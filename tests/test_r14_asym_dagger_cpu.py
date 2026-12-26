"""
CPU-Only Unit & Integration Tests for `scripts/probe_r14_asym_dagger.py`.

Verifies:
  1. Mode 1 (`asym_dagger`) 2-update end-to-end CPU smoke (`N=8, T=8`) with finite decreasing KL
     loss, zero NaNs, beta annealing, optional `--league-dir` + `--payoff-json` support, and clean
     reload via `scripts/eval_v5_scoreboard.py::_load_v5_for_eval`.
  2. Mode 2 (`z_specialist_dagger`) 2-update end-to-end CPU smoke (`N=8, T=8`) with finite
     decreasing KL loss, zero NaNs, duplicate-`z` rejection, `deploy_minimax` weight resolution,
     and clean reload via `_load_v5_for_eval` for `rush`/`farm`/`macro`.
  3. Strict asymmetric observation masking in `asym_dagger`: student actor receives strictly
     `build_sim2real_obs_mask`-masked obs (zero privileged leakage; Ace `plane_y` preserved) while
     the frozen privileged teacher receives unmasked `obs_priv`.
  4. Strict per-`z` teacher routing & zero cross-contamination in `z_specialist_dagger`: each env's
     `z_id` routes exclusively to `T_{z_id}`, and the unified `z_dim=4` student reproduces all 3
     orthogonal specialists from a single checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

# Force strict CPU-only execution (never touch GPU during active R13 training!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    TOWER_FEAT_DIM,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    make_strategy_z_tensor,
    save_v5_checkpoint,
)
from scripts.eval_v5_scoreboard import _load_v5_for_eval
from scripts.probe_r14_asym_dagger import (
    extract_weights_from_payoff_json,
    parse_args as probe_parse_args,
    parse_z_teachers_spec,
    resolve_z_weights,
    run_probe,
)

MAP_PATHS = ["data/maps/offside.toml"]
SMALL_HIDDEN = 64
SMALL_GRU = 48
SMALL_PTR = 32


def _make_teacher_ckpt(
    path: Path,
    sim_hash: str,
    *,
    seed: int,
    sim2real: bool,
    pref_action: int = -1,
    sharp_bias: float = 8.0,
    zero_actor_weight: bool = False,
    strategy_z: str = "",
) -> Path:
    torch.manual_seed(seed)
    m = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=4,
        hidden=SMALL_HIDDEN,
        gru_dim=SMALL_GRU,
        ptr_dim=SMALL_PTR,
    ).cpu()
    with torch.no_grad():
        if zero_actor_weight:
            m.actor_type.weight.zero_()
            m.actor_type.bias.zero_()
        if pref_action >= 0:
            m.actor_type.bias[pref_action] = float(sharp_bias)
    save_v5_checkpoint(
        str(path),
        m,
        opt_actor=None,
        opt_critic=None,
        update=5,
        total_steps=1000,
        sim_hash=sim_hash,
        extra={
            "tag": path.stem,
            "sim2real": bool(sim2real),
            "strategy_z": strategy_z,
            "disable_reserve": True,
        },
    )
    return path


def test_1_asym_dagger_2update_cpu_smoke_and_reload() -> None:
    sim_hash = str(btdb_env.sim_hash("data", MAP_PATHS))
    with tempfile.TemporaryDirectory(prefix="r14_asym_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        teacher_p = _make_teacher_ckpt(
            tmp / "priv_teacher.pt",
            sim_hash,
            seed=101,
            sim2real=False,
            pref_action=0,
            sharp_bias=6.0,
        )
        out_dir = tmp / "asym_out"
        args = probe_parse_args(
            [
                "--mode", "asym_dagger",
                "--teacher-ckpt", str(teacher_p),
                "--save-dir", str(out_dir),
                "--num-envs", "8",
                "--rollout-steps", "8",
                "--updates", "2",
                "--epochs", "4",
                "--minibatches", "2",
                "--replay-window", "2",
                "--lr", "5e-3",
                "--beta-teacher-mix", "0.5",
                "--beta-teacher-mix-end", "0.0",
                "--vf-loss", "mse",
                "--vf-coef", "0.5",
                "--opp-mode", "22",
                "--device", "cpu",
                "--seed", "7",
                "--log-every", "1",
            ]
        )
        summary = run_probe(args)
        hist = summary["history"]
        assert len(hist) == 2, f"Expected 2 updates, got {len(hist)}"
        for rec in hist:
            for k in ("kl_type", "kl_ptr", "kl_cand", "kl_total", "vf_loss", "total_loss"):
                assert np.isfinite(rec[k]), f"Non-finite {k} in asym_dagger: {rec}"
        assert hist[0]["beta_teacher_mix"] == 0.5
        assert hist[-1]["beta_teacher_mix"] == 0.0
        assert hist[-1]["kl_type"] < hist[0]["kl_type"], (
            f"Expected decreasing KL_type in asym_dagger: {hist[0]['kl_type']:.4f} -> {hist[-1]['kl_type']:.4f}"
        )
        assert hist[-1]["kl_total"] < hist[0]["kl_total"], (
            f"Expected decreasing KL_total in asym_dagger: {hist[0]['kl_total']:.4f} -> {hist[-1]['kl_total']:.4f}"
        )

        saved_ckpt = Path(summary["out_ckpt"])
        assert saved_ckpt.exists() and saved_ckpt.name == "latest.pt"
        assert (out_dir / "probe_summary.json").exists()

        # Reload cleanly via eval_v5_scoreboard._load_v5_for_eval (strict sim_hash check!)
        model_eval, meta_eval = _load_v5_for_eval(
            saved_ckpt,
            torch.device("cpu"),
            torch.float32,
            expected_sim_hash=sim_hash,
            allow_hash_mismatch=False,
        )
        assert model_eval.obs_dim == V5_OBS_DIM == 1102
        assert model_eval.num_types == V5_NUM_TYPES == 52
        assert model_eval.z_dim == 4
        assert model_eval.spatial_arch == "oracle_ptr"
        assert meta_eval["obs_dim"] == V5_OBS_DIM

        with torch.no_grad():
            dummy_obs = torch.zeros((2, V5_OBS_DIM), dtype=torch.float32)
            h0 = model_eval.init_hidden(2, torch.device("cpu"), torch.float32)
            logits, _, _ = model_eval.forward_actor_step(dummy_obs, h0)
            assert logits.shape == (2, V5_NUM_TYPES) and torch.isfinite(logits).all()

        # Verify optional --league-dir + --payoff-json codepath works on CPU
        lg_dir = tmp / "league"
        lg_dir.mkdir()
        _make_teacher_ckpt(lg_dir / "opp_a.pt", sim_hash, seed=201, sim2real=True)
        _make_teacher_ckpt(lg_dir / "opp_b.pt", sim_hash, seed=202, sim2real=True)
        payoff_p = tmp / "payoff.json"
        payoff_p.write_text(
            json.dumps({"meta": {"deploy_minimax": {"weights": {"opp_a": 0.7, "opp_b": 0.3}}}}),
            encoding="utf-8",
        )
        args_lg = probe_parse_args(
            [
                "--mode", "asym_dagger",
                "--teacher-ckpt", str(teacher_p),
                "--student-init-ckpt", str(saved_ckpt),
                "--save-dir", str(tmp / "asym_lg_out"),
                "--league-dir", str(lg_dir),
                "--payoff-json", str(payoff_p),
                "--opp-mode", "21",
                "--league-frac", "0.5",
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--epochs", "1",
                "--minibatches", "2",
                "--device", "cpu",
                "--seed", "9",
            ]
        )
        sum_lg = run_probe(args_lg)
        assert sum_lg["n_league"] == 4 and sum_lg["n_bot"] == 4
        assert np.isfinite(sum_lg["history"][0]["total_loss"])

    assert not tmp.exists(), "Temporary directory must be cleaned up"
    print("[PASS] test_1_asym_dagger_2update_cpu_smoke_and_reload")


def test_2_z_specialist_dagger_2update_cpu_smoke_and_reload() -> None:
    sim_hash = str(btdb_env.sim_hash("data", MAP_PATHS))
    with tempfile.TemporaryDirectory(prefix="r14_zspec_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        s1 = _make_teacher_ckpt(tmp / "spec_rush.pt", sim_hash, seed=301, sim2real=True, pref_action=0, sharp_bias=7.0)
        s2 = _make_teacher_ckpt(tmp / "spec_farm.pt", sim_hash, seed=302, sim2real=True, pref_action=1, sharp_bias=7.0)
        s3 = _make_teacher_ckpt(tmp / "spec_macro.pt", sim_hash, seed=303, sim2real=True, pref_action=2, sharp_bias=7.0)

        # Duplicate z code must raise ValueError (strictly 1 specialist per z)
        dup_rejected = False
        try:
            parse_z_teachers_spec(f"1={s1},1={s2}")
        except ValueError:
            dup_rejected = True
        assert dup_rejected, "parse_z_teachers_spec must reject duplicate z codes"

        # Verify deploy_minimax weight resolution from payoff JSON
        payoff_p = tmp / "payoff_dm.json"
        payoff_p.write_text(
            json.dumps(
                {
                    "meta": {
                        "deploy_minimax": {
                            "weights": {"spec_rush": 0.45, "spec_farm": 0.35, "spec_macro": 0.20}
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        z_specs = parse_z_teachers_spec(f"1={s1},2={s2},3={s3}")
        pw = extract_weights_from_payoff_json(str(payoff_p))
        w_dm = resolve_z_weights(z_specs, "deploy_minimax", pw)
        assert np.allclose(w_dm, np.array([0.45, 0.35, 0.20]), atol=1e-6), f"Unexpected dm weights: {w_dm}"

        out_dir = tmp / "zspec_out"
        args = probe_parse_args(
            [
                "--mode", "z_specialist_dagger",
                "--z-teachers", f"1={s1},2={s2},3={s3}",
                "--z-weights", "deploy_minimax",
                "--payoff-json", str(payoff_p),
                "--save-dir", str(out_dir),
                "--num-envs", "8",
                "--rollout-steps", "8",
                "--updates", "2",
                "--epochs", "4",
                "--minibatches", "2",
                "--lr", "5e-3",
                "--beta-teacher-mix", "0.0",
                "--opp-mode", "22",
                "--device", "cpu",
                "--seed", "13",
                "--log-every", "1",
            ]
        )
        summary = run_probe(args)
        hist = summary["history"]
        assert len(hist) == 2
        for rec in hist:
            for k in ("kl_type", "kl_ptr", "kl_cand", "kl_total", "vf_loss", "total_loss"):
                assert np.isfinite(rec[k]), f"Non-finite {k} in z_specialist_dagger: {rec}"
        assert hist[-1]["kl_type"] < hist[0]["kl_type"], (
            f"Expected decreasing KL_type in z_specialist_dagger: {hist[0]['kl_type']:.4f} -> {hist[-1]['kl_type']:.4f}"
        )
        assert hist[-1]["kl_total"] < hist[0]["kl_total"], (
            f"Expected decreasing KL_total in z_specialist_dagger: {hist[0]['kl_total']:.4f} -> {hist[-1]['kl_total']:.4f}"
        )

        saved_ckpt = Path(summary["out_ckpt"])
        assert saved_ckpt.exists()
        for role in ("rush", "farm", "macro"):
            model_eval, meta_eval = _load_v5_for_eval(
                saved_ckpt,
                torch.device("cpu"),
                torch.float32,
                strategy_z=role,
                expected_sim_hash=sim_hash,
                allow_hash_mismatch=False,
            )
            assert model_eval.z_dim == 4
            assert meta_eval["strategy_z"] == role
            with torch.no_grad():
                dummy_obs = torch.zeros((2, V5_OBS_DIM), dtype=torch.float32)
                z_t = make_strategy_z_tensor(role, 2, 4, torch.device("cpu"), torch.float32)
                h0 = model_eval.init_hidden(2, torch.device("cpu"), torch.float32)
                logits, _, _ = model_eval.forward_actor_step(dummy_obs, h0, z=z_t)
                assert logits.shape == (2, V5_NUM_TYPES) and torch.isfinite(logits).all()

    assert not tmp.exists(), "Temporary directory must be cleaned up"
    print("[PASS] test_2_z_specialist_dagger_2update_cpu_smoke_and_reload")


def test_3_asym_dagger_strict_obs_masking_audit() -> None:
    sim_hash = str(btdb_env.sim_hash("data", MAP_PATHS))
    cpu = torch.device("cpu")
    mask = build_sim2real_obs_mask(V5_OBS_DIM, cpu, torch.float32)
    priv_indices = torch.nonzero(mask == 0.0, as_tuple=False).squeeze(-1).tolist()
    assert len(priv_indices) > 0
    for idx in (3, 4, 16, 17, 27, 1004, 1005, 1006, 1007, 1008, 1025):
        assert idx in priv_indices, f"Expected privileged index {idx} to be masked"

    # 1. Perturbation invariance check: changing ONLY privileged dims must produce 0.0 student drift
    #    and >0 privileged teacher drift, while preserving opponent Ace plane_y (+10 when is_ace=1).
    torch.manual_seed(42)
    obs_base = torch.randn((4, V5_OBS_DIM), dtype=torch.float32) * 0.25
    # Make slot 0 of opponent towers a non-Ace (Dart), slot 1 an Ace!
    obs_base[:, OWN_TOWERS_END : OWN_TOWERS_END + NUM_TOWER_SLOTS * TOWER_FEAT_DIM] = 0.0
    obs_base[:, OWN_TOWERS_END + 0 * TOWER_FEAT_DIM + 0] = 1.0   # present
    obs_base[:, OWN_TOWERS_END + 0 * TOWER_FEAT_DIM + 1] = 1.0   # Dart (not Ace)
    obs_base[:, OWN_TOWERS_END + 0 * TOWER_FEAT_DIM + 10] = 0.77 # bank_norm (must be masked!)
    obs_base[:, OWN_TOWERS_END + 1 * TOWER_FEAT_DIM + 0] = 1.0   # present
    obs_base[:, OWN_TOWERS_END + 1 * TOWER_FEAT_DIM + 3] = 1.0   # Ace!
    obs_base[:, OWN_TOWERS_END + 1 * TOWER_FEAT_DIM + 10] = 0.63 # plane_y (must be preserved!)

    obs_pert = obs_base.clone()
    for idx in priv_indices:
        # Leave Ace slot 1 plane_y unchanged so perturbation is strictly privileged
        if idx == OWN_TOWERS_END + 1 * TOWER_FEAT_DIM + 10:
            continue
        obs_pert[:, idx] = 7.5

    stu_in_base = apply_sim2real_obs_mask(obs_base, mask)
    stu_in_pert = apply_sim2real_obs_mask(obs_pert, mask)
    assert torch.allclose(stu_in_base, stu_in_pert, atol=0.0, rtol=0.0), (
        "Student sim2real-masked obs leaked privileged indices!"
    )
    assert float(stu_in_pert[0, OWN_TOWERS_END + 0 * TOWER_FEAT_DIM + 10].item()) == 0.0
    assert abs(float(stu_in_pert[0, OWN_TOWERS_END + 1 * TOWER_FEAT_DIM + 10].item()) - 0.63) < 1e-6

    policy = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM, num_types=V5_NUM_TYPES, spatial_arch="oracle_ptr",
        z_dim=4, hidden=SMALL_HIDDEN, gru_dim=SMALL_GRU, ptr_dim=SMALL_PTR,
    ).eval()
    with torch.no_grad():
        h0 = policy.init_hidden(4, cpu, torch.float32)
        s_log_a, _, _ = policy.forward_actor_step(stu_in_base, h0)
        s_log_b, _, _ = policy.forward_actor_step(stu_in_pert, h0)
        assert float((s_log_a - s_log_b).abs().max().item()) == 0.0

        t_log_a, _, _ = policy.forward_actor_step(obs_base, h0)
        t_log_b, _, _ = policy.forward_actor_step(obs_pert, h0)
        assert float((t_log_a - t_log_b).abs().max().item()) > 1e-3, (
            "Privileged teacher must respond to unmasked privileged observation indices!"
        )

    # 2. Live online rollout audit inside run_probe(asym_dagger)
    records: List[Dict[str, Any]] = []

    def _audit_step(info: Dict[str, Any]) -> None:
        o_priv = info["o_priv"].float()
        o_act = info["o_act"].float()
        tea_obs = info["tea_obs_seen"].float()
        # Teacher MUST receive exact unmasked obs_priv
        assert torch.equal(tea_obs, o_priv), "Teacher did not receive exact unmasked obs_priv in asym_dagger!"
        # Student MUST receive exact sim2real-masked obs
        expected_o_act = apply_sim2real_obs_mask(o_priv, mask)
        assert torch.equal(o_act, expected_o_act), "Student o_act deviated from apply_sim2real_obs_mask!"
        # Check scalar privileged indices (opp.cash=16, opp.eco=17, opp.spikes_left=27) are strictly 0 in o_act
        # and actually non-zero in live VecOffsideEnv obs_priv (e.g. opp starts with cash=650, eco=250, spikes>0!)
        for s_idx in (16, 17, 27):
            assert float(o_act[:, s_idx].abs().max().item()) == 0.0, f"Student obs leaked index {s_idx}"
        records.append(
            {
                "priv_cash_max": float(o_priv[:, 16].abs().max().item()),
                "priv_eco_max": float(o_priv[:, 17].abs().max().item()),
            }
        )

    with tempfile.TemporaryDirectory(prefix="r14_asym_audit_") as tmpdir:
        tmp = Path(tmpdir)
        teacher_p = _make_teacher_ckpt(tmp / "priv_t.pt", sim_hash, seed=401, sim2real=False)
        args = probe_parse_args(
            [
                "--mode", "asym_dagger",
                "--teacher-ckpt", str(teacher_p),
                "--save-dir", str(tmp / "out"),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--epochs", "1",
                "--minibatches", "2",
                "--device", "cpu",
                "--seed", "19",
            ]
        )
        run_probe(args, step_observer=_audit_step)

    assert len(records) == 4
    assert any(r["priv_cash_max"] > 0.0 and r["priv_eco_max"] > 0.0 for r in records), (
        "Expected live VecOffsideEnv obs_priv to contain non-zero opponent cash & eco!"
    )
    print("[PASS] test_3_asym_dagger_strict_obs_masking_audit")


def test_4_z_specialist_strict_routing_and_zero_cross_contamination() -> None:
    """
    Creates 3 strictly orthogonal specialist teachers:
      - z=1 (rush)  -> deterministic Wait1  (action 0, prob > 0.999)
      - z=2 (farm)  -> deterministic Wait4  (action 1, prob > 0.999)
      - z=3 (macro) -> deterministic Wait12 (action 2, prob > 0.999)
    Verifies:
      1. Zero cross-contamination in teacher routing & stored targets at every awake step.
      2. After bounded online DAgger training, the SINGLE unified z_dim=4 student reproduces
         all 3 orthogonal specialists cleanly when queried with z=rush/farm/macro.
    """
    sim_hash = str(btdb_env.sim_hash("data", MAP_PATHS))
    z_seen_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}

    def _audit_routing(info: Dict[str, Any]) -> None:
        env_z = info["env_z_id"]
        routed = info["routed_indices"]
        tp = info["tea_probs_type"].float()
        aw = info["awake_mask"]
        N = env_z.shape[0]

        # Routing partitions 0..N-1 with ZERO overlap and exact match to env_z_id
        seen_env_ids: List[int] = []
        for z_id in (1, 2, 3):
            idx_z = routed[z_id]
            expected = np.flatnonzero(env_z == z_id)
            assert np.array_equal(idx_z, expected), f"Misrouted envs for z={z_id}: {idx_z} != {expected}"
            seen_env_ids.extend(idx_z.tolist())
            z_seen_counts[z_id] += int(idx_z.size)
        assert sorted(seen_env_ids) == list(range(N)), "Routing failed to partition all envs cleanly!"

        # Check target distributions for zero cross-contamination on every awake env
        for i in np.flatnonzero(aw):
            k = int(env_z[i])
            sig_act = k - 1  # z=1 -> act 0, z=2 -> act 1, z=3 -> act 2
            assert float(tp[i, sig_act].item()) > 0.99, (
                f"Expected T_{k} signature prob > 0.99 on act {sig_act}, got {tp[i, sig_act].item():.4f}"
            )
            for other_k in (1, 2, 3):
                if other_k != k:
                    assert float(tp[i, other_k - 1].item()) < 0.01, (
                        f"Cross-contamination! Env z={k} got prob {tp[i, other_k - 1].item():.4f} on act {other_k - 1}"
                    )

    with tempfile.TemporaryDirectory(prefix="r14_zspec_route_") as tmpdir:
        tmp = Path(tmpdir)
        s1 = _make_teacher_ckpt(
            tmp / "t_rush.pt", sim_hash, seed=501, sim2real=True,
            pref_action=0, sharp_bias=12.0, zero_actor_weight=True,
        )
        s2 = _make_teacher_ckpt(
            tmp / "t_farm.pt", sim_hash, seed=502, sim2real=True,
            pref_action=1, sharp_bias=12.0, zero_actor_weight=True,
        )
        s3 = _make_teacher_ckpt(
            tmp / "t_macro.pt", sim_hash, seed=503, sim2real=True,
            pref_action=2, sharp_bias=12.0, zero_actor_weight=True,
        )
        args = probe_parse_args(
            [
                "--mode", "z_specialist_dagger",
                "--z-teachers", f"1={s1},2={s2},3={s3}",
                "--z-weights", "1=0.34,2=0.33,3=0.33",
                "--save-dir", str(tmp / "unified"),
                "--num-envs", "12",
                "--rollout-steps", "8",
                "--updates", "3",
                "--epochs", "5",
                "--minibatches", "2",
                "--lr", "1e-2",
                "--vf-coef", "0.0",
                "--beta-teacher-mix", "0.0",
                "--opp-mode", "22",
                "--device", "cpu",
                "--seed", "29",
                "--log-every", "1",
            ]
        )
        summary = run_probe(args, step_observer=_audit_routing)
        assert all(c > 0 for c in z_seen_counts.values()), f"Expected all 3 z codes exercised, got {z_seen_counts}"

        # Reload unified student and confirm z=rush/farm/macro cleanly separate onto actions 0, 1, 2!
        model_u, _ = _load_v5_for_eval(
            Path(summary["out_ckpt"]),
            torch.device("cpu"),
            torch.float32,
            expected_sim_hash=sim_hash,
            allow_hash_mismatch=False,
        )
        with torch.no_grad():
            probe_obs = torch.zeros((1, V5_OBS_DIM), dtype=torch.float32)
            for role, expected_act in (("rush", 0), ("farm", 1), ("macro", 2)):
                z_vec = make_strategy_z_tensor(role, 1, 4, torch.device("cpu"), torch.float32)
                h0 = model_u.init_hidden(1, torch.device("cpu"), torch.float32)
                logits, _, _ = model_u.forward_actor_step(probe_obs, h0, z=z_vec)
                pred_act = int(logits[0, :3].argmax().item())
                assert pred_act == expected_act, (
                    f"Unified z_dim=4 student failed to separate z={role}: "
                    f"expected act {expected_act}, got {pred_act} (logits[:3]={logits[0, :3].tolist()})"
                )

    print("[PASS] test_4_z_specialist_strict_routing_and_zero_cross_contamination")


def test_5_all_four_heads_live_grad_exercise() -> None:
    """
    Confirms ALL 4 factored distillation heads (`type`, `ptr`, `place_oracle`, `value`) execute
    with non-zero finite gradients & loss in live `VecOffsideEnv` rollouts.
    """
    sim_hash = str(btdb_env.sim_hash("data", MAP_PATHS))
    with tempfile.TemporaryDirectory(prefix="r14_4heads_") as tmpdir:
        tmp = Path(tmpdir)
        torch.manual_seed(707)
        m = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=SMALL_HIDDEN,
            gru_dim=SMALL_GRU,
            ptr_dim=SMALL_PTR,
        ).cpu()
        with torch.no_grad():
            # Strongly favor PlaceDart (3) and pointer verb SetTarget/Upgrade (6..12) so both place & ptr trigger immediately!
            m.actor_type.weight.zero_()
            m.actor_type.bias.fill_(-5.0)
            m.actor_type.bias[3] = 4.0   # PlaceDart (oracle placement head)
            m.actor_type.bias[9] = 6.0   # SetTargetFirst (always legal pointer verb once a Dart is placed!)
            m.critic_head[2].bias.fill_(1.5)  # Distinct value target != 0.5
        t_path = tmp / "four_head_teacher.pt"
        save_v5_checkpoint(
            str(t_path), m, None, None, update=1, total_steps=100, sim_hash=sim_hash,
            extra={"sim2real": False, "disable_reserve": True},
        )
        args = probe_parse_args(
            [
                "--mode", "asym_dagger",
                "--teacher-ckpt", str(t_path),
                "--save-dir", str(tmp / "out"),
                "--num-envs", "8",
                "--rollout-steps", "8",
                "--updates", "2",
                "--epochs", "2",
                "--minibatches", "2",
                "--beta-teacher-mix", "1.0",
                "--beta-teacher-mix-end", "0.5",
                "--vf-loss", "mse",
                "--vf-coef", "0.5",
                "--opp-mode", "21",
                "--device", "cpu",
                "--seed", "77",
                "--log-every", "1",
            ]
        )
        summary = run_probe(args)
        hist = summary["history"]
        assert any(r["kl_type"] > 0.0 for r in hist), f"Expected kl_type > 0: {hist}"
        assert any(r["kl_cand"] > 0.0 for r in hist), f"Expected kl_cand > 0: {hist}"
        assert any(r["kl_ptr"] > 0.0 for r in hist), f"Expected kl_ptr > 0: {hist}"
        assert any(r["vf_loss"] > 0.0 for r in hist), f"Expected vf_loss > 0: {hist}"
        for r in hist:
            assert all(np.isfinite(r[k]) for k in ("kl_type", "kl_ptr", "kl_cand", "vf_loss", "total_loss"))
    print("[PASS] test_5_all_four_heads_live_grad_exercise")


def main() -> None:
    test_1_asym_dagger_2update_cpu_smoke_and_reload()
    test_2_z_specialist_dagger_2update_cpu_smoke_and_reload()
    test_3_asym_dagger_strict_obs_masking_audit()
    test_4_z_specialist_strict_routing_and_zero_cross_contamination()
    test_5_all_four_heads_live_grad_exercise()
    print("\nALL R14 ASYMMETRIC DAGGER & Z-SPECIALIST CPU TESTS PASSED (5/5)!")


if __name__ == "__main__":
    main()
