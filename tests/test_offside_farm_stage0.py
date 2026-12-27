"""
CPU-Only Unit & Integration Tests for Offside-Farm Stage 0B:
  - Annealed KL-to-Anchor PPO (`rl/train_v5.py`: `--kl-anchor-*`, Forward & Reverse KL)
  - RandLock Probe Flags (`rl/train_v5.py` + `rl/rand_lock.py`: `--rand-lock-no-obs-flag`, `--rand-lock-min-unlocked-tail`)
  - `DfaRef` Online DAgger (`rl/clone_v4_to_v5.py`: `--teacher-mode dfa_ref`, `D_map=48`, masked label smoothing,
    label sanitizer, MC critic win-outcome targets, external V5 opponents `--opp-v5-ckpts`, checkpoint schema)

Run strictly on CPU with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_DIM,
    CAND_MAP_SUMMARY_VERSION,
    build_cand_map_summary,
)
from rl.clone_v4_to_v5 import (
    _masked_ce_and_acc,
    build_dagger_checkpoint_extra,
    build_dagger_student,
    compute_mc_win_targets,
    parse_args as clone_parse_args,
    run_dagger_clone,
    sanitize_v5_teacher_labels,
)
from rl.rand_lock import MIN_FINAL_UNLOCKED_UPDATES, RandLockController
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    compute_kl_anchor_coef,
    compute_masked_kl_anchor,
    load_v5_model,
    parse_args as v5_parse_args,
    run_v5_training,
    save_v5_checkpoint,
)


def _make_mini_ckpt(
    path: Path,
    sim_hash: str,
    *,
    map_summary_dim: int = 0,
    seed: int = 0,
) -> V5DFAGruPolicy:
    torch.manual_seed(seed)
    m = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=4,
        hidden=64,
        gru_dim=32,
        ptr_dim=16,
        map_summary_dim=map_summary_dim,
    )
    opt_a = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt_c = torch.optim.AdamW(m.parameters(), lr=1e-3)
    save_v5_checkpoint(
        str(path),
        m,
        opt_a,
        opt_c,
        update=1,
        total_steps=0,
        sim_hash=sim_hash,
        extra={
            "sim2real": True,
            "disable_reserve": True,
            "wait1_only": True,
            "strategy_z": "zero",
            "forbid_farm": False,
        },
    )
    return m


# =============================================================================
# 1. Forward & Reverse Masked KL-to-Anchor Math + Annealing Schedule
# =============================================================================


def test_kl_anchor_math_and_schedule() -> None:
    torch.manual_seed(17)
    B, A = 6, V5_NUM_TYPES
    # Sparse legal masks including: 1 legal action, 2 legal actions, PlaceFarm legal, and 0 legal (degenerate)
    t_mask = torch.zeros((B, A), dtype=torch.bool)
    t_mask[0, 0] = True                                 # single legal action (Wait1)
    t_mask[1, [0, 4]] = True                            # Wait1 + PlaceFarm
    t_mask[2, [0, 4, 6, 28]] = True                     # Wait1 + PlaceFarm + UpgradeP1 + Send
    t_mask[3, [0, 3, 4, 5, 6]] = True
    t_mask[4, [0, 4]] = True
    # Row 5: all-False degenerate mask -> must produce 0.0 and zero NaN!

    anc_logits = torch.randn((B, A), dtype=torch.float32) * 2.0
    # Extreme values on illegal entries must never leak or create NaN
    anc_logits_dirty = anc_logits.clone()
    anc_logits_dirty[~t_mask] = 50.0

    # 1a. Identical logits -> exact 0.0 for both Forward and Reverse KL
    kl_fwd_same = compute_masked_kl_anchor(anc_logits, anc_logits_dirty, t_mask, reverse=False)
    kl_rev_same = compute_masked_kl_anchor(anc_logits, anc_logits_dirty, t_mask, reverse=True)
    assert torch.isfinite(kl_fwd_same) and float(kl_fwd_same.item()) < 1e-6
    assert torch.isfinite(kl_rev_same) and float(kl_rev_same.item()) < 1e-6

    # 1b. Dropping PlaceFarm (idx=4) probability makes Forward KL strongly positive & larger than Reverse KL
    anc_farm = torch.zeros((2, A), dtype=torch.float32)
    cur_drop = torch.zeros((2, A), dtype=torch.float32)
    m_farm = torch.zeros((2, A), dtype=torch.bool)
    m_farm[:, [0, 4]] = True
    anc_farm[:, 4] = 3.0     # anchor strongly prefers PlaceFarm (~95%)
    cur_drop[:, 0] = 4.0     # current policy collapses onto Wait1 (~98%)
    cur_drop.requires_grad_(True)

    kl_fwd = compute_masked_kl_anchor(cur_drop, anc_farm, m_farm, reverse=False)
    assert torch.isfinite(kl_fwd) and float(kl_fwd.item()) > 2.5, f"Expected large forward KL, got {kl_fwd.item()}"
    kl_fwd.backward()
    assert cur_drop.grad is not None and torch.isfinite(cur_drop.grad).all()
    # Zero gradient on every illegal action
    assert float(cur_drop.grad[~m_farm].abs().max().item()) == 0.0
    # Negative gradient on PlaceFarm logit (pushes PlaceFarm UP!)
    assert float(cur_drop.grad[:, 4].mean().item()) < -0.1

    # Reverse KL also finite, positive, and zero-grad on illegal actions
    cur_drop_r = cur_drop.detach().clone().requires_grad_(True)
    kl_rev = compute_masked_kl_anchor(cur_drop_r, anc_farm, m_farm, reverse=True)
    assert torch.isfinite(kl_rev) and float(kl_rev.item()) > 1.0
    assert abs(float(kl_fwd.item()) - float(kl_rev.item())) > 0.1
    kl_rev.backward()
    assert cur_drop_r.grad is not None and torch.isfinite(cur_drop_r.grad).all()
    assert float(cur_drop_r.grad[~m_farm].abs().max().item()) == 0.0

    # 1c. Burn-in masking (`valid_grad`) ignores masked-out rows cleanly
    vg = torch.tensor([1.0, 0.0], dtype=torch.float32)
    cur_bi = cur_drop.detach().clone()
    cur_bi[0] = anc_farm[0]  # row 0 identical -> KL = 0; row 1 huge KL but masked by vg=0
    kl_bi = compute_masked_kl_anchor(cur_bi, anc_farm, m_farm, reverse=False, valid_grad=vg, n_vg=1.0)
    assert float(kl_bi.item()) < 1e-6

    # 1d. Linear annealing schedule checks
    # 500u with anneal_end=300, coef=0.04 -> 0.0 gives strict 0.0 on U301..U500 (200 pure-RL updates)
    assert abs(compute_kl_anchor_coef(1, 0.04, 0.0, 300, 500) - 0.04) < 1e-9
    mid = compute_kl_anchor_coef(150, 0.04, 0.0, 300, 500)
    assert 0.019 < mid < 0.021
    assert compute_kl_anchor_coef(300, 0.04, 0.0, 300, 500) == 0.0
    for u in range(301, 501):
        assert compute_kl_anchor_coef(u, 0.04, 0.0, 300, 500) == 0.0

    # 2u with anneal_end=1 -> U1 = 0.04, U2 = 0.0
    assert abs(compute_kl_anchor_coef(1, 0.04, 0.0, 1, 2) - 0.04) < 1e-9
    assert compute_kl_anchor_coef(2, 0.04, 0.0, 1, 2) == 0.0

    # anneal_end=0 defaults to total_updates
    assert abs(compute_kl_anchor_coef(1, 0.05, 0.01, 0, 5) - 0.05) < 1e-9
    assert abs(compute_kl_anchor_coef(3, 0.05, 0.01, 0, 5) - 0.03) < 1e-9
    assert abs(compute_kl_anchor_coef(5, 0.05, 0.01, 0, 5) - 0.01) < 1e-9


# =============================================================================
# 2. End-to-End 2-Update CPU `run_v5_training`: KL-Anchor + RandLock Probe Flags
# =============================================================================


def test_train_v5_kl_anchor_and_randlock_no_obs_flag_e2e_cpu() -> None:
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    # RandLockController accepts explicit min_final_unlocked_updates < 400 while preserving default 400
    ctrl_fast = RandLockController(
        num_envs=8,
        arch="v5",
        total_updates=500,
        anneal_end=300,
        min_final_unlocked_updates=200,
        data_dir=data_abs,
        seed=7,
    )
    assert ctrl_fast.prob(0) == 1.0
    assert ctrl_fast.prob(300) == 0.0
    rejected_default = False
    try:
        RandLockController(num_envs=8, arch="v5", total_updates=500, anneal_end=300, data_dir=data_abs)
    except ValueError:
        rejected_default = True
    assert rejected_default, f"Default min_final_unlocked_updates={MIN_FINAL_UNLOCKED_UPDATES} must stay enforced"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_ckpt = td_p / "init_d48.pt"
        anchor_ckpt = td_p / "anchor_d48.pt"
        _make_mini_ckpt(init_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=11)
        _make_mini_ckpt(anchor_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=29)

        save_dir = td_p / "run_kla_rlock"
        jsonl_path = save_dir / "train_metrics.jsonl"
        args = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", str(CAND_MAP_SUMMARY_DIM),
                "--init-ckpt", str(init_ckpt),
                "--kl-anchor-ckpt", str(anchor_ckpt),
                "--kl-anchor-coef", "0.04",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "1",
                "--rand-lock",
                "--rand-lock-no-obs-flag",
                "--rand-lock-min-unlocked-tail", "1",
                "--rand-lock-anneal-end", "1",
                "--save-dir", str(save_dir),
                "--log-jsonl", str(jsonl_path),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "2",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "22",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "2",
                "--seed", "105",
            ]
        )

        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            run_v5_training(args)
        finally:
            os.chdir(prev_cwd)

        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2, f"Expected 2 metric rows, got {len(rows)}"
        # Update 1: KL-anchor active (coef=0.04, kl_anchor > 0)
        assert abs(float(rows[0]["kl_anchor_coef"]) - 0.04) < 1e-6, rows[0]
        assert float(rows[0]["kl_anchor"]) > 0.0, f"Expected kl_anchor > 0 on U1, got {rows[0]}"
        # Update 2: strict 0.0 pure unregularized RL tail
        assert float(rows[1]["kl_anchor_coef"]) == 0.0, rows[1]
        assert float(rows[1]["kl_anchor"]) == 0.0, rows[1]
        # RandLock prob schedule active on U1, unlocked on U2
        assert abs(float(rows[0]["rand_lock_prob"]) - 1.0) < 1e-6, rows[0]
        assert float(rows[1]["rand_lock_prob"]) == 0.0, rows[1]

        # Saved checkpoint MUST have obs_dim == 1102 and has_ep_locked_feature == False!
        latest_ckpt = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert int(latest_ckpt["obs_dim"]) == V5_OBS_DIM == 1102, latest_ckpt["obs_dim"]
        assert bool(latest_ckpt["has_ep_locked_feature"]) is False
        assert int(latest_ckpt["map_summary_dim"]) == CAND_MAP_SUMMARY_DIM

        # Also verify compatibility with --critic-warmup-updates 1 (U1 critic-only, U2 actor+KLA)
        save_dir_wu = td_p / "run_kla_warmup"
        jsonl_wu = save_dir_wu / "train_metrics.jsonl"
        args_wu = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", str(CAND_MAP_SUMMARY_DIM),
                "--init-ckpt", str(init_ckpt),
                "--kl-anchor-ckpt", str(anchor_ckpt),
                "--kl-anchor-coef", "0.04",
                "--kl-anchor-coef-end", "0.02",
                "--kl-anchor-anneal-end", "2",
                "--kl-anchor-reverse",
                "--critic-warmup-updates", "1",
                "--save-dir", str(save_dir_wu),
                "--log-jsonl", str(jsonl_wu),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "2",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "22",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "2",
                "--seed", "106",
            ]
        )
        try:
            os.chdir(td_p)
            run_v5_training(args_wu)
        finally:
            os.chdir(prev_cwd)
        rows_wu = [json.loads(ln) for ln in jsonl_wu.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows_wu) == 2
        assert float(rows_wu[0]["kl_anchor"]) == 0.0  # critic-only warmup skipped actor update
        assert abs(float(rows_wu[1]["kl_anchor_coef"]) - 0.02) < 1e-6
        assert float(rows_wu[1]["kl_anchor"]) > 0.0


# =============================================================================
# 3. `rl/clone_v4_to_v5.py`: Label Smoothing, Sanitizer, MC Critic, D_map=48, CLI
# =============================================================================


def test_clone_label_smoothing_sanitizer_mc_critic_and_dmap48_schema() -> None:
    torch.manual_seed(33)
    B, A = 4, V5_NUM_TYPES
    mask = torch.zeros((B, A), dtype=torch.bool)
    mask[0, 0] = True                       # single legal action
    mask[1, [0, 4, 6]] = True               # 3 legal actions
    mask[2, [0, 4, 6, 28, 29]] = True       # 5 legal actions
    mask[3, [0, 3]] = True                  # 2 legal actions
    targets = torch.tensor([0, 4, 28, 3], dtype=torch.long)

    logits_a = torch.randn((B, A), dtype=torch.float32)
    logits_b = logits_a.clone()
    logits_b[~mask] = 100.0  # huge perturbation on illegal actions must NOT affect loss or grad!

    # 3a. eps=0.0 matches F.cross_entropy
    loss0_a, acc0_a = _masked_ce_and_acc(logits_a, mask, targets, label_smooth=0.0)
    loss0_ref = F.cross_entropy(logits_a.masked_fill(~mask, -1e9), targets)
    assert abs(float(loss0_a.item()) - float(loss0_ref.item())) < 1e-6
    assert 0.0 <= float(acc0_a.item()) <= 1.0

    # 3b. eps=0.03: exact masked label smoothing ONLY across legal actions
    eps = 0.03
    la_req = logits_a.clone().requires_grad_(True)
    lb_req = logits_b.clone().requires_grad_(True)
    ls_a, _ = _masked_ce_and_acc(la_req, mask, targets, label_smooth=eps)
    ls_b, _ = _masked_ce_and_acc(lb_req, mask, targets, label_smooth=eps)
    assert abs(float(ls_a.item()) - float(ls_b.item())) < 1e-6, "Illegal logits leaked into label-smoothed CE!"
    ls_a.backward()
    assert la_req.grad is not None and torch.isfinite(la_req.grad).all()
    assert float(la_req.grad[~mask].abs().max().item()) == 0.0, "Non-zero gradient leaked to illegal action!"

    # Manual verification on row 1 (legal={0, 4, 6}, target=4)
    lp1 = F.log_softmax(logits_a[1].masked_fill(~mask[1], -1e9), dim=-1)
    expected_row1 = -((1.0 - eps + eps / 3.0) * lp1[4] + (eps / 3.0) * lp1[0] + (eps / 3.0) * lp1[6])
    got_row1, _ = _masked_ce_and_acc(logits_a[1:2], mask[1:2], targets[1:2], label_smooth=eps)
    assert abs(float(got_row1.item()) - float(expected_row1.item())) < 1e-6

    # Single-legal-action row 0 gives exact 0.0 even with eps=0.03
    got_row0, acc_row0 = _masked_ce_and_acc(logits_a[0:1], mask[0:1], targets[0:1], label_smooth=eps)
    assert abs(float(got_row0.item())) < 1e-6 and float(acc_row0.item()) == 1.0

    # 3c. Teacher label sanitizer (`sanitize_v5_teacher_labels`)
    tm = np.zeros((6, V5_NUM_TYPES), dtype=np.bool_)
    tm[:, 0] = True
    tm[0, 4] = True                          # PlaceFarm legal
    tm[1, 4] = True                          # PlaceFarm legal, but candidate bit unset -> fallback
    tm[2, V5_PTR_TYPE_START] = True          # UpgradeP1 legal, slot 5 bit set -> valid
    tm[3, V5_PTR_TYPE_START] = True          # UpgradeP1 legal, slot 7 bit unset -> fallback
    tm[4, 28] = True                         # Send legal -> valid (arg1 forced to 0)
    # Row 5: type 28 NOT legal in tm -> fallback

    pm = np.zeros((6, V5_NUM_PTR_TYPES), dtype=np.uint32)
    pm[2, 0] = np.uint32(1 << 5)
    cand = np.zeros((6, 3, 2), dtype=np.uint64)
    cand[0, 1, 1] = np.uint64(1 << 3)        # slot=1 (Farm), candidate 64+3=67

    raw_at = np.array([4, 4, V5_PTR_TYPE_START, V5_PTR_TYPE_START, 28, 28], dtype=np.int64)
    raw_a1 = np.array([67, 67, 5, 7, 99, 0], dtype=np.int64)
    san_at, san_a1, n_fb = sanitize_v5_teacher_labels(raw_at, raw_a1, tm, pm, cand)
    assert n_fb == 3, f"Expected 3 fallbacks, got {n_fb}"
    assert san_at.tolist() == [4, 0, V5_PTR_TYPE_START, 0, 28, 0]
    assert san_a1.tolist() == [67, 0, 5, 0, 0, 0]

    # 3d. MC win-outcome targets for privileged critic
    done_cpu = np.zeros((5, 2), dtype=np.bool_)
    win_cpu = np.full((5, 2), 0.5, dtype=np.float32)
    # Env 0: win at t=2, then incomplete tail t=3..4
    done_cpu[2, 0] = True
    win_cpu[2, 0] = 1.0
    # Env 1: loss at t=1, draw at t=4
    done_cpu[1, 1] = True
    win_cpu[1, 1] = 0.0
    done_cpu[4, 1] = True
    win_cpu[4, 1] = 0.5
    mc_t, mc_v = compute_mc_win_targets(done_cpu, win_cpu)
    assert np.allclose(mc_t[:, 0], [1.0, 1.0, 1.0, 0.5, 0.5])
    assert np.allclose(mc_v[:, 0], [1.0, 1.0, 1.0, 0.0, 0.0])
    assert np.allclose(mc_t[:, 1], [0.0, 0.0, 0.5, 0.5, 0.5])
    assert np.allclose(mc_v[:, 1], [1.0, 1.0, 1.0, 1.0, 1.0])

    # 3e. CLI parsing + D_map=48 model construction & checkpoint 0.00-drift round-trip
    cli_args = clone_parse_args(
        [
            "--teacher-mode", "dfa_ref",
            "--map-summary-dim", "48",
            "--label-smooth", "0.03",
            "--opp-v5-ckpts", "opp_a.pt", "opp_b.pt",
            "--wait1-only",
            "--disable-reserve",
            "--hidden", "64",
            "--gru-dim", "32",
            "--ptr-dim", "16",
            "--device", "cpu",
        ]
    )
    assert cli_args.teacher_mode == "dfa_ref"
    assert cli_args.map_summary_dim == 48
    assert abs(cli_args.label_smooth - 0.03) < 1e-9
    assert cli_args.opp_v5_ckpts == ["opp_a.pt", "opp_b.pt"]
    assert cli_args.wait1_only is True
    assert cli_args.disable_reserve is True

    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))
    stu = build_dagger_student(cli_args, torch.device("cpu"))
    assert stu.map_summary_dim == 48 and stu.actor_map_res is not None and stu.critic_map_res is not None
    # Give map-summary residual non-zero weights to verify exact round-trip preservation!
    with torch.no_grad():
        stu.actor_map_res.fc2.weight.fill_(0.02)
        stu.critic_map_res.fc2.weight.fill_(-0.01)

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "dagger_d48.pt"
        save_v5_checkpoint(
            str(ckpt_p),
            stu,
            None,
            None,
            update=10,
            total_steps=4096,
            sim_hash=sim_h,
            extra=build_dagger_checkpoint_extra(cli_args, elapsed_s=1.23),
        )
        raw_ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        for req_k in (
            "model", "arch", "spatial_arch", "obs_dim", "priv_dim", "map_summary_dim",
            "cand_map_summary_version", "sim_hash", "sim_physics_version",
            "v5_mask_version", "wait1_only", "disable_reserve", "args",
        ):
            assert req_k in raw_ck, f"Missing checkpoint key: {req_k}"
        assert raw_ck["arch"] == "v5_dfa_gru" and raw_ck["spatial_arch"] == "oracle_ptr"
        assert int(raw_ck["map_summary_dim"]) == 48
        assert raw_ck["cand_map_summary_version"] == CAND_MAP_SUMMARY_VERSION
        assert raw_ck["wait1_only"] is True and raw_ck["disable_reserve"] is True

        reloaded, _ = load_v5_model(str(ckpt_p), torch.device("cpu"), expected_sim_hash=sim_h)
        assert reloaded.map_summary_dim == 48
        obs_t = torch.randn((4, V5_OBS_DIM), dtype=torch.float32)
        ms_t = torch.randn((4, 48), dtype=torch.float32)
        h0 = stu.init_hidden(4, torch.device("cpu"))
        hc0 = stu.init_critic_hidden(4, torch.device("cpu"))
        with torch.no_grad():
            tl1, _, _ = stu.forward_actor_step(obs_t, h0, map_summary=ms_t)
            tl2, _, _ = reloaded.forward_actor_step(obs_t, h0, map_summary=ms_t)
            v1, _ = stu.forward_critic_step(obs_t, hc0, map_summary=ms_t)
            v2, _ = reloaded.forward_critic_step(obs_t, hc0, map_summary=ms_t)
        assert float((tl1 - tl2).abs().max().item()) == 0.0
        assert float((v1 - v2).abs().max().item()) == 0.0


# =============================================================================
# 4. `dfa_ref` Online DAgger End-to-End Smoke Test (Live Wheel if Built, Else Mocked)
# =============================================================================


def test_clone_dfa_ref_dagger_e2e_with_mixed_dmap_opp_v5_ckpts() -> None:
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    probe_env = btdb_env.VecOffsideEnv(data_abs, 4, 6, 2000, 22, 0.0, False, [map_abs], 0, True, False, 1)
    has_live_rust_dfa_ref = hasattr(probe_env, "expert_dfa_ref_v5_labels_into")
    del probe_env

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        opp_d0 = td_p / "opp_d0.pt"
        opp_d48 = td_p / "opp_d48.pt"
        out_ckpt = td_p / "dfa_ref_student.pt"
        _make_mini_ckpt(opp_d0, sim_h, map_summary_dim=0, seed=51)
        _make_mini_ckpt(opp_d48, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=52)

        # mode=22 has external P1 slots so --opp-v5-ckpts exercises BOTH D_map=0 and D_map=48 opponents!
        args = clone_parse_args(
            [
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--label-smooth", "0.03",
                "--opp-v5-ckpts", str(opp_d0), str(opp_d48),
                "--out", str(out_ckpt),
                "--tag", "test_dfa_ref_d48",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--mode", "22",
                "--updates", "1",
                "--epochs", "1",
                "--minibatches", "2",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--device", "cpu",
                "--log-every", "1",
                "--save-every", "1",
                "--seed", "77",
            ]
        )

        if has_live_rust_dfa_ref:
            run_dagger_clone(args)
        else:
            # Stage 0A Rust wheel not rebuilt yet: wrap real VecOffsideEnv to supply expert_dfa_ref_v5_labels_into
            real_cls = btdb_env.VecOffsideEnv

            class _EnvProxy:
                def __init__(self, *a, **kw):
                    self._inner = real_cls(*a, **kw)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def expert_dfa_ref_v5_labels_into(self, player_idx: int, at5_np: np.ndarray, a15_np: np.ndarray) -> None:
                    # Emit legal Wait1 (0, 0) plus an intentionally illegal probe to verify mask-checking
                    at5_np.fill(0)
                    a15_np.fill(0)
                    if at5_np.size > 1:
                        at5_np[1] = 4  # PlaceFarm (falls back to Wait1 if unmasked)
                        a15_np[1] = 0

            with mock.patch.object(btdb_env, "VecOffsideEnv", side_effect=_EnvProxy):
                run_dagger_clone(args)

        assert out_ckpt.exists(), "DAgger output checkpoint was not saved!"
        reloaded, ck = load_v5_model(str(out_ckpt), torch.device("cpu"), expected_sim_hash=sim_h)
        assert reloaded.map_summary_dim == 48
        assert ck["teacher_mode"] == "dfa_ref"
        assert ck["cand_map_summary_version"] == CAND_MAP_SUMMARY_VERSION
        assert abs(float(ck["label_smooth"]) - 0.03) < 1e-9
        assert len(ck["opp_v5_ckpts"]) == 2


# =============================================================================
# 5. Syntax Compilation Check on All Stage 0B Owned Files
# =============================================================================


def test_stage0b_py_compile() -> None:
    for rel in (
        "rl/clone_v4_to_v5.py",
        "rl/train_v5.py",
        "rl/rand_lock.py",
        "tests/test_offside_farm_stage0.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    test_kl_anchor_math_and_schedule()
    test_train_v5_kl_anchor_and_randlock_no_obs_flag_e2e_cpu()
    test_clone_label_smoothing_sanitizer_mc_critic_and_dmap48_schema()
    test_clone_dfa_ref_dagger_e2e_with_mixed_dmap_opp_v5_ckpts()
    test_stage0b_py_compile()
    print("[OK] All Stage 0B tests passed!", flush=True)
