"""
CPU-Only Unit & Integration Tests for Offside-Farm Stage 0B:
  - Annealed KL-to-Anchor PPO (`rl/train_v5.py`: `--kl-anchor-*`, Forward & Reverse KL)
  - RandLock Probe Flags (`rl/train_v5.py` + `rl/rand_lock.py`: `--rand-lock-no-obs-flag`, `--rand-lock-min-unlocked-tail`)
  - `DfaRef` Online DAgger (`rl/clone_v4_to_v5.py`: `--teacher-mode dfa_ref`, `D_map=48`, masked label smoothing,
    label sanitizer, MC critic win-outcome targets, external V5 opponents `--opp-v5-ckpts`, checkpoint schema)

Run strictly on CPU with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import contextlib
import io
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
    _MACRO_VERB_IDS,
    _UPG_P1_IDX,
    _UPG_P2_IDX,
    _masked_ce_and_acc,
    apply_early_republic_teacher_overlay,
    build_dagger_checkpoint_extra,
    build_dagger_student,
    classify_teacher_farm_upg_and_abilities,
    compute_mc_win_targets,
    compute_rep30_farm_ptr_weights,
    compute_sub_brf_p2_leak_counts,
    compute_upg_p2_farm_ptr_weights,
    detect_farm_only_p2_tokens,
    detect_sub_brf_farm_slots,
    load_weighted_dagger_fork_archives,
    parse_args as clone_parse_args,
    run_dagger_clone,
    sanitize_v5_teacher_labels,
)
from rl.nash_psro import export_v5_payoff_json, solve_symmetric_nash
from rl.rand_lock import MIN_FINAL_UNLOCKED_UPDATES, RandLockController
from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    build_kl_anchor_valid_mask,
    compute_kl_anchor_coef,
    compute_masked_kl_anchor,
    compute_masked_ptr_kl_anchor,
    compute_nash_adapt_probs,
    load_v5_model,
    parse_args as v5_parse_args,
    partition_pfsp_slices,
    resolve_pfsp_k_sim,
    run_v5_training,
    save_v5_checkpoint,
    select_startup_pfsp_k_slots,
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
# 5. Stage 2.0B: DAgger R16-R28 Fork Support & Optional KL-Anchor Round Cap
# =============================================================================


def test_clone_dfa_ref_fork_archive_and_burnin_e2e_cpu() -> None:
    """
    1-update CPU E2E smoke test for `rl/clone_v4_to_v5.py` with:
      - `--teacher-mode dfa_ref --map-summary-dim 48`
      - `--fork-archive data/fork_archives/offside_v2026_4_r16_28_train.btdbarch`
      - `--fork-prob 0.50 --fork-include-bots --fork-burnin 2 --allow-hash-mismatch`
    Also unit-tests `_masked_ce_and_acc(..., valid_grad=...)` zero-gradient burn-in masking.
    """
    # 5a. Unit check: _masked_ce_and_acc burn-in mask zeros out loss & gradient on masked rows
    torch.manual_seed(41)
    B, A = 4, V5_NUM_TYPES
    mask = torch.zeros((B, A), dtype=torch.bool)
    mask[:, [0, 4, 6]] = True
    targets = torch.tensor([4, 6, 0, 4], dtype=torch.long)
    vg = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    for eps in (0.0, 0.03):
        logits = torch.randn((B, A), dtype=torch.float32, requires_grad=True)
        loss_vg, acc_vg = _masked_ce_and_acc(logits, mask, targets, label_smooth=eps, valid_grad=vg)
        loss_vg.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        # Masked-out burn-in rows (1 and 3) must receive exact 0.0 gradient
        assert float(logits.grad[[1, 3]].abs().max().item()) == 0.0
        # Active rows (0 and 2) must match computing on rows [0, 2] alone
        loss_ref, acc_ref = _masked_ce_and_acc(logits.detach()[[0, 2]], mask[[0, 2]], targets[[0, 2]], label_smooth=eps)
        assert abs(float(loss_vg.item()) - float(loss_ref.item())) < 1e-6
        assert abs(float(acc_vg.item()) - float(acc_ref.item())) < 1e-6

    # 5b. 1-update CPU E2E smoke test with real R16-R28 fork archive
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    arch_abs = str(REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch")
    assert Path(arch_abs).exists(), f"Expected fork archive at {arch_abs}"
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    with tempfile.TemporaryDirectory() as td:
        out_ckpt = Path(td) / "dagger_fork_d48.pt"
        args = clone_parse_args(
            [
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--label-smooth", "0.03",
                "--fork-archive", arch_abs,
                "--fork-prob", "0.50",
                "--fork-include-bots",
                "--fork-burnin", "2",
                "--allow-hash-mismatch",
                "--out", str(out_ckpt),
                "--tag", "test_dagger_fork_d48",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--num-envs", "8",
                "--rollout-steps", "6",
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
                "--seed", "88",
            ]
        )
        assert args.fork_archive == arch_abs
        assert abs(args.fork_prob - 0.50) < 1e-9
        assert args.fork_include_bots is True
        assert args.fork_burnin == 2

        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            run_dagger_clone(args)
        out_txt = stdout_buf.getvalue()
        assert "[V5-DAGGER-FORK] Loaded" in out_txt, out_txt
        assert "Acc(FarmUpg/GZ)=" in out_txt, out_txt
        assert "ForkP=0.50 Tea(Farm/UpgP1/SMFC/GZ/Send/Wait)=" in out_txt, out_txt

        assert out_ckpt.exists(), "Fork DAgger output checkpoint was not saved!"
        reloaded, ck = load_v5_model(str(out_ckpt), torch.device("cpu"), expected_sim_hash=sim_h)
        assert reloaded.map_summary_dim == CAND_MAP_SUMMARY_DIM == 48
        assert ck["teacher_mode"] == "dfa_ref"
        assert abs(float(ck["fork_prob"]) - 0.50) < 1e-9
        assert bool(ck["fork_include_bots"]) is True
        assert int(ck["fork_burnin"]) == 2


def test_kl_anchor_max_round_mask_and_e2e_cpu() -> None:
    """
    Verifies `--kl-anchor-max-round 15`:
      - Tokens with `round > 15` contribute exact `0.0` to `kl_anchor_loss` and `0.0` gradient
      - Tokens with `round <= 15` apply full Forward KL (in both fp32 and bf16 obs!)
      - Zero overhead (`returns valid_grad unchanged`) when `max_round == 0`
      - E2E CPU `run_v5_training` logs `max_r=15`, applies KL on R1..R15, and zeros KL on R16..R28 forks.
    """
    torch.manual_seed(91)
    B, A = 6, V5_NUM_TYPES
    rounds = torch.tensor([1.0, 12.0, 15.0, 16.0, 22.0, 28.0], dtype=torch.float32)

    # 6a. Exact fp32 & bf16 round-mask check (including R15/R16 boundary where 16/40 = 0.4 rounds in bf16!)
    for dt in (torch.float32, torch.bfloat16):
        obs = torch.zeros((B, V5_OBS_DIM), dtype=dt)
        obs[:, 0] = (rounds / 40.0).to(dt)
        vg_in = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float32)

        # max_round=0 -> exact identity passthrough (zero overhead)
        assert build_kl_anchor_valid_mask(obs, 0, vg_in) is vg_in
        assert build_kl_anchor_valid_mask(obs, 0, None) is None

        # max_round=15 without burn-in -> [1, 1, 1, 0, 0, 0]
        m15 = build_kl_anchor_valid_mask(obs, 15, None)
        assert m15 is not None and m15.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], (dt, m15.tolist())

        # max_round=16 without burn-in -> [1, 1, 1, 1, 0, 0] (verifies bf16 rounding tolerance on 16/40!)
        m16 = build_kl_anchor_valid_mask(obs, 16, None)
        assert m16 is not None and m16.tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0], (dt, m16.tolist())

        # Intersected with burn-in vg_in -> [1, 0, 1, 0, 0, 0]
        m15_vg = build_kl_anchor_valid_mask(obs, 15, vg_in)
        assert m15_vg is not None and m15_vg.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0], (dt, m15_vg.tolist())

    # 6b. Gradient & loss check with compute_masked_kl_anchor
    obs_bf = torch.zeros((B, V5_OBS_DIM), dtype=torch.bfloat16)
    obs_bf[:, 0] = (rounds / 40.0).to(torch.bfloat16)
    t_mask = torch.zeros((B, A), dtype=torch.bool)
    t_mask[:, [0, 4, 16]] = True
    anc_logits = torch.zeros((B, A), dtype=torch.float32)
    anc_logits[:, 4] = 3.5   # strong anchor preference on PlaceFarm
    cur_logits = torch.zeros((B, A), dtype=torch.float32)
    cur_logits[:, 0] = 3.5   # current strongly prefers Wait1
    cur_logits.requires_grad_(True)

    kla_mask = build_kl_anchor_valid_mask(obs_bf, 15, None)
    kl_loss = compute_masked_kl_anchor(cur_logits, anc_logits, t_mask, reverse=False, valid_grad=kla_mask, n_vg=float(B))
    assert torch.isfinite(kl_loss) and float(kl_loss.item()) > 1.0
    kl_loss.backward()
    assert cur_logits.grad is not None and torch.isfinite(cur_logits.grad).all()
    # Rows 3, 4, 5 (rounds 16, 22, 28) MUST have exact 0.0 gradient!
    assert float(cur_logits.grad[3:].abs().max().item()) == 0.0
    # Rows 0, 1, 2 (rounds 1, 12, 15) MUST receive full Forward KL gradient pushing PlaceFarm UP!
    assert float(cur_logits.grad[:3, 4].max().item()) < -0.1

    # When ALL tokens have round > 15, kl_loss is exact 0.0
    obs_late = torch.zeros((3, V5_OBS_DIM), dtype=torch.bfloat16)
    obs_late[:, 0] = (torch.tensor([16.0, 22.0, 28.0]) / 40.0).to(torch.bfloat16)
    kl_late = compute_masked_kl_anchor(
        cur_logits.detach()[3:],
        anc_logits[3:],
        t_mask[3:],
        reverse=False,
        valid_grad=build_kl_anchor_valid_mask(obs_late, 15, None),
        n_vg=3.0,
    )
    assert float(kl_late.item()) == 0.0

    # 6c. E2E CPU `run_v5_training` with `--kl-anchor-max-round 15`
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    arch_abs = str(REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    from scripts.build_fork_archive import load_fork_archive

    r16_snaps, _ = load_fork_archive(arch_abs, expected_sim_hash=None)
    assert len(r16_snaps) > 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_ckpt = td_p / "init_d48.pt"
        anchor_ckpt = td_p / "anchor_d48.pt"
        _make_mini_ckpt(init_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=121)
        _make_mini_ckpt(anchor_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=242)

        def _make_args(save_sub: str, max_r: int):
            sdir = td_p / save_sub
            return (
                v5_parse_args(
                    [
                        "--device", "cpu",
                        "--data-dir", data_abs,
                        "--map-paths", map_abs,
                        "--spatial-arch", "oracle_ptr",
                        "--map-summary-dim", str(CAND_MAP_SUMMARY_DIM),
                        "--init-ckpt", str(init_ckpt),
                        "--kl-anchor-ckpt", str(anchor_ckpt),
                        "--kl-anchor-coef", "0.04",
                        "--kl-anchor-coef-end", "0.04",
                        "--kl-anchor-max-round", str(max_r),
                        "--save-dir", str(sdir),
                        "--log-jsonl", str(sdir / "train_metrics.jsonl"),
                        "--num-envs", "8",
                        "--rollout-steps", "4",
                        "--updates", "1",
                        "--minibatches", "2",
                        "--ppo-epochs", "1",
                        "--hidden", "64",
                        "--gru-dim", "32",
                        "--ptr-dim", "16",
                        "--mode", "22",
                        "--sim2real",
                        "--search-every", "0",
                        "--log-every", "1",
                        "--save-every", "1",
                        "--seed", "109",
                    ]
                ),
                sdir / "train_metrics.jsonl",
            )

        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            # Case 1: Normal R1 start with --kl-anchor-max-round 15 -> logs max_r=15 and applies Forward KL (> 0)
            args_r1, jsonl_r1 = _make_args("run_maxr15_r1", 15)
            buf_r1 = io.StringIO()
            with contextlib.redirect_stdout(buf_r1):
                run_v5_training(args_r1)
            assert "max_r=15" in buf_r1.getvalue(), buf_r1.getvalue()
            rows_r1 = [json.loads(ln) for ln in jsonl_r1.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(rows_r1) == 1 and float(rows_r1[0]["kl_anchor"]) > 0.0, rows_r1

            # Case 2: All envs restored into R16-R28 snapshot with --kl-anchor-max-round 15 -> exact 0.0 kl_anchor!
            real_cls = btdb_env.VecOffsideEnv

            class _R16EnvProxy:
                def __init__(self, *a, **kw):
                    self._inner = real_cls(*a, **kw)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def reset_v5_into_bf16(self, *a, **kw):
                    self._inner.reset_v5_into_bf16(*a, **kw)
                    self._inner.restore_all_from_snapshot(r16_snaps[0])
                    self._inner.extract_obs_v5_into_bf16(*a, **kw)

            args_late, jsonl_late = _make_args("run_maxr15_late", 15)
            with mock.patch.object(btdb_env, "VecOffsideEnv", side_effect=_R16EnvProxy):
                run_v5_training(args_late)
            rows_late = [json.loads(ln) for ln in jsonl_late.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(rows_late) == 1 and float(rows_late[0]["kl_anchor"]) == 0.0, rows_late
        finally:
            os.chdir(prev_cwd)


# =============================================================================
# 6. Stage 3.0B: Class-Weighted DAgger v3 & Non-Wait-Weighted KL-Anchor PPO
# =============================================================================


def test_stage3_class_weighted_dagger_and_split_telemetry() -> None:
    """
    Verifies Stage 3.0B DAgger v3 features in `rl/clone_v4_to_v5.py`:
      - Exact `_MACRO_VERB_IDS` indices match `V5_ACTION_NAMES`
      - `_masked_ce_and_acc` with `nonwait_weight=3.0, macro_verb_weight=8.0, label_smooth=0.01, label_smooth_wait_only=True`:
          * exact weighted loss with burn-in `valid_grad` intersection
          * zero label-smoothing leakage onto illegal actions AND onto non-Wait classes
          * >5x gradient lift on `UpgradeP1`/`PlaceFarm`/`Ability` vs `Wait1`
          * exact backward compatibility when weights == 1.0 and `label_smooth_wait_only=False`
      - `classify_teacher_farm_upg_and_abilities` splits `SMFC` vs `GZ` and identifies `FarmUpg`
      - CLI args `--nonwait-weight`, `--macro-verb-weight`, `--label-smooth-wait-only` + checkpoint metadata
    """
    # 6a. Exact macro verb indices
    expected_macro = {
        "PlaceFarm": 4,
        "PlaceAce": 5,
        "UpgradeP1": 6,
        "UpgradeP2": 7,
        "Ability": 16,
        "SendBfb": 47,
        "SendFastCooldownBfb": 48,
        "SendZomg": 49,
        "SendFastCooldownZomg": 50,
    }
    assert set(_MACRO_VERB_IDS) == set(expected_macro.values()), _MACRO_VERB_IDS
    for nm, idx in expected_macro.items():
        assert V5_ACTION_NAMES[idx] == nm, (idx, V5_ACTION_NAMES[idx], nm)

    torch.manual_seed(303)
    B, A = 7, V5_NUM_TYPES
    mask = torch.zeros((B, A), dtype=torch.bool)
    mask[:, [0, 3, 4, 6, 7, 16, 49]] = True
    # Wait1(0), PlaceDart(3 -> nw=3), PlaceFarm(4 -> mv=8), UpgradeP1(6 -> mv=8),
    # Ability(16 -> mv=8), SendZomg(49 -> mv=8), masked-out burn-in row(4 -> vg=0)
    targets = torch.tensor([0, 3, 4, 6, 16, 49, 4], dtype=torch.long)
    vg = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float32)

    logits = torch.randn((B, A), dtype=torch.float32)
    logits_dirty = logits.clone()
    logits_dirty[~mask] = 120.0

    # Exact weighted loss verification
    la = logits.clone().requires_grad_(True)
    lb = logits_dirty.clone().requires_grad_(True)
    loss_a, acc_a = _masked_ce_and_acc(
        la,
        mask,
        targets,
        label_smooth=0.01,
        valid_grad=vg,
        nonwait_weight=3.0,
        macro_verb_weight=8.0,
        label_smooth_wait_only=True,
    )
    loss_b, acc_b = _masked_ce_and_acc(
        lb,
        mask,
        targets,
        label_smooth=0.01,
        valid_grad=vg,
        nonwait_weight=3.0,
        macro_verb_weight=8.0,
        label_smooth_wait_only=True,
    )
    assert abs(float(loss_a.item()) - float(loss_b.item())) < 1e-6, "Illegal logits leaked into weighted CE!"
    assert abs(float(acc_a.item()) - float(acc_b.item())) < 1e-6
    loss_a.backward()
    assert la.grad is not None and torch.isfinite(la.grad).all()
    # Zero gradient on illegal actions and on burn-in row 6
    assert float(la.grad[~mask].abs().max().item()) == 0.0
    assert float(la.grad[6].abs().max().item()) == 0.0

    # Manual reference calculation
    w_expected = torch.tensor([1.0, 3.0, 8.0, 8.0, 8.0, 8.0, 0.0], dtype=torch.float32)
    lp_all = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
    per_row_ref = torch.zeros((B,), dtype=torch.float32)
    # Row 0 (Wait1): legal-only label smoothing eps=0.01 across 7 legal actions
    legal_cnt = 7.0
    eps = 0.01
    row0_dist = torch.zeros((A,), dtype=torch.float32)
    row0_dist[mask[0]] = eps / legal_cnt
    row0_dist[0] += 1.0 - eps
    per_row_ref[0] = -(row0_dist * lp_all[0])[mask[0]].sum()
    # Rows 1..6 (non-Wait): exact 0.0 label smoothing -> pure -log_p[target]
    for r in range(1, B):
        per_row_ref[r] = -lp_all[r, targets[r]]
    expected_loss = float((per_row_ref * w_expected).sum().item() / w_expected.sum().item())
    assert abs(float(loss_a.item()) - expected_loss) < 1e-6, (loss_a.item(), expected_loss)

    # Zero label-smoothing leakage onto Wait1 or UpgradeP2(7) for UpgradeP1(6) target!
    l_up1_a = logits[3:4].clone().requires_grad_(True)
    l_up1_b = logits[3:4].clone().requires_grad_(True)
    loss_up1_ws, _ = _masked_ce_and_acc(
        l_up1_a, mask[3:4], targets[3:4], label_smooth=0.05, label_smooth_wait_only=True
    )
    loss_up1_0, _ = _masked_ce_and_acc(
        l_up1_b, mask[3:4], targets[3:4], label_smooth=0.0, label_smooth_wait_only=False
    )
    assert abs(float(loss_up1_ws.item()) - float(loss_up1_0.item())) < 1e-6
    loss_up1_ws.backward()
    loss_up1_0.backward()
    assert float((l_up1_a.grad - l_up1_b.grad).abs().max().item()) < 1e-6

    # >5x gradient share lift on UpgradeP1 / PlaceFarm / Ability vs Wait1
    n_wait = 10
    n_macro = 3
    m_lift = torch.zeros((n_wait + n_macro, A), dtype=torch.bool)
    m_lift[:, [0, 4, 6, 16]] = True
    t_lift = torch.tensor([0] * n_wait + [4, 6, 16], dtype=torch.long)
    # Uniform logits (0.0) across all rows -> identical per-token CE gradient norm when unweighted
    l_unw = torch.zeros((n_wait + n_macro, A), dtype=torch.float32, requires_grad=True)
    loss_unw, _ = _masked_ce_and_acc(l_unw, m_lift, t_lift, label_smooth=0.0)
    loss_unw.backward()
    unw_wait_g = float(l_unw.grad[:n_wait].norm(dim=-1).mean().item())
    unw_macro_g = float(l_unw.grad[n_wait:].norm(dim=-1).mean().item())
    assert abs(unw_macro_g / unw_wait_g - 1.0) < 1e-5

    l_w = torch.zeros((n_wait + n_macro, A), dtype=torch.float32, requires_grad=True)
    loss_w, _ = _masked_ce_and_acc(
        l_w,
        m_lift,
        t_lift,
        label_smooth=0.01,
        nonwait_weight=3.0,
        macro_verb_weight=8.0,
        label_smooth_wait_only=True,
    )
    loss_w.backward()
    w_wait_g = float(l_w.grad[:n_wait].norm(dim=-1).mean().item())
    w_macro_g = float(l_w.grad[n_wait:].norm(dim=-1).mean().item())
    grad_lift = w_macro_g / w_wait_g
    assert grad_lift > 5.0, f"Expected >5x macro-verb gradient lift vs Wait1, got {grad_lift:.2f}x"

    # 6b. Split SMFC vs GZ & FarmUpg classifier (both fp32 and bf16)
    for dt in (torch.float32, torch.bfloat16):
        obs_t = torch.zeros((6, V5_OBS_DIM), dtype=dt)
        # Slot 0 = Dart (+1), Slot 1 = Farm (+2), Slot 2 = Ace (+3)
        obs_t[:, OWN_TOWERS_START + 0 * TOWER_FEAT_DIM + 1] = 1.0
        obs_t[:, OWN_TOWERS_START + 1 * TOWER_FEAT_DIM + 2] = 1.0
        obs_t[:, OWN_TOWERS_START + 2 * TOWER_FEAT_DIM + 3] = 1.0
        at_np = np.array([6, 6, 6, 16, 16, 0], dtype=np.int64)
        a1_np = np.array([0, 1, 2, 0, 2, 0], dtype=np.int64)
        is_fupg, is_gz, is_smfc = classify_teacher_farm_upg_and_abilities(obs_t, at_np, a1_np)
        assert is_fupg.tolist() == [False, True, False, False, False, False], is_fupg
        assert is_gz.tolist() == [False, False, False, False, True, False], is_gz
        assert is_smfc.tolist() == [False, False, False, True, False, False], is_smfc

    # 6c. CLI parsing & checkpoint metadata
    cargs = clone_parse_args(
        [
            "--teacher-mode", "dfa_ref",
            "--nonwait-weight", "3.0",
            "--macro-verb-weight", "8.0",
            "--label-smooth", "0.01",
            "--label-smooth-wait-only",
        ]
    )
    assert abs(cargs.nonwait_weight - 3.0) < 1e-9
    assert abs(cargs.macro_verb_weight - 8.0) < 1e-9
    assert cargs.label_smooth_wait_only is True
    extra = build_dagger_checkpoint_extra(cargs)
    assert abs(float(extra["nonwait_weight"]) - 3.0) < 1e-9
    assert abs(float(extra["macro_verb_weight"]) - 8.0) < 1e-9
    assert extra["label_smooth_wait_only"] is True


def test_stage3_kl_anchor_nonwait_mult_denom_fix_and_e2e_cpu() -> None:
    """
    Verifies Stage 3.0B KL-anchor fixes in `rl/train_v5.py`:
      - Exact token-mean normalization when `kl_anchor_max_round > 0` (`n_vg=None`), zero R16+ dilution
      - `nonwait_mult=8.0` yields exact `w = 1 + (mult - 1) * (1 - p_anc(Wait1))` weighting (~5-8x boost
        on non-Wait anchor ticks vs Wait1 ticks) for both Forward and Reverse KL, zero NaN on all-zero mask
      - 1-update CPU E2E smoke test of `run_v5_training --kl-anchor-max-round 14 --kl-anchor-nonwait-mult 8.0`
    """
    torch.manual_seed(305)
    B, A = 6, V5_NUM_TYPES
    rounds = torch.tensor([1.0, 8.0, 14.0, 16.0, 22.0, 28.0], dtype=torch.float32)
    obs = torch.zeros((B, V5_OBS_DIM), dtype=torch.bfloat16)
    obs[:, 0] = (rounds / 40.0).to(torch.bfloat16)
    t_mask = torch.zeros((B, A), dtype=torch.bool)
    t_mask[:, [0, 4, 6]] = True

    anc_logits = torch.zeros((B, A), dtype=torch.float32)
    anc_logits[:, 4] = 3.0
    cur_logits = torch.zeros((B, A), dtype=torch.float32)
    cur_logits[:, 0] = 3.0

    # 7a. Token-mean normalization (zero R16+ dilution when n_vg=None!)
    kla_mask14 = build_kl_anchor_valid_mask(obs, 14, None)
    assert kla_mask14 is not None and kla_mask14.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    kl_fixed = compute_masked_kl_anchor(cur_logits, anc_logits, t_mask, reverse=False, valid_grad=kla_mask14, n_vg=None)
    kl_r14_only = compute_masked_kl_anchor(cur_logits[:3], anc_logits[:3], t_mask[:3], reverse=False)
    assert abs(float(kl_fixed.item()) - float(kl_r14_only.item())) < 1e-6, (kl_fixed.item(), kl_r14_only.item())
    # Confirm old buggy n_vg=6.0 would have attenuated by 0.5x
    kl_diluted = compute_masked_kl_anchor(cur_logits, anc_logits, t_mask, reverse=False, valid_grad=kla_mask14, n_vg=float(B))
    assert abs(float(kl_fixed.item()) - 2.0 * float(kl_diluted.item())) < 1e-5

    # 7b. Non-Wait anchor multiplier (~5-8x weight boost on non-Wait vs Wait1 anchor ticks)
    tm2 = torch.zeros((2, A), dtype=torch.bool)
    tm2[:, [0, 4]] = True
    anc2 = torch.zeros((2, A), dtype=torch.float32)
    anc2[0, 0] = 4.0   # Row 0: anchor strongly prefers Wait1 (~98.2%)
    anc2[1, 4] = 4.0   # Row 1: anchor strongly prefers PlaceFarm (~98.2%, Wait1 ~1.8%)
    # Symmetric current policy disagreement on both rows
    cur2_base = torch.zeros((2, A), dtype=torch.float32)
    cur2_base[0, 4] = 2.0
    cur2_base[1, 0] = 2.0

    for rev in (False, True):
        c_unw = cur2_base.clone().requires_grad_(True)
        kl_unw = compute_masked_kl_anchor(c_unw, anc2, tm2, reverse=rev, nonwait_mult=1.0)
        kl_unw.backward()
        g_ratio_unw = float(c_unw.grad[1].norm().item() / c_unw.grad[0].norm().item())
        assert abs(g_ratio_unw - 1.0) < 1e-5

        c_nw = cur2_base.clone().requires_grad_(True)
        kl_nw = compute_masked_kl_anchor(c_nw, anc2, tm2, reverse=rev, nonwait_mult=8.0)
        kl_nw.backward()
        assert torch.isfinite(kl_nw) and torch.isfinite(c_nw.grad).all()
        assert float(c_nw.grad[~tm2].abs().max().item()) == 0.0
        g_ratio_nw = float(c_nw.grad[1].norm().item() / c_nw.grad[0].norm().item())
        # Exact expected ratio: w1 / w0 where w0 = 1 + 7*(1 - sig(4)) ~ 1.126, w1 = 1 + 7*sig(4) ~ 7.874 -> ~6.99x!
        p_sig4 = float(torch.sigmoid(torch.tensor(4.0)).item())
        exp_ratio = (1.0 + 7.0 * p_sig4) / (1.0 + 7.0 * (1.0 - p_sig4))
        assert 5.0 < g_ratio_nw < 8.0, f"Expected 5-8x non-Wait gradient boost, got {g_ratio_nw:.2f}x"
        assert abs(g_ratio_nw - exp_ratio) < 1e-4, (g_ratio_nw, exp_ratio)

    # All-zero valid_grad mask with nonwait_mult=8.0 -> exact 0.0 and zero grad (no NaN)
    c_zero = cur2_base.clone().requires_grad_(True)
    kl_zero = compute_masked_kl_anchor(
        c_zero, anc2, tm2, reverse=False, valid_grad=torch.zeros((2,), dtype=torch.float32), nonwait_mult=8.0
    )
    assert float(kl_zero.item()) == 0.0
    kl_zero.backward()
    assert float(c_zero.grad.abs().max().item()) == 0.0

    # 7c. 1-update CPU E2E smoke test of `run_v5_training --kl-anchor-max-round 14 --kl-anchor-nonwait-mult 8.0`
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_ckpt = td_p / "init_d48.pt"
        anchor_ckpt = td_p / "anchor_d48.pt"
        _make_mini_ckpt(init_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=311)
        _make_mini_ckpt(anchor_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=312)

        sdir = td_p / "run_kla_r14_nw8"
        jsonl_p = sdir / "train_metrics.jsonl"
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
                "--kl-anchor-coef-end", "0.04",
                "--kl-anchor-max-round", "14",
                "--kl-anchor-nonwait-mult", "8.0",
                "--save-dir", str(sdir),
                "--log-jsonl", str(jsonl_p),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "22",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "1",
                "--seed", "313",
            ]
        )
        assert args.kl_anchor_max_round == 14
        assert abs(args.kl_anchor_nonwait_mult - 8.0) < 1e-9

        prev_cwd = os.getcwd()
        buf = io.StringIO()
        try:
            os.chdir(td_p)
            with contextlib.redirect_stdout(buf):
                run_v5_training(args)
        finally:
            os.chdir(prev_cwd)

        out_txt = buf.getvalue()
        assert "max_r=14" in out_txt and "nw_mult=8" in out_txt, out_txt
        rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1 and float(rows[0]["kl_anchor"]) > 0.0, rows


# =============================================================================
# 7. Stage 4.0: Adaptive Nash PFSP (`nash_adapt`), K_sim=8 & DAgger 0-1 Farm Ptr Fix
# =============================================================================


def test_stage4_nash_adapt_probs_ksim8_and_e2e_cpu() -> None:
    """
    Verifies Stage 4.0 Adaptive Nash PFSP (`compute_nash_adapt_probs` + `--pfsp-mode nash_adapt`)
    and `K_sim=8` support in `rl/train_v5.py`:
      - Cold start (`games == 0`): exact `base_probs` projected to `[min_floor, single_cap]`
      - Solved opponent (`ema_wr=0.99, games=100, base=0.20`): capped `<= 0.08`
      - Collapsing opponent (`ema_wr=0.40, games=50, base=0.12`): boosted `>= 0.24` (and `<= 0.28`)
      - Exact simplex sum `1.0`, zero NaNs, edge cases (`K=1`, `K=2`, all solved, all hard, NaN inputs)
      - `K_sim=8` resolves cleanly with zero hardcoded cap `< 8`
      - 2-update CPU E2E `run_v5_training --pfsp-mode nash_adapt --payoff-json ... --pfsp-k-sim 2`
    """
    # 7a. Cold start (already in [0.01, 0.28]): exact base_probs
    base6 = np.array([0.20, 0.12, 0.18, 0.18, 0.16, 0.16], dtype=np.float64)
    p_cold = compute_nash_adapt_probs(base6, np.full(6, 0.5), np.zeros(6))
    assert np.isfinite(p_cold).all() and abs(float(p_cold.sum()) - 1.0) < 1e-12
    assert np.allclose(p_cold, base6, atol=1e-12), (p_cold, base6)

    # Cold start with out-of-bounds base_probs -> projected onto [0.01, 0.28]
    base_oob = np.array([0.50, 0.30, 0.15, 0.05, 0.0, 0.0], dtype=np.float64)
    p_oob = compute_nash_adapt_probs(base_oob, np.full(6, 0.5), np.zeros(6))
    assert np.isfinite(p_oob).all() and abs(float(p_oob.sum()) - 1.0) < 1e-12
    assert float(p_oob.min()) >= 0.01 - 1e-12 and float(p_oob.max()) <= 0.28 + 1e-12

    # 7b. Solved opponent (ema_wr=0.99, games=100, base=0.20) -> capped <= 0.08!
    ema_solved = np.array([0.99, 0.75, 0.75, 0.75, 0.75, 0.75], dtype=np.float64)
    g_solved = np.array([100, 50, 50, 50, 50, 50], dtype=np.float64)
    p_solved = compute_nash_adapt_probs(base6, ema_solved, g_solved)
    assert np.isfinite(p_solved).all() and abs(float(p_solved.sum()) - 1.0) < 1e-12
    assert float(p_solved[0]) <= 0.08 + 1e-12, p_solved
    assert float(p_solved.min()) >= 0.01 - 1e-12 and float(p_solved.max()) <= 0.28 + 1e-12

    # 7c. Collapsing opponent (ema_wr=0.40, games=50, base=0.12) -> boosted >= 0.24 (capped <= 0.28)!
    ema_hard = np.array([0.75, 0.40, 0.75, 0.75, 0.75, 0.75], dtype=np.float64)
    g_hard = np.array([50, 50, 50, 50, 50, 50], dtype=np.float64)
    p_hard = compute_nash_adapt_probs(base6, ema_hard, g_hard)
    assert np.isfinite(p_hard).all() and abs(float(p_hard.sum()) - 1.0) < 1e-12
    assert 0.24 - 1e-12 <= float(p_hard[1]) <= 0.28 + 1e-12, p_hard
    assert float(p_hard.min()) >= 0.01 - 1e-12 and float(p_hard.max()) <= 0.28 + 1e-12

    # High-base collapsing opponent (base=0.20 -> 0.40 clamped to single_cap=0.28)
    ema_hard0 = np.array([0.40, 0.75, 0.75, 0.75, 0.75, 0.75], dtype=np.float64)
    p_hard0 = compute_nash_adapt_probs(base6, ema_hard0, g_hard)
    assert abs(float(p_hard0[0]) - 0.28) < 1e-12 and abs(float(p_hard0.sum()) - 1.0) < 1e-12

    # Simultaneous Stage-3 regression scenario: solved exp_farm3_self (17.4%, 99.6% WR) + collapsing exp_farm2_cross (11.7%, 3.6% WR)
    base_s3 = np.array([0.174, 0.117, 0.16, 0.16, 0.15, 0.12, 0.069, 0.05], dtype=np.float64)
    ema_s3 = np.array([0.996, 0.036, 0.72, 0.74, 0.71, 0.78, 0.80, 0.76], dtype=np.float64)
    g_s3 = np.array([250, 180, 120, 120, 100, 90, 60, 50], dtype=np.float64)
    p_s3 = compute_nash_adapt_probs(base_s3, ema_s3, g_s3)
    assert np.isfinite(p_s3).all() and abs(float(p_s3.sum()) - 1.0) < 1e-12
    assert float(p_s3[0]) <= 0.08 + 1e-12, f"Solved opponent not capped: {p_s3}"
    assert 0.234 - 1e-12 <= float(p_s3[1]) <= 0.28 + 1e-12, f"Collapsing opponent not boosted: {p_s3}"

    # 7d. Edge cases: K=1, K=2, all solved, all hard, NaN inputs
    p_k1 = compute_nash_adapt_probs(np.array([1.0]), np.array([0.99]), np.array([100.0]))
    assert p_k1.shape == (1,) and abs(float(p_k1[0]) - 1.0) < 1e-12

    p_k2 = compute_nash_adapt_probs(np.array([0.7, 0.3]), np.array([0.99, 0.40]), np.array([100.0, 50.0]))
    assert p_k2.shape == (2,) and np.isfinite(p_k2).all() and abs(float(p_k2.sum()) - 1.0) < 1e-12
    assert float(p_k2[1]) >= float(p_k2[0])

    p_all_solved = compute_nash_adapt_probs(base6, np.full(6, 0.99), np.full(6, 100.0))
    assert np.isfinite(p_all_solved).all() and abs(float(p_all_solved.sum()) - 1.0) < 1e-12
    assert float(p_all_solved.min()) >= 0.01 - 1e-12 and float(p_all_solved.max()) <= 0.28 + 1e-12

    p_all_hard = compute_nash_adapt_probs(base6, np.full(6, 0.30), np.full(6, 50.0))
    assert np.isfinite(p_all_hard).all() and abs(float(p_all_hard.sum()) - 1.0) < 1e-12
    assert float(p_all_hard.min()) >= 0.01 - 1e-12 and float(p_all_hard.max()) <= 0.28 + 1e-12

    p_nan = compute_nash_adapt_probs(
        np.array([np.nan, 0.2, 0.3, 0.5]),
        np.array([np.nan, 0.95, 0.30, np.nan]),
        np.array([np.nan, 100.0, 50.0, 0.0]),
    )
    assert np.isfinite(p_nan).all() and abs(float(p_nan.sum()) - 1.0) < 1e-12

    # 7e. K_sim=8 verification (no hardcoded cap < 8)
    assert resolve_pfsp_k_sim(8, 32) == 8
    assert resolve_pfsp_k_sim(8, 256) == 8
    sl8 = partition_pfsp_slices(256, 8)
    assert len(sl8) == 8 and all((hi - lo) == 32 for lo, hi in sl8)
    st8 = select_startup_pfsp_k_slots(p_s3, k_sim=8, rng=np.random.default_rng(7))
    assert len(st8) == 8 and len(set(st8)) == 8

    # 7f. 2-update CPU E2E `run_v5_training --pfsp-mode nash_adapt --payoff-json ... --pfsp-k-sim 2`
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))
    names = ["na_alpha", "na_beta", "na_gamma", "na_delta"]
    M = np.array(
        [
            [0.50, 0.30, 0.70, 0.55],
            [0.70, 0.50, 0.35, 0.60],
            [0.30, 0.65, 0.50, 0.45],
            [0.45, 0.40, 0.55, 0.50],
        ],
        dtype=np.float64,
    )
    nash = solve_symmetric_nash(M, n_boot=0)
    expected_cold = compute_nash_adapt_probs(nash.weights, np.full(4, 0.5), np.zeros(4))

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        league_dir = td_p / "league"
        league_dir.mkdir()
        init_ckpt = td_p / "init.pt"
        _make_mini_ckpt(init_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=401)
        paths_map = {}
        for idx_n, nm in enumerate(names):
            ck_p = league_dir / f"{nm}.pt"
            _make_mini_ckpt(ck_p, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=410 + idx_n)
            paths_map[nm] = str(ck_p)

        payoff_path = td_p / "payoff_na.json"
        export_v5_payoff_json(
            payoff_path,
            names,
            nash.weights,
            M,
            meta={"sim_hash": sim_h, "paths": paths_map, "solver": nash.solver},
        )

        save_dir = td_p / "run_nash_adapt"
        jsonl_path = save_dir / "train_metrics.jsonl"
        args = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", str(CAND_MAP_SUMMARY_DIM),
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(save_dir),
                "--log-jsonl", str(jsonl_path),
                "--league-dir", str(league_dir),
                "--league-frac", "0.5",
                "--pfsp-mode", "nash_adapt",
                "--payoff-json", str(payoff_path),
                "--pfsp-k-sim", "2",
                "--pfsp-switch-every", "1",
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "2",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "2",
                "--seed", "420",
            ]
        )
        assert args.pfsp_mode == "nash_adapt"
        assert args.pfsp_k_sim == 2

        prev_cwd = os.getcwd()
        buf = io.StringIO()
        try:
            os.chdir(td_p)
            with contextlib.redirect_stdout(buf):
                run_v5_training(args)
        finally:
            os.chdir(prev_cwd)

        out_txt = buf.getvalue()
        assert "[V5-PFSP] Initial league probs (nash_adapt):" in out_txt, out_txt
        assert "[V5-PFSP] Rotate@U1:" in out_txt and "[V5-PFSP] Rotate@U2:" in out_txt, out_txt
        assert "[V5-PFSP@upd=1]" in out_txt and "[V5-PFSP@upd=2]" in out_txt, out_txt

        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2 and "v5_pfsp" in rows[0] and "v5_pfsp" in rows[1]
        for nm, exp_p in zip(names, expected_cold.tolist()):
            rec_nm = rows[0]["v5_pfsp"][nm]
            assert "ema_wr_pct" in rec_nm and "prob_pct" in rec_nm
            # On U1 with only 4 steps (0 finished games < min_games=20), probs match cold-start exact!
            assert abs(float(rec_nm["prob_pct"]) - 100.0 * exp_p) < 0.05, (nm, rec_nm, exp_p)

        # Fail-closed check: unmatched opponent in league_dir MUST raise ValueError in nash_adapt mode!
        _make_mini_ckpt(league_dir / "unmatched_x.pt", sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=499)
        raised = False
        try:
            os.chdir(td_p)
            run_v5_training(args)
        except ValueError as exc:
            raised = "unmatched" in str(exc).lower()
        finally:
            os.chdir(prev_cwd)
        assert raised, "--pfsp-mode nash_adapt must fail closed on unmatched league opponent!"


def test_stage4_dagger_upg_p2_farm_ptr_weight_and_leak_telemetry_e2e_cpu() -> None:
    """
    Verifies Stage 4.0 DAgger `0-1` Farm pointer-bleed fix in `rl/clone_v4_to_v5.py`:
      - `compute_upg_p2_farm_ptr_weights` assigns `4.0` ONLY when `teacher_type == UpgradeP2 (7)`,
        teacher's target slot is NOT a sub-BRF Farm, and at least one legal slot in `ptr_mask` IS
        a sub-BRF Farm (`is_farm & p1 < 4`); assigns `1.0` in all other cases (both fp32 & bf16).
      - Exact weighted pointer loss normalization & 4x gradient ratio vs unweighted pointer token.
      - Exact `SubBrfP2Leak%` counting (`compute_sub_brf_p2_leak_counts`) ignoring non-UpgradeP2,
        ignoring `4-0` BRF Farms, and respecting burn-in `valid_mask`.
      - 1-update CPU E2E smoke test of `run_dagger_clone --upg-p2-farm-ptr-weight 4.0`.
    """
    assert _UPG_P2_IDX == 7 and V5_ACTION_NAMES[_UPG_P2_IDX] == "UpgradeP2"

    # 8a. Unit test compute_upg_p2_farm_ptr_weights across all 6 cases in both fp32 & bf16
    for dt in (torch.float32, torch.bfloat16):
        B = 6
        obs = torch.zeros((B, V5_OBS_DIM), dtype=dt)
        # Slot 0: Dart (0-2), Slot 1: 0-0 Farm (sub-BRF), Slot 2: 4-0 BRF Farm (NOT sub-BRF), Slot 3: 3-0 Farm (sub-BRF)
        obs[:, OWN_TOWERS_START + 0 * TOWER_FEAT_DIM + 1] = 1.0  # Dart
        obs[:, OWN_TOWERS_START + 1 * TOWER_FEAT_DIM + 2] = 1.0  # Farm p1=0
        obs[:, OWN_TOWERS_START + 1 * TOWER_FEAT_DIM + 6] = 0.0
        obs[:, OWN_TOWERS_START + 2 * TOWER_FEAT_DIM + 2] = 1.0  # Farm p1=4 (BRF)
        obs[:, OWN_TOWERS_START + 2 * TOWER_FEAT_DIM + 6] = 1.0
        obs[:, OWN_TOWERS_START + 3 * TOWER_FEAT_DIM + 2] = 1.0  # Farm p1=3 (Plant, sub-BRF)
        obs[:, OWN_TOWERS_START + 3 * TOWER_FEAT_DIM + 6] = 0.75

        sub_brf = detect_sub_brf_farm_slots(obs)
        assert sub_brf[0, :4].tolist() == [False, True, False, True], sub_brf[0, :4]

        ptr_mask = torch.zeros((B, 24), dtype=torch.bool)
        # Row 0: UpgradeP2 targeting Dart(0), legal sub-BRF Farm(1) -> MUST get 4.0!
        ptr_mask[0, [0, 1]] = True
        # Row 1: UpgradeP2 targeting Dart(0), legal 3-0 Farm(3) -> MUST get 4.0!
        ptr_mask[1, [0, 3]] = True
        # Row 2: UpgradeP2 targeting Dart(0), ONLY legal Farm is 4-0 BRF(2) -> MUST get 1.0!
        ptr_mask[2, [0, 2]] = True
        # Row 3: UpgradeP2 targeting Dart(0), sub-BRF Farms exist on board but ILLEGAL in ptr_mask -> MUST get 1.0!
        ptr_mask[3, [0]] = True
        # Row 4: UpgradeP1 (6) targeting Dart(0) with legal sub-BRF Farm(1) -> MUST get 1.0!
        ptr_mask[4, [0, 1]] = True
        # Row 5: UpgradeP2 targeting sub-BRF Farm(1) itself -> MUST get 1.0!
        ptr_mask[5, [0, 1]] = True

        tea_type = torch.tensor([7, 7, 7, 7, 6, 7], dtype=torch.long)
        tea_slot = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.long)

        w4 = compute_upg_p2_farm_ptr_weights(obs, ptr_mask, tea_type, tea_slot, upg_p2_farm_ptr_weight=4.0)
        assert w4.tolist() == [4.0, 4.0, 1.0, 1.0, 1.0, 1.0], (dt, w4.tolist())

        # Backward compatibility: weight=1.0 -> exact all-ones
        w1 = compute_upg_p2_farm_ptr_weights(obs, ptr_mask, tea_type, tea_slot, upg_p2_farm_ptr_weight=1.0)
        assert w1.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    # 8b. Exact normalized weighted CE & 4x gradient ratio between row 0 (w=4) and row 2 (w=1)
    torch.manual_seed(404)
    p_logits = torch.zeros((6, 24), dtype=torch.float32, requires_grad=True)
    # Give identical 2-legal-slot mask to rows 0 (w=4) and 2 (w=1) so per-token unweighted CE is identical
    pm_eq = torch.zeros((6, 24), dtype=torch.bool)
    pm_eq[0, [0, 1]] = True
    pm_eq[1, [0, 3]] = True
    pm_eq[2, [0, 2]] = True
    pm_eq[3, [0, 2]] = True
    pm_eq[4, [0, 1]] = True
    pm_eq[5, [0, 1]] = True
    w_eq = compute_upg_p2_farm_ptr_weights(obs.float(), pm_eq, tea_type, tea_slot, upg_p2_farm_ptr_weight=4.0)
    assert w_eq.tolist() == [4.0, 4.0, 1.0, 1.0, 1.0, 1.0]
    loss_w, _ = _masked_ce_and_acc(p_logits, pm_eq, tea_slot, label_smooth=0.0, token_weights=w_eq)
    # Every row has 2 legal slots with uniform 0 logits -> per-row CE is exact ln(2), so normalized weighted CE is ln(2)!
    assert abs(float(loss_w.item()) - float(np.log(2.0))) < 1e-6, loss_w.item()
    loss_w.backward()
    g0 = float(p_logits.grad[0].norm().item())
    g2 = float(p_logits.grad[2].norm().item())
    assert abs(g0 / g2 - 4.0) < 1e-5, f"Expected exact 4.0x pointer grad ratio, got {g0 / g2:.4f}x"

    # 8c. Exact SubBrfP2Leak% counting
    t_mask_l = torch.zeros((6, V5_NUM_TYPES), dtype=torch.bool)
    t_mask_l[:, [0, 6, 7]] = True
    t_logits_l = torch.zeros((6, V5_NUM_TYPES), dtype=torch.float32)
    # Rows 0, 1, 2, 3, 5: student predicts UpgradeP2 (7); Row 4: student predicts UpgradeP1 (6)
    t_logits_l[[0, 1, 2, 3, 5], 7] = 5.0
    t_logits_l[4, 6] = 5.0

    p_mask_l = torch.zeros((6, 24), dtype=torch.bool)
    p_mask_l[:, [0, 1, 2, 3]] = True
    p_logits_l = torch.zeros((6, 24), dtype=torch.float32)
    p_logits_l[0, 1] = 5.0  # leak: 0-0 Farm
    p_logits_l[1, 3] = 5.0  # leak: 3-0 Farm
    p_logits_l[2, 2] = 5.0  # NOT leak: 4-0 BRF Farm
    p_logits_l[3, 0] = 5.0  # NOT leak: Dart
    p_logits_l[4, 1] = 5.0  # ignored: student predicted UpgradeP1, not UpgradeP2
    p_logits_l[5, 1] = 5.0  # leak if valid, ignored when valid_mask[5] == 0

    lk_all, tot_all = compute_sub_brf_p2_leak_counts(obs, t_logits_l, t_mask_l, p_logits_l, p_mask_l)
    assert (lk_all, tot_all) == (3, 5), (lk_all, tot_all)

    vg_l = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    lk_vg, tot_vg = compute_sub_brf_p2_leak_counts(obs, t_logits_l, t_mask_l, p_logits_l, p_mask_l, valid_mask=vg_l)
    assert (lk_vg, tot_vg) == (2, 4), (lk_vg, tot_vg)

    # 8d. 1-update CPU E2E smoke test of `run_dagger_clone --upg-p2-farm-ptr-weight 4.0`
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    with tempfile.TemporaryDirectory() as td:
        out_ckpt = Path(td) / "dagger_s4_p2w4.pt"
        cargs = clone_parse_args(
            [
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--upg-p2-farm-ptr-weight", "4.0",
                "--out", str(out_ckpt),
                "--tag", "test_s4_p2w4",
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
                "--seed", "444",
            ]
        )
        assert abs(cargs.upg_p2_farm_ptr_weight - 4.0) < 1e-9

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_dagger_clone(cargs)
        out_txt = buf.getvalue()
        assert "p2farm_w=4.0" in out_txt, out_txt
        assert "SubBrfP2Leak=" in out_txt, out_txt

        assert out_ckpt.exists()
        _, ck = load_v5_model(str(out_ckpt), torch.device("cpu"), expected_sim_hash=sim_h)
        assert abs(float(ck["upg_p2_farm_ptr_weight"]) - 4.0) < 1e-9


# =============================================================================
# 8. Stage 5.0: FarmONLY Head-1 Fix, Early-Republic Overlay, Multi-Archive Forks,
#               & Head-2 Pointer KL Anchor (`--kl-anchor-ptr-coef`)
# =============================================================================


def test_stage5_farm_only_p2_head1_fix_and_rep30_ptr_weight() -> None:
    """
    Verifies Stage 5.0 Head-1 `FarmONLY` `0-1` / `2-2` fix & `--rep30-ptr-weight`:
      - `detect_farm_only_p2_tokens` across `(B, 24)` bool, `(B, 14, 24)` bool, and `(B, 14)` int32 masks
      - `_masked_ce_and_acc` with `suppress_smooth_mask=farm_only_p2` gives exact `0.0` smoothing mass
        on `UpgradeP2 (7)` on `farm_only_p2` `Wait1` ticks (renormalized across remaining legal classes)
      - `farm_only_p2_neg_weight=6.0` gives exact `6.0x` Head-1 CE weight/gradient against `0-1` leaks
      - `compute_rep30_farm_ptr_weights` boosts ONLY `UpgradeP1 (6)` targeting a `2-0` Farm
    """
    B = 5
    obs = torch.zeros((B, V5_OBS_DIM), dtype=torch.float32)
    # Slot 0: Dart, Slot 1: 0-0 Farm (sub-BRF), Slot 2: 2-0 Farm (sub-BRF), Slot 3: 4-0 BRF Farm (not sub-BRF)
    obs[:, OWN_TOWERS_START + 0 * TOWER_FEAT_DIM + 1] = 1.0
    obs[:, OWN_TOWERS_START + 1 * TOWER_FEAT_DIM + 2] = 1.0
    obs[:, OWN_TOWERS_START + 1 * TOWER_FEAT_DIM + 6] = 0.0
    obs[:, OWN_TOWERS_START + 2 * TOWER_FEAT_DIM + 2] = 1.0
    obs[:, OWN_TOWERS_START + 2 * TOWER_FEAT_DIM + 6] = 0.5   # p1 = 2 (2-0 Farm)
    obs[:, OWN_TOWERS_START + 3 * TOWER_FEAT_DIM + 2] = 1.0
    obs[:, OWN_TOWERS_START + 3 * TOWER_FEAT_DIM + 6] = 1.0   # p1 = 4 (4-0 BRF)

    t_mask = torch.zeros((B, V5_NUM_TYPES), dtype=torch.bool)
    t_mask[:, [0, 4, 6]] = True
    t_mask[[0, 1, 2, 3], _UPG_P2_IDX] = True  # Row 4: UpgradeP2 illegal

    p2_bool = torch.zeros((B, 24), dtype=torch.bool)
    p2_bool[0, [1, 2]] = True    # Row 0: ONLY sub-BRF Farms legal -> FarmONLY = True
    p2_bool[1, [0, 1]] = True    # Row 1: Dart + sub-BRF Farm legal -> FarmONLY = False
    p2_bool[2, [3]] = True       # Row 2: ONLY 4-0 BRF Farm legal -> FarmONLY = False
    p2_bool[3, [1]] = True       # Row 3: ONLY 0-0 Farm legal -> FarmONLY = True
    p2_bool[4, [1]] = True       # Row 4: UpgradeP2 illegal in t_mask -> FarmONLY = False

    # Test all 3 ptr_mask representations: (B, 24) bool, (B, 14, 24) bool, (B, 14) int32 bitmask
    p2_3d = torch.zeros((B, V5_NUM_PTR_TYPES, 24), dtype=torch.bool)
    p2_3d[:, 1, :] = p2_bool
    p2_bits = torch.zeros((B, V5_NUM_PTR_TYPES), dtype=torch.int32)
    for r in range(B):
        bits = 0
        for s in range(24):
            if bool(p2_bool[r, s].item()):
                bits |= (1 << s)
        p2_bits[r, 1] = bits

    expected_fo = [True, False, False, True, False]
    for pm_in in (p2_bool, p2_3d, p2_bits):
        fo = detect_farm_only_p2_tokens(obs, t_mask, pm_in)
        assert fo.tolist() == expected_fo, (pm_in.shape, fo.tolist())

    # Verify exact 0.0 smoothing mass on UpgradeP2 (7) for farm_only_p2 Wait1 rows & exact 6.0x CE weight
    eps = 0.005
    fo_mask = detect_farm_only_p2_tokens(obs, t_mask, p2_bool)
    targets = torch.tensor([0, 0, 0, 0, 0], dtype=torch.long)  # all Wait1
    # Identical logits on rows 0 (FarmONLY=True) and 1 (FarmONLY=False), both with legal={0,4,6,7}
    logits = torch.zeros((B, V5_NUM_TYPES), dtype=torch.float32)
    logits[0, [0, 4, 6, 7]] = torch.tensor([2.0, 0.5, -0.5, 1.5])
    logits[1, [0, 4, 6, 7]] = torch.tensor([2.0, 0.5, -0.5, 1.5])
    logits[2, [0, 4, 6, 7]] = torch.tensor([2.0, 0.5, -0.5, 1.5])
    logits[3, [0, 4, 6, 7]] = torch.tensor([2.0, 0.5, -0.5, 1.5])

    # Manual check on row 0 alone: legal={0,4,6,7}, UpgradeP2(7) suppressed -> smooth mass eps split over {0,4,6} ONLY!
    lp0 = F.log_softmax(logits[0].masked_fill(~t_mask[0], -1e9), dim=-1)
    exp_row0 = -(
        (1.0 - eps + eps / 3.0) * lp0[0]
        + (eps / 3.0) * lp0[4]
        + (eps / 3.0) * lp0[6]
        + 0.0 * lp0[7]
    )
    got_row0, _ = _masked_ce_and_acc(
        logits[0:1],
        t_mask[0:1],
        targets[0:1],
        label_smooth=eps,
        label_smooth_wait_only=True,
        suppress_smooth_mask=fo_mask[0:1],
    )
    assert abs(float(got_row0.item()) - float(exp_row0.item())) < 1e-6, (got_row0.item(), exp_row0.item())

    # Verify gradient w.r.t. UpgradeP2(7) on row 0 is strictly +p_cur(7) (exact 0.0 target mass -> pure suppression!)
    l_chk = logits[0:1].clone().requires_grad_(True)
    loss_chk, _ = _masked_ce_and_acc(
        l_chk,
        t_mask[0:1],
        targets[0:1],
        label_smooth=eps,
        label_smooth_wait_only=True,
        suppress_smooth_mask=fo_mask[0:1],
    )
    loss_chk.backward()
    p0_cur = F.softmax(logits[0].masked_fill(~t_mask[0], -1e9), dim=-1)
    # For CE with target q, dL/dz_c = p_c - q_c. Since q_7 == 0.0 exactly, dL/dz_7 MUST equal p0_cur[7]!
    assert abs(float(l_chk.grad[0, _UPG_P2_IDX].item()) - float(p0_cur[_UPG_P2_IDX].item())) < 1e-6

    # Verify exact 6.0x gradient lift on FarmONLY Wait1 (row 0) vs normal Wait1 (row 1) when neg_weight=6.0
    neg_w = torch.where(fo_mask & (targets != _UPG_P2_IDX), torch.full((B,), 6.0), torch.ones((B,)))
    l_batch = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
    loss_6x, _ = _masked_ce_and_acc(
        l_batch,
        t_mask[:2],
        targets[:2],
        label_smooth=0.0,
        token_weights=neg_w[:2],
    )
    loss_6x.backward()
    g_fo = float(l_batch.grad[0].norm().item())
    g_norm = float(l_batch.grad[1].norm().item())
    assert abs(g_fo / g_norm - 6.0) < 1e-5, f"Expected exact 6.0x FarmONLY neg grad ratio, got {g_fo / g_norm:.4f}x"

    # Verify compute_rep30_farm_ptr_weights boosts ONLY UpgradeP1(6) targeting 2-0 Farm (slot 2)
    tea_t = torch.tensor([_UPG_P1_IDX, _UPG_P1_IDX, _UPG_P1_IDX, _UPG_P1_IDX, _UPG_P2_IDX], dtype=torch.long)
    tea_s = torch.tensor([2, 1, 3, 0, 2], dtype=torch.long)
    w_rep = compute_rep30_farm_ptr_weights(obs, tea_t, tea_s, rep30_ptr_weight=6.0)
    assert w_rep.tolist() == [6.0, 1.0, 1.0, 1.0, 1.0], w_rep.tolist()
    assert compute_rep30_farm_ptr_weights(obs, tea_t, tea_s, rep30_ptr_weight=1.0).tolist() == [1.0] * 5


def test_stage5_early_republic_teacher_overlay_and_multi_archive_e2e_cpu() -> None:
    """
    Verifies Stage 5.0 Early-Republic (`R12-R19`) & Pre-R10 Lead-Ready DAgger overlay,
    live `btdb_env` cash decoding, and multi-archive 50/50 weighted fork loading:
      - Live `btdb_env` obs cash decoding (`expm1(obs[:, 7] * 12.0)`) matches Offside starting cash ($650)
        in both fp32 and raw bf16 `uint16` views
      - R13 + 2x 2-0 Farms + $3,300 cash -> relabels Wait1 & PlaceFarm to `(UpgradeP1=6, 2-0_slot)`
      - R13 + 2x 2-0 Farms + $1,200 cash -> relabels PlaceFarm to `Wait1 (0, 0)`, keeps defense untouched
      - R8 + 1x 2-0 Farm + no_lead_def + $1,500 cash -> relabels PlaceFarm to `Wait1 (0, 0)`
      - Multi-archive comma-separated `--fork-archive` & `--fork-stages-json` load balanced pools
      - 1-update CPU E2E `run_dagger_clone` with all Stage 5 flags passes cleanly
    """
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    # 8a. Direct verification of exact cash decoding against live btdb_env obs!
    probe_env = btdb_env.VecOffsideEnv(data_abs, 2, 6, 2000, 22, 0.0, False, [map_abs], 0, True, False, 1)
    obs_raw_i16 = torch.empty((2, V5_OBS_DIM), dtype=torch.int16)
    obs_u16_np = obs_raw_i16.numpy().view(np.uint16)
    obs_bf16 = obs_raw_i16.view(torch.bfloat16)
    tm_live = np.zeros((2, V5_NUM_TYPES), dtype=np.bool_)
    pm_live = np.zeros((2, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_live = np.zeros((2, 3, 2), dtype=np.uint64)
    probe_env.reset_v5_into_bf16(obs_u16_np, tm_live, pm_live, place_mode="oracle_ptr", cand_bits_p0=cand_live)
    obs_f32_from_bf = obs_bf16.float().numpy()
    obs_f32_from_u16 = (obs_u16_np.astype(np.uint32) << np.uint32(16)).view(np.float32)
    assert np.array_equal(obs_f32_from_bf, obs_f32_from_u16)
    live_rnd = np.rint(obs_f32_from_u16[:, 0] * 40.0)
    live_cash = np.expm1(obs_f32_from_u16[:, 7] * 12.0)
    assert np.all(live_rnd == 1.0), live_rnd
    # Starting cash in BTDB1 Offside is $650 (bf16 quantization of ln(651)/12 is within ~$20)
    assert np.all((live_cash >= 620.0) & (live_cash <= 680.0)), f"Unexpected decoded live cash: {live_cash}"
    del probe_env

    # 8b. Unit-test all overlay cases in both float32 and bf16-uint16 input formats
    B = 7
    obs = np.zeros((B, V5_OBS_DIM), dtype=np.float32)
    tm = np.zeros((B, V5_NUM_TYPES), dtype=np.bool_)
    tm[:, [0, 3, 4, 6]] = True
    pm = np.zeros((B, V5_NUM_PTR_TYPES), dtype=np.uint32)

    def _set_state(row: int, rnd_v: int, cash_v: float, towers: list, p1_slots: list):
        obs[row, 0] = float(rnd_v) / 40.0
        obs[row, 7] = float(np.log1p(cash_v)) / 12.0
        for s_idx, kind_off, p1_v, p2_v in towers:
            base = OWN_TOWERS_START + s_idx * TOWER_FEAT_DIM
            obs[row, base + 0] = 1.0
            obs[row, base + kind_off] = 1.0
            obs[row, base + 6] = float(p1_v) * 0.25
            obs[row, base + 7] = float(p2_v) * 0.25
        bits = 0
        for s_idx in p1_slots:
            bits |= (1 << s_idx)
        pm[row, 0] = np.uint32(bits)

    # Row 0: R13, 2x 2-0 Farms (slots 2, 5), $3,300, legal p1 on slot 5, tea=Wait1 -> (6, 5)
    _set_state(0, 13, 3300.0, [(2, 2, 2, 0), (5, 2, 2, 0)], [5])
    # Row 1: R13, 2x 2-0 Farms (slots 1, 4), $3,300, legal p1 on slots 1 & 4, tea=PlaceFarm -> (6, 1)
    _set_state(1, 13, 3300.0, [(1, 2, 2, 0), (4, 2, 2, 0)], [1, 4])
    # Row 2: R13, 2x 2-0 Farms (slots 1, 2), $1,200 (p1_mask empty for farms), tea=PlaceFarm -> Wait1 (0, 0)
    _set_state(2, 13, 1200.0, [(0, 1, 2, 0), (1, 2, 2, 0), (2, 2, 2, 0)], [0])
    # Row 3: R13, 2x 2-0 Farms, $3,300, tea=PlaceDart(3) -> defensive action MUST NOT be overridden!
    _set_state(3, 13, 3300.0, [(1, 2, 2, 0), (2, 2, 2, 0)], [1, 2])
    # Row 4: R8, 1x 2-0 Farm, no lead def, $1,500, tea=PlaceFarm -> Wait1 (0, 0)
    _set_state(4, 8, 1500.0, [(0, 1, 2, 3), (1, 2, 2, 0)], [0])
    # Row 5: R8, 1x 2-0 Farm, HAS 4-0 Jugg lead def, $1,500, tea=PlaceFarm -> untouched!
    _set_state(5, 8, 1500.0, [(0, 1, 4, 0), (1, 2, 2, 0)], [])
    # Row 6: R9, 1x 2-0 Farm, no lead def, $3,100 (>=2900), tea=PlaceFarm -> untouched!
    _set_state(6, 9, 3100.0, [(0, 1, 2, 3), (1, 2, 2, 0)], [])

    tea_at = np.array([0, 4, 4, 3, 4, 4, 4], dtype=np.int64)
    tea_a1 = np.array([0, 12, 15, 7, 22, 25, 29], dtype=np.int64)

    obs_bf_u16 = torch.from_numpy(obs).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    for obs_in in (obs, obs_bf_u16):
        out_at, out_a1, n_rep30, n_pre10 = apply_early_republic_teacher_overlay(obs_in, tm, pm, tea_at, tea_a1)
        assert (n_rep30, n_pre10) == (3, 1), (n_rep30, n_pre10)
        assert out_at.tolist() == [6, 6, 0, 3, 0, 4, 4], out_at.tolist()
        assert out_a1.tolist() == [5, 1, 0, 7, 0, 25, 29], out_a1.tolist()

    # 8c. Multi-archive weighted fork loading (comma-separated 50/50 AND --fork-stages-json 70/30)
    arch_a = str(REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch")
    arch_b = str(REPO_ROOT / "data" / "fork_archives" / "offside_v2026_5_r18_28_brf_gz_train.btdbarch")
    assert Path(arch_a).exists() and Path(arch_b).exists()

    snaps_50, metas_50 = load_weighted_dagger_fork_archives(
        f"{arch_a},{arch_b}",
        "",
        expected_sim_hash=sim_h,
        allow_hash_mismatch=True,
        seed=55,
    )
    assert len(snaps_50) > 0 and len(metas_50) == 2
    assert abs(float(metas_50[0]["share"]) - 0.5) < 0.01 and abs(float(metas_50[1]["share"]) - 0.5) < 0.01, metas_50

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fj_path = td_p / "fork_mix.json"
        fj_path.write_text(
            json.dumps([{"path": arch_a, "weight": 0.7}, {"path": arch_b, "weight": 0.3}]),
            encoding="utf-8",
        )
        snaps_70, metas_70 = load_weighted_dagger_fork_archives(
            "",
            str(fj_path),
            expected_sim_hash=sim_h,
            allow_hash_mismatch=True,
            seed=56,
        )
        assert len(snaps_70) > 0 and len(metas_70) == 2
        assert abs(float(metas_70[0]["share"]) - 0.7) < 0.01 and abs(float(metas_70[1]["share"]) - 0.3) < 0.01, metas_70

        # 8d. 1-update CPU E2E DAgger smoke test with all Stage 5.0 flags enabled!
        out_ckpt = td_p / "dagger_s5_e2e.pt"
        cargs = clone_parse_args(
            [
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--label-smooth", "0.005",
                "--label-smooth-wait-only",
                "--farm-only-p2-neg-weight", "6.0",
                "--teacher-early-republic",
                "--rep30-ptr-weight", "6.0",
                "--fork-archive", f"{arch_a},{arch_b}",
                "--fork-prob", "0.50",
                "--fork-include-bots",
                "--fork-burnin", "2",
                "--allow-hash-mismatch",
                "--out", str(out_ckpt),
                "--tag", "test_s5_e2e",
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
                "--seed", "505",
            ]
        )
        assert abs(cargs.farm_only_p2_neg_weight - 6.0) < 1e-9
        assert cargs.teacher_early_republic is True
        assert abs(cargs.rep30_ptr_weight - 6.0) < 1e-9

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_dagger_clone(cargs)
        out_txt = buf.getvalue()
        assert "fonly_p2_w=6.0" in out_txt and "early_rep=1" in out_txt and "rep30_w=6.0" in out_txt, out_txt
        assert "balanced snaps from 2 archives" in out_txt, out_txt
        assert "RepOv=(" in out_txt, out_txt

        assert out_ckpt.exists()
        _, ck = load_v5_model(str(out_ckpt), torch.device("cpu"), expected_sim_hash=sim_h)
        assert abs(float(ck["farm_only_p2_neg_weight"]) - 6.0) < 1e-9
        assert bool(ck["teacher_early_republic"]) is True
        assert abs(float(ck["rep30_ptr_weight"]) - 6.0) < 1e-9


def test_stage5_kl_anchor_ptr_coef_math_and_e2e_cpu() -> None:
    """
    Verifies Stage 5.0 Head-2 Pointer KL Anchor (`--kl-anchor-ptr-coef 0.5`) in `rl/train_v5.py`:
      - Positive pointer KL loss & finite gradients when `cur_ptr != anc_ptr` on `UpgradeP1(6)/UpgradeP2(7)`
        with `>= 2` legal slots inside `max_round` (both Forward and Reverse KL)
      - Exact `0.0` loss and `0.0` gradient outside `max_round`, on single-slot pointer tokens,
        on non-Upgrade verbs (e.g. Ability/Sell), on burn-in tokens, and when `cur_ptr == anc_ptr`
      - 2-update CPU E2E `run_v5_training --kl-anchor-ptr-coef 0.5 --kl-anchor-anneal-end 1`:
        logs `ptr_c=0.5`, emits `"kl_anchor_ptr"` in `train_metrics.jsonl`, and zeroes cleanly on U2!
    """
    torch.manual_seed(515)
    B = 6
    rounds = torch.tensor([10.0, 12.0, 14.0, 18.0, 10.0, 10.0], dtype=torch.float32)
    obs_bf = torch.zeros((B, V5_OBS_DIM), dtype=torch.bfloat16)
    obs_bf[:, 0] = (rounds / 40.0).to(torch.bfloat16)
    kla_vg = build_kl_anchor_valid_mask(obs_bf, 14, None)
    assert kla_vg is not None and kla_vg.tolist() == [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]

    p_mask = torch.zeros((B, 24), dtype=torch.bool)
    p_mask[0, [0, 2, 5]] = True     # active: UpgradeP1(6), >=2 slots, R10 <= 14
    p_mask[1, [1, 3]] = True        # active: UpgradeP2(7), >=2 slots, R12 <= 14
    p_mask[2, [4]] = True           # INACTIVE: only 1 legal slot
    p_mask[3, [0, 2]] = True        # INACTIVE: R18 > max_round=14
    p_mask[4, [0, 2]] = True        # INACTIVE: Ability(16), not UpgradeP1/P2
    p_mask[5, [0, 2]] = True        # INACTIVE: Sell(8), not UpgradeP1/P2
    at = torch.tensor([6, 7, 6, 6, 16, 8], dtype=torch.long)

    anc_ptr = torch.zeros((B, 24), dtype=torch.float32)
    anc_ptr[:, 2] = 3.5
    anc_ptr[1, 3] = 3.5
    cur_ptr_base = torch.zeros((B, 24), dtype=torch.float32)
    cur_ptr_base[:, 0] = 3.5
    cur_ptr_base[1, 1] = 3.5

    for rev in (False, True):
        c_t = cur_ptr_base.clone().requires_grad_(True)
        kl_p, has_act = compute_masked_ptr_kl_anchor(
            c_t, anc_ptr, p_mask, at, reverse=rev, valid_grad=kla_vg, return_has_active=True
        )
        assert float(has_act.item()) == 1.0
        assert torch.isfinite(kl_p) and float(kl_p.item()) > 1.0
        kl_p.backward()
        assert c_t.grad is not None and torch.isfinite(c_t.grad).all()
        # Rows 2, 3, 4, 5 MUST have exact 0.0 gradient; illegal slots on rows 0, 1 MUST have exact 0.0 gradient!
        assert float(c_t.grad[2:].abs().max().item()) == 0.0
        assert float(c_t.grad[:2][~p_mask[:2]].abs().max().item()) == 0.0
        assert float(c_t.grad[0].abs().max().item()) > 0.05
        assert float(c_t.grad[1].abs().max().item()) > 0.05

        # Identical logits -> exact 0.0
        kl_same = compute_masked_ptr_kl_anchor(anc_ptr, anc_ptr, p_mask, at, reverse=rev, valid_grad=kla_vg)
        assert float(kl_same.item()) < 1e-6

        # Outside max_round only (rows 3..5) -> exact 0.0 and zero grad
        c_late = cur_ptr_base[3:].clone().requires_grad_(True)
        kl_late, has_late = compute_masked_ptr_kl_anchor(
            c_late, anc_ptr[3:], p_mask[3:], at[3:], reverse=rev, valid_grad=kla_vg[3:], return_has_active=True
        )
        assert float(has_late.item()) == 0.0 and float(kl_late.item()) == 0.0
        kl_late.backward()
        assert float(c_late.grad.abs().max().item()) == 0.0

    # 2-update CPU E2E `run_v5_training --kl-anchor-ptr-coef 0.5 --kl-anchor-anneal-end 1`
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    arch_abs = str(REPO_ROOT / "data" / "fork_archives" / "offside_v2026_4_r16_28_train.btdbarch")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))

    from scripts.build_fork_archive import load_fork_archive

    r16_snaps, _ = load_fork_archive(arch_abs, expected_sim_hash=None)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_ckpt = td_p / "init_s5.pt"
        anchor_ckpt = td_p / "anchor_s5.pt"
        m_init = _make_mini_ckpt(init_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=521)
        # Bias init actor_type strongly toward UpgradeP1(6) so U1 samples UpgradeP1 on multi-tower R16 snapshots!
        with torch.no_grad():
            m_init.actor_type.bias.fill_(-4.0)
            m_init.actor_type.bias[6] = 6.0
        save_v5_checkpoint(
            str(init_ckpt),
            m_init,
            None,
            None,
            update=1,
            total_steps=0,
            sim_hash=sim_h,
            extra={"sim2real": True, "disable_reserve": True, "wait1_only": True, "strategy_z": "zero", "forbid_farm": False},
        )
        _make_mini_ckpt(anchor_ckpt, sim_h, map_summary_dim=CAND_MAP_SUMMARY_DIM, seed=522)

        save_dir = td_p / "run_kla_ptr"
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
                "--kl-anchor-ptr-coef", "0.5",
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
                "--seed", "523",
            ]
        )
        assert abs(args.kl_anchor_ptr_coef - 0.5) < 1e-9

        real_cls = btdb_env.VecOffsideEnv

        class _MultiTowerEnvProxy:
            def __init__(self, *a, **kw):
                self._inner = real_cls(*a, **kw)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def reset_v5_into_bf16(self, *a, **kw):
                self._inner.reset_v5_into_bf16(*a, **kw)
                self._inner.restore_all_from_snapshot(r16_snaps[0])
                self._inner.extract_obs_v5_into_bf16(*a, **kw)

        prev_cwd = os.getcwd()
        buf = io.StringIO()
        try:
            os.chdir(td_p)
            with mock.patch.object(btdb_env, "VecOffsideEnv", side_effect=_MultiTowerEnvProxy):
                with contextlib.redirect_stdout(buf):
                    run_v5_training(args)
        finally:
            os.chdir(prev_cwd)

        out_txt = buf.getvalue()
        assert "ptr_c=0.5" in out_txt, out_txt
        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2
        assert "kl_anchor_ptr" in rows[0] and "kl_anchor_ptr" in rows[1], rows
        assert float(rows[0]["kl_anchor_ptr"]) > 0.0, f"Expected kl_anchor_ptr > 0 on U1, got {rows[0]}"
        assert float(rows[1]["kl_anchor_coef"]) == 0.0 and float(rows[1]["kl_anchor_ptr"]) == 0.0, rows[1]


# =============================================================================
# 9. Syntax Compilation Check on All Owned Files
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
    test_clone_dfa_ref_fork_archive_and_burnin_e2e_cpu()
    test_kl_anchor_max_round_mask_and_e2e_cpu()
    test_stage3_class_weighted_dagger_and_split_telemetry()
    test_stage3_kl_anchor_nonwait_mult_denom_fix_and_e2e_cpu()
    test_stage4_nash_adapt_probs_ksim8_and_e2e_cpu()
    test_stage4_dagger_upg_p2_farm_ptr_weight_and_leak_telemetry_e2e_cpu()
    test_stage5_farm_only_p2_head1_fix_and_rep30_ptr_weight()
    test_stage5_early_republic_teacher_overlay_and_multi_archive_e2e_cpu()
    test_stage5_kl_anchor_ptr_coef_math_and_e2e_cpu()
    test_stage0b_py_compile()
    print("[OK] All Stage 0B, 2.0B, 3.0B, 4.0 & 5.0 tests passed!", flush=True)
