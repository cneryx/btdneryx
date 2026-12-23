"""
Step 0.3b — Forked Critic Audit (10k-Fork Common-Seed Paired Placement Evaluation).

Measures how accurately a v4 Spatial checkpoint's critic head `V(s)`, multi-step `ΔV`,
online GAE(lambda) advantage `ΔA_GAE`, and policy preference `Δlogπ` track *true*
win-probability deltas `ΔP(win)` for legal Dart Monkey placements:

  1. Collects `M` real decision states (default 250 across R1-R12) where placing a Dart
     is legal, saving both the serialized Rust `MatchState` snapshot bytes AND the exact
     pre-step GRU hidden state(s) `h_t` so `V(s)` and `π(a|s)` use true recurrent state.
  2. At each state, selects 2 distinct legal Dart placements `(a_1, a_2)` (default:
     policy top-1 vs uniform random legal spot; also supports `top1_vs_sample`,
     `sample_pair`, `top1_vs_top2`).
  3. Restores the exact snapshot and rolls out BOTH `(a_1, a_2)` across `R` common-seed
     (Common Random Number Gumbel) rollouts to completion (default `250 * 2 * 20 = 10,000`
     total forked rollouts!).
  4. Reports Pearson `r`, Spearman `ρ`, sign-agreement accuracy (for `|ΔP(win)| >= 0.05`
     with Wilson 95% CI), noise-ceiling `r_ceiling`, and critic calibration (Brier score,
     10-bin ECE, RMSE vs empirical `P(win)` and discounted return `G`).

Usage:
  .venv/Scripts/python.exe scripts/run_critic_audit.py --ckpt checkpoints_spatial_offside/best.pt --states 250 --rollouts-per-action 20 --opp ProFarm --out-json out/critic_audit.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


OPP_MODE_REGISTRY: Dict[str, Tuple[str, int]] = {
    "selfplay": ("SelfPlay", 0),
    "sp": ("SelfPlay", 0),
    "grandmaster": ("Grandmaster", 21),
    "gm": ("Grandmaster", 21),
    "greedybot": ("GreedyBot", 19),
    "greedy": ("GreedyBot", 19),
    "profarm": ("ProFarm", 5),
    "farmallout": ("FarmAllOut", 17),
    "fao": ("FarmAllOut", 17),
    "nfm": ("NFM", 9),
    "hfi": ("HFI", 12),
    "nfi": ("NFI", 6),
    "tfw": ("TFW", 7),
    "cbm": ("CBM", 11),
    "niv": ("NIV", 14),
    "macro": ("Macro", 1),
    "agro": ("Agro", 2),
}


def wilson_ci(successes: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(xm, ym) / denom)


def _rankdata_average(a: np.ndarray) -> np.ndarray:
    """Exact tie-averaged ranks (equivalent to scipy.stats.rankdata(..., method='average'))."""
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return pearson_r(_rankdata_average(np.asarray(x)), _rankdata_average(np.asarray(y)))


def compute_ece(p_hat: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    """Expected Calibration Error (ECE) over `n_bins` uniform bins in [0, 1]."""
    p_hat = np.asarray(p_hat, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    n = p_hat.size
    if n == 0:
        return float("nan"), []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (p_hat >= lo) & (p_hat <= hi)
        else:
            mask = (p_hat >= lo) & (p_hat < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(p_hat[mask]))
            mean_y = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(mean_p - mean_y)
            bins_info.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}]",
                    "count": cnt,
                    "mean_pred": round(mean_p, 4),
                    "mean_emp": round(mean_y, 4),
                }
            )
    return float(ece), bins_info


def _build_sim2real_mask(obs_dim: int, device: Any, dtype: Any) -> Any:
    import torch

    try:
        from rl.train_spatial import build_sim2real_obs_mask  # type: ignore[attr-defined]
        return build_sim2real_obs_mask(obs_dim, device, dtype)
    except Exception:
        pass
    try:
        from rl.train_ppo import build_sim2real_obs_mask
        return build_sim2real_obs_mask(obs_dim, device, dtype)
    except Exception:
        pass
    m = torch.ones((obs_dim,), dtype=dtype, device=device)
    for idx in (3, 4, 16, 17, 27):
        if idx < obs_dim:
            m[idx] = 0.0
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            if base + off < obs_dim:
                m[base + off] = 0.0
    return m


def _cell_sub_to_xy(
    coarse: int,
    fine: int,
    geom_row: np.ndarray,
    spatial_w: int,
    spatial_fine_w: int,
) -> Tuple[float, float]:
    gx = coarse % spatial_w
    gy = coarse // spatial_w
    sx = fine % spatial_fine_w
    sy = fine // spatial_fine_w
    cell_w, cell_h, sub_w, sub_h = float(geom_row[0]), float(geom_row[1]), float(geom_row[2]), float(geom_row[3])
    return gx * cell_w + (sx + 0.5) * sub_w, gy * cell_h + (sy + 0.5) * sub_h


@dataclass
class CapturedState:
    state_id: int
    snap_bytes: bytes
    h_in_p0: Any            # (1, 1, gru_dim) CPU tensor
    h_in_p1: Optional[Any]  # (1, 1, gru_dim) CPU tensor when SelfPlay
    round_num: int
    tick: int
    map_slug: str
    lives_p0: int
    lives_p1: int
    cash_p0: float
    num_towers_p0: int
    hc_in_p0: Optional[Any] = None  # (1, 1, gru_dim) CPU tensor for separate_gru critic


@dataclass
class CandidatePair:
    state: CapturedState
    v_s: float
    map_id: int
    c1: int
    f1: int
    x1: float
    y1: float
    logp1: float
    c2: int
    f2: int
    x2: float
    y2: float
    logp2: float
    dist_px: float
    n_legal_coarse: int


def _apply_sim2real(obs: Any, mask: Optional[Any]) -> Any:
    if mask is None:
        return obs
    from rl.train_spatial import apply_sim2real_obs_mask

    return apply_sim2real_obs_mask(obs, mask)


def _bucket_for_round(r: int) -> str:
    if r <= 4:
        return "R1-R4"
    if r <= 8:
        return "R5-R8"
    return "R9-R12"


def collect_decision_states(
    model: Any,
    data_dir: str,
    map_paths: List[str],
    opp_mode: int,
    target_states: int,
    round_min: int,
    round_max: int,
    min_gap_steps: int,
    only_policy_dart: bool,
    frame_skip: int,
    max_ticks: int,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    rng_np: np.random.Generator,
) -> List[CapturedState]:
    """
    Rolls out live matches under `model` against `opp_mode` and captures `target_states`
    diverse states across `[round_min, round_max]` where placing a Dart Monkey is legal.
    """
    import torch
    import btdb_env
    from rl.train_spatial import _make_bit_masks_64, act_spatial_batch

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    is_sp = opp_mode == 0
    n_envs = min(64, max(16, target_states // 2))

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, opp_mode, 0.0, False, map_paths, 0, True, False
    )
    bit_masks_64 = _make_bit_masks_64(device)
    with torch.no_grad():
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = model.encode_coarse_table(sp_table)

    obs0_np = np.empty((n_envs, v4_obs_dim), dtype=np.uint16)
    tm0_np = np.empty((n_envs, num_types), dtype=np.bool_)
    obs1_np = np.empty((n_envs, v4_obs_dim), dtype=np.uint16) if is_sp else None
    tm1_np = np.empty((n_envs, num_types), dtype=np.bool_) if is_sp else None
    mids_np = np.empty((n_envs,), dtype=np.int64)
    rew_np = np.empty((n_envs,), dtype=np.float32)
    done_np = np.empty((n_envs,), dtype=np.float32)
    rnd_np = np.empty((n_envs,), dtype=np.int32)
    win_np = np.empty((n_envs,), dtype=np.int32)

    if is_sp:
        env.reset_spatial_into_bf16(obs0_np, tm0_np, None, obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np)
    else:
        env.reset_spatial_into_bf16(obs0_np, tm0_np, None, map_ids=mids_np)

    h0 = model.init_hidden(n_envs, device, dtype=amp_dtype)
    hc0 = model.init_critic_hidden(n_envs, device, dtype=amp_dtype) if hasattr(model, "init_critic_hidden") else None
    h1 = model.init_hidden(n_envs, device, dtype=amp_dtype) if is_sp else None

    # Hard per-bucket round stratification quotas (R1-R4, R5-R8, R9-R12; guaranteeing >=25% R10-R12 when spanning R1..R12)
    span_standard = (round_min <= 4) and (round_max >= 10)
    num_rounds = max(1, round_max - round_min + 1)
    per_round_cap = max(1, int(math.ceil(target_states * 1.4 / num_rounds)))
    if span_standard:
        q_r1_4 = int(math.floor(0.35 * target_states))
        q_r5_8 = int(math.floor(0.35 * target_states))
        q_r9_12 = max(1, target_states - q_r1_4 - q_r5_8)
        bucket_caps = {"R1-R4": q_r1_4, "R5-R8": q_r5_8, "R9-R12": q_r9_12}
        r10_12_min = int(math.ceil(0.25 * target_states))
    else:
        bucket_caps = None
        r10_12_min = 0
    bucket_counts: Dict[str, int] = {"R1-R4": 0, "R5-R8": 0, "R9-R12": 0}
    r10_12_count = 0
    round_counts: Dict[int, int] = {}
    last_capture_step = np.full(n_envs, -min_gap_steps - 1, dtype=np.int64)
    cur_rounds = np.ones(n_envs, dtype=np.int32)

    captured: List[CapturedState] = []
    seen_state_keys: set = set()
    tick0_captured = False
    max_collect_steps = max(8000, target_states * 80)

    with torch.no_grad():
        for step in range(max_collect_steps):
            if len(captured) >= target_states:
                break

            # Save pre-step hidden states BEFORE feeding obs_t into the GRU
            h0_before = h0
            hc0_before = hc0
            h1_before = h1

            o0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_g = _apply_sim2real(o0_priv_g, sim2real_mask)
            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

            at0, ac0, af0, _, _, _, _, _, h0_next, _, _ = act_spatial_batch(
                model, env, 0, None, o0_g, tm0_g, None, mi_g, k_table, h0_before, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )
            if hc0_before is not None and getattr(model, "has_separate_critic", False):
                _, hc0_next = model.forward_critic_step(o0_priv_g, hc0_before)
            else:
                hc0_next = None

            # Check capture eligibility BEFORE stepping the simulator!
            elig_mask = (
                tm0_np[:, 1]
                & (cur_rounds >= round_min)
                & (cur_rounds <= round_max)
                & ((step - last_capture_step) >= min_gap_steps)
            )
            if only_policy_dart:
                elig_mask = elig_mask & (at0 == 1)

            elig_indices = np.flatnonzero(elig_mask)
            if elig_indices.size > 0:
                rng_np.shuffle(elig_indices)
                use_per_round_cap = step < (max_collect_steps // 2)
                for idx in elig_indices:
                    if len(captured) >= target_states:
                        break
                    r_est = int(cur_rounds[idx])
                    b_est = _bucket_for_round(r_est)
                    if bucket_caps is not None and bucket_counts[b_est] >= bucket_caps[b_est]:
                        continue
                    if use_per_round_cap and round_counts.get(r_est, 0) >= per_round_cap:
                        continue
                    # Subsample slightly when not restricted to policy-dart steps to avoid clumping at R1 start
                    if (not only_policy_dart) and r_est < 9 and (rng_np.random() > 0.25):
                        continue
                    summ = env.get_env_summary(int(idx))
                    r_exact = int(summ["round"])
                    if r_exact < round_min or r_exact > round_max:
                        continue
                    b_exact = _bucket_for_round(r_exact)
                    if bucket_caps is not None:
                        if bucket_counts[b_exact] >= bucket_caps[b_exact]:
                            continue
                        # Reserve enough slots inside R9-R12 so R10-R12 strictly meets >=25% quota
                        if b_exact == "R9-R12" and r_exact == 9:
                            r9_12_rem = bucket_caps["R9-R12"] - bucket_counts["R9-R12"]
                            r10_12_need = max(0, r10_12_min - r10_12_count)
                            if r9_12_rem <= r10_12_need:
                                continue
                    if use_per_round_cap and round_counts.get(r_exact, 0) >= per_round_cap:
                        continue
                    tick_exact = int(summ["tick"])
                    if tick_exact == 0 and tick0_captured:
                        continue
                    snap_b = bytes(env.snapshot_env_bytes(int(idx)))
                    state_key = (r_exact, tick_exact, hashlib.sha256(snap_b).hexdigest())
                    if state_key in seen_state_keys:
                        continue
                    seen_state_keys.add(state_key)
                    if tick_exact == 0:
                        tick0_captured = True
                    captured.append(
                        CapturedState(
                            state_id=len(captured),
                            snap_bytes=snap_b,
                            h_in_p0=h0_before[:, idx : idx + 1, :].detach().cpu().clone(),
                            h_in_p1=(
                                h1_before[:, idx : idx + 1, :].detach().cpu().clone()
                                if (is_sp and h1_before is not None)
                                else None
                            ),
                            round_num=r_exact,
                            tick=tick_exact,
                            map_slug=str(summ["map_slug"]),
                            lives_p0=int(summ["lives"][0]),
                            lives_p1=int(summ["lives"][1]),
                            cash_p0=float(summ["cash"][0]),
                            num_towers_p0=int(summ["num_towers"][0]),
                            hc_in_p0=(
                                hc0_before[:, idx : idx + 1, :].detach().cpu().clone()
                                if hc0_before is not None
                                else None
                            ),
                        )
                    )
                    round_counts[r_exact] = round_counts.get(r_exact, 0) + 1
                    bucket_counts[b_exact] += 1
                    if r_exact >= 10:
                        r10_12_count += 1
                    last_capture_step[idx] = step

            if len(captured) >= target_states:
                break

            if is_sp:
                o1_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g = _apply_sim2real(o1_g, sim2real_mask)
                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                at1, ac1, af1, _, _, _, _, _, h1_next, _, _ = act_spatial_batch(
                    model, env, 1, None, o1_g, tm1_g, None, mi_g, k_table, h1_before, bit_masks_64,
                    greedy=False, amp_dtype=amp_dtype,
                )
                env.step_spatial_into_bf16(
                    at0, ac0, af0, at1, ac1, af1,
                    obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np,
                )
                h1 = h1_next
            else:
                env.step_spatial_into_bf16(
                    at0, ac0, af0, None, None, None,
                    obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                    map_ids=mids_np,
                )
            h0 = h0_next
            hc0 = hc0_next

            done_mask = done_np > 0.5
            cur_rounds = np.where(done_mask, 1, rnd_np)
            if done_mask.any():
                d_gpu = torch.from_numpy(done_mask).to(device)
                h0[:, d_gpu, :] = 0.0
                if hc0 is not None:
                    hc0[:, d_gpu, :] = 0.0
                if is_sp and h1 is not None:
                    h1[:, d_gpu, :] = 0.0
                last_capture_step[done_mask] = step - min_gap_steps

    return captured


def select_candidate_pairs(
    states: List[CapturedState],
    model: Any,
    data_dir: str,
    map_paths: List[str],
    pair_mode: str,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    rng_np: np.random.Generator,
) -> List[CandidatePair]:
    """
    For each captured state, restores it into a 1-slot env, evaluates `V(s)` and exact
    legal Dart placement probabilities `logπ(1, c, f | s)` using the saved GRU hidden state
    `h_in_p0`, and picks two distinct legal Dart placements `(a_1, a_2)`.
    """
    import torch
    import torch.nn.functional as F
    import btdb_env
    from rl.train_spatial import _make_bit_masks_64, unpack_u64_bits_1200, unpack_u64_bits_64, u64_to_i64_view

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    spatial_words = int(btdb_env.SPATIAL_WORDS)
    spatial_w = int(btdb_env.SPATIAL_W)
    spatial_fine_w = int(btdb_env.SPATIAL_FINE_W)

    env = btdb_env.VecOffsideEnv(
        data_dir, 1, 6, 20000, 5, 0.0, False, map_paths, 0, True, False
    )
    bit_masks_64 = _make_bit_masks_64(device)
    geom = env.map_spatial_geometry()
    with torch.no_grad():
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = model.encode_coarse_table(sp_table)

    obs_np = np.empty((1, v4_obs_dim), dtype=np.uint16)
    tm_np = np.empty((1, num_types), dtype=np.bool_)
    mid_np = np.empty((1,), dtype=np.int64)
    cbits_i64 = np.empty((1, spatial_words), dtype=np.int64)
    idx0_np = np.array([0], dtype=np.int64)
    slot0_np = np.array([0], dtype=np.int64)
    slot0_g = torch.tensor([0], dtype=torch.int64, device=device)

    pairs: List[CandidatePair] = []

    def _eval_fine(h_out: Any, mid_g: Any, c_val: int) -> Tuple[np.ndarray, np.ndarray]:
        c_np = np.array([c_val], dtype=np.int64)
        fbits_u64 = env.get_spatial_fine_bits(0, idx0_np, slot0_np, c_np)
        fbits_g = torch.from_numpy(u64_to_i64_view(fbits_u64)).to(device)
        f_mask = unpack_u64_bits_64(fbits_g, bit_masks_64)  # (1, 64)
        c_g = torch.tensor([c_val], dtype=torch.int64, device=device)
        f_logits = model.fine_logits_for_placements(h_out, slot0_g, mid_g, c_g, k_table)
        f_l = f_logits.float().masked_fill(~f_mask, -1e9)
        logp_f = F.log_softmax(f_l, dim=-1)[0].cpu().numpy()
        f_legal = np.flatnonzero(f_mask[0].cpu().numpy())
        return logp_f, f_legal

    with torch.no_grad():
        for st in states:
            env.restore_all_from_bytes(st.snap_bytes)
            env.extract_obs_spatial_into_bf16(obs_np, tm_np, None, map_ids=mid_np)
            if not bool(tm_np[0, 1]):
                continue

            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
            obs_g = _apply_sim2real(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device)
            mid_g = torch.from_numpy(mid_np).to(device)
            h_in = st.h_in_p0.to(device=device, dtype=amp_dtype)

            if getattr(model, "has_separate_critic", False):
                t_logits, h_out, _ = model.forward_trunk_step_actor_only(obs_g, h_in)
                hc_in = (
                    st.hc_in_p0.to(device=device, dtype=amp_dtype)
                    if st.hc_in_p0 is not None
                    else model.init_critic_hidden(1, device, dtype=amp_dtype)
                )
                raw_v_s, _ = model.forward_critic_step(obs_priv_g, hc_in)
            else:
                t_logits, raw_v_s, h_out, _ = model.forward_trunk_step(obs_g, h_in)
            val_s = model.value_from_raw(raw_v_s) if hasattr(model, "value_from_raw") else raw_v_s.float()
            t_l = t_logits.float().masked_fill(~tm_g, -1e9)
            logp_type_dart = float(F.log_softmax(t_l, dim=-1)[0, 1].item())
            v_s_val = float(val_s[0].float().item())

            env.get_spatial_coarse_bits_into(0, idx0_np, slot0_np, cbits_i64)
            cbits_g = torch.from_numpy(cbits_i64).to(device)
            c_mask = unpack_u64_bits_1200(cbits_g, bit_masks_64)  # (1, 1200)
            c_legal = np.flatnonzero(c_mask[0].cpu().numpy())
            if c_legal.size == 0:
                continue

            c_logits = model.coarse_logits_for_placements(h_out, slot0_g, mid_g, k_table)
            c_l = c_logits.float().masked_fill(~c_mask, -1e9)
            logp_c = F.log_softmax(c_l, dim=-1)[0].cpu().numpy()
            probs_c = np.exp(logp_c[c_legal])
            probs_c = probs_c / np.maximum(probs_c.sum(), 1e-12)

            if c_legal.size == 1:
                # Only 1 legal coarse cell -> pick 2 distinct fine sub-pixels inside it if available
                c1 = c2 = int(c_legal[0])
                logp_f1, f_legal1 = _eval_fine(h_out, mid_g, c1)
                if f_legal1.size < 2:
                    continue
                order_f = f_legal1[np.argsort(-logp_f1[f_legal1])]
                f1 = int(order_f[0])
                f2 = int(order_f[1]) if pair_mode == "top1_vs_top2" else int(rng_np.choice(order_f[1:]))
                lp1 = logp_type_dart + float(logp_c[c1]) + float(logp_f1[f1])
                lp2 = logp_type_dart + float(logp_c[c2]) + float(logp_f1[f2])
            else:
                order_c = c_legal[np.argsort(-logp_c[c_legal])]
                if pair_mode == "top1_vs_random":
                    c1 = int(order_c[0])
                    c2 = int(rng_np.choice(order_c[1:]))
                    logp_f1, f_legal1 = _eval_fine(h_out, mid_g, c1)
                    logp_f2, f_legal2 = _eval_fine(h_out, mid_g, c2)
                    f1 = int(f_legal1[np.argmax(logp_f1[f_legal1])])
                    f2 = int(rng_np.choice(f_legal2))
                elif pair_mode == "top1_vs_top2":
                    c1 = int(order_c[0])
                    c2 = int(order_c[1])
                    logp_f1, f_legal1 = _eval_fine(h_out, mid_g, c1)
                    logp_f2, f_legal2 = _eval_fine(h_out, mid_g, c2)
                    f1 = int(f_legal1[np.argmax(logp_f1[f_legal1])])
                    f2 = int(f_legal2[np.argmax(logp_f2[f_legal2])])
                elif pair_mode == "top1_vs_sample":
                    c1 = int(order_c[0])
                    # Sample c2 != c1 from conditional policy distribution (fallback to uniform if collapsed)
                    rem_c = order_c[1:]
                    rem_p = np.exp(logp_c[rem_c])
                    if rem_p.sum() > 1e-12:
                        rem_p = rem_p / rem_p.sum()
                        c2 = int(rng_np.choice(rem_c, p=rem_p))
                    else:
                        c2 = int(rng_np.choice(rem_c))
                    logp_f1, f_legal1 = _eval_fine(h_out, mid_g, c1)
                    logp_f2, f_legal2 = _eval_fine(h_out, mid_g, c2)
                    f1 = int(f_legal1[np.argmax(logp_f1[f_legal1])])
                    pf2 = np.exp(logp_f2[f_legal2])
                    pf2 = pf2 / np.maximum(pf2.sum(), 1e-12)
                    f2 = int(rng_np.choice(f_legal2, p=pf2))
                elif pair_mode == "sample_pair":
                    c1 = int(rng_np.choice(c_legal, p=probs_c))
                    rem_c = c_legal[c_legal != c1]
                    rem_p = np.exp(logp_c[rem_c])
                    if rem_p.sum() > 1e-12:
                        rem_p = rem_p / rem_p.sum()
                        c2 = int(rng_np.choice(rem_c, p=rem_p))
                    else:
                        c2 = int(rng_np.choice(rem_c))
                    logp_f1, f_legal1 = _eval_fine(h_out, mid_g, c1)
                    logp_f2, f_legal2 = _eval_fine(h_out, mid_g, c2)
                    pf1 = np.exp(logp_f1[f_legal1])
                    pf1 = pf1 / np.maximum(pf1.sum(), 1e-12)
                    pf2 = np.exp(logp_f2[f_legal2])
                    pf2 = pf2 / np.maximum(pf2.sum(), 1e-12)
                    f1 = int(rng_np.choice(f_legal1, p=pf1))
                    f2 = int(rng_np.choice(f_legal2, p=pf2))
                else:
                    raise ValueError(f"Unknown pair_mode: {pair_mode}")

                lp1 = logp_type_dart + float(logp_c[c1]) + float(logp_f1[f1])
                lp2 = logp_type_dart + float(logp_c[c2]) + float(logp_f2[f2])

            mid_i = int(mid_np[0])
            x1, y1 = _cell_sub_to_xy(c1, f1, geom[mid_i], spatial_w, spatial_fine_w)
            x2, y2 = _cell_sub_to_xy(c2, f2, geom[mid_i], spatial_w, spatial_fine_w)
            dist = math.hypot(x1 - x2, y1 - y2)

            pairs.append(
                CandidatePair(
                    state=st,
                    v_s=v_s_val,
                    map_id=mid_i,
                    c1=c1,
                    f1=f1,
                    x1=x1,
                    y1=y1,
                    logp1=lp1,
                    c2=c2,
                    f2=f2,
                    x2=x2,
                    y2=y2,
                    logp2=lp2,
                    dist_px=dist,
                    n_legal_coarse=int(c_legal.size),
                )
            )
    return pairs


def _sample_actions_crn(
    model: Any,
    env: Any,
    player_idx: int,
    t_logits: Any,
    h_out: Any,
    tmask_gpu: Any,
    map_ids_gpu: Any,
    k_table: Any,
    bit_masks_64: Any,
    b_states: int,
    rollouts_per_action: int,
    greedy: bool,
    gen: Any,
    spatial_words: int,
    spatial_cells: int,
    spatial_fine_cells: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Batched spatial action sampling with **Common Random Numbers (CRN)** paired across
    Arm 1 (`0..R-1`) and Arm 2 (`R..2R-1`) for each state `b in 0..b_states-1`.
    """
    import torch
    from rl.train_spatial import unpack_u64_bits_1200, unpack_u64_bits_64, u64_to_i64_view

    B = t_logits.shape[0]
    num_types = t_logits.shape[1]
    device = t_logits.device
    R = rollouts_per_action

    l_t = t_logits.float().masked_fill(~tmask_gpu, -1e9)
    if greedy:
        a_type = l_t.argmax(dim=-1)
    else:
        u_t = torch.empty((b_states, 1, R, num_types), dtype=torch.float32, device=device)
        u_t.exponential_(1.0, generator=gen).clamp_min_(1e-9)
        g_t = (-u_t.log()).expand(b_states, 2, R, num_types).reshape(B, num_types)
        a_type = (l_t + g_t).argmax(dim=-1)

    at_np = a_type.cpu().numpy()
    ac_np = np.zeros(B, dtype=np.int64)
    af_np = np.zeros(B, dtype=np.int64)

    place_idx_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    if place_idx_np.size > 0:
        slots_np = at_np[place_idx_np] - 1
        place_idx = torch.from_numpy(place_idx_np).to(device, non_blocking=True)
        slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
        mids = map_ids_gpu[place_idx]
        h_p = h_out[place_idx]

        cbits_np = np.empty((place_idx_np.size, spatial_words), dtype=np.int64)
        env.get_spatial_coarse_bits_into(player_idx, place_idx_np, slots_np, cbits_np)
        c_mask = unpack_u64_bits_1200(torch.from_numpy(cbits_np).to(device, non_blocking=True), bit_masks_64)
        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        l_c = c_logits.float().masked_fill(~c_mask, -1e9)

        pair_ids_np = (place_idx_np // (2 * R)) * R + (place_idx_np % R)
        pair_ids = torch.from_numpy(pair_ids_np).to(device, non_blocking=True)

        if greedy:
            c_act = l_c.argmax(dim=-1)
        else:
            u_c = torch.empty((b_states * R, spatial_cells), dtype=torch.float32, device=device)
            u_c.exponential_(1.0, generator=gen).clamp_min_(1e-9)
            g_c = (-u_c.log())[pair_ids]
            c_act = (l_c + g_c).argmax(dim=-1)

        c_act_np = c_act.cpu().numpy()
        fbits_u64 = env.get_spatial_fine_bits(player_idx, place_idx_np, slots_np, c_act_np)
        f_mask = unpack_u64_bits_64(
            torch.from_numpy(u64_to_i64_view(fbits_u64)).to(device, non_blocking=True), bit_masks_64
        )
        f_logits = model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        l_f = f_logits.float().masked_fill(~f_mask, -1e9)

        if greedy:
            f_act = l_f.argmax(dim=-1)
        else:
            u_f = torch.empty((b_states * R, spatial_fine_cells), dtype=torch.float32, device=device)
            u_f.exponential_(1.0, generator=gen).clamp_min_(1e-9)
            g_f = (-u_f.log())[pair_ids]
            f_act = (l_f + g_f).argmax(dim=-1)

        ac_np[place_idx_np] = c_act_np
        af_np[place_idx_np] = f_act.cpu().numpy()

    return at_np, ac_np, af_np


def run_paired_forks(
    pairs: List[CandidatePair],
    model: Any,
    data_dir: str,
    map_paths: List[str],
    opp_mode: int,
    rollouts_per_action: int,
    batch_states: int,
    horizons: List[int],
    gamma: float,
    gae_lambda: float,
    frame_skip: int,
    max_ticks: int,
    greedy_rollout: bool,
    sim2real_mask: Optional[Any],
    device: Any,
    amp_dtype: Any,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float]]]:
    """
    Executes `len(pairs) * 2 * rollouts_per_action` forked rollouts in batches of `batch_states`
    with exact Common Random Numbers between Arm 1 and Arm 2.
    Returns `(per_state_records, rollout_calibration_pairs)` where `rollout_calibration_pairs`
    holds `(p_hat_from_V_s, y_rollout)` for rollout-level Brier scoring.
    """
    import torch
    import btdb_env
    from rl.train_spatial import _make_bit_masks_64

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    num_types = int(btdb_env.SPATIAL_NUM_TYPES)
    spatial_words = int(btdb_env.SPATIAL_WORDS)
    spatial_cells = int(btdb_env.SPATIAL_CELLS)
    spatial_fine_cells = int(btdb_env.SPATIAL_FINE_CELLS)

    is_sp = opp_mode == 0
    is_bce = (getattr(model, "vf_loss", "mse") == "bce")
    has_sep_critic = bool(getattr(model, "has_separate_critic", False))
    R = int(rollouts_per_action)
    if R < 2 or (R % 2) != 0:
        raise ValueError(
            f"rollouts_per_action (-R) must be an even integer >= 2 for split-half leak-free audit, got {R}"
        )
    R_half = R // 2
    B_max = max(1, min(int(batch_states), len(pairs)))
    num_envs = B_max * 2 * R

    env = btdb_env.VecOffsideEnv(
        data_dir, num_envs, frame_skip, max_ticks, opp_mode, 0.0, False, map_paths, 0, True, False
    )
    bit_masks_64 = _make_bit_masks_64(device)
    with torch.no_grad():
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = model.encode_coarse_table(sp_table)

    obs0_np = np.empty((num_envs, v4_obs_dim), dtype=np.uint16)
    tm0_np = np.empty((num_envs, num_types), dtype=np.bool_)
    obs1_np = np.empty((num_envs, v4_obs_dim), dtype=np.uint16) if is_sp else None
    tm1_np = np.empty((num_envs, num_types), dtype=np.bool_) if is_sp else None
    mids_np = np.empty((num_envs,), dtype=np.int64)
    rew_np = np.empty((num_envs,), dtype=np.float32)
    done_np = np.empty((num_envs,), dtype=np.float32)
    rnd_np = np.empty((num_envs,), dtype=np.int32)
    win_np = np.empty((num_envs,), dtype=np.int32)

    horizon_set = set(horizons)
    max_steps = (max_ticks // max(frame_skip, 1)) + 10
    records: List[Dict[str, Any]] = []
    rollout_cal_pairs: List[Tuple[float, float]] = []

    gen_p0 = torch.Generator(device=device)
    gen_p0.manual_seed(seed + 10007)
    gen_p1 = torch.Generator(device=device)
    gen_p1.manual_seed(seed + 20011)

    with torch.no_grad():
        for chunk_start in range(0, len(pairs), B_max):
            chunk = pairs[chunk_start : chunk_start + B_max]
            cur_B = len(chunk)
            active_envs = cur_B * 2 * R

            # Reset bot internal state (e.g. last_decision_tick) cleanly before restoring snapshots
            if is_sp:
                env.reset_spatial_into_bf16(
                    obs0_np, tm0_np, None, obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np
                )
            else:
                env.reset_spatial_into_bf16(obs0_np, tm0_np, None, map_ids=mids_np)

            # Restore snapshots into env slots
            if B_max == 1:
                env.restore_all_from_bytes(chunk[0].state.snap_bytes)
            else:
                for b, pair in enumerate(chunk):
                    snap = btdb_env.EnvSnapshot.from_bytes(pair.state.snap_bytes)
                    base = b * 2 * R
                    for j in range(2 * R):
                        env.restore_env(base + j, snap)
                # Pad unused tail slots with the last state's snapshot so extraction stays valid
                if cur_B < B_max:
                    pad_snap = btdb_env.EnvSnapshot.from_bytes(chunk[-1].state.snap_bytes)
                    for idx in range(active_envs, num_envs):
                        env.restore_env(idx, pad_snap)

            # Reseed scripted opponent RNGs with IDENTICAL per-pair seeds for Arm 1 & Arm 2!
            opp_seeds = [1] * num_envs
            for b in range(cur_B):
                base = b * 2 * R
                st_global = chunk_start + b
                for r in range(R):
                    p_seed = ((int(seed) + 1) * 1000003 + st_global * 10007 + r * 97 + 1) & 0xFFFFFFFFFFFFFFFF
                    opp_seeds[base + r] = p_seed
                    opp_seeds[base + R + r] = p_seed
            env.reseed_env_opponents(opp_seeds)

            if is_sp:
                env.extract_obs_spatial_into_bf16(
                    obs0_np, tm0_np, None, obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np
                )
            else:
                env.extract_obs_spatial_into_bf16(obs0_np, tm0_np, None, map_ids=mids_np)

            # Initialize exact saved GRU hidden states for every restored slot
            h0 = model.init_hidden(num_envs, device, dtype=amp_dtype)
            hc0 = model.init_critic_hidden(num_envs, device, dtype=amp_dtype) if has_sep_critic else None
            h1 = model.init_hidden(num_envs, device, dtype=amp_dtype) if is_sp else None
            for b, pair in enumerate(chunk):
                base = b * 2 * R
                h0[:, base : base + 2 * R, :] = pair.state.h_in_p0.to(device=device, dtype=amp_dtype)
                if hc0 is not None and pair.state.hc_in_p0 is not None:
                    hc0[:, base : base + 2 * R, :] = pair.state.hc_in_p0.to(device=device, dtype=amp_dtype)
                if is_sp and h1 is not None and pair.state.h_in_p1 is not None:
                    h1[:, base : base + 2 * R, :] = pair.state.h_in_p1.to(device=device, dtype=amp_dtype)

            # Step 0: evaluate V(s_0), advance GRU, force paired Dart actions (a_1 vs a_2)
            o0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_g = _apply_sim2real(o0_priv_g, sim2real_mask)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            if has_sep_critic and hc0 is not None:
                _, _, h0 = model.forward_trunk_step_actor_only(o0_g, h0)
                raw_v0_g, hc0 = model.forward_critic_step(o0_priv_g, hc0)
            else:
                _, raw_v0_g, _, h0 = model.forward_trunk_step(o0_g, h0)
            val0_g = model.value_from_raw(raw_v0_g) if hasattr(model, "value_from_raw") else raw_v0_g.float()
            v_prev = val0_g.float().cpu().numpy()

            at0 = np.zeros(num_envs, dtype=np.int64)
            ac0 = np.zeros(num_envs, dtype=np.int64)
            af0 = np.zeros(num_envs, dtype=np.int64)
            for b, pair in enumerate(chunk):
                base = b * 2 * R
                at0[base : base + R] = 1
                ac0[base : base + R] = pair.c1
                af0[base : base + R] = pair.f1
                at0[base + R : base + 2 * R] = 1
                ac0[base + R : base + 2 * R] = pair.c2
                af0[base + R : base + 2 * R] = pair.f2

            if is_sp and h1 is not None:
                o1_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g = _apply_sim2real(o1_g, sim2real_mask)
                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                t1_logits, _, h1_out, h1 = model.forward_trunk_step(o1_g, h1)
                at1, ac1, af1 = _sample_actions_crn(
                    model, env, 1, t1_logits, h1_out, tm1_g, mi_g, k_table, bit_masks_64,
                    B_max, R, greedy_rollout, gen_p1, spatial_words, spatial_cells, spatial_fine_cells,
                )
                env.step_spatial_into_bf16(
                    at0, ac0, af0, at1, ac1, af1,
                    obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np,
                )
            else:
                env.step_spatial_into_bf16(
                    at0, ac0, af0, None, None, None,
                    obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                    map_ids=mids_np,
                )

            finished = np.zeros(num_envs, dtype=bool)
            if active_envs < num_envs:
                finished[active_envs:] = True

            gae_acc = np.zeros(num_envs, dtype=np.float64)
            gae_w = np.ones(num_envs, dtype=np.float64)
            disc_ret = np.full(num_envs, 0.5, dtype=np.float64) if is_bce else np.zeros(num_envs, dtype=np.float64)
            disc_w = np.ones(num_envs, dtype=np.float64)
            final_outcome = np.full(num_envs, 0.5, dtype=np.float64)
            final_round = np.zeros(num_envs, dtype=np.int32)
            steps_taken = np.zeros(num_envs, dtype=np.int32)

            v_at_h: Dict[int, np.ndarray] = {k: np.zeros(num_envs, dtype=np.float64) for k in horizons}
            q_at_h: Dict[int, np.ndarray] = {k: np.zeros(num_envs, dtype=np.float64) for k in horizons}

            # Process step 0 rewards & any immediate step-0 terminations
            r_prev = rew_np.astype(np.float64)
            active0 = ~finished
            if not is_bce:
                disc_ret[active0] += disc_w[active0] * r_prev[active0]
                disc_w[active0] *= gamma

            done0 = done_np > 0.5
            nd0 = done0 & (~finished)
            if nd0.any():
                if is_bce:
                    y0 = np.clip((r_prev[nd0] / 10.0 + 1.0) * 0.5, 0.0, 1.0)
                    disc_ret[nd0] = 0.5 + disc_w[nd0] * (y0 - 0.5)
                    gae_acc[nd0] += gae_w[nd0] * (y0 - v_prev[nd0])
                else:
                    gae_acc[nd0] += gae_w[nd0] * (r_prev[nd0] - v_prev[nd0])
                final_outcome[nd0] = np.where(win_np[nd0] > 0, 1.0, np.where(win_np[nd0] < 0, 0.0, 0.5))
                final_round[nd0] = rnd_np[nd0]
                steps_taken[nd0] = 1
                finished[nd0] = True
            if is_bce:
                still0 = ~finished
                disc_w[still0] *= gamma
            if done0.any():
                d_gpu = torch.from_numpy(done0).to(device)
                h0[:, d_gpu, :] = 0.0
                if hc0 is not None:
                    hc0[:, d_gpu, :] = 0.0
                if is_sp and h1 is not None:
                    h1[:, d_gpu, :] = 0.0

            # Steps 1..max_steps under policy with paired CRN Gumbel noise
            for step in range(1, max_steps + 1):
                o0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o0_g = _apply_sim2real(o0_priv_g, sim2real_mask)
                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                if has_sep_critic and hc0 is not None:
                    t0_logits, h0_out, h0 = model.forward_trunk_step_actor_only(o0_g, h0)
                    raw_vc_g, hc0 = model.forward_critic_step(o0_priv_g, hc0)
                else:
                    t0_logits, raw_vc_g, h0_out, h0 = model.forward_trunk_step(o0_g, h0)
                val_cur_g = model.value_from_raw(raw_vc_g) if hasattr(model, "value_from_raw") else raw_vc_g.float()
                v_cur = val_cur_g.float().cpu().numpy()

                # Close previous step's TD delta for all still-alive envs
                alive = ~finished
                if alive.any():
                    if is_bce:
                        delta_prev = (0.5 + gamma * (v_cur[alive] - 0.5)) - v_prev[alive]
                    else:
                        delta_prev = r_prev[alive] + gamma * v_cur[alive] - v_prev[alive]
                    gae_acc[alive] += gae_w[alive] * delta_prev
                    gae_w[alive] *= gamma * gae_lambda

                if step in horizon_set:
                    term_v = final_outcome if is_bce else (2.0 * final_outcome - 1.0) * 10.0
                    v_at_h[step] = np.where(alive, v_cur, term_v)
                    if is_bce:
                        q_at_h[step] = np.where(alive, 0.5 + disc_w * (v_cur - 0.5), disc_ret)
                    else:
                        q_at_h[step] = disc_ret + np.where(alive, disc_w * v_cur, 0.0)

                if finished.all():
                    term_v = final_outcome if is_bce else (2.0 * final_outcome - 1.0) * 10.0
                    for k in horizons:
                        if k > step:
                            v_at_h[k] = term_v.copy()
                            q_at_h[k] = disc_ret.copy()
                    break

                at0, ac0, af0 = _sample_actions_crn(
                    model, env, 0, t0_logits, h0_out, tm0_g, mi_g, k_table, bit_masks_64,
                    B_max, R, greedy_rollout, gen_p0, spatial_words, spatial_cells, spatial_fine_cells,
                )

                if is_sp and h1 is not None:
                    o1_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                    o1_g = _apply_sim2real(o1_g, sim2real_mask)
                    tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                    t1_logits, h1_out, h1 = model.forward_trunk_step_actor_only(o1_g, h1)
                    at1, ac1, af1 = _sample_actions_crn(
                        model, env, 1, t1_logits, h1_out, tm1_g, mi_g, k_table, bit_masks_64,
                        B_max, R, greedy_rollout, gen_p1, spatial_words, spatial_cells, spatial_fine_cells,
                    )
                    env.step_spatial_into_bf16(
                        at0, ac0, af0, at1, ac1, af1,
                        obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                        obs_p1=obs1_np, type_mask_p1=tm1_np, map_ids=mids_np,
                    )
                else:
                    env.step_spatial_into_bf16(
                        at0, ac0, af0, None, None, None,
                        obs0_np, tm0_np, None, rew_np, done_np, rnd_np, win_np,
                        map_ids=mids_np,
                    )

                r_new = rew_np.astype(np.float64)
                if not is_bce:
                    disc_ret[alive] += disc_w[alive] * r_new[alive]
                    disc_w[alive] *= gamma

                done_now = done_np > 0.5
                nd = done_now & (~finished)
                if nd.any():
                    if is_bce:
                        yn = np.clip((r_new[nd] / 10.0 + 1.0) * 0.5, 0.0, 1.0)
                        disc_ret[nd] = 0.5 + disc_w[nd] * (yn - 0.5)
                        gae_acc[nd] += gae_w[nd] * (yn - v_cur[nd])
                    else:
                        gae_acc[nd] += gae_w[nd] * (r_new[nd] - v_cur[nd])
                    final_outcome[nd] = np.where(win_np[nd] > 0, 1.0, np.where(win_np[nd] < 0, 0.0, 0.5))
                    final_round[nd] = rnd_np[nd]
                    steps_taken[nd] = step + 1
                    finished[nd] = True
                if is_bce:
                    still_now = ~finished
                    disc_w[still_now] *= gamma

                if done_now.any():
                    d_gpu = torch.from_numpy(done_now).to(device)
                    h0[:, d_gpu, :] = 0.0
                    if hc0 is not None:
                        hc0[:, d_gpu, :] = 0.0
                    if is_sp and h1 is not None:
                        h1[:, d_gpu, :] = 0.0

                v_prev = v_cur
                r_prev = r_new

                if finished.all():
                    # Fill any remaining unreached horizons with exact terminal value (never 0.0!)
                    term_v = final_outcome if is_bce else (2.0 * final_outcome - 1.0) * 10.0
                    for k in horizons:
                        if k > step:
                            v_at_h[k] = term_v.copy()
                            q_at_h[k] = disc_ret.copy()
                    break

            # Aggregate paired stats with strict split-half separation (zero outcome leakage!):
            #   - First half [0 : R//2] computes critic signals (ΔA_GAE, ΔQ, ΔV)
            #   - Independent second half [R//2 : R] computes empirical target ΔP(win) & SE
            for b, pair in enumerate(chunk):
                base = b * 2 * R
                s1_sig = slice(base, base + R_half)
                s2_sig = slice(base + R, base + R + R_half)
                s1_out = slice(base + R_half, base + R)
                s2_out = slice(base + R + R_half, base + 2 * R)

                y1 = final_outcome[s1_out]
                y2 = final_outcome[s2_out]
                diff_y = y1 - y2
                p1 = float(np.mean(y1))
                p2 = float(np.mean(y2))
                delta_p = float(np.mean(diff_y))
                se_delta_p = float(np.std(diff_y, ddof=1) / math.sqrt(R_half)) if R_half > 1 else 0.0

                g1 = float(np.mean(disc_ret[s1_out]))
                g2 = float(np.mean(disc_ret[s2_out]))
                a_gae1 = float(np.mean(gae_acc[s1_sig]))
                a_gae2 = float(np.mean(gae_acc[s2_sig]))
                delta_gae = a_gae1 - a_gae2

                delta_v_map: Dict[str, float] = {}
                delta_q_map: Dict[str, float] = {}
                v_arm1_map: Dict[str, float] = {}
                v_arm2_map: Dict[str, float] = {}
                for k in horizons:
                    vk1 = float(np.mean(v_at_h[k][s1_sig]))
                    vk2 = float(np.mean(v_at_h[k][s2_sig]))
                    qk1 = float(np.mean(q_at_h[k][s1_sig]))
                    qk2 = float(np.mean(q_at_h[k][s2_sig]))
                    v_arm1_map[str(k)] = round(vk1, 5)
                    v_arm2_map[str(k)] = round(vk2, 5)
                    delta_v_map[str(k)] = round(vk1 - vk2, 5)
                    delta_q_map[str(k)] = round(qk1 - qk2, 5)

                p_hat_s = max(0.0, min(1.0, pair.v_s if is_bce else ((pair.v_s / 10.0 + 1.0) * 0.5)))
                for yv in y1:
                    rollout_cal_pairs.append((p_hat_s, float(yv)))
                for yv in y2:
                    rollout_cal_pairs.append((p_hat_s, float(yv)))

                records.append(
                    {
                        "state_id": pair.state.state_id,
                        "round": pair.state.round_num,
                        "tick": pair.state.tick,
                        "map_slug": pair.state.map_slug,
                        "lives": [pair.state.lives_p0, pair.state.lives_p1],
                        "cash_p0": round(pair.state.cash_p0, 1),
                        "num_towers_p0": pair.state.num_towers_p0,
                        "n_legal_coarse": pair.n_legal_coarse,
                        "v_s": round(pair.v_s, 5),
                        "p_hat_s": round(p_hat_s, 5),
                        "a1": {"coarse": pair.c1, "fine": pair.f1, "x": round(pair.x1, 1), "y": round(pair.y1, 1), "logp": round(pair.logp1, 5)},
                        "a2": {"coarse": pair.c2, "fine": pair.f2, "x": round(pair.x2, 1), "y": round(pair.y2, 1), "logp": round(pair.logp2, 5)},
                        "dist_px": round(pair.dist_px, 2),
                        "delta_logp": round(pair.logp1 - pair.logp2, 5),
                        "p_win_a1": round(p1, 5),
                        "p_win_a2": round(p2, 5),
                        "p_win_mean": round(0.5 * (p1 + p2), 5),
                        "delta_p_win": round(delta_p, 5),
                        "se_delta_p_win": round(se_delta_p, 5),
                        "disc_ret_a1": round(g1, 5),
                        "disc_ret_a2": round(g2, 5),
                        "disc_ret_mean": round(0.5 * (g1 + g2), 5),
                        "delta_disc_ret": round(g1 - g2, 5),
                        "gae_a1": round(a_gae1, 5),
                        "gae_a2": round(a_gae2, 5),
                        "delta_gae": round(delta_gae, 5),
                        "v_arm1": v_arm1_map,
                        "v_arm2": v_arm2_map,
                        "delta_v": delta_v_map,
                        "delta_q": delta_q_map,
                        "avg_end_round": round(float(np.mean(final_round[base : base + 2 * R])), 2),
                    }
                )

            done_states = min(chunk_start + cur_B, len(pairs))
            print(
                f"[AUDIT] Completed {done_states}/{len(pairs)} states "
                f"({done_states * 2 * R:,}/{len(pairs) * 2 * R:,} forked rollouts)",
                file=sys.stderr,
                flush=True,
            )

    return records, rollout_cal_pairs


def _signal_metrics(
    x: np.ndarray,
    delta_p: np.ndarray,
    se_delta_p: np.ndarray,
    r_ceiling: float,
) -> Dict[str, Any]:
    r_val = pearson_r(x, delta_p)
    rho_val = spearman_rho(x, delta_p)

    def _sign_acc(mask: np.ndarray) -> Dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0, "acc_pct": None, "ci_lo_pct": None, "ci_hi_pct": None}
        # Strict sign agreement (exact 0 prediction counts as 0.5 tie)
        prod = x[mask] * delta_p[mask]
        agree = float(np.sum(prod > 0.0)) + 0.5 * float(np.sum(prod == 0.0))
        acc, lo, hi = wilson_ci(agree, n)
        return {
            "n": n,
            "acc_pct": round(100.0 * acc, 2),
            "ci_lo_pct": round(100.0 * lo, 2),
            "ci_hi_pct": round(100.0 * hi, 2),
        }

    m05 = np.abs(delta_p) >= 0.05
    m10 = np.abs(delta_p) >= 0.10
    m2se = (se_delta_p > 0.0) & (np.abs(delta_p) >= 2.0 * se_delta_p)

    disatt_r = (
        round(r_val / r_ceiling, 4)
        if (not math.isnan(r_val) and not math.isnan(r_ceiling) and r_ceiling > 1e-6)
        else None
    )

    return {
        "pearson_r": None if math.isnan(r_val) else round(r_val, 4),
        "disattenuated_r": disatt_r,
        "spearman_rho": None if math.isnan(rho_val) else round(rho_val, 4),
        "sign_acc_ge_005": _sign_acc(m05),
        "sign_acc_ge_010": _sign_acc(m10),
        "sign_acc_ge_2se": _sign_acc(m2se),
        "mean": round(float(np.mean(x)), 5) if x.size else 0.0,
        "std": round(float(np.std(x)), 5) if x.size else 0.0,
    }


def summarize_audit(
    records: List[Dict[str, Any]],
    rollout_cal_pairs: List[Tuple[float, float]],
    horizons: List[int],
    vf_loss: str = "mse",
) -> Dict[str, Any]:
    if not records:
        return {"num_states": 0}

    delta_p = np.array([r["delta_p_win"] for r in records], dtype=np.float64)
    se_dp = np.array([r["se_delta_p_win"] for r in records], dtype=np.float64)
    delta_logp = np.array([r["delta_logp"] for r in records], dtype=np.float64)
    delta_gae = np.array([r["delta_gae"] for r in records], dtype=np.float64)
    v_s = np.array([r["v_s"] for r in records], dtype=np.float64)
    p_hat_s = np.array([r["p_hat_s"] for r in records], dtype=np.float64)
    p_emp_s = np.array([r["p_win_mean"] for r in records], dtype=np.float64)
    g_emp_s = np.array([r["disc_ret_mean"] for r in records], dtype=np.float64)
    dists = np.array([r["dist_px"] for r in records], dtype=np.float64)
    rounds = np.array([r["round"] for r in records], dtype=np.int32)

    var_dp = float(np.var(delta_p, ddof=1)) if delta_p.size > 1 else 0.0
    mean_se2 = float(np.mean(se_dp ** 2))
    r_ceiling = math.sqrt(max(0.0, 1.0 - mean_se2 / var_dp)) if var_dp > 1e-12 else float("nan")

    signals: Dict[str, Any] = {}
    for k in horizons:
        dv_k = np.array([r["delta_v"][str(k)] for r in records], dtype=np.float64)
        dq_k = np.array([r["delta_q"][str(k)] for r in records], dtype=np.float64)
        signals[f"delta_V_{k}"] = _signal_metrics(dv_k, delta_p, se_dp, r_ceiling)
        signals[f"delta_Q_{k}"] = _signal_metrics(dq_k, delta_p, se_dp, r_ceiling)
    signals["delta_A_GAE"] = _signal_metrics(delta_gae, delta_p, se_dp, r_ceiling)
    signals["delta_logpi"] = _signal_metrics(delta_logp, delta_p, se_dp, r_ceiling)

    # State-level & rollout-level critic calibration
    brier_state = float(np.mean((p_hat_s - p_emp_s) ** 2))
    rmse_p_state = math.sqrt(brier_state)
    ece_state, ece_bins = compute_ece(p_hat_s, p_emp_s, n_bins=10)
    r_v_p = pearson_r(v_s, p_emp_s)
    rho_v_p = spearman_rho(v_s, p_emp_s)
    rmse_g = math.sqrt(float(np.mean((v_s - g_emp_s) ** 2)))
    bias_g = float(np.mean(v_s - g_emp_s))

    if rollout_cal_pairs:
        rp_arr = np.asarray(rollout_cal_pairs, dtype=np.float64)
        brier_rollout = float(np.mean((rp_arr[:, 0] - rp_arr[:, 1]) ** 2))
    else:
        brier_rollout = float("nan")

    # Also evaluate post-action 1-step V(s'_1) calibration across all 2*M arms
    k1 = str(horizons[0])
    v_post = np.concatenate([
        np.array([r["v_arm1"][k1] for r in records], dtype=np.float64),
        np.array([r["v_arm2"][k1] for r in records], dtype=np.float64),
    ])
    p_hat_post = np.clip(v_post, 0.0, 1.0) if vf_loss == "bce" else np.clip((v_post / 10.0 + 1.0) * 0.5, 0.0, 1.0)
    p_emp_post = np.concatenate([
        np.array([r["p_win_a1"] for r in records], dtype=np.float64),
        np.array([r["p_win_a2"] for r in records], dtype=np.float64),
    ])
    brier_post = float(np.mean((p_hat_post - p_emp_post) ** 2))
    ece_post, _ = compute_ece(p_hat_post, p_emp_post, n_bins=10)

    # Round-bucket breakdown
    buckets: Dict[str, Any] = {}
    for label, lo_r, hi_r in [("R1-R4", 1, 4), ("R5-R8", 5, 8), ("R9-R12", 9, 12), ("R13+", 13, 999)]:
        m = (rounds >= lo_r) & (rounds <= hi_r)
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        dv1_b = np.array([r["delta_v"][str(horizons[0])] for r in records], dtype=np.float64)[m]
        dgae_b = delta_gae[m]
        dlp_b = delta_logp[m]
        dp_b = delta_p[m]
        buckets[label] = {
            "states": cnt,
            "mean_delta_p_win": round(float(np.mean(dp_b)), 4),
            "r_delta_V1": None if math.isnan(pearson_r(dv1_b, dp_b)) else round(pearson_r(dv1_b, dp_b), 4),
            "r_delta_GAE": None if math.isnan(pearson_r(dgae_b, dp_b)) else round(pearson_r(dgae_b, dp_b), 4),
            "r_delta_logpi": None if math.isnan(pearson_r(dlp_b, dp_b)) else round(pearson_r(dlp_b, dp_b), 4),
            "rmse_p_state": round(math.sqrt(float(np.mean((p_hat_s[m] - p_emp_s[m]) ** 2))), 4),
        }

    return {
        "num_states": len(records),
        "delta_p_win_stats": {
            "mean": round(float(np.mean(delta_p)), 5),
            "std": round(float(np.std(delta_p, ddof=1)) if delta_p.size > 1 else 0.0, 5),
            "mean_abs": round(float(np.mean(np.abs(delta_p))), 5),
            "mean_paired_se": round(float(np.mean(se_dp)), 5),
            "frac_abs_ge_005": round(float(np.mean(np.abs(delta_p) >= 0.05)), 4),
            "frac_abs_ge_010": round(float(np.mean(np.abs(delta_p) >= 0.10)), 4),
            "noise_ceiling_r": None if math.isnan(r_ceiling) else round(r_ceiling, 4),
            "mean_spot_dist_px": round(float(np.mean(dists)), 2),
        },
        "signals": signals,
        "calibration": {
            "state_brier": round(brier_state, 5),
            "rollout_brier": None if math.isnan(brier_rollout) else round(brier_rollout, 5),
            "state_rmse_p": round(rmse_p_state, 5),
            "state_ece_10bin": round(ece_state, 5),
            "post_step1_brier": round(brier_post, 5),
            "post_step1_ece_10bin": round(ece_post, 5),
            "v_vs_p_pearson_r": None if math.isnan(r_v_p) else round(r_v_p, 4),
            "v_vs_p_spearman_rho": None if math.isnan(rho_v_p) else round(rho_v_p, 4),
            "v_vs_disc_ret_rmse": round(rmse_g, 4),
            "v_vs_disc_ret_bias": round(bias_g, 4),
            "mean_v_s": round(float(np.mean(v_s)), 4),
            "mean_emp_p_win": round(float(np.mean(p_emp_s)), 4),
            "ece_bins": ece_bins,
        },
        "by_round_bucket": buckets,
    }


def _fmt_num(val: Optional[float], fmt: str = ".3f") -> str:
    return "n/a" if val is None else format(val, fmt)


def render_markdown(report: Dict[str, Any]) -> str:
    env_m = report["env"]
    cfg = report["config"]
    ckpt_m = report["checkpoint"]
    summ = report["summary"]
    dp = summ["delta_p_win_stats"]
    cal = summ["calibration"]

    lines: List[str] = []
    lines.append("# Forked Critic Audit Report (Dart Placement ΔP(win))")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_s']:.1f}s`"
    )
    lines.append(
        f"- **Checkpoint:** `{ckpt_m['label']}` (`upd={ckpt_m['update']}`, `tag={ckpt_m['tag']}`, "
        f"`critic={ckpt_m.get('critic_arch', 'detached_linear')}/{ckpt_m.get('vf_loss', 'mse')}`, `obs_dim={ckpt_m['obs_dim']}`)"
    )
    lines.append(
        f"- **Sim Provenance:** `sim_hash={env_m['sim_hash'][:16]}...` | "
        f"`SIM_PHYSICS_VERSION={env_m['sim_physics_version']}` | "
        f"`V4_OBS_DIM={env_m['v4_obs_dim']}` | `SPATIAL_FEAT_DIM={env_m['spatial_feat_dim']}`"
    )
    lines.append(
        f"- **Audit Setup:** `states={summ['num_states']}` "
        f"(`unique_states={cfg.get('unique_states', summ['num_states'])}/{cfg.get('total_states_collected', summ['num_states'])}`) | "
        f"`R={cfg['rollouts_per_action']}` | "
        f"`total_forks={summ['num_states'] * 2 * cfg['rollouts_per_action']:,}` | "
        f"`opp={cfg['opp']}` | `pair_mode={cfg['pair_mode']}` | `rounds=R{cfg['round_min']}-R{cfg['round_max']}` | "
        f"`gamma={cfg['gamma']}` | `gae_lambda={cfg['gae_lambda']}`"
    )
    lines.append(
        f"- **Empirical ΔP(win) Spread:** mean=`{dp['mean']:+.4f}` | mean|ΔP|=`{dp['mean_abs']:.4f}` | "
        f"mean paired SE=`{dp['mean_paired_se']:.4f}` | noise-ceiling `r_max={_fmt_num(dp['noise_ceiling_r'])}` | "
        f"avg spot dist=`{dp['mean_spot_dist_px']:.1f}px`"
    )
    lines.append("")
    lines.append("## Signal Alignment vs True Empirical ΔP(win)")
    lines.append("")
    lines.append(
        "| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | :---: | :---: | :---: |")

    def _fmt_sa(d: Dict[str, Any], with_ci: bool = False) -> str:
        if not d or d["n"] == 0 or d["acc_pct"] is None:
            return "n/a (0)"
        if with_ci:
            return f"**{d['acc_pct']:.1f}%** [{d['ci_lo_pct']:.1f}-{d['ci_hi_pct']:.1f}] (n={d['n']})"
        return f"{d['acc_pct']:.1f}% (n={d['n']})"

    for name, m in summ["signals"].items():
        lines.append(
            f"| `{name}` | {_fmt_num(m['pearson_r'])} | {_fmt_num(m['disattenuated_r'])} | "
            f"{_fmt_num(m['spearman_rho'])} | {_fmt_sa(m['sign_acc_ge_005'], True)} | "
            f"{_fmt_sa(m['sign_acc_ge_010'])} | {_fmt_sa(m['sign_acc_ge_2se'])} |"
        )
    lines.append("")
    lines.append("## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | ---: |")
    lines.append(f"| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `{cal['state_brier']:.4f}` |")
    lines.append(f"| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {{0,0.5,1}}`) | `{_fmt_num(cal['rollout_brier'], '.4f')}` |")
    lines.append(f"| State-level RMSE (`P_hat(V)` vs `P_emp`) | `{cal['state_rmse_p']:.4f}` |")
    lines.append(f"| State-level ECE (10-bin) | `{cal['state_ece_10bin']:.4f}` |")
    lines.append(f"| Post-Step-1 Brier / ECE (2M arms) | `{cal['post_step1_brier']:.4f}` / `{cal['post_step1_ece_10bin']:.4f}` |")
    lines.append(f"| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `{_fmt_num(cal['v_vs_p_pearson_r'])}` / `{_fmt_num(cal['v_vs_p_spearman_rho'])}` |")
    lines.append(f"| `V(s)` vs Discounted Return `G` RMSE / Bias | `{cal['v_vs_disc_ret_rmse']:.3f}` / `{cal['v_vs_disc_ret_bias']:+.3f}` |")
    lines.append(f"| Mean `V(s)` / Mean Empirical `P(win)` | `{cal['mean_v_s']:+.3f}` / `{100.0 * cal['mean_emp_p_win']:.1f}%` |")
    lines.append("")

    if summ.get("by_round_bucket"):
        lines.append("## Breakdown by Round Bucket")
        lines.append("")
        lines.append("| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for bname, bm in summ["by_round_bucket"].items():
            lines.append(
                f"| {bname} | {bm['states']} | {bm['mean_delta_p_win']:+.4f} | "
                f"{_fmt_num(bm['r_delta_V1'])} | {_fmt_num(bm['r_delta_GAE'])} | "
                f"{_fmt_num(bm['r_delta_logpi'])} | {bm['rmse_p_state']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fable's 10k-Fork Critic Audit: paired common-seed evaluation of ΔV, ΔA_GAE, and Δlogπ vs true ΔP(win)."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to v4 Spatial checkpoint (.pt)")
    p.add_argument("--states", type=int, default=250, help="Number of decision states M to audit (default: 250)")
    p.add_argument(
        "--rollouts-per-action",
        "-R",
        type=int,
        default=20,
        help="Paired common-seed rollouts R per action arm (default: 20 -> 250*2*20 = 10,000 forks)",
    )
    p.add_argument(
        "--opp",
        type=str,
        default="ProFarm",
        help="Opponent for state collection & forked rollouts (default: ProFarm; supports SelfPlay or any bot)",
    )
    p.add_argument(
        "--pair-mode",
        type=str,
        default="top1_vs_random",
        choices=("top1_vs_random", "top1_vs_sample", "sample_pair", "top1_vs_top2"),
        help="How to pick the 2 distinct legal Dart placement actions (a_1, a_2) at each state",
    )
    p.add_argument("--round-min", type=int, default=1, help="Minimum round for captured decision states (default: 1)")
    p.add_argument("--round-max", type=int, default=12, help="Maximum round for captured decision states (default: 12)")
    p.add_argument("--min-state-gap-steps", type=int, default=20, help="Min steps between captures in same env (default: 20)")
    p.add_argument(
        "--only-policy-dart",
        action="store_true",
        help="Only capture states where the policy itself sampled PlaceDart (default: any state where PlaceDart is legal)",
    )
    p.add_argument(
        "--batch-states",
        type=int,
        default=8,
        help="States rolled out concurrently per VecOffsideEnv batch (1 uses restore_all_from_bytes directly; default: 8)",
    )
    p.add_argument("--horizons", type=str, default="1,5,20", help="Comma-separated step horizons for ΔV (default: 1,5,20)")
    p.add_argument("--gamma", type=float, default=0.9997, help="Discount factor matching training (default: 0.9997)")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda for online advantage audit (default: 0.95)")
    p.add_argument("--frame-skip", type=int, default=6, help="Sim ticks per RL step (default: 6)")
    p.add_argument("--max-ticks", type=int, default=20000, help="Max sim ticks per forked game (default: 20000)")
    p.add_argument("--data-dir", type=str, default="data", help="Path to game config data directory (default: data)")
    p.add_argument("--map-path", type=str, default="data/maps/offside.toml", help="Map TOML path")
    p.add_argument("--sim2real", action="store_true", help="Apply real-BTDB1 partial-observability mask")
    p.add_argument("--allow-hash-mismatch", action="store_true", help="Warn instead of erroring on sim_hash mismatch")
    p.add_argument("--greedy-rollout", action="store_true", help="Use deterministic argmax policy after step 0 (default: stochastic CRN)")
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"), help="Compute device")
    p.add_argument("--out-json", type=str, default="", help="Optional path to save full JSON audit (summary + per-state records)")
    p.add_argument("--out-md", type=str, default="", help="Optional path to save Markdown audit report")
    p.add_argument("--no-state-records-in-json", action="store_true", help="Omit per-state records list from JSON output")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"Error: checkpoint not found: {ckpt_path}")

    opp_key = args.opp.strip().lower()
    if opp_key not in OPP_MODE_REGISTRY:
        valid = ", ".join(sorted({v[0] for v in OPP_MODE_REGISTRY.values()}))
        raise SystemExit(f"Error: unknown --opp '{args.opp}'. Valid options: {valid}")
    opp_label, opp_mode = OPP_MODE_REGISTRY[opp_key]

    horizons = sorted({int(h.strip()) for h in args.horizons.split(",") if h.strip() and int(h.strip()) >= 1})
    if not horizons:
        horizons = [1, 5, 20]
    map_paths = [m.strip() for m in args.map_path.split(",") if m.strip()]

    import torch
    import btdb_env
    from rl.train_spatial import load_spatial_model

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_np = np.random.default_rng(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    v4_obs_dim = int(btdb_env.V4_OBS_DIM)
    spatial_feat_dim = int(btdb_env.SPATIAL_FEAT_DIM)
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, map_paths))
    sim2real_mask = _build_sim2real_mask(v4_obs_dim, device, amp_dtype) if args.sim2real else None

    t0 = time.perf_counter()
    model, ckpt = load_spatial_model(
        str(ckpt_path),
        device,
        expected_sim_hash=sim_hash_val,
        allow_hash_mismatch=bool(args.allow_hash_mismatch),
    )
    model_obs_dim = int(getattr(model, "obs_dim", ckpt.get("obs_dim", v4_obs_dim)))
    if model_obs_dim != v4_obs_dim:
        raise SystemExit(
            f"Error: checkpoint obs_dim={model_obs_dim} != btdb_env.V4_OBS_DIM={v4_obs_dim}."
        )
    model = model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda" and hasattr(model, "gru"):
        model.gru.flatten_parameters()
    if device.type == "cuda" and getattr(model, "critic_gru", None) is not None:
        model.critic_gru.flatten_parameters()

    ckpt_meta = {
        "path": str(ckpt_path),
        "label": ckpt_path.stem,
        "update": int(ckpt.get("update", -1)),
        "tag": str(
            ckpt.get("tag")
            or ckpt.get("run_tag")
            or ckpt.get("run_name")
            or ckpt.get("phase")
            or ckpt.get("arch", "v4_spatial")
        ),
        "critic_arch": str(getattr(model, "critic_arch", ckpt.get("critic_arch", "detached_linear"))),
        "vf_loss": str(getattr(model, "vf_loss", ckpt.get("vf_loss", "mse"))),
        "obs_dim": model_obs_dim,
        "hidden": int(getattr(model, "hidden", ckpt.get("hidden", -1))),
        "gru_dim": int(getattr(model, "gru_dim", ckpt.get("gru_dim", -1))),
        "ptr_dim": int(getattr(model, "ptr_dim", ckpt.get("ptr_dim", -1))),
    }

    print(
        f"[AUDIT] Collecting {args.states} Dart-legal states (R{args.round_min}-R{args.round_max}) vs {opp_label}...",
        file=sys.stderr,
        flush=True,
    )
    states = collect_decision_states(
        model=model,
        data_dir=args.data_dir,
        map_paths=map_paths,
        opp_mode=opp_mode,
        target_states=args.states,
        round_min=args.round_min,
        round_max=args.round_max,
        min_gap_steps=args.min_state_gap_steps,
        only_policy_dart=args.only_policy_dart,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        rng_np=rng_np,
    )
    if not states:
        raise SystemExit("Error: failed to collect any Dart-legal states in the requested round window.")

    print(
        f"[AUDIT] Collected {len(states)} states; selecting paired Dart placements ({args.pair_mode})...",
        file=sys.stderr,
        flush=True,
    )
    pairs = select_candidate_pairs(
        states=states,
        model=model,
        data_dir=args.data_dir,
        map_paths=map_paths,
        pair_mode=args.pair_mode,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        rng_np=rng_np,
    )
    if not pairs:
        raise SystemExit("Error: no states had >= 2 distinct legal Dart placements.")

    total_forks = len(pairs) * 2 * args.rollouts_per_action
    print(
        f"[AUDIT] Running {total_forks:,} forked CRN rollouts ({len(pairs)} states x 2 arms x R={args.rollouts_per_action})...",
        file=sys.stderr,
        flush=True,
    )
    records, rollout_cal_pairs = run_paired_forks(
        pairs=pairs,
        model=model,
        data_dir=args.data_dir,
        map_paths=map_paths,
        opp_mode=opp_mode,
        rollouts_per_action=args.rollouts_per_action,
        batch_states=args.batch_states,
        horizons=horizons,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        greedy_rollout=args.greedy_rollout,
        sim2real_mask=sim2real_mask,
        device=device,
        amp_dtype=amp_dtype,
        seed=args.seed,
    )

    summary = summarize_audit(
        records, rollout_cal_pairs, horizons, vf_loss=str(getattr(model, "vf_loss", "mse"))
    )
    elapsed = time.perf_counter() - t0

    report: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(elapsed, 2),
        "env": {
            "sim_hash": sim_hash_val,
            "sim_physics_version": sim_phys_ver,
            "v4_obs_dim": v4_obs_dim,
            "spatial_feat_dim": spatial_feat_dim,
            "spatial_num_types": int(btdb_env.SPATIAL_NUM_TYPES),
            "device": str(device),
            "dtype": str(amp_dtype),
        },
        "checkpoint": ckpt_meta,
        "config": {
            "states_requested": int(args.states),
            "states_audited": len(records),
            "unique_states": len({(s.round_num, s.tick, hashlib.sha256(s.snap_bytes).hexdigest()) for s in states}),
            "total_states_collected": len(states),
            "rollouts_per_action": int(args.rollouts_per_action),
            "total_forks": len(records) * 2 * int(args.rollouts_per_action),
            "opp": opp_label,
            "opp_mode": opp_mode,
            "pair_mode": args.pair_mode,
            "round_min": int(args.round_min),
            "round_max": int(args.round_max),
            "horizons": horizons,
            "gamma": float(args.gamma),
            "gae_lambda": float(args.gae_lambda),
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "sim2real": bool(args.sim2real),
            "greedy_rollout": bool(args.greedy_rollout),
            "seed": int(args.seed),
            "data_dir": args.data_dir,
            "map_paths": map_paths,
        },
        "summary": summary,
    }
    if not args.no_state_records_in_json:
        report["states"] = records

    md = render_markdown(report)
    print(md)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[SAVED] JSON -> {out_p}", file=sys.stderr)

    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
        print(f"[SAVED] Markdown -> {out_m}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
