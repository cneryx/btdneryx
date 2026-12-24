"""
Step 0: Mandatory Pre-Training Calibration (`scripts/eval_step0_calibration.py`).

Implements:
  - Step 0.1 Validation Sweep:
      All 5 checkpoints (`v4_macro_v1`, `exp_macro`, `exp_g3`, `v4_psro_g3`, `W`) over
      `T_type in {0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0}` x `spatial in {greedy, stochastic}` (14 decoders)
      on 100 unused seeds (`94001..94100`) x 2 seats = 200 mirrored games per cell vs the other 4
      checkpoints at fixed reference (`1.0/stoch` for the 4 PPO checkpoints, `0.5/greedy` for `W`).
      Selects one `(T*, spatial*)` per checkpoint maximizing worst-opponent `(W + 0.5*D)/N`.
      Checks Step 3 V5 Trigger (`>= 15 pp` gain for any PPO baseline from `T < 1 + greedy spatial`).
  - Step 0.1 Locked Round-Robin Confirmation:
      Fresh unused mirrored seeds (`95001..95200`, 200 seeds x 2 seats = 400 games/pair, all 10 pairs)
      across 3 regimes:
        Regime 1: `1.0/stoch` vs `1.0/stoch`
        Regime 2: `0.5/greedy` vs `0.5/greedy`
        Regime 3: `T*/spatial*` vs `T*/spatial*`
  - Step 0.2 Baked `W` Verification:
      `checkpoints_step0/v4_bc_weighted_baked.pt` @ native `1.0/stoch` vs unbaked `W` @ `0.5/greedy`
      on fresh mirrored seeds `95001..95200` (400 games each) vs `v4_macro_v1`, `exp_macro`, `exp_g3`,
      under both opponent regimes (`1.0/stoch` and each opponent's own `T*/spatial*`).
  - Step 0.3 Exploiter Evaluation & Final Scorecard (`--mode exploiters`):
      Evaluates `exp_w_from_bakedw` and `exp_w_from_expmacro` vs frozen baked `W` on `95001..95200`
      (400 mirrored games each) at native `1.0/stoch` AND `0.5/greedy`, logging W-D-L, decisive WR,
      `(W+0.5*D)/N` with paired-by-seed bootstrap 95% CIs, winning round stats/histogram, and top sends,
      and writes final `logs/step0_calibration/scorecard.json` and `scorecard.md` with PASS/FAIL verdicts.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from scripts.eval_decoding_ablation import _M32, _act_spatial_stateless
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    git_short_rev,
    sha256_file,
)

# Seat-symmetric stateless RNG head IDs
HEAD_P0_TYPE = 0
HEAD_P0_COARSE = 1
HEAD_P0_FINE = 2
HEAD_P1_TYPE = 3
HEAD_P1_COARSE = 4
HEAD_P1_FINE = 5

CHECKPOINTS: List[Tuple[str, str]] = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    ("exp_macro", "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
    ("exp_g3", "checkpoints_psro/exp_g3/spatial_latest.pt"),
    ("v4_psro_g3", "checkpoints_psro/v4_psro_g3/spatial_latest.pt"),
    ("W", "checkpoints_imitation_ab/v4_bc_weighted.pt"),
]
PPO_NAMES = ["v4_macro_v1", "exp_macro", "exp_g3", "v4_psro_g3"]
STEP02_OPPS = ["v4_macro_v1", "exp_macro", "exp_g3"]

VAL_TEMPS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
VAL_SPATIAL = ["greedy", "stochastic"]

# Fixed opponent reference decoders for Step 0.1 validation sweep
VAL_OPP_REF: Dict[str, Tuple[float, str]] = {
    "v4_macro_v1": (1.0, "stochastic"),
    "exp_macro": (1.0, "stochastic"),
    "exp_g3": (1.0, "stochastic"),
    "v4_psro_g3": (1.0, "stochastic"),
    "W": (0.5, "greedy"),
}


def dec_key(t: float, sp: str) -> str:
    ts = f"{float(t):.2f}".rstrip("0").rstrip(".")
    if "." not in ts:
        ts = f"{ts}.0"
    return f"t{ts}/{'greedy' if sp == 'greedy' else 'stoch'}"


def spatial_temp_of(sp: str) -> float:
    return 0.0 if sp == "greedy" else 1.0


def paired_seed_scores(recs: List[Dict[str, Any]]) -> Tuple[List[int], np.ndarray]:
    by_seed: Dict[int, List[float]] = {}
    for r in recs:
        by_seed.setdefault(int(r["seed"]), []).append(float(r["score"]))
    seeds = sorted(by_seed.keys())
    arr = np.empty((len(seeds),), dtype=np.float64)
    for i, s in enumerate(seeds):
        assert len(by_seed[s]) == 2, f"Seed {s} has {len(by_seed[s])} seats (expected 2)"
        arr[i] = 0.5 * (by_seed[s][0] + by_seed[s][1])
    return seeds, arr


def bootstrap_single_ci(
    recs: List[Dict[str, Any]],
    n_resamples: int = 5000,
    boot_seed: int = 20260901,
) -> Dict[str, Any]:
    seeds, arr = paired_seed_scores(recs)
    obs = 100.0 * float(np.mean(arr))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(seeds), size=(n_resamples, len(seeds)))
    boots = 100.0 * arr[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return {
        "n_seeds": len(seeds),
        "mean_pct": round(obs, 2),
        "ci95_lo_pct": round(lo, 2),
        "ci95_hi_pct": round(hi, 2),
    }


def bootstrap_diff_ci(
    recs_a: List[Dict[str, Any]],
    recs_b: List[Dict[str, Any]],
    n_resamples: int = 5000,
    boot_seed: int = 20260902,
) -> Dict[str, Any]:
    seeds_a, arr_a = paired_seed_scores(recs_a)
    seeds_b, arr_b = paired_seed_scores(recs_b)
    assert seeds_a == seeds_b, "Mismatched seeds in paired bootstrap diff"
    diffs = 100.0 * (arr_a - arr_b)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(seeds_a), size=(n_resamples, len(seeds_a)))
    boots = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return {
        "n_seeds": len(seeds_a),
        "mean_diff_pp": round(obs, 2),
        "ci95_lo_pp": round(lo, 2),
        "ci95_hi_pp": round(hi, 2),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def bootstrap_mean_across_opps(
    recs_list: List[List[Dict[str, Any]]],
    n_resamples: int = 5000,
    boot_seed: int = 20260903,
) -> Dict[str, Any]:
    seed_ref = None
    mat = []
    for recs in recs_list:
        seeds, arr = paired_seed_scores(recs)
        if seed_ref is None:
            seed_ref = seeds
        else:
            assert seeds == seed_ref
        mat.append(arr)
    mean_per_seed = np.mean(np.stack(mat, axis=0), axis=0)
    obs = 100.0 * float(np.mean(mean_per_seed))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(seed_ref), size=(n_resamples, len(seed_ref)))
    boots = 100.0 * mean_per_seed[idx].mean(axis=1)
    return {
        "n_seeds": len(seed_ref),
        "mean_pct": round(obs, 2),
        "ci95_lo_pct": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_hi_pct": round(float(np.percentile(boots, 97.5)), 2),
    }


def bootstrap_diff_across_opps(
    recs_list_a: List[List[Dict[str, Any]]],
    recs_list_b: List[List[Dict[str, Any]]],
    n_resamples: int = 5000,
    boot_seed: int = 20260904,
) -> Dict[str, Any]:
    assert len(recs_list_a) == len(recs_list_b)
    seed_ref = None
    diffs_mat = []
    for ra, rb in zip(recs_list_a, recs_list_b):
        sa, aa = paired_seed_scores(ra)
        sb, ab = paired_seed_scores(rb)
        assert sa == sb
        if seed_ref is None:
            seed_ref = sa
        else:
            assert sa == seed_ref
        diffs_mat.append(100.0 * (aa - ab))
    mean_diff_per_seed = np.mean(np.stack(diffs_mat, axis=0), axis=0)
    obs = float(np.mean(mean_diff_per_seed))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(seed_ref), size=(n_resamples, len(seed_ref)))
    boots = mean_diff_per_seed[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return {
        "n_seeds": len(seed_ref),
        "mean_diff_pp": round(obs, 2),
        "ci95_lo_pp": round(lo, 2),
        "ci95_hi_pp": round(hi, 2),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def invert_records(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    inv: List[Dict[str, Any]] = []
    for r in recs:
        out = "L" if r["outcome"] == "W" else ("W" if r["outcome"] == "L" else "D")
        inv.append({
            "seed": r["seed"],
            "seat": 1 - r["seat"],
            "score": 1.0 - float(r["score"]),
            "outcome": out,
            "terminal_round": r["terminal_round"],
        })
    return inv


def summarize_matchup(
    recs: List[Dict[str, Any]],
    n_resamples: int = 5000,
    boot_seed: int = 20260901,
) -> Dict[str, Any]:
    n = len(recs)
    w = sum(1 for r in recs if r["outcome"] == "W")
    d = sum(1 for r in recs if r["outcome"] == "D")
    l = sum(1 for r in recs if r["outcome"] == "L")
    dec_n = w + l
    dec_wr = round(100.0 * w / dec_n, 2) if dec_n > 0 else None
    score_pct = round(100.0 * (w + 0.5 * d) / max(n, 1), 2)
    ci = bootstrap_single_ci(recs, n_resamples=n_resamples, boot_seed=boot_seed)
    p0 = [r for r in recs if r["seat"] == 0]
    p1 = [r for r in recs if r["seat"] == 1]
    p0_pct = round(100.0 * sum(r["score"] for r in p0) / max(len(p0), 1), 2)
    p1_pct = round(100.0 * sum(r["score"] for r in p1) / max(len(p1), 1), 2)
    avg_r = round(float(np.mean([r["terminal_round"] for r in recs])), 2) if recs else 0.0
    return {
        "n": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "wdl": f"{w}-{d}-{l}",
        "decisive_wr_pct": dec_wr,
        "score_pct": score_pct,
        "ci95_lo_pct": ci["ci95_lo_pct"],
        "ci95_hi_pct": ci["ci95_hi_pct"],
        "p0_score_pct": p0_pct,
        "p1_score_pct": p1_pct,
        "avg_round": avg_r,
    }


def _u32_hash_gumbel_sample_vec(
    logits: torch.Tensor,
    mask: torch.Tensor,
    seeds_i64: torch.Tensor,
    step: int,
    head_id: int,
    temp_vec: torch.Tensor,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
) -> torch.Tensor:
    """
    Vectorized stateless counter-based Gumbel-max sampling supporting per-env temperatures `temp_vec (M,)`.
    Bit-identical to `_u32_hash_gumbel_sample` for every env `i` with `temp_vec[i]`.
    """
    l = logits.float().masked_fill(~mask, -1e9)
    greedy_act = l.argmax(dim=-1)
    if bool((temp_vec <= 0.0).all().item()):
        return greedy_act

    K = l.shape[-1]
    ckey = (l.device, K)
    idx = arange_cache.get(ckey)
    if idx is None:
        idx = torch.arange(K, dtype=torch.int64, device=l.device).unsqueeze(0)
        arange_cache[ckey] = idx

    s = (seeds_i64 & _M32).unsqueeze(1)
    x = (s ^ ((int(step) * 0x9E3779B1) & _M32) ^ ((int(head_id) * 0x85EBCA6B) & _M32)) & _M32
    x = ((x + ((idx * 0xC2B2AE35) & _M32)) ^ 0x27D4EB2F) & _M32
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & _M32
    x = ((x ^ (x >> 15)) * 0x846CA68B) & _M32
    x = (x ^ (x >> 16)) & _M32

    u = (x.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u.clamp_(1e-7, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    safe_t = torch.where(temp_vec > 0.0, temp_vec, torch.ones_like(temp_vec)).unsqueeze(1)
    stoch_act = ((l / safe_t) + g).argmax(dim=-1)
    return torch.where(temp_vec <= 0.0, greedy_act, stoch_act)


@torch.no_grad()
def _act_spatial_stateless_vec(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    obs_gpu: torch.Tensor,
    tmask_gpu: torch.Tensor,
    map_ids_gpu: torch.Tensor,
    k_table: torch.Tensor,
    h: torch.Tensor,
    bit_masks_64: torch.Tensor,
    seeds_i64: torch.Tensor,
    step: int,
    type_head: int,
    coarse_head: int,
    fine_head: int,
    type_temp_vec: torch.Tensor,
    spatial_temp_vec: torch.Tensor,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    B = obs_gpu.shape[0]
    device = obs_gpu.device
    t_logits, _, h_out, h_new = model.forward_trunk_step(obs_gpu, h)

    a_type = _u32_hash_gumbel_sample_vec(
        t_logits, tmask_gpu, seeds_i64, step, type_head, type_temp_vec, arange_cache
    )
    at_np = a_type.cpu().numpy()
    ac_np = np.zeros(B, dtype=np.int64)
    af_np = np.zeros(B, dtype=np.int64)

    local_idx_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    if local_idx_np.size > 0:
        slots_np = at_np[local_idx_np] - 1
        place_idx = torch.from_numpy(local_idx_np).to(device, non_blocking=True)
        slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
        mids = map_ids_gpu[place_idx]
        h_p = h_out[place_idx]
        seeds_p = seeds_i64[place_idx]
        sp_t_p = spatial_temp_vec[place_idx]

        c_bits_sel_np = np.empty((local_idx_np.size, SPATIAL_WORDS), dtype=np.int64)
        env.get_spatial_coarse_bits_into(player_idx, local_idx_np, slots_np, c_bits_sel_np)
        c_bits_sel = torch.from_numpy(c_bits_sel_np).to(device, non_blocking=True)
        c_mask = unpack_u64_bits_1200(c_bits_sel, bit_masks_64)

        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act = _u32_hash_gumbel_sample_vec(
            c_logits, c_mask, seeds_p, step, coarse_head, sp_t_p, arange_cache
        )
        c_act_np = c_act.cpu().numpy()

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, local_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)

        f_logits = model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        f_act = _u32_hash_gumbel_sample_vec(
            f_logits, f_mask, seeds_p, step, fine_head, sp_t_p, arange_cache
        )
        f_act_np = f_act.cpu().numpy()

        ac_np[local_idx_np] = c_act_np
        af_np[local_idx_np] = f_act_np

    return at_np, ac_np, af_np, h_new


@torch.no_grad()
def run_val_sweep_14dec_batch(
    m_p0: SpatialDFAGruPolicy,
    k_p0: torch.Tensor,
    t_p0_vec: torch.Tensor,
    sp_p0_vec: torch.Tensor,
    m_p1: SpatialDFAGruPolicy,
    k_p1: torch.Tensor,
    t_p1_vec: torch.Tensor,
    sp_p1_vec: torch.Tensor,
    seed_base: int,
    n_seeds: int,
    n_decs: int,
    env: btdb_env.VecOffsideEnv,
    ctx: Dict[str, Any],
) -> List[List[Dict[str, Any]]]:
    """
    Runs all `n_decs` decoders x `n_seeds` games in ONE vectorized `B = n_decs * n_seeds` batch!
    Returns list of length `n_decs`, each containing `n_seeds` P0 per-game records.
    """
    B = int(n_decs * n_seeds)
    device = ctx["device"]
    amp_dtype = ctx["amp_dtype"]
    s2r_mask = ctx["s2r_mask"]
    bit_masks_64 = ctx["bit_masks_64"]
    swap_cols = ctx["swap_cols"]
    arange_cache = ctx["arange_cache"]

    env.set_seed(int(seed_base) & 0xFFFFFFFFFFFFFFFF)
    obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((B, OBS_GLOBAL_DIM), dtype=np.uint16)
    tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((B,), dtype=np.int64)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

    h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
    h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
    o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
    base_seeds = torch.arange(seed_base, seed_base + n_seeds, dtype=torch.int64, device=device)
    seeds_i64 = base_seeds.repeat(n_decs)

    finished = np.zeros(B, dtype=bool)
    outcomes_p0 = np.zeros(B, dtype=np.int32)
    scores_p0 = np.zeros(B, dtype=np.float64)
    term_rounds = np.zeros(B, dtype=np.int32)

    max_steps = (ctx["max_ticks"] // ctx["frame_skip"]) + 16
    for step in range(max_steps):
        if finished.all():
            break

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
        torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

        o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask)
        o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask)
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, h0 = _act_spatial_stateless_vec(
            m_p0, env, 0, o0_act, tm0_g, mi_g, k_p0, h0,
            bit_masks_64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE,
            t_p0_vec, sp_p0_vec, arange_cache,
        )
        at1, ac1, af1, h1 = _act_spatial_stateless_vec(
            m_p1, env, 1, o1_act, tm1_g, mi_g, k_p1, h1,
            bit_masks_64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE,
            t_p1_vec, sp_p1_vec, arange_cache,
        )

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        d_new = (done > 0.5) & (~finished)
        if d_new.any():
            di = np.flatnonzero(d_new)
            w_arr = win[di]
            outcomes_p0[di] = w_arr
            scores_p0[di] = np.where(w_arr > 0, 1.0, np.where(w_arr < 0, 0.0, 0.5))
            term_rounds[di] = rnd[di]
            finished[di] = True

            dg = torch.from_numpy(d_new).to(device)
            h0[:, dg, :] = 0.0
            h1[:, dg, :] = 0.0

    assert finished.all(), "Some games did not finish within max_steps"

    out_per_dec: List[List[Dict[str, Any]]] = []
    for d_idx in range(n_decs):
        off = d_idx * n_seeds
        recs: List[Dict[str, Any]] = []
        for i in range(n_seeds):
            k = off + i
            recs.append({
                "seed": int(seed_base + i),
                "seat": 0,
                "score": float(scores_p0[k]),
                "outcome": "W" if outcomes_p0[k] > 0 else ("L" if outcomes_p0[k] < 0 else "D"),
                "terminal_round": int(term_rounds[k]),
            })
        out_per_dec.append(recs)
    return out_per_dec


@torch.no_grad()
def run_seat_batch_v4(
    m_p0: SpatialDFAGruPolicy,
    k_p0: torch.Tensor,
    t_p0: float,
    sp_p0: str,
    m_p1: SpatialDFAGruPolicy,
    k_p1: torch.Tensor,
    t_p1: float,
    sp_p1: str,
    seed_base: int,
    n_seeds: int,
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    s2r_mask: torch.Tensor,
    bit_masks_64: torch.Tensor,
    swap_cols: torch.Tensor,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
    record_actions: bool = False,
    env: Optional[btdb_env.VecOffsideEnv] = None,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Runs `n_seeds` parallel V4 spatial games with P0=`m_p0`, P1=`m_p1`.
    Returns P0's per-game records (plus optional `(n_seeds, 45)` action histograms for P0 and P1).
    """
    B = int(n_seeds)
    sp_t0 = spatial_temp_of(sp_p0)
    sp_t1 = spatial_temp_of(sp_p1)

    if env is None:
        env = btdb_env.VecOffsideEnv(
            data_dir, B, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
            int(seed_base) & 0xFFFFFFFFFFFFFFFF,
        )
    else:
        env.set_seed(int(seed_base) & 0xFFFFFFFFFFFFFFFF)

    obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((B, OBS_GLOBAL_DIM), dtype=np.uint16)
    tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((B,), dtype=np.int64)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

    h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
    h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
    o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)

    finished = np.zeros(B, dtype=bool)
    outcomes_p0 = np.zeros(B, dtype=np.int32)
    scores_p0 = np.zeros(B, dtype=np.float64)
    term_rounds = np.zeros(B, dtype=np.int32)

    p0_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32) if record_actions else None
    p1_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32) if record_actions else None

    max_steps = (max_ticks // frame_skip) + 16
    for step in range(max_steps):
        if finished.all():
            break

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_full[:, :OBS_GLOBAL_DIM].copy_(o1_g28)
        torch.index_select(o0_raw, 1, swap_cols, out=o1_full[:, OBS_GLOBAL_DIM:])

        o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask)
        o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask)
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, h0 = _act_spatial_stateless(
            m_p0, env, 0, o0_act, tm0_g, mi_g, k_p0, h0,
            bit_masks_64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE,
            t_p0, sp_t0, arange_cache,
        )
        at1, ac1, af1, h1 = _act_spatial_stateless(
            m_p1, env, 1, o1_act, tm1_g, mi_g, k_p1, h1,
            bit_masks_64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE,
            t_p1, sp_t1, arange_cache,
        )

        if record_actions:
            active_idx = np.flatnonzero(~finished)
            if active_idx.size > 0:
                p0_acts[active_idx, at0[active_idx]] += 1
                p1_acts[active_idx, at1[active_idx]] += 1

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        d_new = (done > 0.5) & (~finished)
        if d_new.any():
            di = np.flatnonzero(d_new)
            w_arr = win[di]
            outcomes_p0[di] = w_arr
            scores_p0[di] = np.where(w_arr > 0, 1.0, np.where(w_arr < 0, 0.0, 0.5))
            term_rounds[di] = rnd[di]
            finished[di] = True

            dg = torch.from_numpy(d_new).to(device)
            h0[:, dg, :] = 0.0
            h1[:, dg, :] = 0.0

    assert finished.all(), "Some games did not finish within max_steps"

    recs_p0: List[Dict[str, Any]] = []
    for i in range(B):
        recs_p0.append({
            "seed": int(seed_base + i),
            "seat": 0,
            "score": float(scores_p0[i]),
            "outcome": "W" if outcomes_p0[i] > 0 else ("L" if outcomes_p0[i] < 0 else "D"),
            "terminal_round": int(term_rounds[i]),
        })
    return recs_p0, p0_acts, p1_acts


def run_mirrored_match(
    m_a: SpatialDFAGruPolicy,
    k_a: torch.Tensor,
    t_a: float,
    sp_a: str,
    m_b: SpatialDFAGruPolicy,
    k_b: torch.Tensor,
    t_b: float,
    sp_b: str,
    seed_base: int,
    n_seeds: int,
    ctx: Dict[str, Any],
    record_actions: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Runs `n_seeds` x 2 seats = `2 * n_seeds` mirrored games between A and B.
    Returns A's per-game records (seat=0 when A is P0, seat=1 when A is P1) and optional action telemetry.
    """
    recs_s0, a_acts_s0, b_acts_s0 = run_seat_batch_v4(
        m_a, k_a, t_a, sp_a, m_b, k_b, t_b, sp_b,
        seed_base, n_seeds,
        ctx["data_dir"], ctx["map_path"], ctx["frame_skip"], ctx["max_ticks"],
        ctx["device"], ctx["amp_dtype"], ctx["s2r_mask"], ctx["bit_masks_64"],
        ctx["swap_cols"], ctx["arange_cache"], record_actions=record_actions,
        env=ctx.get("rr_env"),
    )
    recs_b_as_p0, b_acts_s1, a_acts_s1 = run_seat_batch_v4(
        m_b, k_b, t_b, sp_b, m_a, k_a, t_a, sp_a,
        seed_base, n_seeds,
        ctx["data_dir"], ctx["map_path"], ctx["frame_skip"], ctx["max_ticks"],
        ctx["device"], ctx["amp_dtype"], ctx["s2r_mask"], ctx["bit_masks_64"],
        ctx["swap_cols"], ctx["arange_cache"], record_actions=record_actions,
        env=ctx.get("rr_env"),
    )
    recs_s1 = invert_records(recs_b_as_p0)
    recs_all = recs_s0 + recs_s1

    telemetry = None
    if record_actions:
        assert a_acts_s0 is not None and a_acts_s1 is not None
        a_acts = np.concatenate([a_acts_s0, a_acts_s1], axis=0)
        b_acts = np.concatenate([b_acts_s0, b_acts_s1], axis=0)
        win_rounds = [r["terminal_round"] for r in recs_all if r["outcome"] == "W"]
        loss_rounds = [r["terminal_round"] for r in recs_all if r["outcome"] == "L"]
        all_rounds = [r["terminal_round"] for r in recs_all]
        win_mask = np.array([r["outcome"] == "W" for r in recs_all], dtype=bool)
        a_win_sum = a_acts[win_mask].sum(axis=0) if win_mask.any() else np.zeros(SPATIAL_NUM_TYPES, dtype=np.int64)
        n_wins = int(win_mask.sum())
        per_win = {
            V4_ACTION_NAMES[i]: round(float(a_win_sum[i]) / max(n_wins, 1), 2)
            for i in range(1, SPATIAL_NUM_TYPES)
            if a_win_sum[i] > 0
        }
        top_sends = sorted(
            [(k, v) for k, v in per_win.items() if k.startswith("Send")],
            key=lambda kv: -kv[1],
        )[:10]
        r18_plus_wins = sum(1 for r in win_rounds if r >= 18)
        telemetry = {
            "avg_round_all": round(float(np.mean(all_rounds)), 2) if all_rounds else 0.0,
            "avg_round_wins": round(float(np.mean(win_rounds)), 2) if win_rounds else 0.0,
            "median_round_wins": round(float(np.median(win_rounds)), 1) if win_rounds else 0.0,
            "avg_round_losses": round(float(np.mean(loss_rounds)), 2) if loss_rounds else 0.0,
            "win_r18_plus_pct": round(100.0 * r18_plus_wins / max(len(win_rounds), 1), 1) if win_rounds else 0.0,
            "win_round_hist": {str(k): int(v) for k, v in sorted(Counter(win_rounds).items())},
            "loss_round_hist": {str(k): int(v) for k, v in sorted(Counter(loss_rounds).items())},
            "per_win_actions": per_win,
            "top_sends_per_win": top_sends,
        }
    return recs_all, telemetry


def load_models_ctx(
    ckpt_list: List[Tuple[str, str]],
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
) -> Tuple[Dict[str, Tuple[SpatialDFAGruPolicy, torch.Tensor]], Dict[str, Any], Dict[str, Dict[str, str]]]:
    sim_hash_val = str(btdb_env.sim_hash(data_dir, [map_path]))
    assert sim_hash_val == EXPECTED_SIM_HASH, f"sim_hash mismatch: {sim_hash_val} != {EXPECTED_SIM_HASH}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols = _make_v4_swap_cols(device)

    probe_env = btdb_env.VecOffsideEnv(
        data_dir, 1, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, 1
    )
    sp_tab = torch.from_numpy(probe_env.map_spatial_table()).to(device, dtype=amp_dtype)
    del probe_env

    loaded: Dict[str, Tuple[SpatialDFAGruPolicy, torch.Tensor]] = {}
    prov: Dict[str, Dict[str, str]] = {}
    for lb, rel in ckpt_list:
        pth = REPO_ROOT / rel
        assert pth.exists(), f"Missing checkpoint: {pth}"
        prov[lb] = {"path": rel, "sha256": sha256_file(pth)}
        m, ck = load_spatial_model(str(pth), device, expected_sim_hash=sim_hash_val)
        assert bool(ck.get("sim2real", False)) is True, f"{lb} does not have sim2real=True"
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        kt = m.encode_coarse_table(sp_tab)
        loaded[lb] = (m, kt)

    ctx = {
        "data_dir": data_dir,
        "map_path": map_path,
        "frame_skip": frame_skip,
        "max_ticks": max_ticks,
        "device": device,
        "amp_dtype": amp_dtype,
        "s2r_mask": s2r_mask,
        "bit_masks_64": bit_masks_64,
        "swap_cols": swap_cols,
        "arange_cache": {},
        "sim_hash": sim_hash_val,
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
    }
    return loaded, ctx, prov


def run_calibration(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ckpt_list = list(CHECKPOINTS) + [("W_baked", args.baked_w)]
    loaded, ctx, prov = load_models_ctx(
        ckpt_list, args.data_dir, args.map_path, args.frame_skip, args.max_ticks
    )
    names = [n for n, _ in CHECKPOINTS]
    print(f"[Step0] Verified sim_hash={ctx['sim_hash']} ({ctx['sim_physics_version']})", flush=True)

    # ------------------------------------------------------------------
    # Step 0.1A: Validation Sweep (94001..94100, 100 seeds x 2 seats = 200 games/cell)
    # Batched across all 14 decoders simultaneously (B = 14 * val_n_seeds = 1400)!
    # ------------------------------------------------------------------
    print("\n=== Step 0.1A: Validation Decoding Sweep (seeds 94001..94100, 200 games/cell, 14-dec batched) ===", flush=True)
    val_summary: Dict[str, Dict[str, Any]] = {}
    selected_tstar: Dict[str, Dict[str, Any]] = {}
    v5_trigger_val: Dict[str, Any] = {}

    dec_grid: List[Tuple[float, str, str]] = [
        (float(t), sp, dec_key(t, sp)) for t in VAL_TEMPS for sp in VAL_SPATIAL
    ]
    n_decs = len(dec_grid)
    val_B = n_decs * args.val_n_seeds
    val_env = btdb_env.VecOffsideEnv(
        args.data_dir, val_B, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False,
        int(args.val_seed_base) & 0xFFFFFFFFFFFFFFFF,
    )
    device = ctx["device"]
    t_sweep_vec = torch.tensor(
        [t for t, _, _ in dec_grid for _ in range(args.val_n_seeds)], dtype=torch.float32, device=device
    )
    sp_sweep_vec = torch.tensor(
        [spatial_temp_of(sp) for _, sp, _ in dec_grid for _ in range(args.val_n_seeds)], dtype=torch.float32, device=device
    )

    for m_name in names:
        m_mod, m_kt = loaded[m_name]
        opps = [o for o in names if o != m_name]
        val_summary[m_name] = {}
        recs_by_dec: Dict[str, Dict[str, List[Dict[str, Any]]]] = {dk: {} for _, _, dk in dec_grid}

        for o_name in opps:
            o_mod, o_kt = loaded[o_name]
            ot, osp = VAL_OPP_REF[o_name]
            t_opp_vec = torch.full((val_B,), float(ot), dtype=torch.float32, device=device)
            sp_opp_vec = torch.full((val_B,), spatial_temp_of(osp), dtype=torch.float32, device=device)

            s0_per_dec = run_val_sweep_14dec_batch(
                m_mod, m_kt, t_sweep_vec, sp_sweep_vec,
                o_mod, o_kt, t_opp_vec, sp_opp_vec,
                args.val_seed_base, args.val_n_seeds, n_decs, val_env, ctx,
            )
            b_as_p0_per_dec = run_val_sweep_14dec_batch(
                o_mod, o_kt, t_opp_vec, sp_opp_vec,
                m_mod, m_kt, t_sweep_vec, sp_sweep_vec,
                args.val_seed_base, args.val_n_seeds, n_decs, val_env, ctx,
            )
            for d_idx, (_, _, dk) in enumerate(dec_grid):
                recs_by_dec[dk][o_name] = s0_per_dec[d_idx] + invert_records(b_as_p0_per_dec[d_idx])

        for t, sp, dk in dec_grid:
            opp_stats = {
                o_name: summarize_matchup(recs_by_dec[dk][o_name], n_resamples=args.bootstrap_resamples)
                for o_name in opps
            }
            mean_ci = bootstrap_mean_across_opps(
                [recs_by_dec[dk][o] for o in opps], n_resamples=args.bootstrap_resamples
            )
            worst_opp = min(opps, key=lambda o: opp_stats[o]["score_pct"])
            worst_score = opp_stats[worst_opp]["score_pct"]
            val_summary[m_name][dk] = {
                "type_temp": float(t),
                "spatial": sp,
                "per_opp": opp_stats,
                "mean_score_pct": mean_ci["mean_pct"],
                "mean_ci95_lo_pct": mean_ci["ci95_lo_pct"],
                "mean_ci95_hi_pct": mean_ci["ci95_hi_pct"],
                "worst_opp": worst_opp,
                "worst_score_pct": worst_score,
            }
            print(
                f"[Val] {m_name:12s} {dk:12s} | worst={worst_score:6.2f}% ({worst_opp:11s}) | "
                f"mean={mean_ci['mean_pct']:6.2f}% [{mean_ci['ci95_lo_pct']:5.1f},{mean_ci['ci95_hi_pct']:5.1f}]",
                flush=True,
            )

        # Select single (T*, spatial*) maximizing worst-opponent score, tie-break by mean score
        best_dk = max(
            val_summary[m_name].keys(),
            key=lambda k: (val_summary[m_name][k]["worst_score_pct"], val_summary[m_name][k]["mean_score_pct"]),
        )
        best_info = val_summary[m_name][best_dk]
        selected_tstar[m_name] = {
            "dec_key": best_dk,
            "type_temp": best_info["type_temp"],
            "spatial": best_info["spatial"],
            "val_worst_opp": best_info["worst_opp"],
            "val_worst_score_pct": best_info["worst_score_pct"],
            "val_mean_score_pct": best_info["mean_score_pct"],
        }
        print(
            f"[Val-SELECT] {m_name:12s} -> {best_dk} "
            f"(worst={best_info['worst_score_pct']:.2f}% vs {best_info['worst_opp']}, "
            f"mean={best_info['mean_score_pct']:.2f}%)",
            flush=True,
        )

        # Step 3 V5 Trigger check on validation sweep for PPO baselines (filtered to PPO_NAMES opponents!)
        if m_name in PPO_NAMES:
            base_dk = dec_key(1.0, "stochastic")
            ppo_opps = [o for o in opps if o in PPO_NAMES] or opps
            best_mean_gain = None
            best_opp_gain = None
            for t in VAL_TEMPS:
                if t >= 1.0:
                    continue
                dk = dec_key(t, "greedy")
                mdiff = bootstrap_diff_across_opps(
                    [recs_by_dec[dk][o] for o in ppo_opps],
                    [recs_by_dec[base_dk][o] for o in ppo_opps],
                    n_resamples=args.bootstrap_resamples,
                )
                cand_m = {"dec_key": dk, **mdiff}
                if best_mean_gain is None or cand_m["mean_diff_pp"] > best_mean_gain["mean_diff_pp"]:
                    best_mean_gain = cand_m
                for o in ppo_opps:
                    odiff = bootstrap_diff_ci(
                        recs_by_dec[dk][o], recs_by_dec[base_dk][o],
                        n_resamples=args.bootstrap_resamples,
                    )
                    cand_o = {"dec_key": dk, "opponent": o, **odiff}
                    if best_opp_gain is None or cand_o["mean_diff_pp"] > best_opp_gain["mean_diff_pp"]:
                        best_opp_gain = cand_o
            v5_trigger_val[m_name] = {
                "best_mean_gain_t_lt1_greedy_vs_t1_stoch": best_mean_gain,
                "best_single_opp_gain_t_lt1_greedy_vs_t1_stoch": best_opp_gain,
                "mean_triggered_ge_15pp": bool(best_mean_gain["mean_diff_pp"] >= 15.0),
                "any_opp_triggered_ge_15pp": bool(best_opp_gain["mean_diff_pp"] >= 15.0),
            }

    del val_env
    ctx["rr_env"] = btdb_env.VecOffsideEnv(
        args.data_dir, args.rr_n_seeds, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False,
        int(args.rr_seed_base) & 0xFFFFFFFFFFFFFFFF,
    )

    # ------------------------------------------------------------------
    # Step 0.1B: Locked Round-Robin Confirmation (95001..95200, 400 games/pair, 3 regimes)
    # ------------------------------------------------------------------
    print("\n=== Step 0.1B: Locked Round-Robin Confirmation (seeds 95001..95200, 400 games/pair) ===", flush=True)
    regimes: Dict[str, Dict[str, Tuple[float, str]]] = {
        "regime1_t1.0_stoch": {n: (1.0, "stochastic") for n in names},
        "regime2_t0.5_greedy": {n: (0.5, "greedy") for n in names},
        "regime3_tstar": {
            n: (selected_tstar[n]["type_temp"], selected_tstar[n]["spatial"]) for n in names
        },
    }
    rr_results: Dict[str, Any] = {}
    rr_recs_store: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {}

    for reg_name, dec_map in regimes.items():
        print(f"\n--- Round-Robin: {reg_name} ---", flush=True)
        pair_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {n: {} for n in names}
        matrix: Dict[str, Dict[str, Any]] = {n: {} for n in names}

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                ma, ka = loaded[na]
                mb, kb = loaded[nb]
                ta, spa = dec_map[na]
                tb, spb = dec_map[nb]
                recs_ab, _ = run_mirrored_match(
                    ma, ka, ta, spa, mb, kb, tb, spb,
                    args.rr_seed_base, args.rr_n_seeds, ctx,
                )
                recs_ba = invert_records(recs_ab)
                pair_recs[na][nb] = recs_ab
                pair_recs[nb][na] = recs_ba
                s_ab = summarize_matchup(recs_ab, n_resamples=args.bootstrap_resamples)
                s_ba = summarize_matchup(recs_ba, n_resamples=args.bootstrap_resamples)
                matrix[na][nb] = s_ab
                matrix[nb][na] = s_ba
                print(
                    f"[RR {reg_name}] {na:11s} vs {nb:11s} | "
                    f"{s_ab['wdl']:10s} decWR={s_ab['decisive_wr_pct']}% "
                    f"score={s_ab['score_pct']:6.2f}% [{s_ab['ci95_lo_pct']:5.1f},{s_ab['ci95_hi_pct']:5.1f}]",
                    flush=True,
                )

        row_stats: Dict[str, Any] = {}
        for n in names:
            opps = [o for o in names if o != n]
            m_ci = bootstrap_mean_across_opps(
                [pair_recs[n][o] for o in opps], n_resamples=args.bootstrap_resamples
            )
            w_opp = min(opps, key=lambda o: matrix[n][o]["score_pct"])
            row_stats[n] = {
                "decoder": dec_key(*dec_map[n]),
                "row_mean_pct": m_ci["mean_pct"],
                "row_mean_ci95_lo_pct": m_ci["ci95_lo_pct"],
                "row_mean_ci95_hi_pct": m_ci["ci95_hi_pct"],
                "worst_opp": w_opp,
                "worst_score_pct": matrix[n][w_opp]["score_pct"],
                "worst_ci95_lo_pct": matrix[n][w_opp]["ci95_lo_pct"],
                "worst_ci95_hi_pct": matrix[n][w_opp]["ci95_hi_pct"],
            }

        rr_results[reg_name] = {
            "decoders": {n: dec_key(*dec_map[n]) for n in names},
            "matrix": matrix,
            "row_stats": row_stats,
        }
        rr_recs_store[reg_name] = pair_recs

    # Paired regime comparisons (Regime 2 vs 1, Regime 3 vs 1) on RR seeds
    rr_regime_diffs: Dict[str, Dict[str, Any]] = {}
    for comp_reg in ("regime2_t0.5_greedy", "regime3_tstar"):
        rr_regime_diffs[comp_reg] = {}
        for n in names:
            opps = [o for o in names if o != n]
            rr_regime_diffs[comp_reg][n] = bootstrap_diff_across_opps(
                [rr_recs_store[comp_reg][n][o] for o in opps],
                [rr_recs_store["regime1_t1.0_stoch"][n][o] for o in opps],
                n_resamples=args.bootstrap_resamples,
            )

    # ------------------------------------------------------------------
    # Step 0.2: Baked W Verification (95001..95200, 400 games each)
    # ------------------------------------------------------------------
    print("\n=== Step 0.2: Baked W @ 1.0/stoch vs Unbaked W @ 0.5/greedy (seeds 95001..95200) ===", flush=True)
    m_wb, k_wb = loaded["W_baked"]
    m_wu, k_wu = loaded["W"]

    step02_results: Dict[str, Any] = {}
    for opp_reg_label, opp_dec_fn in [
        ("opp_t1.0_stoch", lambda o: (1.0, "stochastic")),
        ("opp_tstar", lambda o: (selected_tstar[o]["type_temp"], selected_tstar[o]["spatial"])),
    ]:
        step02_results[opp_reg_label] = {"per_opp": {}}
        baked_recs_list = []
        unbaked_recs_list = []
        max_abs_diff = 0.0

        for o_name in STEP02_OPPS:
            o_mod, o_kt = loaded[o_name]
            ot, osp = opp_dec_fn(o_name)
            recs_baked, _ = run_mirrored_match(
                m_wb, k_wb, 1.0, "stochastic", o_mod, o_kt, ot, osp,
                args.rr_seed_base, args.rr_n_seeds, ctx,
            )
            recs_unbaked, _ = run_mirrored_match(
                m_wu, k_wu, 0.5, "greedy", o_mod, o_kt, ot, osp,
                args.rr_seed_base, args.rr_n_seeds, ctx,
            )
            baked_recs_list.append(recs_baked)
            unbaked_recs_list.append(recs_unbaked)

            s_b = summarize_matchup(recs_baked, n_resamples=args.bootstrap_resamples)
            s_u = summarize_matchup(recs_unbaked, n_resamples=args.bootstrap_resamples)
            diff = bootstrap_diff_ci(recs_baked, recs_unbaked, n_resamples=args.bootstrap_resamples)
            max_abs_diff = max(max_abs_diff, abs(diff["mean_diff_pp"]))
            step02_results[opp_reg_label]["per_opp"][o_name] = {
                "opp_decoder": dec_key(ot, osp),
                "baked_t1.0_stoch": s_b,
                "unbaked_t0.5_greedy": s_u,
                "baked_minus_unbaked": diff,
                "within_4pp": bool(abs(diff["mean_diff_pp"]) <= 4.0),
            }
            print(
                f"[BakeVerify {opp_reg_label}] vs {o_name:11s} ({dec_key(ot, osp):11s}) | "
                f"baked={s_b['score_pct']:6.2f}% ({s_b['wdl']}) vs unbaked={s_u['score_pct']:6.2f}% ({s_u['wdl']}) | "
                f"diff={diff['mean_diff_pp']:+.2f} pp [{diff['ci95_lo_pp']:+.1f},{diff['ci95_hi_pp']:+.1f}]",
                flush=True,
            )

        mean_b = bootstrap_mean_across_opps(baked_recs_list, n_resamples=args.bootstrap_resamples)
        mean_u = bootstrap_mean_across_opps(unbaked_recs_list, n_resamples=args.bootstrap_resamples)
        mean_diff = bootstrap_diff_across_opps(
            baked_recs_list, unbaked_recs_list, n_resamples=args.bootstrap_resamples
        )
        step02_results[opp_reg_label]["mean_baked"] = mean_b
        step02_results[opp_reg_label]["mean_unbaked"] = mean_u
        step02_results[opp_reg_label]["mean_diff"] = mean_diff
        step02_results[opp_reg_label]["max_abs_diff_pp"] = round(max_abs_diff, 2)
        step02_results[opp_reg_label]["all_within_4pp"] = bool(max_abs_diff <= 4.0)

    elapsed_s = round(time.perf_counter() - t0, 1)
    cal_report = {
        "provenance": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": git_short_rev(),
            "sim_physics_version": ctx["sim_physics_version"],
            "sim_hash": ctx["sim_hash"],
            "map_path": args.map_path,
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "val_seeds": f"{args.val_seed_base}..{args.val_seed_base + args.val_n_seeds - 1}",
            "val_n_seeds": int(args.val_n_seeds),
            "val_opp_reference": {k: dec_key(*v) for k, v in VAL_OPP_REF.items()},
            "rr_seeds": f"{args.rr_seed_base}..{args.rr_seed_base + args.rr_n_seeds - 1}",
            "rr_n_seeds": int(args.rr_n_seeds),
            "checkpoints": prov,
            "calibration_elapsed_s": elapsed_s,
        },
        "step01_validation_sweep": val_summary,
        "step01_selected_tstar": selected_tstar,
        "step01_v5_trigger_val": v5_trigger_val,
        "step01_round_robin": rr_results,
        "step01_rr_regime_diffs": rr_regime_diffs,
        "step02_baked_w_verification": step02_results,
    }
    return cal_report


def run_exploiter_eval(args: argparse.Namespace, cal_report: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    exp_ckpts = [
        ("W_baked", args.baked_w),
        ("exp_w_from_bakedw", args.exp_from_bakedw),
        ("exp_w_from_expmacro", args.exp_from_expmacro),
    ]
    loaded, ctx, prov = load_models_ctx(
        exp_ckpts, args.data_dir, args.map_path, args.frame_skip, args.max_ticks
    )
    cal_report["provenance"]["checkpoints"].update(prov)

    m_wb, k_wb = loaded["W_baked"]
    exp_eval: Dict[str, Any] = {}

    for exp_name in ("exp_w_from_bakedw", "exp_w_from_expmacro"):
        m_e, k_e = loaded[exp_name]
        exp_eval[exp_name] = {}
        for dec_label, t_e, sp_e in [
            ("t1.0_stoch", 1.0, "stochastic"),
            ("t0.5_greedy", 0.5, "greedy"),
        ]:
            # Target frozen baked W always plays native 1.0/stoch (and we also record exp at dec_label)
            recs, telem = run_mirrored_match(
                m_e, k_e, t_e, sp_e, m_wb, k_wb, 1.0, "stochastic",
                args.rr_seed_base, args.rr_n_seeds, ctx, record_actions=True,
            )
            summ = summarize_matchup(recs, n_resamples=args.bootstrap_resamples)
            exp_eval[exp_name][dec_label] = {
                "exploiter_decoder": dec_key(t_e, sp_e),
                "target_decoder": "t1.0/stoch",
                "summary": summ,
                "telemetry": telem,
            }
            print(
                f"[Step0.3 Eval] {exp_name:20s} ({dec_key(t_e, sp_e):11s}) vs W_baked (t1.0/stoch) | "
                f"{summ['wdl']:10s} decWR={summ['decisive_wr_pct']}% "
                f"score={summ['score_pct']:6.2f}% [{summ['ci95_lo_pct']:5.1f},{summ['ci95_hi_pct']:5.1f}] "
                f"avgWinR={telem['avg_round_wins']} medWinR={telem['median_round_wins']}",
                flush=True,
            )

    cal_report["step03_exploiter_eval"] = exp_eval
    cal_report["provenance"]["exploiter_eval_elapsed_s"] = round(time.perf_counter() - t0, 1)

    # ------------------------------------------------------------------
    # Compute explicit PASS / FAIL verdicts on all 3 Step 0 gates
    # ------------------------------------------------------------------
    s02_stoch = cal_report["step02_baked_w_verification"]["opp_t1.0_stoch"]
    s02_tstar = cal_report["step02_baked_w_verification"]["opp_tstar"]

    repro_stoch_ok = bool(s02_stoch["all_within_4pp"])
    repro_tstar_ok = bool(s02_tstar["all_within_4pp"])
    repro_ok = repro_stoch_ok and repro_tstar_ok

    baked_vs_macro_sym = s02_stoch["per_opp"]["v4_macro_v1"]["baked_t1.0_stoch"]["score_pct"]
    sym_macro_ge_40 = bool(baked_vs_macro_sym >= 40.0)

    exp1_wr = exp_eval["exp_w_from_bakedw"]["t1.0_stoch"]["summary"]["score_pct"]
    exp2_wr = exp_eval["exp_w_from_expmacro"]["t1.0_stoch"]["summary"]["score_pct"]
    exp1_r18 = exp_eval["exp_w_from_bakedw"]["t1.0_stoch"]["telemetry"]["win_r18_plus_pct"]
    exp2_r18 = exp_eval["exp_w_from_expmacro"]["t1.0_stoch"]["telemetry"]["win_r18_plus_pct"]
    exp1_med_r = exp_eval["exp_w_from_bakedw"]["t1.0_stoch"]["telemetry"]["median_round_wins"]
    exp2_med_r = exp_eval["exp_w_from_expmacro"]["t1.0_stoch"]["telemetry"]["median_round_wins"]
    max_exp_wr = max(exp1_wr, exp2_wr)
    exp_le_90 = bool(max_exp_wr <= 90.0)

    gate1_pass = repro_ok and sym_macro_ge_40 and exp_le_90

    baked_mean_vs_tstar = s02_tstar["mean_baked"]["mean_pct"]
    exp_lt_80 = bool(max_exp_wr < 80.0)
    wins_shift_r18 = bool(exp1_med_r >= 18.0 and exp2_med_r >= 18.0)
    if baked_mean_vs_tstar >= 45.0 and (exp_lt_80 or wins_shift_r18):
        gate2_verdict = "PASS"
    elif baked_mean_vs_tstar >= 35.0 and (exp_lt_80 or wins_shift_r18):
        gate2_verdict = "CAUTIOUS_PASS"
    else:
        gate2_verdict = "FAIL"

    v5_val = cal_report["step01_v5_trigger_val"]
    any_ppo_mean_15 = any(v5_val[n]["mean_triggered_ge_15pp"] for n in PPO_NAMES)
    any_ppo_opp_15 = any(v5_val[n]["any_opp_triggered_ge_15pp"] for n in PPO_NAMES)
    v5_triggered = any_ppo_mean_15 or any_ppo_opp_15

    cal_report["step0_gate_verdicts"] = {
        "gate1_pfsp_sparring_baked_w": {
            "verdict": "PASS" if gate1_pass else "FAIL",
            "reproduces_t05_greedy_within_4pp_opp_t10": repro_stoch_ok,
            "reproduces_t05_greedy_within_4pp_opp_tstar": repro_tstar_ok,
            "max_abs_diff_opp_t10_pp": s02_stoch["max_abs_diff_pp"],
            "max_abs_diff_opp_tstar_pp": s02_tstar["max_abs_diff_pp"],
            "baked_w_vs_v4_macro_v1_sym_pct": baked_vs_macro_sym,
            "sym_macro_ge_40pct": sym_macro_ge_40,
            "max_fresh_exploiter_score_pct": max_exp_wr,
            "fresh_exploiters_le_90pct": exp_le_90,
        },
        "gate2_step2a_warmstart_baked_w": {
            "verdict": gate2_verdict,
            "baked_w_mean_vs_3opps_at_tstar_pct": baked_mean_vs_tstar,
            "max_fresh_exploiter_score_pct": max_exp_wr,
            "fresh_exploiters_lt_80pct": exp_lt_80,
            "exp_from_bakedw_med_win_round": exp1_med_r,
            "exp_from_expmacro_med_win_round": exp2_med_r,
            "exp_from_bakedw_r18_plus_win_pct": exp1_r18,
            "exp_from_expmacro_r18_plus_win_pct": exp2_r18,
            "wins_shift_to_r18_plus": wins_shift_r18,
        },
        "gate3_step3_v5_trigger": {
            "triggered": v5_triggered,
            "verdict": "TRIGGERED" if v5_triggered else "NOT_TRIGGERED",
            "any_ppo_mean_ge_15pp": any_ppo_mean_15,
            "any_ppo_single_opp_ge_15pp": any_ppo_opp_15,
        },
    }
    return cal_report


def _fmt_dec_wr(v: Optional[float]) -> str:
    return f"{v:.2f}%" if v is not None else "-"


def format_scorecard_md(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    names = [n for n, _ in CHECKPOINTS]
    lines: List[str] = [
        "# Step 0: Mandatory Pre-Training Calibration Scorecard",
        "",
        "## Provenance",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **SIM_PHYSICS_VERSION:** `{prov['sim_physics_version']}`",
        f"- **sim_hash:** `{prov['sim_hash']}`",
        f"- **Map:** `{prov['map_path']}` (R1 Offside, `frame_skip={prov['frame_skip']}`, `max_ticks={prov['max_ticks']}`, `sim2real=True`)",
        f"- **Validation Sweep Seeds:** `{prov['val_seeds']}` ({prov['val_n_seeds']} seeds × 2 seats = {prov['val_n_seeds']*2} mirrored games/cell)",
        f"- **Validation Opponent Reference Decoders:** `{prov['val_opp_reference']}`",
        f"- **Locked Confirmation / Baked Verification / Exploiter Eval Seeds:** `{prov['rr_seeds']}` ({prov['rr_n_seeds']} seeds × 2 seats = {prov['rr_n_seeds']*2} mirrored games/pair)",
        "- **RNG:** Stateless vectorized counter-based Gumbel-max keyed by `(seed, decision_step, action_head, class_idx)` with seat-symmetric P0/P1 head IDs.",
        "",
        "### Checkpoint SHA-256 Digests",
        "| Label | Path | SHA-256 |",
        "| :--- | :--- | :--- |",
    ]
    for lb, info in prov["checkpoints"].items():
        lines.append(f"| `{lb}` | `{info['path']}` | `{info['sha256']}` |")

    if "step0_gate_verdicts" in report:
        gv = report["step0_gate_verdicts"]
        g1 = gv["gate1_pfsp_sparring_baked_w"]
        g2 = gv["gate2_step2a_warmstart_baked_w"]
        g3 = gv["gate3_step3_v5_trigger"]
        lines += [
            "",
            "## Step 0 Gate Verdicts",
            "",
            f"1. **PFSP Sparring Gate for Baked `W`:** **{g1['verdict']}**",
            f"   - Reproduces `t0.5/greedy` within `<= 4 pp` (opp @ `1.0/stoch`): `{g1['reproduces_t05_greedy_within_4pp_opp_t10']}` (max `|diff| = {g1['max_abs_diff_opp_t10_pp']:.2f} pp`)",
            f"   - Reproduces `t0.5/greedy` within `<= 4 pp` (opp @ `T*`): `{g1['reproduces_t05_greedy_within_4pp_opp_tstar']}` (max `|diff| = {g1['max_abs_diff_opp_tstar_pp']:.2f} pp`)",
            f"   - Symmetric vs `v4_macro_v1` `>= 40%`: `{g1['sym_macro_ge_40pct']}` (`{g1['baked_w_vs_v4_macro_v1_sym_pct']:.2f}%`)",
            f"   - Fresh exploiters `<= 90%`: `{g1['fresh_exploiters_le_90pct']}` (max `{g1['max_fresh_exploiter_score_pct']:.2f}%`)",
            f"2. **Step 2a Warm-Start Gate for Baked `W`:** **{g2['verdict']}**",
            f"   - Mean vs `{{v4_macro_v1, exp_macro, exp_g3}}` at their own `T*`: `{g2['baked_w_mean_vs_3opps_at_tstar_pct']:.2f}%` (threshold: `>= 45%` pass, `35–45%` cautious)",
            f"   - Fresh exploiters `< 80%`: `{g2['fresh_exploiters_lt_80pct']}` (max `{g2['max_fresh_exploiter_score_pct']:.2f}%`)",
            f"   - Wins shift to `R18+`: `{g2['wins_shift_to_r18_plus']}` (med win round: `from_bakedw=R{g2['exp_from_bakedw_med_win_round']:.1f}` [{g2['exp_from_bakedw_r18_plus_win_pct']:.1f}% R18+], `from_expmacro=R{g2['exp_from_expmacro_med_win_round']:.1f}` [{g2['exp_from_expmacro_r18_plus_win_pct']:.1f}% R18+])",
            f"3. **Step 3 V5 Trigger Check (`>= 15 pp` PPO gain from `T < 1 + greedy spatial`):** **{g3['verdict']}**",
            f"   - Any PPO baseline mean gain `>= 15 pp`: `{g3['any_ppo_mean_ge_15pp']}`",
            f"   - Any PPO baseline single-matchup gain `>= 15 pp`: `{g3['any_ppo_single_opp_ge_15pp']}`",
        ]

    # Step 0.1 Validation Selection & V5 Trigger
    lines += [
        "",
        "## Step 0.1A — Validation Sweep Selection (`94001..94100`, 200 games/cell)",
        "",
        "| Checkpoint | Selected `(T*, spatial*)` | Val Worst-Opp Score | Worst Opponent | Val Mean Score (95% CI) |",
        "| :--- | :---: | ---: | :--- | :---: |",
    ]
    for n in names:
        st = report["step01_selected_tstar"][n]
        vs = report["step01_validation_sweep"][n][st["dec_key"]]
        lines.append(
            f"| `{n}` | `{st['dec_key']}` | **{st['val_worst_score_pct']:.2f}%** | `{st['val_worst_opp']}` | "
            f"{vs['mean_score_pct']:.2f}% [{vs['mean_ci95_lo_pct']:.2f}, {vs['mean_ci95_hi_pct']:.2f}] |"
        )

    lines += [
        "",
        "### Step 3 V5 Trigger Diagnostic (Validation Sweep: Best `T < 1 + greedy` vs `1.0/stoch`)",
        "",
        "| PPO Baseline | Best Mean Gain (`T<1/greedy - 1.0/stoch`) | Best Single-Matchup Gain | `>= 15 pp` Trigger? |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for n in PPO_NAMES:
        vt = report["step01_v5_trigger_val"][n]
        bm = vt["best_mean_gain_t_lt1_greedy_vs_t1_stoch"]
        bo = vt["best_single_opp_gain_t_lt1_greedy_vs_t1_stoch"]
        trig = "YES" if (vt["mean_triggered_ge_15pp"] or vt["any_opp_triggered_ge_15pp"]) else "NO"
        lines.append(
            f"| `{n}` | `{bm['dec_key']}`: **{bm['mean_diff_pp']:+.2f} pp** [{bm['ci95_lo_pp']:+.2f}, {bm['ci95_hi_pp']:+.2f}] | "
            f"`{bo['dec_key']}` vs `{bo['opponent']}`: **{bo['mean_diff_pp']:+.2f} pp** [{bo['ci95_lo_pp']:+.2f}, {bo['ci95_hi_pp']:+.2f}] | **{trig}** |"
        )

    # Step 0.1B Locked Round-Robin
    lines += [
        "",
        "## Step 0.1B — Locked Round-Robin Confirmation (`95001..95200`, 400 games/pair)",
    ]
    for reg_name, reg_title in [
        ("regime1_t1.0_stoch", "Regime 1: `1.0/stoch` vs `1.0/stoch`"),
        ("regime2_t0.5_greedy", "Regime 2: `0.5/greedy` vs `0.5/greedy`"),
        ("regime3_tstar", "Regime 3: `T*/spatial*` vs `T*/spatial*`"),
    ]:
        rr = report["step01_round_robin"][reg_name]
        lines += [
            "",
            f"### {reg_title}",
            "",
            "| Row \\ Col | " + " | ".join(f"`{c}`" for c in names) + " | Row Mean (95% CI) | Worst Opp |",
            "| :--- | " + " | ".join(":---:" for _ in names) + " | :---: | :---: |",
        ]
        for r_name in names:
            cells = []
            for c_name in names:
                if r_name == c_name:
                    cells.append("—")
                else:
                    s = rr["matrix"][r_name][c_name]
                    cells.append(f"**{s['score_pct']:.1f}%** ({s['wdl']})")
            rs = rr["row_stats"][r_name]
            lines.append(
                f"| `{r_name}` (`{rs['decoder']}`) | " + " | ".join(cells) + " | "
                f"**{rs['row_mean_pct']:.2f}%** [{rs['row_mean_ci95_lo_pct']:.1f}, {rs['row_mean_ci95_hi_pct']:.1f}] | "
                f"{rs['worst_score_pct']:.2f}% (`{rs['worst_opp']}`) |"
            )

        lines += [
            "",
            "<details><summary>Detailed Pairwise Stats (W-D-L, Decisive WR, Score 95% CI)</summary>",
            "",
            "| Matchup | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | AvgR |",
            "| :--- | :---: | ---: | :---: | :---: | ---: |",
        ]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                s = rr["matrix"][na][nb]
                lines.append(
                    f"| `{na}` vs `{nb}` | {s['wdl']} | {_fmt_dec_wr(s['decisive_wr_pct'])} | "
                    f"**{s['score_pct']:.2f}%** [{s['ci95_lo_pct']:.2f}, {s['ci95_hi_pct']:.2f}] | "
                    f"{s['p0_score_pct']:.1f} / {s['p1_score_pct']:.1f} | {s['avg_round']:.1f} |"
                )
        lines += ["", "</details>"]

    lines += [
        "",
        "### Round-Robin Regime Deltas vs Regime 1 (`1.0/stoch`, Paired-by-Seed Bootstrap 95% CI)",
        "",
        "| Checkpoint | Regime 2 (`0.5/greedy`) − Regime 1 | Regime 3 (`T*/spatial*`) − Regime 1 |",
        "| :--- | :---: | :---: |",
    ]
    for n in names:
        d2 = report["step01_rr_regime_diffs"]["regime2_t0.5_greedy"][n]
        d3 = report["step01_rr_regime_diffs"]["regime3_tstar"][n]
        lines.append(
            f"| `{n}` | {d2['mean_diff_pp']:+.2f} pp [{d2['ci95_lo_pp']:+.2f}, {d2['ci95_hi_pp']:+.2f}] | "
            f"{d3['mean_diff_pp']:+.2f} pp [{d3['ci95_lo_pp']:+.2f}, {d3['ci95_hi_pp']:+.2f}] |"
        )

    # Step 0.2 Baked W Verification
    lines += [
        "",
        "## Step 0.2 — Baked `W` Verification (`95001..95200`, 400 games each)",
    ]
    for opp_reg_label, title in [
        ("opp_t1.0_stoch", "Opponents at Native `1.0/stoch`"),
        ("opp_tstar", "Opponents at Their Own `T*/spatial*`"),
    ]:
        s02 = report["step02_baked_w_verification"][opp_reg_label]
        lines += [
            "",
            f"### {title}",
            "",
            "| Opponent (Dec) | Baked `W` @ `1.0/stoch` (W-D-L / DecWR / Score CI) | Unbaked `W` @ `0.5/greedy` (W-D-L / DecWR / Score CI) | Baked − Unbaked (95% CI) | `<= 4 pp`? |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for o_name in STEP02_OPPS:
            po = s02["per_opp"][o_name]
            sb = po["baked_t1.0_stoch"]
            su = po["unbaked_t0.5_greedy"]
            df = po["baked_minus_unbaked"]
            ok = "PASS" if po["within_4pp"] else "FAIL"
            lines.append(
                f"| `{o_name}` (`{po['opp_decoder']}`) | "
                f"{sb['wdl']} / {_fmt_dec_wr(sb['decisive_wr_pct'])} / **{sb['score_pct']:.2f}%** [{sb['ci95_lo_pct']:.1f},{sb['ci95_hi_pct']:.1f}] | "
                f"{su['wdl']} / {_fmt_dec_wr(su['decisive_wr_pct'])} / **{su['score_pct']:.2f}%** [{su['ci95_lo_pct']:.1f},{su['ci95_hi_pct']:.1f}] | "
                f"**{df['mean_diff_pp']:+.2f} pp** [{df['ci95_lo_pp']:+.2f},{df['ci95_hi_pp']:+.2f}] | **{ok}** |"
            )
        mb = s02["mean_baked"]
        mu = s02["mean_unbaked"]
        md = s02["mean_diff"]
        lines.append(
            f"| **Mean (3 opps)** | **{mb['mean_pct']:.2f}%** [{mb['ci95_lo_pct']:.1f},{mb['ci95_hi_pct']:.1f}] | "
            f"**{mu['mean_pct']:.2f}%** [{mu['ci95_lo_pct']:.1f},{mu['ci95_hi_pct']:.1f}] | "
            f"**{md['mean_diff_pp']:+.2f} pp** [{md['ci95_lo_pp']:+.2f},{md['ci95_hi_pp']:+.2f}] | "
            f"**{'PASS' if s02['all_within_4pp'] else 'FAIL'}** (max `{s02['max_abs_diff_pp']:.2f} pp`) |"
        )

    # Step 0.3 Exploiter Evaluation
    if "step03_exploiter_eval" in report:
        lines += [
            "",
            "## Step 0.3 — Fresh 650-Update Exploiters vs Frozen Baked `W` (`95001..95200`, 400 games each)",
            "",
            "| Exploiter | Decoder | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | Avg/Med Win Round | R18+ Wins % |",
            "| :--- | :---: | :---: | ---: | :---: | :---: | :---: | ---: |",
        ]
        for exp_name in ("exp_w_from_bakedw", "exp_w_from_expmacro"):
            for dec_label in ("t1.0_stoch", "t0.5_greedy"):
                ev = report["step03_exploiter_eval"][exp_name][dec_label]
                s = ev["summary"]
                t = ev["telemetry"]
                lines.append(
                    f"| `{exp_name}` | `{ev['exploiter_decoder']}` | {s['wdl']} | {_fmt_dec_wr(s['decisive_wr_pct'])} | "
                    f"**{s['score_pct']:.2f}%** [{s['ci95_lo_pct']:.2f}, {s['ci95_hi_pct']:.2f}] | "
                    f"{s['p0_score_pct']:.1f} / {s['p1_score_pct']:.1f} | "
                    f"R{t['avg_round_wins']:.2f} / R{t['median_round_wins']:.1f} | {t['win_r18_plus_pct']:.1f}% |"
                )

        lines += ["", "### Exploiter Win-Round Histograms & Top Sends (at Native `1.0/stoch`)"]
        for exp_name in ("exp_w_from_bakedw", "exp_w_from_expmacro"):
            t = report["step03_exploiter_eval"][exp_name]["t1.0_stoch"]["telemetry"]
            lines += [
                f"- **`{exp_name}`:**",
                f"  - Win round histogram: `{t['win_round_hist']}`",
                f"  - Top sends per win: `{t['top_sends_per_win']}`",
            ]

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 0 Mandatory Pre-Training Calibration")
    p.add_argument("--mode", choices=("calibration", "exploiters"), default="calibration")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--val-seed-base", type=int, default=94001)
    p.add_argument("--val-n-seeds", type=int, default=100)
    p.add_argument("--rr-seed-base", type=int, default=95001)
    p.add_argument("--rr-n-seeds", type=int, default=200)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--baked-w", default="checkpoints_step0/v4_bc_weighted_baked.pt")
    p.add_argument("--exp-from-bakedw", default="checkpoints_step0/exp_w_from_bakedw/spatial_latest.pt")
    p.add_argument("--exp-from-expmacro", default="checkpoints_step0/exp_w_from_expmacro/spatial_latest.pt")
    p.add_argument("--out-dir", default="logs/step0_calibration")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard_json = out_dir / "scorecard.json"
    scorecard_md = out_dir / "scorecard.md"

    if args.mode == "calibration":
        report = run_calibration(args)
        scorecard_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        scorecard_md.write_text(format_scorecard_md(report), encoding="utf-8")
        print(f"\n[Step0] Calibration complete -> {scorecard_md}", flush=True)
        return 0

    assert scorecard_json.exists(), f"Run --mode calibration first; missing {scorecard_json}"
    cal_report = json.loads(scorecard_json.read_text(encoding="utf-8"))
    full_report = run_exploiter_eval(args, cal_report)
    scorecard_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    scorecard_md.write_text(format_scorecard_md(full_report), encoding="utf-8")
    print(f"\n[Step0] Final scorecard with Step 0.3 exploiters -> {scorecard_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
