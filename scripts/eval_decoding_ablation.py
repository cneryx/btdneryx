"""
Offside DFA: Experiment B — Decoding Ablation (`scripts/eval_decoding_ablation.py`).

Evaluates 3 student checkpoints with NO retraining and 0% teacher intervention:
  - `v4_bc_weighted`
  - `v4_bc_unweighted`
  - `v4_skill_bc`

Across:
  - Action-type temperature: `0.0` (exact argmax), `0.25`, `0.5`, `1.0`
  - Coarse/fine placement decoding: `greedy` (argmax), `stochastic` (temp 1.0)
  - Opponents: `v4_macro_v1`, `exploiter_vs_macro_v1`, `exp_g3` (frozen, sim2real=True, greedy=False)
  - 200 matched unused seeds (`93001..93200`) x 2 seats = 400 mirror-balanced games per config

Critical correctness invariant:
  - Independent per-environment stateless counter-based RNG streams keyed by
    `(seed, decision_step, action_head, action_idx)` on GPU (zero Python per-env loops!),
    so variable placement counts across envs or arms NEVER desynchronize random draws.

Outputs under `logs/decoding_ablation/`:
  - `configs.jsonl`
  - `scorecard.json`
  - `scorecard.md`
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
    SPATIAL_NUM_TYPES,
    SPATIAL_WORDS,
    V4_OBS_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
)
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    git_short_rev,
    paired_bootstrap_by_seed,
    sha256_file,
)
from scripts.test_dfa_feasibility import _bf16_u16_to_f32

# Head IDs for stateless per-(seed, step, head, class) RNG streams
HEAD_TYPE = 0
HEAD_COARSE = 1
HEAD_FINE = 2
HEAD_OPP_TYPE = 3
HEAD_OPP_COARSE = 4
HEAD_OPP_FINE = 5

MODELS = [
    ("v4_bc_weighted", "checkpoints_imitation_ab/v4_bc_weighted.pt"),
    ("v4_bc_unweighted", "checkpoints_imitation_ab/v4_bc_unweighted.pt"),
    ("v4_skill_bc", "checkpoints_step2_skills/v4_skill_bc.pt"),
]
OPPS = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    ("exploiter_vs_macro_v1", "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
    ("exp_g3", "checkpoints_psro/exp_g3/spatial_latest.pt"),
]
TYPE_TEMPS = [0.0, 0.25, 0.5, 1.0]
SPATIAL_MODES = ["greedy", "stochastic"]

_M32 = 0xFFFFFFFF


def _u32_hash_gumbel_sample(
    logits: torch.Tensor,
    mask: torch.Tensor,
    seeds_i64: torch.Tensor,
    step: int,
    head_id: int,
    temp: float,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
) -> torch.Tensor:
    """
    Stateless vectorized counter-based Gumbel-max sampling keyed by (seed, step, head_id, class_idx).
    Uses exact modulo-2^32 SplitMix/PCG-style mixing inside int64 (every shift masked to unsigned u32).
    """
    l = logits.float().masked_fill(~mask, -1e9)
    if temp <= 0.0:
        return l.argmax(dim=-1)

    K = l.shape[-1]
    ckey = (l.device, K)
    idx = arange_cache.get(ckey)
    if idx is None:
        idx = torch.arange(K, dtype=torch.int64, device=l.device).unsqueeze(0)
        arange_cache[ckey] = idx

    # Mix (seed, step, head_id) -> per-env state, then mix with class index idx -> (M, K) u32
    s = (seeds_i64 & _M32).unsqueeze(1)
    x = (s ^ ((int(step) * 0x9E3779B1) & _M32) ^ ((int(head_id) * 0x85EBCA6B) & _M32)) & _M32
    x = ((x + ((idx * 0xC2B2AE35) & _M32)) ^ 0x27D4EB2F) & _M32
    # Two avalanche rounds (exact unsigned u32 shifts via & _M32)
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & _M32
    x = ((x ^ (x >> 15)) * 0x846CA68B) & _M32
    x = (x ^ (x >> 16)) & _M32

    u = (x.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    u.clamp_(1e-7, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    return ((l / float(temp)) + g).argmax(dim=-1)


@torch.no_grad()
def _act_spatial_stateless(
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
    type_temp: float,
    spatial_temp: float,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    B = obs_gpu.shape[0]
    device = obs_gpu.device
    t_logits, _, h_out, h_new = model.forward_trunk_step(obs_gpu, h)

    a_type = _u32_hash_gumbel_sample(
        t_logits, tmask_gpu, seeds_i64, step, type_head, type_temp, arange_cache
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

        c_bits_sel_np = np.empty((local_idx_np.size, SPATIAL_WORDS), dtype=np.int64)
        env.get_spatial_coarse_bits_into(player_idx, local_idx_np, slots_np, c_bits_sel_np)
        c_bits_sel = torch.from_numpy(c_bits_sel_np).to(device, non_blocking=True)
        c_mask = unpack_u64_bits_1200(c_bits_sel, bit_masks_64)

        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act = _u32_hash_gumbel_sample(
            c_logits, c_mask, seeds_p, step, coarse_head, spatial_temp, arange_cache
        )
        c_act_np = c_act.cpu().numpy()

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, local_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)

        f_logits = model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        f_act = _u32_hash_gumbel_sample(
            f_logits, f_mask, seeds_p, step, fine_head, spatial_temp, arange_cache
        )
        f_act_np = f_act.cpu().numpy()

        ac_np[local_idx_np] = c_act_np
        af_np[local_idx_np] = f_act_np

    return at_np, ac_np, af_np, h_new


@torch.no_grad()
def run_ablation_batch(
    model_name: str,
    opp_name: str,
    type_temp: float,
    spatial_mode: str,
    seat: int,
    seed_base: int,
    n_seeds: int,
    data_dir: str,
    map_path: str,
    frame_skip: int,
    max_ticks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    arm_model: SpatialDFAGruPolicy,
    arm_k_table: torch.Tensor,
    opp_model: SpatialDFAGruPolicy,
    opp_k_table: torch.Tensor,
    s2r_mask: torch.Tensor,
    bit_masks_64: torch.Tensor,
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor],
) -> List[Dict[str, Any]]:
    B = int(n_seeds)
    spatial_temp = 0.0 if spatial_mode == "greedy" else 1.0

    env = btdb_env.VecOffsideEnv(
        data_dir, B, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False,
        int(seed_base) & 0xFFFFFFFFFFFFFFFF,
    )
    env.set_wait1_only(True)

    obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((B, 3, 2), dtype=np.uint64)
    cand1 = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm_arm = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    v4_tm_opp = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)
    aw0 = np.ones((B,), dtype=np.uint8)
    aw1 = np.ones((B,), dtype=np.uint8)
    mids = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    h_opp = opp_model.init_hidden(B, device, dtype=amp_dtype)
    h_arm = arm_model.init_hidden(B, device, dtype=amp_dtype)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)

    arm_is_p0 = (seat == 0)
    arm_pi = 0 if arm_is_p0 else 1
    opp_pi = 1 - arm_pi

    finished = np.zeros(B, dtype=bool)
    reached_r20 = np.zeros(B, dtype=bool)
    total_steps = np.zeros(B, dtype=np.int64)
    noop_steps = np.zeros(B, dtype=np.int64)
    # Vectorized action counters: (B, 45)
    act_hist = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
    scores = np.zeros(B, dtype=np.float64)
    outcomes = np.zeros(B, dtype=np.int32)  # 1=W, 0=D, -1=L
    term_rounds = np.zeros(B, dtype=np.int32)

    max_steps = (max_ticks // frame_skip) + 16
    for step in range(max_steps):
        if finished.all():
            break

        obs_arm_u16 = obs0 if arm_is_p0 else obs1
        obs_opp_u16 = obs1 if arm_is_p0 else obs0

        # Quick round check from bf16 obs[0] (top 16 bits of f32) -> fast vectorized check
        o_arm_rnd = np.rint(_bf16_u16_to_f32(obs_arm_u16[:, :1])[:, 0] * 40.0).astype(np.int32)
        reached_r20 |= (~finished) & (o_arm_rnd >= 20)

        o_opp_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_opp_u16)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_opp_act = apply_sim2real_obs_mask(o_opp_raw, s2r_mask)
        env.get_spatial_type_masks_into(opp_pi, v4_tm_opp)
        tm_opp_g = torch.from_numpy(v4_tm_opp).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
        at_opp, ac_opp, af_opp, h_opp = _act_spatial_stateless(
            opp_model, env, opp_pi, o_opp_act, tm_opp_g, mi_g, opp_k_table, h_opp,
            bit_masks_64, seeds_i64, step, HEAD_OPP_TYPE, HEAD_OPP_COARSE, HEAD_OPP_FINE,
            1.0, 1.0, arange_cache,
        )

        o_arm_raw = torch.from_numpy(v5_obs_to_v4_obs(obs_arm_u16)).view(torch.bfloat16).to(
            device, dtype=amp_dtype, non_blocking=True
        )
        o_arm_act = apply_sim2real_obs_mask(o_arm_raw, s2r_mask)
        env.get_spatial_type_masks_into(arm_pi, v4_tm_arm)
        tm_arm_g = torch.from_numpy(v4_tm_arm).to(device, non_blocking=True)
        at_arm, ac_arm, af_arm, h_arm = _act_spatial_stateless(
            arm_model, env, arm_pi, o_arm_act, tm_arm_g, mi_g, arm_k_table, h_arm,
            bit_masks_64, seeds_i64, step, HEAD_TYPE, HEAD_COARSE, HEAD_FINE,
            type_temp, spatial_temp, arange_cache,
        )

        active = ~finished
        total_steps[active] += 1
        noop_steps[active & (at_arm == 0)] += 1
        active_idxs = np.flatnonzero(active)
        act_hist[active_idxs, at_arm[active_idxs]] += 1

        if arm_is_p0:
            at0_s, ac0_s, af0_s = at_arm, ac_arm, af_arm
            at1_s, ac1_s, af1_s = at_opp, ac_opp, af_opp
        else:
            at0_s, ac0_s, af0_s = at_opp, ac_opp, af_opp
            at1_s, ac1_s, af1_s = at_arm, ac_arm, af_arm

        env.step_mixed_v4_v5_into_bf16(
            False, False,
            at0_s, ac0_s, af0_s, at1_s, ac1_s, af1_s,
            obs0, tm0, pm0, obs1, tm1, pm1,
            rew, done, rnd, win, aw0, aw1,
            place_mode="oracle_ptr", cand_bits_p0=cand0, cand_bits_p1=cand1, map_ids=mids,
        )

        d_new = (done > 0.5) & (~finished)
        if d_new.any():
            di = np.flatnonzero(d_new)
            w_arr = win[di] if arm_is_p0 else -win[di]
            outcomes[di] = w_arr
            scores[di] = np.where(w_arr > 0, 1.0, np.where(w_arr < 0, 0.0, 0.5))
            term_rounds[di] = rnd[di]
            reached_r20[di] |= (rnd[di] >= 20)
            finished[di] = True

            dg = torch.from_numpy(d_new).to(device)
            h_opp[:, dg, :] = 0.0
            h_arm[:, dg, :] = 0.0

    assert finished.all(), "Some games did not finish within max_steps"

    # Build minimal per-game records for bootstrap
    idx_sd = V4_ACTION_NAMES.index("SellDart")
    idx_sf = V4_ACTION_NAMES.index("SellFarm")
    idx_pd = V4_ACTION_NAMES.index("PlaceDart")
    idx_pf = V4_ACTION_NAMES.index("PlaceFarm")
    idx_uf1 = V4_ACTION_NAMES.index("UpgFarmP1")
    idx_smfc = V4_ACTION_NAMES.index("ActSMFC")
    idx_tb = V4_ACTION_NAMES.index("TowerBoost")
    idx_bb = V4_ACTION_NAMES.index("BloonBoost")
    idx_fcm = V4_ACTION_NAMES.index("SendFastCooldownMoab")

    recs: List[Dict[str, Any]] = []
    for i in range(B):
        recs.append({
            "seed": int(seed_base + i),
            "seat": int(seat),
            "score": float(scores[i]),
            "outcome": "W" if outcomes[i] > 0 else ("L" if outcomes[i] < 0 else "D"),
            "terminal_round": int(term_rounds[i]),
            "reached_r20": bool(reached_r20[i]),
            "total_steps": int(total_steps[i]),
            "noop_steps": int(noop_steps[i]),
            "SellDart": int(act_hist[i, idx_sd]),
            "SellFarm": int(act_hist[i, idx_sf]),
            "PlaceDart": int(act_hist[i, idx_pd]),
            "PlaceFarm": int(act_hist[i, idx_pf]),
            "UpgFarmP1": int(act_hist[i, idx_uf1]),
            "SMFC": int(act_hist[i, idx_smfc]),
            "TB": int(act_hist[i, idx_tb]),
            "BB": int(act_hist[i, idx_bb]),
            "SendFCMoab": int(act_hist[i, idx_fcm]),
        })
    return recs


def summarize_config(
    model_name: str,
    opp_name: str,
    type_temp: float,
    spatial_mode: str,
    recs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    n = len(recs)
    wins = sum(1 for r in recs if r["outcome"] == "W")
    draws = sum(1 for r in recs if r["outcome"] == "D")
    losses = sum(1 for r in recs if r["outcome"] == "L")
    score_pct = 100.0 * sum(r["score"] for r in recs) / max(n, 1)

    p0 = [r for r in recs if r["seat"] == 0]
    p1 = [r for r in recs if r["seat"] == 1]
    p0_pct = 100.0 * sum(r["score"] for r in p0) / max(len(p0), 1)
    p1_pct = 100.0 * sum(r["score"] for r in p1) / max(len(p1), 1)

    r20 = [r for r in recs if r["reached_r20"]]
    r20_pct = 100.0 * len(r20) / max(n, 1)
    cond_r20 = (100.0 * sum(r["score"] for r in r20) / len(r20)) if r20 else None

    tot_steps = sum(r["total_steps"] for r in recs)
    tot_noop = sum(r["noop_steps"] for r in recs)

    return {
        "model": model_name,
        "opponent": opp_name,
        "type_temp": float(type_temp),
        "spatial_mode": spatial_mode,
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_pct, 2),
        "p0_score_pct": round(p0_pct, 2),
        "p1_score_pct": round(p1_pct, 2),
        "r20_pct": round(r20_pct, 2),
        "cond_r20_pct": round(cond_r20, 2) if cond_r20 is not None else None,
        "avg_round": round(float(np.mean([r["terminal_round"] for r in recs])), 2),
        "wait_pct": round(100.0 * tot_noop / max(tot_steps, 1), 2),
        "SellDart": round(float(np.mean([r["SellDart"] for r in recs])), 2),
        "SellFarm": round(float(np.mean([r["SellFarm"] for r in recs])), 2),
        "PlaceDart": round(float(np.mean([r["PlaceDart"] for r in recs])), 2),
        "PlaceFarm": round(float(np.mean([r["PlaceFarm"] for r in recs])), 2),
        "UpgFarmP1": round(float(np.mean([r["UpgFarmP1"] for r in recs])), 2),
        "SMFC": round(float(np.mean([r["SMFC"] for r in recs])), 2),
        "TB": round(float(np.mean([r["TB"] for r in recs])), 2),
        "BB": round(float(np.mean([r["BB"] for r in recs])), 2),
        "SendFCMoab": round(float(np.mean([r["SendFCMoab"] for r in recs])), 2),
    }


def _cfg_key(t: float, sm: str) -> str:
    ts = {0.0: "t0", 0.25: "t025", 0.5: "t05", 1.0: "t10"}[float(t)]
    return f"{ts}_{sm}"


def format_scorecard_md(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        "# Offside DFA: Experiment B — Decoding Ablation Scorecard",
        "",
        "## Provenance",
        f"- **Timestamp (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **sim_hash:** `{prov['sim_hash']}`",
        f"- **Map:** `{prov['map_path']}` (R1 start, `frame_skip={prov['frame_skip']}`, `max_ticks={prov['max_ticks']}`, `sim2real=True`)",
        f"- **Seeds:** `{prov['seed_start']}..{prov['seed_end']}` ({prov['n_seeds']} seeds x 2 seats = {prov['n_seeds']*2} games per cell)",
        "- **RNG:** Stateless vectorized counter-based hash keyed by `(seed, decision_step, action_head, class_idx)`",
        "- **Teacher intervention:** `0%`",
        "",
        "### Checkpoint SHA-256 Digests",
        "| Label | Path | SHA-256 |",
        "| :--- | :--- | :--- |",
    ]
    for lb, info in prov["checkpoints"].items():
        lines.append(f"| `{lb}` | `{info['path']}` | `{info['sha256']}` |")

    lines += [
        "",
        "## Best Config per Model (by Primary `v4_macro_v1` Score)",
        "",
        "| Model | Best Config | vs `v4_macro_v1` | vs `exploiter_vs_macro_v1` | vs `exp_g3` | Gain vs `t1.0/stoch` (`v4_macro_v1`) |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
    ]
    for m_name, _ in MODELS:
        bi = report["best_per_model"][m_name]
        ck = bi["best_key"]
        s_mac = report["summary"][m_name][ck]["v4_macro_v1"]["score_pct"]
        s_exp = report["summary"][m_name][ck]["exploiter_vs_macro_v1"]["score_pct"]
        s_g3 = report["summary"][m_name][ck]["exp_g3"]["score_pct"]
        b = bi["best_minus_t10_stoch_macro"]
        lines.append(
            f"| `{m_name}` | `{ck}` | **{s_mac:.2f}%** | {s_exp:.2f}% | {s_g3:.2f}% | "
            f"{b['mean_diff_pp']:+.2f} pp [{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}] |"
        )

    lines += [
        "",
        "## Type Randomness vs Spatial Placement Randomness Diagnosis (`v4_macro_v1`)",
        "",
        "| Model | `t0/g - t1/g` (type effect @ greedy sp) | `t0/s - t1/s` (type effect @ stoch sp) | `t0/g - t0/s` (spatial effect @ t=0) | `t1/g - t1/s` (spatial effect @ t=1) | `t0/g - t1/s` (total) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_name, _ in MODELS:
        pb = report["paired_bootstrap"][m_name]["v4_macro_v1"]
        def _fmt(k: str) -> str:
            b = pb[k]
            sig = "*" if b["excludes_zero"] else ""
            return f"{b['mean_diff_pp']:+.2f}{sig} [{b['ci95_lo_pp']:+.1f},{b['ci95_hi_pp']:+.1f}]"
        lines.append(
            f"| `{m_name}` | {_fmt('t0_greedy_minus_t10_greedy')} | {_fmt('t0_stoch_minus_t10_stoch')} | "
            f"{_fmt('t0_greedy_minus_t0_stoch')} | {_fmt('t10_greedy_minus_t10_stoch')} | {_fmt('t0_greedy_minus_t10_stoch')} |"
        )

    for opp_name, _ in OPPS:
        lines += [
            "",
            f"## Full Table vs `{opp_name}`",
            "",
            "| Model | T_type | Spatial | W/D/L | Score % | P0/P1 % | R20+ % | CondR20 % | AvgR | Wait % | SD/SF | PD/PF | UpgFP1 | SMFC | TB/BB | FCMoab |",
            "| :--- | ---: | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: | ---: |",
        ]
        for m_name, _ in MODELS:
            for t in TYPE_TEMPS:
                for sm in SPATIAL_MODES:
                    ck = _cfg_key(t, sm)
                    s = report["summary"][m_name][ck][opp_name]
                    cr = f"{s['cond_r20_pct']:.1f}%" if s["cond_r20_pct"] is not None else "-"
                    lines.append(
                        f"| `{m_name}` | {t:.2f} | {sm[:5]} | {s['wins']}/{s['draws']}/{s['losses']} | "
                        f"**{s['score_pct']:.2f}%** | {s['p0_score_pct']:.1f}/{s['p1_score_pct']:.1f} | "
                        f"{s['r20_pct']:.1f}% | {cr} | {s['avg_round']:.1f} | {s['wait_pct']:.1f}% | "
                        f"{s['SellDart']:.1f}/{s['SellFarm']:.1f} | {s['PlaceDart']:.1f}/{s['PlaceFarm']:.1f} | "
                        f"{s['UpgFarmP1']:.2f} | {s['SMFC']:.2f} | {s['TB']:.2f}/{s['BB']:.2f} | {s['SendFCMoab']:.2f} |"
                    )

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside DFA: Experiment B — Decoding Ablation")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument("--seed-base", type=int, default=93001)
    p.add_argument("--n-seeds", type=int, default=200)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--out-dir", default="logs/decoding_ablation")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    assert sim_hash_val == EXPECTED_SIM_HASH, (
        f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}"
    )
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))

    ckpt_prov: Dict[str, Dict[str, str]] = {}
    for lb, rel in MODELS + OPPS:
        pth = REPO_ROOT / rel
        assert pth.exists(), f"Missing checkpoint: {pth}"
        ckpt_prov[lb] = {"path": rel, "sha256": sha256_file(pth)}

    print(f"[DecodingAbl] Verified sim_hash={sim_hash_val} ({sim_phys_ver})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    s2r_mask = build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)
    arange_cache: Dict[Tuple[torch.device, int], torch.Tensor] = {}

    probe_env = btdb_env.VecOffsideEnv(
        args.data_dir, 1, args.frame_skip, args.max_ticks, 0, 0.0, False, [args.map_path], 0, True, False, 1
    )
    sp_tab = torch.from_numpy(probe_env.map_spatial_table()).to(device, dtype=amp_dtype)
    del probe_env

    loaded: Dict[str, Tuple[SpatialDFAGruPolicy, torch.Tensor]] = {}
    for lb, rel in MODELS + OPPS:
        m, ck = load_spatial_model(str(REPO_ROOT / rel), device, expected_sim_hash=sim_hash_val)
        assert bool(ck.get("sim2real", False)) is True, f"Checkpoint {lb} does not have sim2real=True"
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
        kt = m.encode_coarse_table(sp_tab)
        loaded[lb] = (m, kt)

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    configs_jsonl = out_dir / "configs.jsonl"

    summary: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {
        m_name: {} for m_name, _ in MODELS
    }
    paired_boot: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {
        m_name: {o_name: {} for o_name, _ in OPPS} for m_name, _ in MODELS
    }
    best_per_model: Dict[str, Dict[str, Any]] = {}

    comparisons = [
        ("t0_greedy_minus_t0_stoch", "t0_greedy", "t0_stochastic", 20260701),
        ("t10_greedy_minus_t10_stoch", "t10_greedy", "t10_stochastic", 20260702),
        ("t0_greedy_minus_t10_greedy", "t0_greedy", "t10_greedy", 20260703),
        ("t0_stoch_minus_t10_stoch", "t0_stochastic", "t10_stochastic", 20260704),
        ("t0_greedy_minus_t10_stoch", "t0_greedy", "t10_stochastic", 20260705),
        ("t025_greedy_minus_t10_stoch", "t025_greedy", "t10_stochastic", 20260706),
        ("t0_greedy_minus_t05_greedy", "t0_greedy", "t05_greedy", 20260707),
        ("t0_greedy_minus_t025_greedy", "t0_greedy", "t025_greedy", 20260708),
    ]

    with open(configs_jsonl, "w", encoding="utf-8") as fp_cfg:
        for m_name, _ in MODELS:
            arm_m, arm_kt = loaded[m_name]
            # Keep records in memory per model to compute paired bootstraps, then discard
            m_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
                _cfg_key(t, sm): {} for t in TYPE_TEMPS for sm in SPATIAL_MODES
            }
            for t in TYPE_TEMPS:
                for sm in SPATIAL_MODES:
                    ck = _cfg_key(t, sm)
                    summary[m_name][ck] = {}
                    for opp_name, _ in OPPS:
                        opp_m, opp_kt = loaded[opp_name]
                        cell_t0 = time.perf_counter()
                        recs_all: List[Dict[str, Any]] = []
                        for seat in (0, 1):
                            recs_all.extend(run_ablation_batch(
                                model_name=m_name,
                                opp_name=opp_name,
                                type_temp=t,
                                spatial_mode=sm,
                                seat=seat,
                                seed_base=args.seed_base,
                                n_seeds=args.n_seeds,
                                data_dir=args.data_dir,
                                map_path=args.map_path,
                                frame_skip=args.frame_skip,
                                max_ticks=args.max_ticks,
                                device=device,
                                amp_dtype=amp_dtype,
                                arm_model=arm_m,
                                arm_k_table=arm_kt,
                                opp_model=opp_m,
                                opp_k_table=opp_kt,
                                s2r_mask=s2r_mask,
                                bit_masks_64=bit_masks_64,
                                arange_cache=arange_cache,
                            ))
                        m_recs[ck][opp_name] = recs_all
                        s = summarize_config(m_name, opp_name, t, sm, recs_all)
                        summary[m_name][ck][opp_name] = s
                        fp_cfg.write(json.dumps(s, separators=(",", ":")) + "\n")
                        fp_cfg.flush()
                        dt = time.perf_counter() - cell_t0
                        print(
                            f"[DecodingAbl] {m_name:16s} {ck:14s} vs {opp_name:21s} | "
                            f"Score={s['score_pct']:6.2f}% R20={s['r20_pct']:5.1f}% "
                            f"AvgR={s['avg_round']:4.1f} Wait={s['wait_pct']:5.1f}% ({dt:.1f}s)",
                            flush=True,
                        )

            for opp_name, _ in OPPS:
                for label, k1, k2, bseed in comparisons:
                    paired_boot[m_name][opp_name][label] = paired_bootstrap_by_seed(
                        m_recs[k1][opp_name], m_recs[k2][opp_name],
                        n_resamples=args.bootstrap_resamples, boot_seed=bseed,
                    )

            best_key = max(
                m_recs.keys(),
                key=lambda k: summary[m_name][k]["v4_macro_v1"]["score_pct"],
            )
            best_per_model[m_name] = {
                "best_key": best_key,
                "best_macro_score_pct": summary[m_name][best_key]["v4_macro_v1"]["score_pct"],
                "best_minus_t10_stoch_macro": paired_bootstrap_by_seed(
                    m_recs[best_key]["v4_macro_v1"], m_recs["t10_stochastic"]["v4_macro_v1"],
                    n_resamples=args.bootstrap_resamples, boot_seed=20260799,
                ),
            }

    elapsed_s = time.perf_counter() - t0
    report = {
        "provenance": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": git_short_rev(),
            "sim_physics_version": sim_phys_ver,
            "sim_hash": sim_hash_val,
            "map_path": args.map_path,
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "seed_start": int(args.seed_base),
            "seed_end": int(args.seed_base + args.n_seeds - 1),
            "n_seeds": int(args.n_seeds),
            "checkpoints": ckpt_prov,
            "elapsed_s": round(elapsed_s, 1),
        },
        "best_per_model": best_per_model,
        "summary": summary,
        "paired_bootstrap": paired_boot,
    }

    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(format_scorecard_md(report), encoding="utf-8")
    print(f"[DecodingAbl] Done in {elapsed_s:.1f}s -> {out_dir / 'scorecard.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
