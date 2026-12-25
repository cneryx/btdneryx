"""
Section 3 Diagnostic Probe (No Training): Forced-Action Counterfactual Probe on `v5_3c`
(`scripts/probe_v5_3c_forced_actions.py`).

Tests whether `v5_3c` fails to Farm (`PlaceFarm` / `UpgFarmP1`) or build Lead defense
(`UpgDartP1` Spike-o-pult/Juggernaut, `PlaceAce`, `UpgAceP2` Pineapple) because of:
  1. Credit-assignment bottleneck: `True ΔWR > 0` and `Critic ΔV ~ 0`, OR
  2. Missing follow-up play:       `True ΔWR <= 0`.

Key Guarantees:
  - Runs on `btdb-sim-v2026.5-parity` (`sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`).
  - Always passes the REAL frozen V4 opponent model (`opp_model`) with its REAL synced GRU hidden
    state `h_p1` (NEVER `pol_inf`), `sim2real=True`, and Fix #2 frozen action-45 mask active.
  - Exact Paired Common-Random-Number (CRN) rollouts: identical restored snapshot, identical synced
    `(h_p0, hc_p0, h_p1)`, and identical tick-indexed Gumbel noise across Control and Forced arms
    for all `R` paired rollouts per root.
  - Strict separation between Natural R1-rollout roots and Chained post-forced-Farm roots (when
    `v5_3c` never naturally builds a `0-0` or `1-0` Farm).
  - Never modifies simulator/data files, never commits/pushes, never mentions raw SPS.

Deliverables under `logs/r6_forced_action_probe/`:
  - `report.md`
  - `report.json`
  - `roots.jsonl`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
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
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
FRAME_SKIP = 6
MAX_TICKS_HARVEST = 24000
MAX_TICKS_ROLLOUT = 24000
BOOT_RESAMPLES = 5000

V5_CKPT_REL = "checkpoints_phase3c/v5_3c_sparring/latest.pt"
OPPONENT_SPECS: List[Tuple[str, str]] = [
    ("v4_macro_v1", "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    ("c3_t256_fork25", "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt"),
    ("exp_v4_vs_v5_3c", "checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt"),
]


@dataclass
class ProbeRoot:
    opponent: str
    category: str                  # e.g. PlaceFarm, UpgFarmP1_nat_0to1, UpgFarmP1_chain_0to1, ...
    root_source: str               # "natural" or "chained"
    seed: int
    round: int
    tick: int
    cash: float
    eco: float
    lives: int
    opp_lives: int
    map_id: int
    forced_at: int                 # V5 action type (4, 5, 6, 7)
    forced_arg1: int               # exact oracle candidate idx or tower slot idx
    forced_detail: str             # human-readable detail e.g. "UpgFarmP1(0-0->1-0,slot=3)"
    snapshot: Any
    h_p0: torch.Tensor             # (gru_dim,) float32 on CPU (state entering root step)
    hc_p0: torch.Tensor            # (gru_dim,) float32 on CPU
    h_p1: torch.Tensor             # (gru_dim,) float32 on CPU
    v0_harvest: float
    towers_summary: Dict[str, int] = field(default_factory=dict)


def _gumbel_noise(shape: Tuple[int, ...], device: torch.device, gen: torch.Generator) -> torch.Tensor:
    u = torch.empty(shape, dtype=torch.float32, device=device)
    u.uniform_(1e-6, 1.0 - 1e-6, generator=gen)
    return -torch.log(-torch.log(u))


def _rankdata_avg_ties(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_arr = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3:
        return None, None
    sx = float(np.std(xa))
    sy = float(np.std(ya))
    if sx < 1e-12 or sy < 1e-12:
        return None, None
    r = float(np.corrcoef(xa, ya)[0, 1])
    rx = _rankdata_avg_ties(xa)
    ry = _rankdata_avg_ties(ya)
    if float(np.std(rx)) < 1e-12 or float(np.std(ry)) < 1e-12:
        rho = None
    else:
        rho = float(np.corrcoef(rx, ry)[0, 1])
    return (None if math.isnan(r) else r), (None if (rho is None or math.isnan(rho)) else rho)


def _bootstrap_mean_ci(
    vals: np.ndarray,
    n_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = 42,
) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if n == 1:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def _summarize_towers(tw_i: np.ndarray) -> Dict[str, int]:
    """Summarizes own 24 tower slots `(24, 12)` into readable counts."""
    c: Counter[str] = Counter()
    for s in range(NUM_TOWER_SLOTS):
        if tw_i[s, 0] > 0.5:
            if tw_i[s, 1] > 0.5:
                k = "Dart"
            elif tw_i[s, 2] > 0.5:
                k = "Farm"
            elif tw_i[s, 3] > 0.5:
                k = "Ace"
            else:
                k = "Other"
            p1 = int(round(float(tw_i[s, 6]) * 4.0))
            p2 = int(round(float(tw_i[s, 7]) * 4.0))
            c[f"{k}_{p1}-{p2}"] += 1
    return dict(c)


def _decode_cash(obs_row_f32: np.ndarray) -> float:
    return max(0.0, math.exp(float(obs_row_f32[7]) * 12.0) - 1.0)


@torch.no_grad()
def _select_best_oracle_cand(
    v5_model: V5DFAGruPolicy,
    h_out_1: torch.Tensor,         # (1, gru_dim)
    obs_act_1: torch.Tensor,       # (1, 1030)
    slot_kind: int,                # 0=Dart, 1=Farm, 2=Ace
    map_id: int,
    cand_bits_2: np.ndarray,       # (2,) uint64
    oracle_keys: torch.Tensor,
    cand_xy_g: torch.Tensor,
    bm64: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Optional[int]:
    cb_i64 = torch.from_numpy(np.ascontiguousarray(cand_bits_2.view(np.int64))).to(device).unsqueeze(0)
    cmask = unpack_u64_bits_128(cb_i64, bm64)  # (1, 128)
    if not bool(cmask.any().item()):
        return None
    slots_t = torch.tensor([slot_kind], dtype=torch.int64, device=device)
    mids_t = torch.tensor([map_id], dtype=torch.int64, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        o_logits = v5_model.oracle_place_logits(h_out_1, obs_act_1, slots_t, mids_t, oracle_keys, cand_xy_g)
    best = int(o_logits.float().masked_fill(~cmask, -1e9).argmax(dim=-1).item())
    assert bool(cmask[0, best].item()), "Selected oracle placement candidate is not legal!"
    return best


@torch.no_grad()
def _select_best_ptr_slot(
    v5_model: V5DFAGruPolicy,
    h_out_1: torch.Tensor,         # (1, gru_dim)
    obs_act_1: torch.Tensor,       # (1, 1030)
    verb_idx: int,                 # 0 = UpgradeP1 (type 6), 1 = UpgradeP2 (type 7)
    eligible_slots: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> int:
    assert len(eligible_slots) > 0
    if len(eligible_slots) == 1:
        return int(eligible_slots[0])
    verbs_t = torch.tensor([verb_idx], dtype=torch.int64, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        p_logits = v5_model.tower_ptr_logits(h_out_1, obs_act_1, verbs_t).float().squeeze(0)
    mask = torch.zeros((NUM_TOWER_SLOTS,), dtype=torch.bool, device=device)
    for s in eligible_slots:
        mask[s] = True
    best = int(p_logits.masked_fill(~mask, -1e9).argmax().item())
    assert best in eligible_slots
    return best


@torch.no_grad()
def _act_v5_crn_step(
    model: V5DFAGruPolicy,
    obs_actor_gpu: torch.Tensor,        # (S, 1030)
    obs_priv_gpu: torch.Tensor,         # (S, 1030)
    tmask_gpu: torch.Tensor,            # (S, 52) bool
    pmask_gpu: torch.Tensor,            # (S, 14) int32
    cand_bits_gpu: torch.Tensor,        # (S, 3, 2) int64
    map_ids_gpu: torch.Tensor,          # (S,) int64
    awake_mask_gpu: torch.Tensor,       # (S,) bool
    h: torch.Tensor,                    # (1, S, gru_dim)
    hc: torch.Tensor,                   # (1, S, gru_dim)
    oracle_keys: torch.Tensor,
    cand_xy_g: torch.Tensor,
    bm64: torch.Tensor,
    bm24: torch.Tensor,
    g_type: torch.Tensor,               # (S, 52)
    g_ptr: torch.Tensor,                # (S, 24)
    g_cand: torch.Tensor,               # (S, 128)
    amp_dtype: torch.dtype,
    forced_mask_gpu: Optional[torch.Tensor] = None,  # (S,) bool (True on forced arm at step 0)
    forced_at_gpu: Optional[torch.Tensor] = None,    # (S,) int64
    forced_arg1_gpu: Optional[torch.Tensor] = None,  # (S,) int64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact CRN V5 `oracle_ptr` step with Semi-MDP GRU freezing (`where(awake, h_cand, h)`).
    Always returns `val_now = value_from_raw(raw_val_cand)` evaluated at the current `obs_priv`
    entering this step (using `hc` entering this step), while keeping `hc_new` frozen when sleeping.
    """
    S = obs_actor_gpu.shape[0]
    dev = obs_actor_gpu.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = model.forward_actor_step(obs_actor_gpu, h, z=None)
        raw_val, hc_cand = model.forward_critic_step(obs_priv_gpu, hc, z=None)
        val_now = model.value_from_raw(raw_val)

    aw3 = awake_mask_gpu.view(1, S, 1)
    h_new = torch.where(aw3, h_cand, h)
    hc_new = torch.where(aw3, hc_cand, hc)
    h_use = h_new.squeeze(0)

    l_t = t_logits.float().masked_fill(~tmask_gpu, -1e9)
    at_g = (l_t + g_type).argmax(dim=-1)
    if forced_mask_gpu is not None and forced_at_gpu is not None:
        at_g = torch.where(forced_mask_gpu, forced_at_gpu, at_g)

    arg1_g = torch.zeros((S,), dtype=torch.int64, device=dev)
    arg2_g = torch.zeros((S,), dtype=torch.int64, device=dev)

    need_sub = awake_mask_gpu if forced_mask_gpu is None else (awake_mask_gpu & (~forced_mask_gpu))

    # Pointer verbs (6..=19)
    is_ptr = need_sub & (at_g >= V5_PTR_TYPE_START) & (at_g < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    ptr_idx = torch.nonzero(is_ptr, as_tuple=False).squeeze(-1)
    if ptr_idx.numel() > 0:
        verbs = at_g.index_select(0, ptr_idx) - V5_PTR_TYPE_START
        p_bits = pmask_gpu.index_select(0, ptr_idx).gather(1, verbs.unsqueeze(1)).squeeze(1)
        p_mask = unpack_u32_bits_24(p_bits, bm24)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            p_logits = model.tower_ptr_logits(
                h_use.index_select(0, ptr_idx),
                obs_actor_gpu.index_select(0, ptr_idx),
                verbs,
            )
        p_scores = p_logits.float().masked_fill(~p_mask, -1e9) + g_ptr.index_select(0, ptr_idx)
        arg1_g.index_copy_(0, ptr_idx, p_scores.argmax(dim=-1))

    # Oracle placements (3..=5)
    is_pl = need_sub & (at_g >= 3) & (at_g <= 5)
    pl_idx = torch.nonzero(is_pl, as_tuple=False).squeeze(-1)
    if pl_idx.numel() > 0:
        slots = at_g.index_select(0, pl_idx) - 3
        mids_p = map_ids_gpu.index_select(0, pl_idx)
        pb_sel = cand_bits_gpu.index_select(0, pl_idx).gather(
            1, slots.view(-1, 1, 1).expand(-1, 1, 2)
        ).squeeze(1)
        cmask = unpack_u64_bits_128(pb_sel, bm64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            o_logits = model.oracle_place_logits(
                h_use.index_select(0, pl_idx),
                obs_actor_gpu.index_select(0, pl_idx),
                slots,
                mids_p,
                oracle_keys,
                cand_xy_g,
            )
        o_scores = o_logits.float().masked_fill(~cmask, -1e9) + g_cand.index_select(0, pl_idx)
        arg1_g.index_copy_(0, pl_idx, o_scores.argmax(dim=-1))

    if forced_mask_gpu is not None and forced_arg1_gpu is not None:
        arg1_g = torch.where(forced_mask_gpu, forced_arg1_gpu, arg1_g)

    act_cpu = torch.stack((at_g, arg1_g, arg2_g), dim=0).cpu().numpy()
    return (
        np.ascontiguousarray(act_cpu[0], dtype=np.int64),
        np.ascontiguousarray(act_cpu[1], dtype=np.int64),
        np.ascontiguousarray(act_cpu[2], dtype=np.int64),
        h_new,
        hc_new,
        val_now,
    )


@torch.no_grad()
def _act_v4_crn_step(
    v4_model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    obs_v4_act_gpu: torch.Tensor,       # (S, 994)
    v4_tmask_gpu: torch.Tensor,         # (S, 46) bool
    map_ids_gpu: torch.Tensor,          # (S,) int64
    k_table: torch.Tensor,
    h: torch.Tensor,                    # (1, S, gru_dim)
    bm64: torch.Tensor,
    g_type: torch.Tensor,               # (S, 46)
    g_coarse: torch.Tensor,             # (S, 1200)
    g_fine: torch.Tensor,               # (S, 64)
    amp_dtype: torch.dtype,
    c_bits_scratch: np.ndarray,         # (S, 19) int64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Exact CRN V4 opponent step with Fix #2 frozen action-45 mask (`mask_legacy_action_types`) active.
    """
    S = obs_v4_act_gpu.shape[0]
    dev = obs_v4_act_gpu.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_out, h_new = v4_model.forward_trunk_step(obs_v4_act_gpu, h)

    tmask_eff = v4_model.mask_legacy_action_types(v4_tmask_gpu)
    a_type = (t_logits.float().masked_fill(~tmask_eff, -1e9) + g_type).argmax(dim=-1)
    at_np = np.ascontiguousarray(a_type.cpu().numpy(), dtype=np.int64)
    ac_np = np.zeros((S,), dtype=np.int64)
    af_np = np.zeros((S,), dtype=np.int64)

    pl_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    k_pl = int(pl_np.size)
    if k_pl > 0:
        slots_np = (at_np[pl_np] - 1).astype(np.int64, copy=False)
        env.get_spatial_coarse_bits_into(player_idx, pl_np, slots_np, c_bits_scratch[:k_pl])
        pl_g = torch.from_numpy(pl_np).to(dev, non_blocking=use_cuda)
        slots_g = torch.from_numpy(slots_np).to(dev, non_blocking=use_cuda)
        cb_g = torch.from_numpy(c_bits_scratch[:k_pl]).to(dev, non_blocking=use_cuda)
        h_p = h_out.index_select(0, pl_g)
        mids_p = map_ids_gpu.index_select(0, pl_g)
        c_mask = unpack_u64_bits_1200(cb_g, bm64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            c_logits = v4_model.coarse_logits_for_placements(h_p, slots_g, mids_p, k_table)
        c_act = (c_logits.float().masked_fill(~c_mask, -1e9) + g_coarse.index_select(0, pl_g)).argmax(dim=-1)
        c_act_np = np.ascontiguousarray(c_act.cpu().numpy(), dtype=np.int64)

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, pl_np, slots_np, c_act_np)
        fb_g = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(dev, non_blocking=use_cuda)
        f_mask = unpack_u64_bits_64(fb_g, bm64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            f_logits = v4_model.fine_logits_for_placements(h_p, slots_g, mids_p, c_act, k_table)
        f_act = (f_logits.float().masked_fill(~f_mask, -1e9) + g_fine.index_select(0, pl_g)).argmax(dim=-1)
        f_act_np = np.ascontiguousarray(f_act.cpu().numpy(), dtype=np.int64)

        ac_np[pl_np] = c_act_np
        af_np[pl_np] = f_act_np

    return at_np, ac_np, af_np, h_new


@torch.no_grad()
def harvest_natural_roots_for_opponent(
    opp_name: str,
    v5_model: V5DFAGruPolicy,
    v4_model: SpatialDFAGruPolicy,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
) -> Tuple[Dict[str, List[ProbeRoot]], Dict[str, Any]]:
    """
    Runs clean R1 rollouts of `v5_3c` (P0) vs frozen V4 `opp_model` (P1) on `seeds` (`101001..101120`),
    tracking exact `(h_p0, hc_p0)` AND `h_p1` at every step, and harvests 1 independent root per game
    for each qualifying natural category:
      - `PlaceFarm`                  (R4-R10, tm0[4] == True, cash >= $1,100)
      - `UpgFarmP1_nat_0to1`         (R4-R10, tm0[6] == True on a 0-0 Farm, cash >= $400)
      - `UpgFarmP1_nat_1to2`         (R4-R10, tm0[6] == True on a 1-0 Farm, cash >= $1,500)
      - `LeadDef_DartP1_Spult`       (R8-R10, tm0[6] == True on a 2-x Dart -> 3-x Spike-o-pult)
      - `LeadDef_DartP1_Jugg`        (R8-R10, tm0[6] == True on a 3-x Dart -> 4-x Juggernaut)
      - `LeadDef_PlaceAce`           (R8-R10, tm0[5] == True, cash >= $850)
      - `LeadDef_AceP2_Pineapple`    (R8-R10, tm0[7] == True on an x-0 Ace -> x-1 Exploding Pineapple)
      - `LeadDef_DartP1_TowardSpult` (R8-R10, tm0[6] == True on a 0-x/1-x Dart toward Spike-o-pult)
    """
    B = len(seeds)
    torch.manual_seed(seeds[0] + sum(ord(c) for c in opp_name) * 97)
    env = btdb_env.VecOffsideEnv(
        "data", B, FRAME_SKIP, MAX_TICKS_HARVEST, 0, 0.0, False,
        ["data/maps/offside.toml"], 0, True, False, seeds[0],
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    v4_k_tab = v4_model.encode_coarse_table(sp_tab)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    oracle_keys = v5_model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    o0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    o1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0_np = np.empty((B, 3, 2), dtype=np.uint64)
    c1_np = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.ones((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw0_np = np.ones((B,), dtype=np.uint8)
    aw1_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(
        o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
        obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
    )
    env.reseed_env_opponents(seeds)

    h_p0 = v5_model.init_hidden(B, device, dtype=amp_dtype)
    hc_p0 = v5_model.init_critic_hidden(B, device, dtype=amp_dtype)
    h_p1 = v4_model.init_hidden(B, device, dtype=amp_dtype)

    categories = [
        "PlaceFarm",
        "UpgFarmP1_nat_0to1",
        "UpgFarmP1_nat_1to2",
        "LeadDef_DartP1_Spult",
        "LeadDef_DartP1_Jugg",
        "LeadDef_PlaceAce",
        "LeadDef_AceP2_Pineapple",
        "LeadDef_DartP1_TowardSpult",
    ]
    roots_by_cat: Dict[str, List[ProbeRoot]] = {k: [] for k in categories}
    captured: Dict[str, np.ndarray] = {k: np.zeros(B, dtype=bool) for k in categories}
    # Spread target harvest round gently across R4-R7 for PlaceFarm (with fallback if earlier)
    pf_target_r = np.array([4 + (i % 4) for i in range(B)], dtype=np.int32)
    pf_fallback: List[Optional[ProbeRoot]] = [None] * B

    finished = np.zeros(B, dtype=bool)
    wins = draws = losses = 0
    term_rounds: List[int] = []
    opp_act45_count = 0
    max_steps = (MAX_TICKS_HARVEST // FRAME_SKIP) + 64

    for step in range(max_steps):
        o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
        o0_act = apply_v5_sim2real(o0_priv, v5_s2r_mask)
        o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r_mask)

        # Evaluate P0 actor/critic forward entering this step (for root selection + rollout)
        tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
        pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
        aw0_b = aw0_np > 0
        aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

        # Save pre-step hidden states for any candidate root captured at this step
        h_p0_pre = h_p0
        hc_p0_pre = hc_p0
        h_p1_pre = h_p1

        out5 = act_v5_batch(
            model=v5_model, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=o0_priv, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
            place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b,
            h=h_p0, hc=hc_p0, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
            greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        h_p0_next = out5["h"]
        hc_p0_next = out5["hc"]
        val0_all = out5["val"]  # (B,) float32

        # Check root capture BEFORE stepping simulator
        active_r4_10 = (~finished) & aw0_b & (rnd_np >= 4) & (rnd_np <= 10)
        if active_r4_10.any():
            cand_indices = np.flatnonzero(active_r4_10)
            o0_f32_cpu = o0_priv.float().cpu().numpy()
            tw_all = o0_f32_cpu[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            val0_cpu = val0_all.float().cpu().numpy()

            for i in cand_indices:
                r_i = int(rnd_np[i])
                tw_i = tw_all[i]
                bits_u6 = int(pm0_np[i, 0]) if tm0_np[i, 6] else 0
                bits_u7 = int(pm0_np[i, 1]) if tm0_np[i, 7] else 0

                def _make_root(cat: str, f_at: int, f_a1: int, detail: str) -> ProbeRoot:
                    summ = env.get_env_summary(int(i))
                    return ProbeRoot(
                        opponent=opp_name,
                        category=cat,
                        root_source="natural",
                        seed=int(seeds[i]),
                        round=int(summ["round"]),
                        tick=int(summ["tick"]),
                        cash=float(summ["cash"][0]),
                        eco=float(summ["eco"][0]),
                        lives=int(summ["lives"][0]),
                        opp_lives=int(summ["lives"][1]),
                        map_id=int(mids_np[i]),
                        forced_at=int(f_at),
                        forced_arg1=int(f_a1),
                        forced_detail=detail,
                        snapshot=env.snapshot_env(int(i)),
                        h_p0=h_p0_pre[0, i].detach().float().cpu().clone(),
                        hc_p0=hc_p0_pre[0, i].detach().float().cpu().clone(),
                        h_p1=h_p1_pre[0, i].detach().float().cpu().clone(),
                        v0_harvest=float(val0_cpu[i]),
                        towers_summary=_summarize_towers(tw_i),
                    )

                h_out_i = h_p0_next[0, i : i + 1]
                obs_act_i = o0_act[i : i + 1]

                # 1. PlaceFarm (R4-R10)
                if (not captured["PlaceFarm"][i]) and bool(tm0_np[i, 4]):
                    if r_i >= int(pf_target_r[i]):
                        best_c = _select_best_oracle_cand(
                            v5_model, h_out_i, obs_act_i, 1, int(mids_np[i]),
                            c0_np[i, 1], oracle_keys, cand_xy_g, bm64, device, amp_dtype,
                        )
                        if best_c is not None:
                            captured["PlaceFarm"][i] = True
                            roots_by_cat["PlaceFarm"].append(
                                _make_root("PlaceFarm", 4, best_c, f"PlaceFarm(cand={best_c})")
                            )
                            pf_fallback[i] = None
                    elif pf_fallback[i] is None:
                        best_c = _select_best_oracle_cand(
                            v5_model, h_out_i, obs_act_i, 1, int(mids_np[i]),
                            c0_np[i, 1], oracle_keys, cand_xy_g, bm64, device, amp_dtype,
                        )
                        if best_c is not None:
                            pf_fallback[i] = _make_root("PlaceFarm", 4, best_c, f"PlaceFarm(cand={best_c})")

                # 2. Natural UpgFarmP1 (0->1 and 1->2 separately!)
                if bits_u6 != 0:
                    f0_slots: List[int] = []
                    f1_slots: List[int] = []
                    d_spult_slots: List[int] = []
                    d_jugg_slots: List[int] = []
                    d_toward_slots: List[int] = []
                    for s in range(NUM_TOWER_SLOTS):
                        if not ((bits_u6 >> s) & 1):
                            continue
                        if tw_i[s, 0] <= 0.5:
                            continue
                        p1t = int(round(float(tw_i[s, 6]) * 4.0))
                        if tw_i[s, 2] > 0.5:  # Farm
                            if p1t == 0:
                                f0_slots.append(s)
                            elif p1t == 1:
                                f1_slots.append(s)
                        elif tw_i[s, 1] > 0.5 and 8 <= r_i <= 10:  # Dart in R8-R10
                            if p1t == 2:
                                d_spult_slots.append(s)
                            elif p1t == 3:
                                d_jugg_slots.append(s)
                            elif p1t in (0, 1):
                                d_toward_slots.append(s)

                    if f0_slots and not captured["UpgFarmP1_nat_0to1"][i]:
                        sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 0, f0_slots, device, amp_dtype)
                        captured["UpgFarmP1_nat_0to1"][i] = True
                        roots_by_cat["UpgFarmP1_nat_0to1"].append(
                            _make_root("UpgFarmP1_nat_0to1", 6, sl, f"UpgFarmP1(0-0->1-0,slot={sl})")
                        )
                    if f1_slots and not captured["UpgFarmP1_nat_1to2"][i]:
                        sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 0, f1_slots, device, amp_dtype)
                        captured["UpgFarmP1_nat_1to2"][i] = True
                        roots_by_cat["UpgFarmP1_nat_1to2"].append(
                            _make_root("UpgFarmP1_nat_1to2", 6, sl, f"UpgFarmP1(1-0->2-0,slot={sl})")
                        )
                    if d_spult_slots and not captured["LeadDef_DartP1_Spult"][i]:
                        sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 0, d_spult_slots, device, amp_dtype)
                        captured["LeadDef_DartP1_Spult"][i] = True
                        roots_by_cat["LeadDef_DartP1_Spult"].append(
                            _make_root("LeadDef_DartP1_Spult", 6, sl, f"UpgDartP1(2-x->3-x_Spult,slot={sl})")
                        )
                    if d_jugg_slots and not captured["LeadDef_DartP1_Jugg"][i]:
                        sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 0, d_jugg_slots, device, amp_dtype)
                        captured["LeadDef_DartP1_Jugg"][i] = True
                        roots_by_cat["LeadDef_DartP1_Jugg"].append(
                            _make_root("LeadDef_DartP1_Jugg", 6, sl, f"UpgDartP1(3-x->4-x_Jugg,slot={sl})")
                        )
                    if d_toward_slots and not captured["LeadDef_DartP1_TowardSpult"][i]:
                        sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 0, d_toward_slots, device, amp_dtype)
                        p1t = int(round(float(tw_i[sl, 6]) * 4.0))
                        captured["LeadDef_DartP1_TowardSpult"][i] = True
                        roots_by_cat["LeadDef_DartP1_TowardSpult"].append(
                            _make_root(
                                "LeadDef_DartP1_TowardSpult", 6, sl,
                                f"UpgDartP1({p1t}-x->{p1t+1}-x_TowardSpult,slot={sl})",
                            )
                        )

                # 3. R8-R10 PlaceAce & AceP2 Pineapple
                if 8 <= r_i <= 10:
                    if (not captured["LeadDef_PlaceAce"][i]) and bool(tm0_np[i, 5]):
                        best_c = _select_best_oracle_cand(
                            v5_model, h_out_i, obs_act_i, 2, int(mids_np[i]),
                            c0_np[i, 2], oracle_keys, cand_xy_g, bm64, device, amp_dtype,
                        )
                        if best_c is not None:
                            captured["LeadDef_PlaceAce"][i] = True
                            roots_by_cat["LeadDef_PlaceAce"].append(
                                _make_root("LeadDef_PlaceAce", 5, best_c, f"PlaceAce(cand={best_c})")
                            )
                    if bits_u7 != 0 and not captured["LeadDef_AceP2_Pineapple"][i]:
                        ace_p2_slots: List[int] = []
                        for s in range(NUM_TOWER_SLOTS):
                            if ((bits_u7 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 3] > 0.5:
                                p2t = int(round(float(tw_i[s, 7]) * 4.0))
                                if p2t == 0:
                                    ace_p2_slots.append(s)
                        if ace_p2_slots:
                            sl = _select_best_ptr_slot(v5_model, h_out_i, obs_act_i, 1, ace_p2_slots, device, amp_dtype)
                            captured["LeadDef_AceP2_Pineapple"][i] = True
                            roots_by_cat["LeadDef_AceP2_Pineapple"].append(
                                _make_root("LeadDef_AceP2_Pineapple", 7, sl, f"UpgAceP2(x-0->x-1_Pineapple,slot={sl})")
                            )

        # P1 V4 opponent step (with Fix #2 mask inside act_spatial_batch!)
        env.get_spatial_type_masks_into(1, v4_tm_np)
        v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
        at4, ac4, af4, _, _, _, _, _, h_p1_next, _, _ = act_spatial_batch(
            v4_model, env, 1, None, o1_act, v4_tm_g, None, mi_g,
            v4_k_tab, h_p1, bm64, greedy=False, amp_dtype=amp_dtype,
        )
        opp_act45_count += int(np.sum((~finished) & (at4 == 45)))

        h_p0, hc_p0, h_p1 = h_p0_next, hc_p0_next, h_p1_next

        env.step_mixed_v4_v5_into_bf16(
            True, False,
            out5["at_np"], out5["arg1_np"], out5["arg2_np"],
            at4, ac4, af4,
            o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
            rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
            place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )

        d_mask = done_np > 0.5
        if d_mask.any():
            just = d_mask & (~finished)
            for i in np.flatnonzero(just):
                finished[i] = True
                term_rounds.append(int(rnd_np[i]))
                wc = int(win_np[i])
                if wc > 0:
                    wins += 1
                elif wc < 0:
                    losses += 1
                else:
                    draws += 1
            dg = torch.from_numpy(d_mask).to(device)
            h_p0[:, dg, :] = 0.0
            hc_p0[:, dg, :] = 0.0
            h_p1[:, dg, :] = 0.0
        if finished.all():
            break

    # Add PlaceFarm fallbacks for games that qualified earlier than target_r but never again at >= target_r
    for i in range(B):
        if (not captured["PlaceFarm"][i]) and pf_fallback[i] is not None:
            roots_by_cat["PlaceFarm"].append(pf_fallback[i])

    # Verify Fix #2 on legacy 45-action models
    orig_nt = int(getattr(v4_model, "orig_num_types", SPATIAL_NUM_TYPES))
    if orig_nt <= 45:
        assert opp_act45_count == 0, f"Fix #2 violated: {opp_name} fired action 45 {opp_act45_count} times!"

    baseline_summary = {
        "opponent": opp_name,
        "n_games": int(B),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wr_pct": round(100.0 * (wins + 0.5 * draws) / max(B, 1), 2),
        "avg_round": round(float(np.mean(term_rounds)) if term_rounds else 0.0, 2),
        "opp_orig_num_types": orig_nt,
        "opp_act45_count": int(opp_act45_count),
        "harvested_counts": {k: len(v) for k, v in roots_by_cat.items()},
    }
    return roots_by_cat, baseline_summary


@torch.no_grad()
def harvest_chained_farm_upgrade_roots(
    opp_name: str,
    parent_roots: List[ProbeRoot],
    target_tier: int,               # 0 => 0-0->1-0 (chained from PlaceFarm), 1 => 1-0->2-0 (chained from 0->1)
    category_name: str,
    v5_model: V5DFAGruPolicy,
    v4_model: SpatialDFAGruPolicy,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    seed_offset: int,
) -> List[ProbeRoot]:
    """
    Starting from `parent_roots` (each with exact synced `(h_p0, hc_p0, h_p1)`), forces the parent
    Farm action at step 0, then continues autonomously (real `v5_3c` vs real `v4_model`) until the
    first awake P0 state in R4-R10 where `UpgFarmP1(target_tier -> target_tier+1)` is legal.
    Snapshots that state with exact synced `(h_p0, hc_p0, h_p1)` for paired CRN probing.
    """
    B = len(parent_roots)
    if B == 0:
        return []

    torch.manual_seed(seed_offset)
    env = btdb_env.VecOffsideEnv(
        "data", B, FRAME_SKIP, MAX_TICKS_HARVEST, 0, 0.0, False,
        ["data/maps/offside.toml"], 0, True, False, seed_offset,
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
    v4_k_tab = v4_model.encode_coarse_table(sp_tab)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    oracle_keys = v5_model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    env.restore_groups_from_snapshots([rt.snapshot for rt in parent_roots], 1)

    o0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    o1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    c0_np = np.empty((B, 3, 2), dtype=np.uint64)
    c1_np = np.empty((B, 3, 2), dtype=np.uint64)
    v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.array([rt.round for rt in parent_roots], dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw0_np = np.ones((B,), dtype=np.uint8)
    aw1_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.extract_obs_v5_into_bf16(
        o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
        obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
    )

    h_p0 = torch.stack([rt.h_p0 for rt in parent_roots], dim=0).unsqueeze(0).to(device, dtype=amp_dtype)
    hc_p0 = torch.stack([rt.hc_p0 for rt in parent_roots], dim=0).unsqueeze(0).to(device, dtype=amp_dtype)
    h_p1 = torch.stack([rt.h_p1 for rt in parent_roots], dim=0).unsqueeze(0).to(device, dtype=amp_dtype)

    forced_at0 = np.array([rt.forced_at for rt in parent_roots], dtype=np.int64)
    forced_a10 = np.array([rt.forced_arg1 for rt in parent_roots], dtype=np.int64)
    forced_a20 = np.zeros((B,), dtype=np.int64)

    done_or_cap = np.zeros(B, dtype=bool)
    out_roots: List[ProbeRoot] = []

    for step in range(2500):
        if done_or_cap.all():
            break

        o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
        o0_act = apply_v5_sim2real(o0_priv, v5_s2r_mask)
        o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r_mask)

        tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
        pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
        aw0_b = aw0_np > 0
        aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

        h_p0_pre = h_p0
        hc_p0_pre = hc_p0
        h_p1_pre = h_p1

        out5 = act_v5_batch(
            model=v5_model, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=o0_priv, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
            place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b,
            h=h_p0, hc=hc_p0, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
            oracle_static_keys=oracle_keys, oracle_cand_xy=cand_xy_g,
            greedy=False, compute_logp=False, amp_dtype=amp_dtype,
        )
        h_p0_next = out5["h"]
        hc_p0_next = out5["hc"]
        val0_all = out5["val"]

        if step == 0:
            at0_use, a10_use, a20_use = forced_at0, forced_a10, forced_a20
        else:
            at0_use, a10_use, a20_use = out5["at_np"], out5["arg1_np"], out5["arg2_np"]
            cand_mask = (~done_or_cap) & aw0_b & (rnd_np >= 4) & (rnd_np <= 10) & tm0_np[:, 6]
            if cand_mask.any():
                o0_f32_cpu = o0_priv.float().cpu().numpy()
                tw_all = o0_f32_cpu[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                val0_cpu = val0_all.float().cpu().numpy()
                for i in np.flatnonzero(cand_mask):
                    bits_u6 = int(pm0_np[i, 0])
                    tw_i = tw_all[i]
                    slots: List[int] = []
                    for s in range(NUM_TOWER_SLOTS):
                        if ((bits_u6 >> s) & 1) and tw_i[s, 0] > 0.5 and tw_i[s, 2] > 0.5:
                            p1t = int(round(float(tw_i[s, 6]) * 4.0))
                            if p1t == target_tier:
                                slots.append(s)
                    if slots:
                        sl = _select_best_ptr_slot(
                            v5_model, h_p0_next[0, i : i + 1], o0_act[i : i + 1], 0, slots, device, amp_dtype
                        )
                        summ = env.get_env_summary(int(i))
                        done_or_cap[i] = True
                        out_roots.append(
                            ProbeRoot(
                                opponent=opp_name,
                                category=category_name,
                                root_source="chained",
                                seed=parent_roots[i].seed,
                                round=int(summ["round"]),
                                tick=int(summ["tick"]),
                                cash=float(summ["cash"][0]),
                                eco=float(summ["eco"][0]),
                                lives=int(summ["lives"][0]),
                                opp_lives=int(summ["lives"][1]),
                                map_id=int(mids_np[i]),
                                forced_at=6,
                                forced_arg1=sl,
                                forced_detail=f"UpgFarmP1({target_tier}-0->{target_tier+1}-0,slot={sl})",
                                snapshot=env.snapshot_env(int(i)),
                                h_p0=h_p0_pre[0, i].detach().float().cpu().clone(),
                                hc_p0=hc_p0_pre[0, i].detach().float().cpu().clone(),
                                h_p1=h_p1_pre[0, i].detach().float().cpu().clone(),
                                v0_harvest=float(val0_cpu[i]),
                                towers_summary=_summarize_towers(tw_i),
                            )
                        )
            # Mark any game that passed R10 as done
            done_or_cap |= (rnd_np > 10)
            if done_or_cap.all():
                break

        env.get_spatial_type_masks_into(1, v4_tm_np)
        v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
        at4, ac4, af4, _, _, _, _, _, h_p1_next, _, _ = act_spatial_batch(
            v4_model, env, 1, None, o1_act, v4_tm_g, None, mi_g,
            v4_k_tab, h_p1, bm64, greedy=False, amp_dtype=amp_dtype,
        )
        h_p0, hc_p0, h_p1 = h_p0_next, hc_p0_next, h_p1_next

        env.step_mixed_v4_v5_into_bf16(
            True, False,
            at0_use, a10_use, a20_use,
            at4, ac4, af4,
            o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
            rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
            place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )
        d_mask = done_np > 0.5
        if d_mask.any():
            done_or_cap |= d_mask

    return out_roots


@torch.no_grad()
def evaluate_roots_paired_crn(
    roots: List[ProbeRoot],
    v5_model: V5DFAGruPolicy,
    v4_model: SpatialDFAGruPolicy,
    R: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    base_seed: int,
    chunk_roots: int = 64,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Runs exact paired CRN rollouts (Control arm vs Forced arm, `R` paired rollouts per root)
    to terminal for every root in `roots`.
    """
    if not roots:
        return [], {}

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    orig_nt = int(getattr(v4_model, "orig_num_types", SPATIAL_NUM_TYPES))

    root_records: List[Dict[str, Any]] = []
    ctrl_step0_actions: Counter[str] = Counter()
    total_opp_act45 = 0
    max_v0_drift = 0.0

    for ch_start in range(0, len(roots), chunk_roots):
        batch = roots[ch_start : ch_start + chunk_roots]
        B = len(batch)
        G = 2 * R          # arm 0 = Control, arm 1 = Forced for each r in 0..R-1
        S = B * G

        env = btdb_env.VecOffsideEnv(
            "data", S, FRAME_SKIP, MAX_TICKS_ROLLOUT, 0, 0.0, False,
            ["data/maps/offside.toml"], 0, True, False, base_seed + ch_start * 13,
        )
        env.set_disable_reserve(True)
        env.set_wait1_only(False)

        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        v4_k_tab = v4_model.encode_coarse_table(sp_tab)
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        oracle_keys = v5_model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        env.restore_groups_from_snapshots([rt.snapshot for rt in batch], G)

        o0_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        o1_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
        c0_np = np.empty((S, 3, 2), dtype=np.uint64)
        c1_np = np.empty((S, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((S, SPATIAL_NUM_TYPES), dtype=np.bool_)
        c_bits_scratch = np.empty((S, SPATIAL_WORDS), dtype=np.int64)
        rew_np = np.empty((S,), dtype=np.float32)
        done_np = np.empty((S,), dtype=np.float32)
        rnd_np = np.repeat(np.array([rt.round for rt in batch], dtype=np.int32), G)
        win_np = np.empty((S,), dtype=np.int32)
        aw0_np = np.ones((S,), dtype=np.uint8)
        aw1_np = np.ones((S,), dtype=np.uint8)
        mids_np = np.empty((S,), dtype=np.int64)

        env.extract_obs_v5_into_bf16(
            o0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=c0_np,
            obs_p1=o1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=c1_np, map_ids=mids_np,
        )

        # Verify legality of forced action at every root slot
        for b_i, rt in enumerate(batch):
            s0 = b_i * G
            assert bool(tm0_np[s0, rt.forced_at]), (
                f"Forced action {rt.forced_at} ({rt.forced_detail}) not legal after snapshot restore!"
            )
            if rt.forced_at in (3, 4, 5):
                slot_k = rt.forced_at - 3
                word = rt.forced_arg1 // 64
                bit = rt.forced_arg1 % 64
                assert (int(c0_np[s0, slot_k, word]) >> bit) & 1, f"Forced oracle cand {rt.forced_arg1} illegal!"
            elif V5_PTR_TYPE_START <= rt.forced_at < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
                verb = rt.forced_at - V5_PTR_TYPE_START
                assert (int(pm0_np[s0, verb]) >> rt.forced_arg1) & 1, f"Forced ptr slot {rt.forced_arg1} illegal!"

        h_p0 = torch.stack([rt.h_p0 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        hc_p0 = torch.stack([rt.hc_p0 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)
        h_p1 = torch.stack([rt.h_p1 for rt in batch], dim=0).unsqueeze(0).to(device, dtype=amp_dtype).repeat_interleave(G, dim=1)

        # Forced mask & forced actions at step 0: arm 1 is odd slots
        arm_is_forced = torch.zeros((B, R, 2), dtype=torch.bool, device=device)
        arm_is_forced[:, :, 1] = True
        forced_mask_g = arm_is_forced.reshape(S)
        forced_at_g = torch.tensor([rt.forced_at for rt in batch], dtype=torch.int64, device=device).repeat_interleave(G)
        forced_a1_g = torch.tensor([rt.forced_arg1 for rt in batch], dtype=torch.int64, device=device).repeat_interleave(G)

        gen = torch.Generator(device=device)
        gen.manual_seed(base_seed + ch_start * 1009 + 77)

        ep_done = np.zeros(S, dtype=bool)
        term_score = np.full(S, 0.5, dtype=np.float64)
        term_win_code = np.zeros(S, dtype=np.int32)
        term_round = np.zeros(S, dtype=np.int32)
        max_round = np.repeat(np.array([rt.round for rt in batch], dtype=np.int32), G)
        post_upg_farm_p1 = np.zeros(S, dtype=np.int32)
        total_upg_farm_p1 = np.zeros(S, dtype=np.int32)
        max_farms_20 = np.zeros(S, dtype=np.int32)
        max_farms_any = np.zeros(S, dtype=np.int32)

        v_at_step: Dict[int, np.ndarray] = {}
        ctrl_at0_np: Optional[np.ndarray] = None
        ctrl_a10_np: Optional[np.ndarray] = None

        max_steps = (MAX_TICKS_ROLLOUT // FRAME_SKIP) + 64
        for step in range(max_steps):
            o0_priv = torch.from_numpy(o0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(o1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            o0_act = apply_v5_sim2real(o0_priv, v5_s2r_mask)
            o1_act = apply_v4_sim2real(v5_obs_to_v4_obs(o1_priv), v4_s2r_mask)

            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            pb0_g = torch.from_numpy(c0_np.view(np.int64)).to(device, non_blocking=True)
            aw0_b = aw0_np > 0
            aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

            # Shared CRN Gumbel noise per (b, r), broadcast identically to arm=0 and arm=1!
            g0_t = _gumbel_noise((B, R, 1, V5_NUM_TYPES), device, gen).expand(B, R, 2, V5_NUM_TYPES).reshape(S, V5_NUM_TYPES)
            g0_p = _gumbel_noise((B, R, 1, NUM_TOWER_SLOTS), device, gen).expand(B, R, 2, NUM_TOWER_SLOTS).reshape(S, NUM_TOWER_SLOTS)
            g0_c = _gumbel_noise((B, R, 1, 128), device, gen).expand(B, R, 2, 128).reshape(S, 128)

            at0_np, a10_np, a20_np, h_p0, hc_p0, val_now = _act_v5_crn_step(
                model=v5_model,
                obs_actor_gpu=o0_act,
                obs_priv_gpu=o0_priv,
                tmask_gpu=tm0_g,
                pmask_gpu=pm0_g,
                cand_bits_gpu=pb0_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g,
                h=h_p0,
                hc=hc_p0,
                oracle_keys=oracle_keys,
                cand_xy_g=cand_xy_g,
                bm64=bm64,
                bm24=bm24,
                g_type=g0_t,
                g_ptr=g0_p,
                g_cand=g0_c,
                amp_dtype=amp_dtype,
                forced_mask_gpu=forced_mask_g if step == 0 else None,
                forced_at_gpu=forced_at_g if step == 0 else None,
                forced_arg1_gpu=forced_a1_g if step == 0 else None,
            )

            # Record critic snapshots at steps 0, 1, 5, 20, 60 (using terminal outcome if already ended)
            if step in (0, 1, 5, 20, 60):
                vn_cpu = val_now.float().cpu().numpy().astype(np.float64)
                v_at_step[step] = np.where(ep_done, term_score, vn_cpu)
                if step == 0:
                    ctrl_at0_np = at0_np.copy()
                    ctrl_a10_np = a10_np.copy()
                    v0_arr = v_at_step[0].reshape(B, R, 2)
                    # Check exact equality between ctrl & forced at step 0, and vs harvested V0
                    assert float(np.max(np.abs(v0_arr[:, :, 1] - v0_arr[:, :, 0]))) < 1e-5
                    for b_i, rt in enumerate(batch):
                        max_v0_drift = max(max_v0_drift, abs(float(v0_arr[b_i, 0, 0]) - rt.v0_harvest))

            # Track farm telemetry on active slots
            active = ~ep_done
            if active.any():
                tw = o0_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].view(S, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
                is_farm = (tw[..., 0] > 0.5) & (tw[..., 2] > 0.5)
                p1_tier = torch.round(tw[..., 6] * 4.0)
                is_f20 = is_farm & (p1_tier >= 2.0)
                cur_f = is_farm.sum(dim=-1).cpu().numpy().astype(np.int32)
                cur_f20 = is_f20.sum(dim=-1).cpu().numpy().astype(np.int32)
                np.maximum(max_farms_any, cur_f * active, out=max_farms_any)
                np.maximum(max_farms_20, cur_f20 * active, out=max_farms_20)

                upg_idx = np.flatnonzero(active & aw0_b & (at0_np == 6))
                if upg_idx.size > 0:
                    slots = np.clip(a10_np[upg_idx], 0, NUM_TOWER_SLOTS - 1)
                    is_farm_cpu = is_farm.cpu().numpy()
                    hits = upg_idx[is_farm_cpu[upg_idx, slots]]
                    if hits.size > 0:
                        total_upg_farm_p1[hits] += 1
                        if step > 0:
                            post_upg_farm_p1[hits] += 1

            # P1 V4 opponent CRN step (shared across arm=0 and arm=1!)
            env.get_spatial_type_masks_into(1, v4_tm_np)
            v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
            g1_t = _gumbel_noise((B, R, 1, SPATIAL_NUM_TYPES), device, gen).expand(B, R, 2, SPATIAL_NUM_TYPES).reshape(S, SPATIAL_NUM_TYPES)
            g1_c = _gumbel_noise((B, R, 1, 1200), device, gen).expand(B, R, 2, 1200).reshape(S, 1200)
            g1_f = _gumbel_noise((B, R, 1, 64), device, gen).expand(B, R, 2, 64).reshape(S, 64)

            at1_np, a11_np, a21_np, h_p1 = _act_v4_crn_step(
                v4_model=v4_model, env=env, player_idx=1,
                obs_v4_act_gpu=o1_act, v4_tmask_gpu=v4_tm_g, map_ids_gpu=mi_g,
                k_table=v4_k_tab, h=h_p1, bm64=bm64,
                g_type=g1_t, g_coarse=g1_c, g_fine=g1_f,
                amp_dtype=amp_dtype, c_bits_scratch=c_bits_scratch,
            )
            total_opp_act45 += int(np.sum((~ep_done) & (at1_np == 45)))

            env.step_mixed_v4_v5_into_bf16(
                True, False,
                at0_np, a10_np, a20_np,
                at1_np, a11_np, a21_np,
                o0_np, tm0_np, pm0_np, o1_np, tm1_np, pm1_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                place_mode="oracle_ptr", cand_bits_p0=c0_np, cand_bits_p1=c1_np, map_ids=mids_np,
            )

            act_now = ~ep_done
            max_round[act_now] = np.maximum(max_round[act_now], rnd_np[act_now])
            d_mask = done_np > 0.5
            if d_mask.any():
                just = d_mask & (~ep_done)
                for idx_d in np.flatnonzero(just):
                    ep_done[idx_d] = True
                    tr = int(rnd_np[idx_d])
                    term_round[idx_d] = tr
                    max_round[idx_d] = max(int(max_round[idx_d]), tr)
                    wc = int(win_np[idx_d])
                    term_win_code[idx_d] = wc
                    term_score[idx_d] = 1.0 if wc > 0 else (0.0 if wc < 0 else 0.5)
                dg = torch.from_numpy(d_mask).to(device)
                h_p0[:, dg, :] = 0.0
                hc_p0[:, dg, :] = 0.0
                h_p1[:, dg, :] = 0.0

            if ep_done.all():
                # Fill any remaining critic checkpoints >= current step with terminal outcome
                for ck_s in (1, 5, 20, 60):
                    if ck_s not in v_at_step:
                        v_at_step[ck_s] = term_score.copy()
                break

        assert ep_done.all(), f"Not all paired CRN rollouts terminated within {max_steps} steps!"
        if orig_nt <= 45:
            assert total_opp_act45 == 0, f"Fix #2 violated during CRN rollout: act45={total_opp_act45}"

        # Unpack per-root results (B, R, 2)
        sc = term_score.reshape(B, R, 2)
        wc_arr = term_win_code.reshape(B, R, 2)
        tr_arr = term_round.reshape(B, R, 2)
        mr_arr = max_round.reshape(B, R, 2)
        p_uf = post_upg_farm_p1.reshape(B, R, 2)
        t_uf = total_upg_farm_p1.reshape(B, R, 2)
        mf20 = max_farms_20.reshape(B, R, 2)
        mfa = max_farms_any.reshape(B, R, 2)
        v0_a = v_at_step[0].reshape(B, R, 2)
        v1_a = v_at_step[1].reshape(B, R, 2)
        v5_a = v_at_step[5].reshape(B, R, 2)
        v20_a = v_at_step[20].reshape(B, R, 2)
        v60_a = v_at_step[60].reshape(B, R, 2)
        cat0 = ctrl_at0_np.reshape(B, R, 2)[:, :, 0]
        ca10 = ctrl_a10_np.reshape(B, R, 2)[:, :, 0]

        for b_i, rt in enumerate(batch):
            same_type = [bool(int(cat0[b_i, r]) == rt.forced_at) for r in range(R)]
            same_exact = [
                bool(int(cat0[b_i, r]) == rt.forced_at and int(ca10[b_i, r]) == rt.forced_arg1)
                for r in range(R)
            ]
            c_names = [V5_ACTION_NAMES[int(cat0[b_i, r])] for r in range(R)]
            for nm in c_names:
                ctrl_step0_actions[nm] += 1

            sc_ctrl = float(np.mean(sc[b_i, :, 0]))
            sc_forc = float(np.mean(sc[b_i, :, 1]))
            v0_m = float(np.mean(v0_a[b_i, :, 0]))
            v1_c = float(np.mean(v1_a[b_i, :, 0]))
            v1_f = float(np.mean(v1_a[b_i, :, 1]))
            v5_c = float(np.mean(v5_a[b_i, :, 0]))
            v5_f = float(np.mean(v5_a[b_i, :, 1]))
            v20_c = float(np.mean(v20_a[b_i, :, 0]))
            v20_f = float(np.mean(v20_a[b_i, :, 1]))
            v60_c = float(np.mean(v60_a[b_i, :, 0]))
            v60_f = float(np.mean(v60_a[b_i, :, 1]))

            root_records.append(
                {
                    "opponent": rt.opponent,
                    "category": rt.category,
                    "root_source": rt.root_source,
                    "seed": rt.seed,
                    "round": rt.round,
                    "tick": rt.tick,
                    "cash": round(rt.cash, 1),
                    "eco": round(rt.eco, 1),
                    "lives": rt.lives,
                    "opp_lives": rt.opp_lives,
                    "forced_at": rt.forced_at,
                    "forced_action_name": V5_ACTION_NAMES[rt.forced_at],
                    "forced_arg1": rt.forced_arg1,
                    "forced_detail": rt.forced_detail,
                    "towers_summary": rt.towers_summary,
                    "R": R,
                    "ctrl_step0_actions": c_names,
                    "ctrl_same_type_frac": float(np.mean(same_type)),
                    "ctrl_same_exact_frac": float(np.mean(same_exact)),
                    "score_ctrl": sc_ctrl,
                    "score_forced": sc_forc,
                    "delta_wr": sc_forc - sc_ctrl,
                    "ctrl_wdl": [
                        int(np.sum(wc_arr[b_i, :, 0] > 0)),
                        int(np.sum(wc_arr[b_i, :, 0] == 0)),
                        int(np.sum(wc_arr[b_i, :, 0] < 0)),
                    ],
                    "forced_wdl": [
                        int(np.sum(wc_arr[b_i, :, 1] > 0)),
                        int(np.sum(wc_arr[b_i, :, 1] == 0)),
                        int(np.sum(wc_arr[b_i, :, 1] < 0)),
                    ],
                    "avg_r_ctrl": float(np.mean(tr_arr[b_i, :, 0])),
                    "avg_r_forced": float(np.mean(tr_arr[b_i, :, 1])),
                    "delta_avg_r": float(np.mean(tr_arr[b_i, :, 1] - tr_arr[b_i, :, 0])),
                    "r20_ctrl": float(np.mean(mr_arr[b_i, :, 0] >= 20)),
                    "r20_forced": float(np.mean(mr_arr[b_i, :, 1] >= 20)),
                    "post_upg_farm_p1_ctrl": float(np.mean(p_uf[b_i, :, 0])),
                    "post_upg_farm_p1_forced": float(np.mean(p_uf[b_i, :, 1])),
                    "total_upg_farm_p1_ctrl": float(np.mean(t_uf[b_i, :, 0])),
                    "total_upg_farm_p1_forced": float(np.mean(t_uf[b_i, :, 1])),
                    "max_farms_20_ctrl": float(np.mean(mf20[b_i, :, 0])),
                    "max_farms_20_forced": float(np.mean(mf20[b_i, :, 1])),
                    "max_farms_any_ctrl": float(np.mean(mfa[b_i, :, 0])),
                    "max_farms_any_forced": float(np.mean(mfa[b_i, :, 1])),
                    "v0": v0_m,
                    "v1_ctrl": v1_c,
                    "v1_forced": v1_f,
                    "dV1": v1_f - v1_c,
                    "v5_ctrl": v5_c,
                    "v5_forced": v5_f,
                    "dV5": v5_f - v5_c,
                    "dV20": v20_f - v20_c,
                    "dV60": v60_f - v60_c,
                }
            )

    # Aggregate cell summary
    n_roots = len(root_records)
    d_wr = np.array([r["delta_wr"] for r in root_records], dtype=np.float64)
    sc_c = np.array([r["score_ctrl"] for r in root_records], dtype=np.float64)
    sc_f = np.array([r["score_forced"] for r in root_records], dtype=np.float64)
    d_r = np.array([r["delta_avg_r"] for r in root_records], dtype=np.float64)
    dv1 = np.array([r["dV1"] for r in root_records], dtype=np.float64)
    dv5 = np.array([r["dV5"] for r in root_records], dtype=np.float64)
    dv20 = np.array([r["dV20"] for r in root_records], dtype=np.float64)
    dv60 = np.array([r["dV60"] for r in root_records], dtype=np.float64)
    v0 = np.array([r["v0"] for r in root_records], dtype=np.float64)

    boot_base = base_seed + n_roots * 17
    dwr_m, dwr_lo, dwr_hi = _bootstrap_mean_ci(d_wr * 100.0, BOOT_RESAMPLES, boot_base + 1)
    scc_m, scc_lo, scc_hi = _bootstrap_mean_ci(sc_c * 100.0, BOOT_RESAMPLES, boot_base + 2)
    scf_m, scf_lo, scf_hi = _bootstrap_mean_ci(sc_f * 100.0, BOOT_RESAMPLES, boot_base + 3)
    dr_m, dr_lo, dr_hi = _bootstrap_mean_ci(d_r, BOOT_RESAMPLES, boot_base + 4)
    dv1_m, dv1_lo, dv1_hi = _bootstrap_mean_ci(dv1, BOOT_RESAMPLES, boot_base + 5)
    dv5_m, dv5_lo, dv5_hi = _bootstrap_mean_ci(dv5, BOOT_RESAMPLES, boot_base + 6)
    dv20_m, _, _ = _bootstrap_mean_ci(dv20, BOOT_RESAMPLES, boot_base + 7)
    dv60_m, _, _ = _bootstrap_mean_ci(dv60, BOOT_RESAMPLES, boot_base + 8)

    r_dv1, rho_dv1 = _pearson_and_spearman(dv1, d_wr)
    r_dv5, rho_dv5 = _pearson_and_spearman(dv5, d_wr)
    r_dv20, rho_dv20 = _pearson_and_spearman(dv20, d_wr)
    r_dv60, rho_dv60 = _pearson_and_spearman(dv60, d_wr)

    c_w = sum(r["ctrl_wdl"][0] for r in root_records)
    c_d = sum(r["ctrl_wdl"][1] for r in root_records)
    c_l = sum(r["ctrl_wdl"][2] for r in root_records)
    f_w = sum(r["forced_wdl"][0] for r in root_records)
    f_d = sum(r["forced_wdl"][1] for r in root_records)
    f_l = sum(r["forced_wdl"][2] for r in root_records)

    # Decision Rule Verdict
    if dwr_lo > 0.0:
        if abs(dv1_m) < 0.01 and abs(dv5_m) < 0.01:
            verdict = "Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV ~ 0)"
        elif dv1_m <= 0.0 and dv5_m <= 0.0:
            verdict = "Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV <= 0)"
        else:
            verdict = "Actor/exploration bottleneck (True ΔWR > 0 and Critic ΔV > 0)"
    elif dwr_hi < 0.0:
        verdict = "Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)"
    elif dwr_m > 0.5:
        if abs(dv1_m) < 0.01 and abs(dv5_m) < 0.01:
            verdict = "Weak/noisy positive (CI crosses 0) + Critic ΔV ~ 0"
        else:
            verdict = "Weak/noisy positive (CI crosses 0)"
    else:
        if scc_m >= 95.0:
            verdict = "Missing follow-up play / ceiling-saturated (True ΔWR <= 0; Ctrl already >=95%)"
        else:
            verdict = "Missing follow-up play (True ΔWR <= 0)"

    summary = {
        "opponent": roots[0].opponent,
        "category": roots[0].category,
        "root_source": roots[0].root_source,
        "n_roots": n_roots,
        "R": R,
        "games_per_arm": n_roots * R,
        "mean_root_round": round(float(np.mean([r["round"] for r in root_records])), 2),
        "mean_root_cash": round(float(np.mean([r["cash"] for r in root_records])), 1),
        "ctrl_wdl": f"{c_w}-{c_d}-{c_l}",
        "forced_wdl": f"{f_w}-{f_d}-{f_l}",
        "ctrl_wr_pct": round(scc_m, 2),
        "ctrl_wr_ci": [round(scc_lo, 2), round(scc_hi, 2)],
        "forced_wr_pct": round(scf_m, 2),
        "forced_wr_ci": [round(scf_lo, 2), round(scf_hi, 2)],
        "delta_wr_pp": round(dwr_m, 2),
        "delta_wr_ci_pp": [round(dwr_lo, 2), round(dwr_hi, 2)],
        "paired_root_gt_eq_lt": [
            int(np.sum(d_wr > 1e-9)),
            int(np.sum(np.abs(d_wr) <= 1e-9)),
            int(np.sum(d_wr < -1e-9)),
        ],
        "avg_r_ctrl": round(float(np.mean([r["avg_r_ctrl"] for r in root_records])), 2),
        "avg_r_forced": round(float(np.mean([r["avg_r_forced"] for r in root_records])), 2),
        "delta_avg_r": round(dr_m, 2),
        "delta_avg_r_ci": [round(dr_lo, 2), round(dr_hi, 2)],
        "r20_ctrl_pct": round(100.0 * float(np.mean([r["r20_ctrl"] for r in root_records])), 2),
        "r20_forced_pct": round(100.0 * float(np.mean([r["r20_forced"] for r in root_records])), 2),
        "post_upg_farm_p1_ctrl": round(float(np.mean([r["post_upg_farm_p1_ctrl"] for r in root_records])), 3),
        "post_upg_farm_p1_forced": round(float(np.mean([r["post_upg_farm_p1_forced"] for r in root_records])), 3),
        "total_upg_farm_p1_ctrl": round(float(np.mean([r["total_upg_farm_p1_ctrl"] for r in root_records])), 3),
        "total_upg_farm_p1_forced": round(float(np.mean([r["total_upg_farm_p1_forced"] for r in root_records])), 3),
        "max_farms_20_ctrl": round(float(np.mean([r["max_farms_20_ctrl"] for r in root_records])), 3),
        "max_farms_20_forced": round(float(np.mean([r["max_farms_20_forced"] for r in root_records])), 3),
        "ctrl_same_type_pct": round(100.0 * float(np.mean([r["ctrl_same_type_frac"] for r in root_records])), 2),
        "ctrl_same_exact_pct": round(100.0 * float(np.mean([r["ctrl_same_exact_frac"] for r in root_records])), 2),
        "ctrl_top3_actions": ctrl_step0_actions.most_common(3),
        "mean_v0": round(float(np.mean(v0)), 4),
        "mean_dV1": round(dv1_m, 5),
        "dV1_ci": [round(dv1_lo, 5), round(dv1_hi, 5)],
        "mean_dV5": round(dv5_m, 5),
        "dV5_ci": [round(dv5_lo, 5), round(dv5_hi, 5)],
        "mean_dV20": round(dv20_m, 5),
        "mean_dV60": round(dv60_m, 5),
        "pearson_dV1_dWR": None if r_dv1 is None else round(r_dv1, 4),
        "spearman_dV1_dWR": None if rho_dv1 is None else round(rho_dv1, 4),
        "pearson_dV5_dWR": None if r_dv5 is None else round(r_dv5, 4),
        "spearman_dV5_dWR": None if rho_dv5 is None else round(rho_dv5, 4),
        "pearson_dV20_dWR": None if r_dv20 is None else round(r_dv20, 4),
        "spearman_dV20_dWR": None if rho_dv20 is None else round(rho_dv20, 4),
        "pearson_dV60_dWR": None if r_dv60 is None else round(r_dv60, 4),
        "spearman_dV60_dWR": None if rho_dv60 is None else round(rho_dv60, 4),
        "max_v0_restore_drift": round(max_v0_drift, 6),
        "opp_act45_count": int(total_opp_act45),
        "verdict": verdict,
    }
    return root_records, summary


def _fmt_opt(val: Optional[float], fmt: str = "+.3f") -> str:
    return "n/a" if val is None else format(val, fmt)


def write_markdown_report(
    out_path: Path,
    meta: Dict[str, Any],
    baselines: List[Dict[str, Any]],
    cells: List[Dict[str, Any]],
) -> None:
    lines: List[str] = []
    lines.append("# Section 3 Diagnostic: Forced-Action Counterfactual Probe on `v5_3c` (No Training)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`")
    lines.append(f"- **Simulator:** `btdb-sim-v2026.5-parity` (`sim_hash = {meta['sim_hash']}`)")
    lines.append(f"- **Subject Policy:** `{meta['v5_ckpt']}` (`update={meta['v5_update']}`, `sim2real=True`, `wait1_only=False`)")
    lines.append(f"- **Harvest Seeds:** `{meta['seed_start']}..{meta['seed_end']}` (`{meta['n_seeds']}` fresh seeds/opponent, R1 start, `v5_3c` as P0 vs real frozen V4 P1)")
    lines.append(f"- **Paired CRN Rollouts:** `R={meta['R']}` paired rollouts/root × 2 arms (`policy` control vs `forced` step-0 action), exact synced `(h_p0, hc_p0, h_p1)`, tick-indexed shared CRN Gumbel noise, `5,000` paired-by-root bootstrap resamples.")
    lines.append(f"- **Total Evaluated Root-Action Pairs:** `{meta['total_roots_evaluated']}` (`{meta['total_natural_roots']}` natural R1 roots + `{meta['total_chained_roots']}` chained post-Farm roots) | **Total Paired Rollout Games:** `{meta['total_rollout_games']}`")
    lines.append(f"- **Fix #2 Verification:** `v4_macro_v1` (`orig_num_types=45`) fired action 45 (`SendGroupedRainbows`) `{meta['v4_macro_v1_total_act45']}` times across all harvesting + CRN rollouts.")
    lines.append("")

    lines.append("## 1. Clean R1 Harvest Baselines (`v5_3c` P0 vs Real V4 P1)")
    lines.append("")
    lines.append("| Opponent | W-D-L | WR% | AvgR | Opp Act45 | PlaceFarm | Nat UpgFP1(0→1) | Nat UpgFP1(1→2) | R8-10 Spult | R8-10 Jugg | R8-10 PlaceAce | R8-10 AceP2(0→1) | R8-10 DartP1(0/1→) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in baselines:
        hc = b["harvested_counts"]
        lines.append(
            f"| `{b['opponent']}` | {b['wins']}-{b['draws']}-{b['losses']} | {b['wr_pct']:.2f}% | {b['avg_round']:.2f} "
            f"| {b['opp_act45_count']} | {hc.get('PlaceFarm', 0)} | {hc.get('UpgFarmP1_nat_0to1', 0)} | {hc.get('UpgFarmP1_nat_1to2', 0)} "
            f"| {hc.get('LeadDef_DartP1_Spult', 0)} | {hc.get('LeadDef_DartP1_Jugg', 0)} | {hc.get('LeadDef_PlaceAce', 0)} "
            f"| {hc.get('LeadDef_AceP2_Pineapple', 0)} | {hc.get('LeadDef_DartP1_TowardSpult', 0)} |"
        )
    lines.append("")

    def _emit_cell_table(title: str, sub_cells: List[Dict[str, Any]]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        if not sub_cells:
            lines.append("_No qualifying roots._")
            lines.append("")
            return
        lines.append(
            "| Opponent | Forced Action | Roots (Games/arm) | AvgR0 / Cash0 | Ctrl WR% (W-D-L) | Forced WR% (W-D-L) | **True ΔWR (95% CI)** | ΔAvgR | R20+ C→F | Post-Step0 UpgFP1 C→F | Ctrl V0 | **ΔV1 (95% CI)** | **ΔV5 (95% CI)** | r(ΔV1,ΔWR) / ρ | r(ΔV5,ΔWR) / ρ | Verdict |"
        )
        lines.append(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        for c in sub_cells:
            lines.append(
                f"| `{c['opponent']}` | `{c['category']}` | {c['n_roots']} ({c['games_per_arm']}) "
                f"| R{c['mean_root_round']:.1f} / ${c['mean_root_cash']:.0f} "
                f"| {c['ctrl_wr_pct']:.2f}% ({c['ctrl_wdl']}) "
                f"| {c['forced_wr_pct']:.2f}% ({c['forced_wdl']}) "
                f"| **{c['delta_wr_pp']:+.2f}pp** [{c['delta_wr_ci_pp'][0]:+.2f}, {c['delta_wr_ci_pp'][1]:+.2f}] "
                f"| {c['delta_avg_r']:+.2f} "
                f"| {c['r20_ctrl_pct']:.1f}%→{c['r20_forced_pct']:.1f}% "
                f"| {c['post_upg_farm_p1_ctrl']:.3f}→{c['post_upg_farm_p1_forced']:.3f} "
                f"| {c['mean_v0']:.3f} "
                f"| **{c['mean_dV1']:+.4f}** [{c['dV1_ci'][0]:+.4f}, {c['dV1_ci'][1]:+.4f}] "
                f"| **{c['mean_dV5']:+.4f}** [{c['dV5_ci'][0]:+.4f}, {c['dV5_ci'][1]:+.4f}] "
                f"| {_fmt_opt(c['pearson_dV1_dWR'])} / {_fmt_opt(c['spearman_dV1_dWR'])} "
                f"| {_fmt_opt(c['pearson_dV5_dWR'])} / {_fmt_opt(c['spearman_dV5_dWR'])} "
                f"| {c['verdict']} |"
            )
        lines.append("")

    nat_cells = [c for c in cells if c["root_source"] == "natural"]
    chain_cells = [c for c in cells if c["root_source"] == "chained"]
    _emit_cell_table("2. Primary Natural-Root Paired CRN Results (Clean Unmodified R1 Trajectories)", nat_cells)
    _emit_cell_table("3. Chained Post-Farm Upgrade Probe (`0-0→1-0` & `1-0→2-0` from Forced-Farm States)", chain_cells)

    lines.append("## 4. Extended Critic Horizon & Control Policy Behavior")
    lines.append("")
    lines.append("| Opponent | Category | Source | Paired Roots (> / = / <) | Ctrl Same-Type% | Max 2-0+ C→F | ΔV1 | ΔV5 | ΔV20 | ΔV60 | Top-3 Ctrl Step-0 Actions |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for c in cells:
        gt, eq, lt = c["paired_root_gt_eq_lt"]
        top3 = ", ".join(f"{k}:{v}" for k, v in c["ctrl_top3_actions"])
        lines.append(
            f"| `{c['opponent']}` | `{c['category']}` | {c['root_source']} "
            f"| {gt} / {eq} / {lt} | {c['ctrl_same_type_pct']:.1f}% "
            f"| {c['max_farms_20_ctrl']:.3f}→{c['max_farms_20_forced']:.3f} "
            f"| {c['mean_dV1']:+.4f} | {c['mean_dV5']:+.4f} | {c['mean_dV20']:+.4f} | {c['mean_dV60']:+.4f} "
            f"| {top3} |"
        )
    lines.append("")

    lines.append("## 5. Decision Rule Synthesis")
    lines.append("")
    pos_cells = [c for c in cells if c["delta_wr_ci_pp"][0] > 0.0]
    neg_cells = [c for c in cells if c["delta_wr_ci_pp"][1] < 0.0]
    neu_cells = [c for c in cells if c["delta_wr_ci_pp"][0] <= 0.0 <= c["delta_wr_ci_pp"][1]]
    lines.append(f"- **Statistically Positive Cells (`CI_lo > 0`):** `{len(pos_cells)}/{len(cells)}`")
    for c in pos_cells:
        lines.append(
            f"  - `{c['opponent']}` / `{c['category']}` ({c['root_source']}, n={c['n_roots']}): "
            f"ΔWR={c['delta_wr_pp']:+.2f}pp [{c['delta_wr_ci_pp'][0]:+.2f}, {c['delta_wr_ci_pp'][1]:+.2f}], "
            f"ΔV1={c['mean_dV1']:+.4f}, ΔV5={c['mean_dV5']:+.4f} → **{c['verdict']}**"
        )
    lines.append(f"- **Statistically Negative Cells (`CI_hi < 0`):** `{len(neg_cells)}/{len(cells)}`")
    for c in neg_cells:
        lines.append(
            f"  - `{c['opponent']}` / `{c['category']}` ({c['root_source']}, n={c['n_roots']}): "
            f"ΔWR={c['delta_wr_pp']:+.2f}pp [{c['delta_wr_ci_pp'][0]:+.2f}, {c['delta_wr_ci_pp'][1]:+.2f}], "
            f"ΔV1={c['mean_dV1']:+.4f}, ΔV5={c['mean_dV5']:+.4f} → **{c['verdict']}**"
        )
    lines.append(f"- **Null / Indistinguishable Cells (`0 in 95% CI`):** `{len(neu_cells)}/{len(cells)}`")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3 Forced-Action Counterfactual Probe on v5_3c")
    parser.add_argument("--seed-start", type=int, default=101001)
    parser.add_argument("--n-seeds", type=int, default=120)
    parser.add_argument("--rollouts-per-root", type=int, default=4)
    parser.add_argument("--chunk-roots", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="logs/r6_forced_action_probe")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sim_hash_val = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    assert sim_hash_val == EXPECTED_SIM_HASH, f"sim_hash mismatch: {sim_hash_val} != {EXPECTED_SIM_HASH}"

    v5_path = REPO_ROOT / V5_CKPT_REL
    v5_model, ck_v5 = load_v5_model(
        str(v5_path), device, expected_sim_hash=sim_hash_val, allow_hash_mismatch=True
    )
    assert bool(ck_v5.get("sim2real", False)), "v5_3c checkpoint must have sim2real=True"
    v5_model = v5_model.to(device=device, dtype=amp_dtype).eval()
    for p in v5_model.parameters():
        p.requires_grad_(False)

    v5_s2r_mask = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r_mask = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    baselines: List[Dict[str, Any]] = []
    all_cells: List[Dict[str, Any]] = []
    all_root_records: List[Dict[str, Any]] = []
    v4_macro_v1_act45 = 0

    for opp_idx, (opp_name, opp_rel) in enumerate(OPPONENT_SPECS):
        opp_path = REPO_ROOT / opp_rel
        v4_model, ck_v4 = load_spatial_model(
            str(opp_path), device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=True,
            for_training=False,
        )
        assert bool(ck_v4.get("sim2real", False)), f"{opp_name} checkpoint must have sim2real=True"
        orig_nt = int(getattr(v4_model, "orig_num_types", SPATIAL_NUM_TYPES))
        v4_model = v4_model.to(device=device, dtype=amp_dtype).eval()
        v4_model.orig_num_types = orig_nt
        for p in v4_model.parameters():
            p.requires_grad_(False)

        print(f"\n=== [{opp_idx+1}/3] Harvesting natural roots vs {opp_name} ({len(seeds)} seeds, orig_num_types={orig_nt}) ===", flush=True)
        roots_by_cat, base_info = harvest_natural_roots_for_opponent(
            opp_name, v5_model, v4_model, seeds, device, amp_dtype, v5_s2r_mask, v4_s2r_mask
        )
        baselines.append(base_info)
        if opp_name == "v4_macro_v1":
            v4_macro_v1_act45 += int(base_info["opp_act45_count"])
        print(
            f"  Baseline {opp_name}: W-D-L={base_info['wins']}-{base_info['draws']}-{base_info['losses']} "
            f"({base_info['wr_pct']:.2f}%, avgR={base_info['avg_round']:.2f}) | counts={base_info['harvested_counts']}",
            flush=True,
        )

        # Harvest chained post-Farm upgrade roots (0->1 from PlaceFarm, 1->2 from 0->1)
        pf_roots = roots_by_cat.get("PlaceFarm", [])
        chain_0to1 = harvest_chained_farm_upgrade_roots(
            opp_name, pf_roots, 0, "UpgFarmP1_chain_0to1",
            v5_model, v4_model, device, amp_dtype, v5_s2r_mask, v4_s2r_mask,
            seed_offset=201001 + opp_idx * 1000,
        )
        chain_1to2 = harvest_chained_farm_upgrade_roots(
            opp_name, chain_0to1, 1, "UpgFarmP1_chain_1to2",
            v5_model, v4_model, device, amp_dtype, v5_s2r_mask, v4_s2r_mask,
            seed_offset=301001 + opp_idx * 1000,
        )
        print(
            f"  Chained Farm roots vs {opp_name}: UpgFarmP1_chain_0to1={len(chain_0to1)}, "
            f"UpgFarmP1_chain_1to2={len(chain_1to2)}",
            flush=True,
        )

        eval_queue: List[Tuple[str, List[ProbeRoot]]] = [
            ("PlaceFarm", roots_by_cat["PlaceFarm"]),
            ("UpgFarmP1_nat_0to1", roots_by_cat["UpgFarmP1_nat_0to1"]),
            ("UpgFarmP1_nat_1to2", roots_by_cat["UpgFarmP1_nat_1to2"]),
            ("UpgFarmP1_chain_0to1", chain_0to1),
            ("UpgFarmP1_chain_1to2", chain_1to2),
            ("LeadDef_DartP1_Spult", roots_by_cat["LeadDef_DartP1_Spult"]),
            ("LeadDef_DartP1_Jugg", roots_by_cat["LeadDef_DartP1_Jugg"]),
            ("LeadDef_PlaceAce", roots_by_cat["LeadDef_PlaceAce"]),
            ("LeadDef_AceP2_Pineapple", roots_by_cat["LeadDef_AceP2_Pineapple"]),
            ("LeadDef_DartP1_TowardSpult", roots_by_cat["LeadDef_DartP1_TowardSpult"]),
        ]

        for cat_idx, (cat_name, cat_roots) in enumerate(eval_queue):
            if not cat_roots:
                print(f"  [SKIP] {opp_name} / {cat_name}: 0 qualifying roots", flush=True)
                continue
            t_c = time.perf_counter()
            recs, cell_sum = evaluate_roots_paired_crn(
                cat_roots, v5_model, v4_model, args.rollouts_per_root,
                device, amp_dtype, v5_s2r_mask, v4_s2r_mask,
                base_seed=400001 + opp_idx * 50000 + cat_idx * 5000,
                chunk_roots=args.chunk_roots,
            )
            all_root_records.extend(recs)
            all_cells.append(cell_sum)
            if opp_name == "v4_macro_v1":
                v4_macro_v1_act45 += int(cell_sum["opp_act45_count"])
            print(
                f"  [CELL] {opp_name:15s} | {cat_name:26s} | n={cell_sum['n_roots']:3d} "
                f"| Ctrl={cell_sum['ctrl_wr_pct']:6.2f}% -> Forced={cell_sum['forced_wr_pct']:6.2f}% "
                f"| dWR={cell_sum['delta_wr_pp']:+6.2f}pp [{cell_sum['delta_wr_ci_pp'][0]:+6.2f},{cell_sum['delta_wr_ci_pp'][1]:+6.2f}] "
                f"| dV1={cell_sum['mean_dV1']:+.4f} dV5={cell_sum['mean_dV5']:+.4f} "
                f"| r1={_fmt_opt(cell_sum['pearson_dV1_dWR'])} r5={_fmt_opt(cell_sum['pearson_dV5_dWR'])} "
                f"| ({time.perf_counter()-t_c:.1f}s)",
                flush=True,
            )

    total_nat = sum(c["n_roots"] for c in all_cells if c["root_source"] == "natural")
    total_chain = sum(c["n_roots"] for c in all_cells if c["root_source"] == "chained")
    total_games = sum(c["games_per_arm"] * 2 for c in all_cells)

    meta = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_hash": sim_hash_val,
        "v5_ckpt": V5_CKPT_REL,
        "v5_update": int(ck_v5.get("update", 0)),
        "opponents": [{"name": n, "ckpt": p} for n, p in OPPONENT_SPECS],
        "seed_start": args.seed_start,
        "seed_end": args.seed_start + args.n_seeds - 1,
        "n_seeds": args.n_seeds,
        "R": args.rollouts_per_root,
        "boot_resamples": BOOT_RESAMPLES,
        "total_roots_evaluated": total_nat + total_chain,
        "total_natural_roots": total_nat,
        "total_chained_roots": total_chain,
        "total_rollout_games": total_games,
        "v4_macro_v1_total_act45": v4_macro_v1_act45,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    # Write roots.jsonl
    roots_jsonl = out_dir / "roots.jsonl"
    with open(roots_jsonl, "w", encoding="utf-8") as fh:
        for rec in all_root_records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # Write report.json
    report_json = out_dir / "report.json"
    report_json.write_text(
        json.dumps({"meta": meta, "baselines": baselines, "cells": all_cells}, indent=2),
        encoding="utf-8",
    )

    # Write report.md
    report_md = out_dir / "report.md"
    write_markdown_report(report_md, meta, baselines, all_cells)

    print(
        f"\n[DONE] Evaluated {meta['total_roots_evaluated']} roots ({total_nat} natural + {total_chain} chained) "
        f"across {len(all_cells)} cells ({total_games} paired games) in {meta['elapsed_s']:.1f}s.",
        flush=True,
    )
    print(f"  Wrote: {report_md}", flush=True)
    print(f"  Wrote: {report_json}", flush=True)
    print(f"  Wrote: {roots_jsonl}", flush=True)


if __name__ == "__main__":
    main()
