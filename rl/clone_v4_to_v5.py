"""
Online Stateful DAgger Cloning (`v4 Spatial` OR native Rust `DfaReferenceBot` -> `V5 oracle_ptr`).

Trains a fresh `V5` `V5DFAGruPolicy` (`oracle_ptr`, optional `D_map=48` `cand_map_summary` residual,
`wait1_only`, `disable_reserve`, `sim2real`, `strategy_z="zero"`, separate privileged GRU BCE critic)
purely via supervised online stateful DAgger:
  - `--teacher-mode v4` (default):
      * Feeds `v5_obs_to_v4_obs(obs_v5)` to a frozen BF16 `v4` `SpatialDFAGruPolicy` teacher.
      * Maps pre-step `v4` actions `(at, ac, af)` to strictly legal V5 `(at5, arg1_5)` labels via Rust
        `v4_actions_to_v5_labels_into`.
      * Distills the teacher's privileged critic value via `BCE(V_stu_priv, V_tea_priv)`.
  - `--teacher-mode dfa_ref`:
      * No V4 checkpoint required! Calls native Rust `env.expert_dfa_ref_v5_labels_into(0, at5, arg1_5)`
        each rollout step for exact lossless V5 `(at5, arg1_5)` labels from `DfaReferenceBot`.
      * Mask-checks every label strictly against `(t_mask, ptr_mask, cand_bits)` (fallback `Wait1`).
      * Supports masked Head-1 label smoothing (`--label-smooth`, e.g. `0.03`) across legal actions only.
      * Supports frozen external V5 opponents (`--opp-v5-ckpts`, auto-detecting `D_map=0/48`) in external
        P1 slots (e.g. `mode=27` or `mode=33`).
      * Trains the privileged critic via MC win-outcome `BCE(raw_v, win_outcome)` on finished-episode
        trajectories (never dummy zeros!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn.functional as F

import btdb_env
from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_DIM,
    CAND_MAP_SUMMARY_VERSION,
    build_cand_map_summary,
)
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_adamw_groups,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    _set_env_fork_archive_compat,
    _sync_bf16_copy,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    make_strategy_z_tensor,
    reconstruct_v5_p1_from_compact,
    save_v5_checkpoint,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
    v5_obs_to_v4_obs,
)

# Canonical action-type index groups for teacher action breakdown logging & class weighting
_SEND_TYPE_INDICES: np.ndarray = np.asarray(
    [i for i, nm in enumerate(V5_ACTION_NAMES) if nm.startswith("Send")],
    dtype=np.int64,
)
_WAIT_TYPE_INDICES: np.ndarray = np.asarray([0, 1, 2], dtype=np.int64)
_FARM_PLACE_IDX: int = V5_ACTION_NAMES.index("PlaceFarm") if "PlaceFarm" in V5_ACTION_NAMES else 4
_UPG_P1_IDX: int = V5_ACTION_NAMES.index("UpgradeP1") if "UpgradeP1" in V5_ACTION_NAMES else 6
_UPG_P1_VERB_IDX: int = _UPG_P1_IDX - V5_PTR_TYPE_START
_UPG_P2_IDX: int = V5_ACTION_NAMES.index("UpgradeP2") if "UpgradeP2" in V5_ACTION_NAMES else 7
_UPG_P2_VERB_IDX: int = _UPG_P2_IDX - V5_PTR_TYPE_START
_ABILITY_IDX: int = V5_ACTION_NAMES.index("Ability") if "Ability" in V5_ACTION_NAMES else 16
_MACRO_VERB_NAMES: Tuple[str, ...] = (
    "PlaceFarm",
    "PlaceAce",
    "UpgradeP1",
    "UpgradeP2",
    "Ability",
    "SendBfb",
    "SendFastCooldownBfb",
    "SendZomg",
    "SendFastCooldownZomg",
)
_MACRO_VERB_IDS: Tuple[int, ...] = tuple(V5_ACTION_NAMES.index(nm) for nm in _MACRO_VERB_NAMES)


def classify_teacher_farm_upg_and_abilities(
    obs: torch.Tensor,
    at_np: np.ndarray,
    a1_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classifies teacher actions using pre-step tower one-hot features in `obs`
    (`OWN_TOWERS_START = 220`, `(B, 24, 12)`: `+1` Dart, `+2` Farm, `+3` Ace):
      - `is_farm_upg`: `at == UpgradeP1` targeting a Farm slot (`+2 > 0.5`)
      - `is_gz`:       `at == Ability`   targeting an Ace slot (`+3 > 0.5`)
      - `is_smfc`:     `at == Ability`   targeting a Dart slot (`+1 > 0.5`)
    """
    n = int(at_np.shape[0])
    is_farm_upg = np.zeros((n,), dtype=np.bool_)
    is_gz = np.zeros((n,), dtype=np.bool_)
    is_smfc = np.zeros((n,), dtype=np.bool_)
    valid_slot = (a1_np >= 0) & (a1_np < NUM_TOWER_SLOTS)

    up1_rows = np.flatnonzero((at_np == _UPG_P1_IDX) & valid_slot)
    if up1_rows.size > 0:
        rows_t = torch.from_numpy(up1_rows).to(device=obs.device)
        cols_t = torch.from_numpy(
            OWN_TOWERS_START + a1_np[up1_rows] * TOWER_FEAT_DIM + 2
        ).to(device=obs.device)
        is_farm_upg[up1_rows] = (obs[rows_t, cols_t].float() > 0.5).cpu().numpy()

    ab_rows = np.flatnonzero((at_np == _ABILITY_IDX) & valid_slot)
    if ab_rows.size > 0:
        rows_t = torch.from_numpy(ab_rows).to(device=obs.device)
        base_cols = OWN_TOWERS_START + a1_np[ab_rows] * TOWER_FEAT_DIM
        ace_cols_t = torch.from_numpy(base_cols + 3).to(device=obs.device)
        dart_cols_t = torch.from_numpy(base_cols + 1).to(device=obs.device)
        is_gz[ab_rows] = (obs[rows_t, ace_cols_t].float() > 0.5).cpu().numpy()
        is_smfc[ab_rows] = (obs[rows_t, dart_cols_t].float() > 0.5).cpu().numpy()

    return is_farm_upg, is_gz, is_smfc


def detect_sub_brf_farm_slots(obs: torch.Tensor) -> torch.Tensor:
    """
    Returns `(..., 24)` bool mask of own BananaFarm slots strictly below BRF (`path1 < 4`).
    Uses pre-step own tower block `[OWN_TOWERS_START : OWN_TOWERS_START + 24 * 12]`:
      - `tw[..., 2] > 0.5` is BananaFarm one-hot
      - `torch.round(tw[..., 6] * 4.0) < 4.0` is `path1 < 4` (0-x / 1-x / 2-x / 3-x)
    """
    tw = obs[..., OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].float()
    tw = tw.view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_farm = tw[..., 2] > 0.5
    p1 = torch.round(tw[..., 6] * 4.0)
    return is_farm & (p1 < 4.0)


def detect_farm_only_p2_tokens(
    obs: torch.Tensor,
    t_mask: torch.Tensor,
    ptr_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Returns `(B,)` bool mask: True iff `UpgradeP2 (7)` is legal in `t_mask[:, 7]` AND
    every legal slot in `UpgradeP2`'s 24-slot pointer mask is a sub-BRF Farm (`is_farm & p1 < 4`).
    Accepts `ptr_mask` as:
      - `(B, 24)` bool mask for `UpgradeP2`
      - `(B, >=2, 24)` bool mask (selects `[:, _UPG_P2_VERB_IDX, :]`)
      - `(B, V5_NUM_PTR_TYPES)` packed int32 bitmasks (unpacks `[:, _UPG_P2_VERB_IDX]`)
    """
    if ptr_mask.ndim == 3:
        p2_mask = ptr_mask[:, _UPG_P2_VERB_IDX, :].bool()
    elif ptr_mask.ndim == 2 and ptr_mask.shape[1] == NUM_TOWER_SLOTS and ptr_mask.dtype == torch.bool:
        p2_mask = ptr_mask
    elif ptr_mask.ndim == 2 and ptr_mask.shape[1] == V5_NUM_PTR_TYPES:
        bit_masks_24 = _make_bit_masks_24(ptr_mask.device)
        p2_mask = unpack_u32_bits_24(ptr_mask[:, _UPG_P2_VERB_IDX].to(torch.int32), bit_masks_24)
    else:
        raise ValueError(f"Unsupported ptr_mask shape/dtype: {tuple(ptr_mask.shape)}, {ptr_mask.dtype}")
    sub_brf = detect_sub_brf_farm_slots(obs)
    p2_legal = t_mask[:, _UPG_P2_IDX].bool()
    has_sub_brf = (p2_mask & sub_brf).any(dim=-1)
    has_non_sub_brf = (p2_mask & (~sub_brf)).any(dim=-1)
    return p2_legal & has_sub_brf & (~has_non_sub_brf)


def compute_rep30_farm_ptr_weights(
    obs_ptr: torch.Tensor,
    teacher_type: torch.Tensor,
    teacher_slot: torch.Tensor,
    rep30_ptr_weight: float = 1.0,
) -> torch.Tensor:
    """
    Per-token pointer CE weights boosting Head-2 `2-0 -> 3-0` Banana Republic upgrades:
      - When `rep30_ptr_weight == 1.0`: returns all-ones.
      - Otherwise, assigns `rep30_ptr_weight` whenever `teacher_type == UpgradeP1 (6)` AND
        `teacher_slot` is a `2-0` BananaFarm (`is_farm & (p1 == 2)`).
    """
    n = int(teacher_type.shape[0])
    w_val = float(rep30_ptr_weight)
    ones = torch.ones((n,), dtype=torch.float32, device=teacher_type.device)
    if n == 0 or w_val == 1.0:
        return ones
    tw = obs_ptr[..., OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].float()
    tw = tw.view(n, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_20_farm = (tw[..., 2] > 0.5) & (torch.round(tw[..., 6] * 4.0) == 2.0)
    safe_slot = teacher_slot.clamp(0, NUM_TOWER_SLOTS - 1)
    target_is_20_farm = is_20_farm.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
    upweight = (teacher_type == _UPG_P1_IDX) & target_is_20_farm
    return torch.where(upweight, torch.full_like(ones, w_val), ones)


def _decode_obs_np_to_f32(obs_np: Any) -> np.ndarray:
    """Decodes float32/float16/bf16-uint16/torch.Tensor observations to float32 NumPy `(B, D)`."""
    if isinstance(obs_np, torch.Tensor):
        return obs_np.detach().float().cpu().numpy()
    arr = np.asarray(obs_np)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return arr.astype(np.float32, copy=False)


def apply_early_republic_teacher_overlay(
    obs_np: Any,
    t_mask_np: np.ndarray,
    ptr_mask_np: np.ndarray,
    tea_at5_np: np.ndarray,
    tea_a15_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Vectorized Stage 5 Early-Republic (`R12-R19`) & Pre-R10 Lead-Ready DAgger teacher overlay (ZERO Rust edit):
      - Reads exact obs scalars from `crates/btdb-sim/src/obs.rs`:
          * `rnd = round(obs[:, 0] * 40.0)`
          * `cash = expm1(obs[:, 7] * 12.0)`
          * own towers at `[OWN_TOWERS_START : OWN_TOWERS_START + 24 * 12]`:
            `+1` Dart, `+2` Farm, `+3` Ace, `+6` path1/4, `+7` path2/4
      - Rule (a) Early `3-0` Republic Pivot (`12 <= rnd <= 19`, `n_20_plus >= 2`, `n_30_plus < 2`):
          * If `UpgradeP1 (6)` is legal AND any `2-0` Farm slot is legal in `p1_mask` AND `tea_at5 in {Wait1(0), PlaceFarm(4)}`:
            relabel to `(UpgradeP1=6, first_legal_20_farm_slot)`.
          * Else if `12 <= rnd <= 16` AND `tea_at5 == PlaceFarm (4)` AND `n_farms <= 2`:
            relabel to `Wait1 (0, 0)` (save to `$3,200` on `2x 2-0` instead of dropping a 3rd `0-0` Farm).
      - Rule (b) Pre-R10 Lead-Ready Guard (`rnd in {8, 9}`, `n_20_plus >= 1`, `~has_lead_def`):
          * If `tea_at5 == PlaceFarm (4)` and `cash < 2900.0`:
            relabel to `Wait1 (0, 0)` so `$1,900` `4-0` Juggernaut finishes before R10 Leads arrive.
    Returns `(tea_at5_out, tea_a15_out, n_rep30_overrides, n_pre10_overrides)`.
    """
    obs_f = _decode_obs_np_to_f32(obs_np)
    b = int(obs_f.shape[0])
    at_out = np.asarray(tea_at5_np, dtype=np.int64).copy()
    a1_out = np.asarray(tea_a15_np, dtype=np.int64).copy()
    if b == 0:
        return at_out, a1_out, 0, 0

    tm_b = np.asarray(t_mask_np, dtype=np.bool_)
    pm_arr = np.asarray(ptr_mask_np)
    if pm_arr.ndim == 3:
        p1_mask = pm_arr[:, _UPG_P1_VERB_IDX, :].astype(np.bool_, copy=False)
    elif pm_arr.ndim == 2 and pm_arr.shape[1] == NUM_TOWER_SLOTS and pm_arr.dtype == np.bool_:
        p1_mask = pm_arr
    elif pm_arr.ndim == 2 and pm_arr.shape[1] == V5_NUM_PTR_TYPES:
        p1_bits = pm_arr[:, _UPG_P1_VERB_IDX].view(np.uint32)
        bit_u32 = np.uint32(1) << np.arange(NUM_TOWER_SLOTS, dtype=np.uint32)
        p1_mask = (p1_bits[:, None] & bit_u32[None, :]) != 0
    else:
        raise ValueError(f"Unsupported ptr_mask_np shape/dtype: {pm_arr.shape}, {pm_arr.dtype}")

    rnd = np.rint(obs_f[:, 0] * 40.0).astype(np.int32)
    cash = np.expm1(np.clip(obs_f[:, 7] * 12.0, 0.0, 20.0))

    tw = obs_f[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].reshape(
        b, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
    )
    is_dart = tw[..., 1] > 0.5
    is_farm = tw[..., 2] > 0.5
    is_ace = tw[..., 3] > 0.5
    p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)
    p2 = np.rint(tw[..., 7] * 4.0).astype(np.int32)

    n_farms = is_farm.sum(axis=1)
    n_20_plus = (is_farm & (p1 >= 2)).sum(axis=1)
    n_30_plus = (is_farm & (p1 >= 3)).sum(axis=1)
    is_20_farm = is_farm & (p1 == 2)
    has_lead_def = ((is_dart & (p1 >= 4)) | (is_ace & (p2 >= 1))).any(axis=1)

    # Rule (a): Early 3-0 Republic Pivot (R12..R19, >=2x 2-0 Farms, <2x 3-0 Farms)
    in_rep_win = (rnd >= 12) & (rnd <= 19) & (n_20_plus >= 2) & (n_30_plus < 2)
    legal_20_farm = is_20_farm & p1_mask
    has_legal_20_farm = legal_20_farm.any(axis=1)
    first_legal_20_slot = np.argmax(legal_20_farm, axis=1).astype(np.int64)

    can_rep30_upg = (
        in_rep_win
        & tm_b[:, _UPG_P1_IDX]
        & has_legal_20_farm
        & ((at_out == 0) | (at_out == _FARM_PLACE_IDX))
    )
    save_for_rep30 = (
        in_rep_win
        & (~can_rep30_upg)
        & (rnd <= 16)
        & (at_out == _FARM_PLACE_IDX)
        & (n_farms <= 2)
    )
    if save_for_rep30.any():
        at_out[save_for_rep30] = 0
        a1_out[save_for_rep30] = 0
    if can_rep30_upg.any():
        at_out[can_rep30_upg] = _UPG_P1_IDX
        a1_out[can_rep30_upg] = first_legal_20_slot[can_rep30_upg]
    n_rep30_overrides = int(can_rep30_upg.sum() + save_for_rep30.sum())

    # Rule (b): Pre-R10 Lead-Ready Guard (R8..R9, >=1x 2-0 Farm, no Jugg/ODS lead def)
    pre10_guard = (
        ((rnd == 8) | (rnd == 9))
        & (n_20_plus >= 1)
        & (~has_lead_def)
        & (at_out == _FARM_PLACE_IDX)
        & (cash < 2900.0)
    )
    if pre10_guard.any():
        at_out[pre10_guard] = 0
        a1_out[pre10_guard] = 0
    n_pre10_overrides = int(pre10_guard.sum())

    return at_out, a1_out, n_rep30_overrides, n_pre10_overrides


def load_weighted_dagger_fork_archives(
    fork_archive_spec: str,
    fork_stages_json: str,
    *,
    expected_sim_hash: Optional[str],
    allow_hash_mismatch: bool,
    seed: int = 42,
) -> Tuple[List[object], List[Dict[str, Any]]]:
    """
    Loads one or more `.btdbarch` replay-fork archives for DAgger:
      - `--fork-stages-json`: JSON list `[{"path": "...", "weight": 0.5}, ...]`
        (also accepts `{"archives": [...]}` or `{"stages": [{"archives": [...]}]}`).
      - `--fork-archive`: single `.btdbarch` path OR comma-separated `"pathA.btdbarch,pathB.btdbarch"`
        (equal weight across listed archives).
    When multiple archives are specified, builds a deterministically balanced & shuffled combined
    snapshot pool matching the requested archive weights (e.g. exact 50/50 split).
    Returns `(snaps_list, archive_meta_list)`.
    """
    from scripts.build_fork_archive import load_fork_archive

    specs: List[Tuple[str, float]] = []
    if fork_stages_json:
        raw = json.loads(Path(fork_stages_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if "archives" in raw:
                entries = raw["archives"]
            elif "stages" in raw and isinstance(raw["stages"], list) and raw["stages"]:
                entries = raw["stages"][0].get("archives", [])
            else:
                raise ValueError(f"Unsupported --fork-stages-json format in {fork_stages_json}")
        elif isinstance(raw, list):
            entries = raw
        else:
            raise ValueError(f"Unsupported --fork-stages-json format in {fork_stages_json}")
        for ent in entries:
            if isinstance(ent, str):
                p_s = ent.strip()
                if p_s:
                    specs.append((p_s, 1.0))
            elif isinstance(ent, dict):
                p_s = str(ent.get("path", "")).strip()
                w_v = float(ent.get("weight", 1.0))
                if p_s and w_v > 0.0:
                    specs.append((p_s, w_v))
    elif fork_archive_spec:
        for tok in fork_archive_spec.split(","):
            p_s = tok.strip()
            if p_s:
                specs.append((p_s, 1.0))

    if not specs:
        return [], []

    pools: List[List[object]] = []
    metas: List[Dict[str, Any]] = []
    weights: List[float] = []
    for p_s, w_v in specs:
        snaps, hdr = load_fork_archive(
            p_s,
            expected_sim_hash=(None if allow_hash_mismatch else expected_sim_hash),
        )
        if allow_hash_mismatch and expected_sim_hash is not None and str(hdr.get("sim_hash", "")) != str(expected_sim_hash):
            print(
                f"[WARN] Fork archive sim_hash mismatch for {p_s}: "
                f"archive='{hdr.get('sim_hash', '')}' != env='{expected_sim_hash}' (--allow-hash-mismatch enabled)",
                file=sys.stderr,
                flush=True,
            )
        snaps_l = list(snaps)
        if not snaps_l:
            continue
        pools.append(snaps_l)
        weights.append(float(w_v))
        metas.append({"path": p_s, "raw_count": len(snaps_l), "weight": float(w_v), "buckets": hdr.get("buckets", {})})

    if not pools:
        return [], metas
    if len(pools) == 1:
        metas[0]["used_count"] = len(pools[0])
        metas[0]["share"] = 1.0
        return pools[0], metas

    rng = np.random.default_rng(int(seed) + 1337)
    w_arr = np.asarray(weights, dtype=np.float64)
    p_arr = w_arr / float(w_arr.sum())
    target_tot = min(sum(len(pl) for pl in pools), 8192)
    combined: List[object] = []
    for idx_p, (pv, pl) in enumerate(zip(p_arr.tolist(), pools)):
        cnt = max(1, int(round(target_tot * pv)))
        n_pl = len(pl)
        full_reps = cnt // n_pl
        rem = cnt % n_pl
        for _ in range(full_reps):
            combined.extend(pl)
        if rem > 0:
            sel_idx = rng.choice(n_pl, size=rem, replace=False)
            combined.extend(pl[int(i)] for i in sel_idx)
        metas[idx_p]["used_count"] = int(cnt)
    tot_used = max(len(combined), 1)
    for m_d in metas:
        m_d["share"] = float(m_d["used_count"]) / float(tot_used)
    perm = rng.permutation(len(combined))
    return [combined[int(i)] for i in perm], metas


def compute_upg_p2_farm_ptr_weights(
    obs_ptr: torch.Tensor,
    ptr_mask: torch.Tensor,
    teacher_type: torch.Tensor,
    teacher_slot: torch.Tensor,
    upg_p2_farm_ptr_weight: float = 1.0,
) -> torch.Tensor:
    """
    Per-token pointer CE weights targeting `0-1` Long Life Bananas pointer bleed on `UpgradeP2 (7)`:
      - When `upg_p2_farm_ptr_weight == 1.0`: returns all-ones (100% backward compatible).
      - Otherwise, assigns `upg_p2_farm_ptr_weight` ONLY on tokens where:
          1. `teacher_type == UpgradeP2 (7)`,
          2. the teacher's target slot is NOT a sub-BRF Farm, AND
          3. at least one slot `s in 0..23` is BOTH legal in `ptr_mask[:, s]` AND a sub-BRF Farm (`is_farm & p1 < 4`).
      - All other pointer tokens keep weight `1.0`.
    """
    n = int(teacher_type.shape[0])
    w_val = float(upg_p2_farm_ptr_weight)
    ones = torch.ones((n,), dtype=torch.float32, device=teacher_type.device)
    if n == 0 or w_val == 1.0:
        return ones
    sub_brf = detect_sub_brf_farm_slots(obs_ptr)
    legal_sub_brf_any = (sub_brf & ptr_mask).any(dim=-1)
    safe_slot = teacher_slot.clamp(0, NUM_TOWER_SLOTS - 1)
    target_is_sub_brf = sub_brf.gather(1, safe_slot.unsqueeze(1)).squeeze(1)
    upweight = (teacher_type == _UPG_P2_IDX) & (~target_is_sub_brf) & legal_sub_brf_any
    return torch.where(upweight, torch.full_like(ones, w_val), ones)


def select_stu_upg_p2_indices(
    type_logits: torch.Tensor,
    type_mask: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Returns 1D row indices where student's legal argmax Head-1 action is `UpgradeP2 (7)`."""
    masked = type_logits.detach().float().masked_fill(~type_mask, -1e9)
    is_p2 = masked.argmax(dim=-1) == _UPG_P2_IDX
    if valid_mask is not None:
        is_p2 = is_p2 & (valid_mask > 0.5)
    return torch.nonzero(is_p2, as_tuple=False).squeeze(-1)


def count_sub_brf_ptr_leaks(
    obs_sel: torch.Tensor,
    ptr_logits_sel: torch.Tensor,
    ptr_mask_sel: torch.Tensor,
) -> Tuple[int, int]:
    """
    Counts `(n_leaks, n_total)` among rows where student chose `UpgradeP2`:
    a leak occurs when the student's legal argmax pointer slot is a sub-BRF Farm (`is_farm & p1 < 4`).
    """
    n_tot = int(ptr_logits_sel.shape[0])
    if n_tot == 0:
        return 0, 0
    sub_brf = detect_sub_brf_farm_slots(obs_sel)
    masked_ptr = ptr_logits_sel.detach().float().masked_fill(~ptr_mask_sel, -1e9)
    pred_slot = masked_ptr.argmax(dim=-1)
    leaked = sub_brf.gather(1, pred_slot.unsqueeze(1)).squeeze(1)
    return int(leaked.sum().item()), n_tot


def compute_sub_brf_p2_leak_counts(
    obs: torch.Tensor,
    type_logits: torch.Tensor,
    type_mask: torch.Tensor,
    ptr_logits_p2: torch.Tensor,
    ptr_mask_p2: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[int, int]:
    """Full-batch helper returning `(n_leaks, n_stu_upg_p2)` for `SubBrfP2Leak%` telemetry."""
    loc = select_stu_upg_p2_indices(type_logits, type_mask, valid_mask=valid_mask)
    if loc.numel() == 0:
        return 0, 0
    return count_sub_brf_ptr_leaks(
        obs.index_select(0, loc),
        ptr_logits_p2.index_select(0, loc),
        ptr_mask_p2.index_select(0, loc),
    )


def _pin_np(shape, torch_dtype: torch.dtype, use_cuda: bool, np_view_dtype=None):
    alloc_dtype = torch.int16 if torch_dtype == torch.bfloat16 else torch_dtype
    t_raw = torch.empty(shape, dtype=alloc_dtype, pin_memory=use_cuda)
    arr = t_raw.numpy()
    if np_view_dtype is not None:
        arr = arr.view(np_view_dtype)
    t_out = t_raw.view(torch.bfloat16) if torch_dtype == torch.bfloat16 else t_raw
    return t_out, arr


def _masked_ce_and_acc(
    logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    label_smooth: float = 0.0,
    valid_grad: Optional[torch.Tensor] = None,
    nonwait_weight: float = 1.0,
    macro_verb_weight: float = 1.0,
    label_smooth_wait_only: bool = False,
    macro_verb_ids: Optional[Sequence[int]] = None,
    token_weights: Optional[torch.Tensor] = None,
    suppress_smooth_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Masked cross-entropy and top-1 accuracy with optional legal-only label smoothing,
    per-token class weighting, explicit per-token weights (`token_weights`), and optional
    per-token/per-class smoothing suppression (`suppress_smooth_mask`):
      - `label_smooth_wait_only=False`: `target_dist = (1 - eps) * one_hot(target) + eps * (smooth_legal / smooth_legal.sum())`
      - `label_smooth_wait_only=True`:  applies `eps` ONLY where `target == 0` (`Wait1`); exact `0.0` smoothing
        on all non-Wait tokens so rare macro verbs never bleed probability mass onto `Wait1` or `UpgradeP2(Farm)`.
      - `suppress_smooth_mask`: optional `(B, C)` bool OR `(B,)` bool (suppressing class `_UPG_P2_IDX = 7` on True rows)
        so suppressed classes receive exact `0.0` label-smoothing mass (renormalized over remaining legal classes).
      - Per-token class weights `w` (when `nonwait_weight != 1.0` or `macro_verb_weight != 1.0`):
          * `target == 0` (`Wait1`):          `1.0`
          * `target in _MACRO_VERB_IDS`:      `macro_verb_weight`
          * all other `target != 0`:          `nonwait_weight`
        Multiplied by optional `token_weights` and optional `valid_grad` burn-in mask:
        `(ce_per * w_eff).sum() / w_eff.sum().clamp_min(1.0)`.
    Zero probability mass and zero gradient ever leak onto illegal actions.
    """
    masked = logits.float().masked_fill(~mask, -1e9)
    eps = float(max(0.0, min(1.0, label_smooth)))
    if eps <= 0.0:
        loss_per = F.cross_entropy(masked, targets, reduction="none")
    else:
        log_probs = F.log_softmax(masked, dim=-1)
        if suppress_smooth_mask is not None:
            if suppress_smooth_mask.ndim == 1:
                sup_2d = torch.zeros_like(mask)
                if _UPG_P2_IDX < logits.shape[-1]:
                    sup_2d[:, _UPG_P2_IDX] = suppress_smooth_mask.bool()
            else:
                sup_2d = suppress_smooth_mask.bool()
            smooth_legal = mask & (~sup_2d)
            smooth_f = smooth_legal.float()
            n_smooth = smooth_f.sum(dim=-1, keepdim=True)
            has_smooth = n_smooth > 0.5
            smooth_dist = smooth_f / n_smooth.clamp_min(1.0)
        else:
            mask_f = mask.float()
            n_legal = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            has_smooth = None
            smooth_dist = mask_f / n_legal
        one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).float()
        if label_smooth_wait_only:
            eps_tok = (targets == 0).float().unsqueeze(-1) * eps
            if has_smooth is not None:
                eps_tok = torch.where(has_smooth, eps_tok, torch.zeros_like(eps_tok))
            target_dist = (1.0 - eps_tok) * one_hot + eps_tok * smooth_dist
        else:
            if has_smooth is not None:
                eps_tok = torch.where(has_smooth, torch.full_like(n_smooth, eps), torch.zeros_like(n_smooth))
                target_dist = (1.0 - eps_tok) * one_hot + eps_tok * smooth_dist
            else:
                target_dist = (1.0 - eps) * one_hot + eps * smooth_dist
        loss_per = -torch.where(mask, target_dist * log_probs, torch.zeros_like(log_probs)).sum(dim=-1)

    correct = (masked.argmax(dim=-1) == targets).float()
    nw_w = float(nonwait_weight)
    mv_w = float(macro_verb_weight)
    use_class_weights = (nw_w != 1.0) or (mv_w != 1.0)

    if use_class_weights or (token_weights is not None):
        if use_class_weights:
            ids = _MACRO_VERB_IDS if macro_verb_ids is None else macro_verb_ids
            lut = torch.full((logits.shape[-1],), nw_w, dtype=torch.float32, device=targets.device)
            lut[0] = 1.0
            for mid in ids:
                mid_i = int(mid)
                if 0 < mid_i < logits.shape[-1]:
                    lut[mid_i] = mv_w
            w = lut[targets]
            if token_weights is not None:
                w = w * token_weights.float()
        else:
            assert token_weights is not None
            w = token_weights.float()
        if valid_grad is not None:
            vg_f = valid_grad.float()
            w_eff = w * vg_f
            loss = (loss_per * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            acc = (correct * vg_f).sum() / vg_f.sum().clamp_min(1.0)
        else:
            loss = (loss_per * w).sum() / w.sum().clamp_min(1.0)
            acc = correct.mean()
    elif valid_grad is not None:
        vg_f = valid_grad.float()
        denom = vg_f.sum().clamp_min(1.0)
        loss = (loss_per * vg_f).sum() / denom
        acc = (correct * vg_f).sum() / denom
    else:
        loss = loss_per.mean()
        acc = correct.mean()
    return loss, acc


def sanitize_v5_teacher_labels(
    at5_np: np.ndarray,
    arg1_np: np.ndarray,
    tm_np: np.ndarray,
    pm_np: np.ndarray,
    cand_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Strictly validates V5 teacher `(at5, arg1)` labels against `(tm_np, pm_np, cand_np)`:
      - `at5` must be in `[0, num_types)` and legal in `tm_np`.
      - Placements (`3..=5`): `arg1` in `[0, 128)` with bit set in `cand_np[i, slot]`.
      - Pointer verbs (`V5_PTR_TYPE_START..+V5_NUM_PTR_TYPES`): `arg1` in `[0, 24)` with bit set in `pm_np[i, verb]`.
      - All other legal actions: `arg1` forced to `0`.
      - Any illegal/out-of-range label falls back to `Wait1 (0, 0)`.
    Returns `(sanitized_at5, sanitized_arg1, num_fallbacks)`.
    """
    n = int(at5_np.shape[0])
    num_types = int(tm_np.shape[1])
    at_out = np.asarray(at5_np, dtype=np.int64).copy()
    a1_out = np.asarray(arg1_np, dtype=np.int64).copy()
    rows = np.arange(n, dtype=np.int64)

    at_in_range = (at_out >= 0) & (at_out < num_types)
    at_safe = np.where(at_in_range, at_out, 0)
    valid = at_in_range & tm_np[rows, at_safe]

    is_pl = valid & (at_out >= 3) & (at_out <= 5)
    if is_pl.any():
        pl_rows = rows[is_pl]
        pl_slots = at_out[pl_rows] - 3
        pl_a1 = a1_out[pl_rows]
        a1_ok = (pl_a1 >= 0) & (pl_a1 < 128)
        a1_safe = np.where(a1_ok, pl_a1, 0)
        word = a1_safe >> 6
        bit = np.uint64(1) << (a1_safe & 63).astype(np.uint64)
        cand_u64 = cand_np.view(np.uint64)
        bit_set = (cand_u64[pl_rows, pl_slots, word] & bit) != 0
        valid[pl_rows] = a1_ok & bit_set

    is_ptr = valid & (at_out >= V5_PTR_TYPE_START) & (at_out < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    if is_ptr.any():
        ptr_rows = rows[is_ptr]
        ptr_verbs = at_out[ptr_rows] - V5_PTR_TYPE_START
        ptr_a1 = a1_out[ptr_rows]
        a1_ok = (ptr_a1 >= 0) & (ptr_a1 < 24)
        a1_safe = np.where(a1_ok, ptr_a1, 0)
        bit32 = np.uint32(1) << a1_safe.astype(np.uint32)
        pm_u32 = pm_np.view(np.uint32)
        bit_set = (pm_u32[ptr_rows, ptr_verbs] & bit32) != 0
        valid[ptr_rows] = a1_ok & bit_set

    is_other = valid & (~is_pl) & (~is_ptr)
    a1_out[is_other] = 0

    invalid = ~valid
    n_fb = int(invalid.sum())
    if n_fb > 0:
        at_out[invalid] = 0
        a1_out[invalid] = 0
    return at_out, a1_out, n_fb


def compute_mc_win_targets(
    done_cpu: np.ndarray,
    win_cpu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Backward-fills terminal episode win outcomes (`0.0` loss, `0.5` draw, `1.0` win) to all
    preceding steps of finished episodes within the rollout `(T, N)`.
    Incomplete tail segments (after the last `done` in each env) receive `valid_mask = 0.0`
    so the privileged critic is trained strictly on real finished-episode outcomes.
    """
    T_n, N_n = done_cpu.shape
    targets = np.full((T_n, N_n), 0.5, dtype=np.float32)
    valid = np.zeros((T_n, N_n), dtype=np.float32)
    cur_outcome = np.full((N_n,), 0.5, dtype=np.float32)
    has_outcome = np.zeros((N_n,), dtype=np.bool_)
    for t in range(T_n - 1, -1, -1):
        d_t = done_cpu[t]
        if d_t.any():
            cur_outcome[d_t] = win_cpu[t, d_t]
            has_outcome[d_t] = True
        valid[t] = has_outcome.astype(np.float32)
        targets[t] = np.where(has_outcome, cur_outcome, np.float32(0.5))
    return targets, valid


def build_dagger_student(
    args: argparse.Namespace,
    device: torch.device,
) -> V5DFAGruPolicy:
    """Constructs a fresh V5 `oracle_ptr` student policy matching DAgger CLI flags."""
    return V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=int(args.z_dim),
        hidden=int(args.hidden),
        gru_dim=int(args.gru_dim),
        ptr_dim=int(args.ptr_dim),
        map_summary_dim=int(getattr(args, "map_summary_dim", 0)),
    ).to(device)


def build_dagger_checkpoint_extra(
    args: argparse.Namespace,
    *,
    elapsed_s: float = 0.0,
) -> Dict[str, object]:
    """Builds checkpoint metadata dict compatible with `rl/train_v5.py --init-ckpt` (0.00 drift)."""
    msd = int(getattr(args, "map_summary_dim", 0))
    args_dict = {
        k: (list(v) if isinstance(v, (list, tuple)) else v)
        for k, v in vars(args).items()
    }
    return {
        "tag": str(args.tag),
        "strategy_z": "zero",
        "forbid_farm": False,
        "priv_dim": int(V5_OBS_DIM),
        "cand_map_summary_version": CAND_MAP_SUMMARY_VERSION if msd > 0 else "",
        "disable_reserve": bool(getattr(args, "disable_reserve", True)),
        "wait1_only": bool(getattr(args, "wait1_only", True)),
        "sim2real": bool(args.sim2real),
        "mode": int(args.mode),
        "seed": int(args.seed),
        "teacher_mode": str(getattr(args, "teacher_mode", "v4")),
        "teacher_ckpt": str(args.teacher_ckpt) if str(getattr(args, "teacher_mode", "v4")) == "v4" else "",
        "label_smooth": float(getattr(args, "label_smooth", 0.0)),
        "label_smooth_wait_only": bool(getattr(args, "label_smooth_wait_only", False)),
        "nonwait_weight": float(getattr(args, "nonwait_weight", 1.0)),
        "macro_verb_weight": float(getattr(args, "macro_verb_weight", 1.0)),
        "upg_p2_farm_ptr_weight": float(getattr(args, "upg_p2_farm_ptr_weight", 1.0)),
        "farm_only_p2_neg_weight": float(getattr(args, "farm_only_p2_neg_weight", 1.0)),
        "teacher_early_republic": bool(getattr(args, "teacher_early_republic", False)),
        "rep30_ptr_weight": float(getattr(args, "rep30_ptr_weight", 1.0)),
        "opp_v5_ckpts": list(getattr(args, "opp_v5_ckpts", None) or []),
        "fork_archive": str(getattr(args, "fork_archive", "") or ""),
        "fork_stages_json": str(getattr(args, "fork_stages_json", "") or ""),
        "fork_prob": float(getattr(args, "fork_prob", 0.0)),
        "fork_include_bots": bool(getattr(args, "fork_include_bots", False)),
        "fork_burnin": int(getattr(args, "fork_burnin", 12)),
        "clone_zero_rl": True,
        "elapsed_s": round(float(elapsed_s), 2),
        "args": args_dict,
    }


def _partition_external_slices(n_ext: int, num_models: int) -> List[Tuple[int, int]]:
    if n_ext <= 0 or num_models <= 0:
        return []
    slices: List[Tuple[int, int]] = []
    for i in range(num_models):
        lo = (i * n_ext) // num_models
        hi = ((i + 1) * n_ext) // num_models
        if hi > lo:
            slices.append((lo, hi))
    return slices


def run_dagger_clone(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32

    teacher_mode = str(getattr(args, "teacher_mode", "v4")).strip().lower()
    if teacher_mode not in ("v4", "dfa_ref"):
        raise ValueError(f"Unsupported --teacher-mode '{teacher_mode}'; expected 'v4' or 'dfa_ref'")
    map_summary_dim = int(getattr(args, "map_summary_dim", 0))
    wait1_only = bool(getattr(args, "wait1_only", True))
    disable_reserve = bool(getattr(args, "disable_reserve", True))
    label_smooth = float(getattr(args, "label_smooth", 0.0))
    label_smooth_wait_only = bool(getattr(args, "label_smooth_wait_only", False))
    nonwait_weight = float(getattr(args, "nonwait_weight", 1.0))
    macro_verb_weight = float(getattr(args, "macro_verb_weight", 1.0))
    upg_p2_farm_ptr_weight = float(getattr(args, "upg_p2_farm_ptr_weight", 1.0))
    farm_only_p2_neg_weight = float(getattr(args, "farm_only_p2_neg_weight", 1.0))
    teacher_early_republic = bool(getattr(args, "teacher_early_republic", False))
    rep30_ptr_weight = float(getattr(args, "rep30_ptr_weight", 1.0))
    if (
        nonwait_weight < 0.0
        or macro_verb_weight < 0.0
        or upg_p2_farm_ptr_weight < 0.0
        or farm_only_p2_neg_weight < 0.0
        or rep30_ptr_weight < 0.0
    ):
        raise ValueError(
            f"Weights must be >= 0 (got nonwait_weight={nonwait_weight}, "
            f"macro_verb_weight={macro_verb_weight}, upg_p2_farm_ptr_weight={upg_p2_farm_ptr_weight}, "
            f"farm_only_p2_neg_weight={farm_only_p2_neg_weight}, rep30_ptr_weight={rep30_ptr_weight})"
        )
    opp_v5_ckpt_paths = [str(p) for p in (getattr(args, "opp_v5_ckpts", None) or []) if str(p).strip()]
    fork_archive_path = str(getattr(args, "fork_archive", "") or "").strip()
    fork_stages_json = str(getattr(args, "fork_stages_json", "") or "").strip()
    fork_prob = max(0.0, min(1.0, float(getattr(args, "fork_prob", 0.0))))
    fork_include_bots = bool(getattr(args, "fork_include_bots", False))
    fork_enabled = bool(fork_archive_path or fork_stages_json) and fork_prob > 0.0
    fork_burnin = max(0, int(getattr(args, "fork_burnin", 12))) if fork_enabled else 0

    N = int(args.num_envs)
    T = int(args.rollout_steps)
    map_paths = list(args.map_paths)

    env = btdb_env.VecOffsideEnv(
        args.data_dir,
        N,
        int(args.frame_skip),
        int(args.max_ticks),
        int(args.mode),
        0.0,
        bool(args.drill_mix),
        map_paths,
        0,
        True,
        False,
        int(args.seed),
    )
    env.set_disable_reserve(disable_reserve)
    env.set_wait1_only(wait1_only)
    sim_hash_val = str(env.sim_hash())
    ext_p1_idx = np.asarray(env.external_p1_indices(), dtype=np.int64)
    n_ext = int(ext_p1_idx.size)

    fork_snaps_list: List[object] = []
    if fork_enabled:
        fork_snaps_list, fork_metas = load_weighted_dagger_fork_archives(
            fork_archive_path,
            fork_stages_json,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(args.allow_hash_mismatch),
            seed=int(args.seed),
        )
        _set_env_fork_archive_compat(env, fork_snaps_list, fork_prob, include_bots=fork_include_bots)
        if len(fork_metas) == 1:
            fm0 = fork_metas[0]
            print(
                f"[V5-DAGGER-FORK] Loaded {len(fork_snaps_list)} snaps from {fm0['path']} "
                f"(prob={fork_prob:.2f}, include_bots={fork_include_bots}, burnin={fork_burnin}, "
                f"buckets={fm0.get('buckets', {})})",
                flush=True,
            )
        else:
            mix_desc = ", ".join(
                f"{Path(m['path']).name}:{m['used_count']}({100.0*m['share']:.1f}%)"
                for m in fork_metas
            )
            print(
                f"[V5-DAGGER-FORK] Loaded {len(fork_snaps_list)} balanced snaps from {len(fork_metas)} archives "
                f"[{mix_desc}] (prob={fork_prob:.2f}, include_bots={fork_include_bots}, burnin={fork_burnin})",
                flush=True,
            )

    if teacher_mode == "dfa_ref" and not hasattr(env, "expert_dfa_ref_v5_labels_into"):
        raise RuntimeError(
            "btdb_env.VecOffsideEnv does not expose `expert_dfa_ref_v5_labels_into`; "
            "rebuild the Rust wheel (Stage 0A) before running `--teacher-mode dfa_ref`."
        )

    # Map tables on GPU (always precompute static 48-dim map summaries when student or any opp needs it)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_f32_gpu = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
    cand_feats_gpu = cand_feats_f32_gpu.to(dtype=amp_dtype)
    cand_xy_gpu = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
    map_summaries_gpu = build_cand_map_summary(cand_feats_f32_gpu).to(device=device, dtype=amp_dtype).contiguous()
    del cand_feats_f32_gpu

    # Optional frozen BF16 v4 teacher (only when --teacher-mode v4)
    teacher = None
    tea_ckpt: dict = {}
    tea_has_sep_critic = False
    tea_k_table = None
    if teacher_mode == "v4":
        teacher, tea_ckpt = load_spatial_model(
            args.teacher_ckpt,
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(args.allow_hash_mismatch),
        )
        teacher = teacher.to(device=device, dtype=amp_dtype).eval()
        if use_cuda:
            teacher.gru.flatten_parameters()
            if getattr(teacher, "critic_gru", None) is not None:
                teacher.critic_gru.flatten_parameters()
        for p in teacher.parameters():
            p.requires_grad_(False)
        tea_has_sep_critic = getattr(teacher, "critic_arch", "") == "separate_gru"
        with torch.no_grad():
            sp_table_gpu = torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)
            tea_k_table = teacher.encode_coarse_table(sp_table_gpu)

    # Optional external frozen V5 opponents for P1 slots (`--opp-v5-ckpts`)
    opp_v5_models: List[V5DFAGruPolicy] = []
    opp_v5_ckpts_meta: List[dict] = []
    opp_v5_oracle_keys: List[torch.Tensor] = []
    opp_v5_slices: List[Tuple[int, int]] = []
    opp_v5_h: List[torch.Tensor] = []
    if n_ext > 0 and opp_v5_ckpt_paths:
        for op_path in opp_v5_ckpt_paths:
            m_opp, ck_opp = load_v5_model(
                op_path,
                device,
                target_obs_dim=V5_OBS_DIM,
                expected_sim_hash=sim_hash_val,
                allow_hash_mismatch=bool(args.allow_hash_mismatch),
                drop_ep_locked=True,
            )
            if m_opp.spatial_arch != "oracle_ptr":
                raise ValueError(f"--opp-v5-ckpts requires oracle_ptr checkpoints, got {m_opp.spatial_arch} in {op_path}")
            m_opp = m_opp.to(device=device, dtype=amp_dtype).eval()
            for p_o in m_opp.parameters():
                p_o.requires_grad_(False)
            if use_cuda:
                m_opp.gru.flatten_parameters()
            with torch.no_grad():
                ok_opp = m_opp.encode_oracle_static_keys(cand_feats_gpu)
            opp_v5_models.append(m_opp)
            opp_v5_ckpts_meta.append(ck_opp)
            opp_v5_oracle_keys.append(ok_opp)
        opp_v5_slices = _partition_external_slices(n_ext, len(opp_v5_models))
        for m_opp, (lo, hi) in zip(opp_v5_models, opp_v5_slices):
            opp_v5_h.append(m_opp.init_hidden(hi - lo, device, dtype=amp_dtype))

    # Fresh V5 student (FP32 train + BF16 rollout mirror)
    student = build_dagger_student(args, device)
    stu_inf = build_dagger_student(args, device).to(dtype=amp_dtype).eval()
    _sync_bf16_copy(student, stu_inf)
    if use_cuda:
        stu_inf.gru.flatten_parameters()
        stu_inf.critic_gru.flatten_parameters()

    # Optimizers
    actor_groups, actor_params = _make_adamw_groups(student, select_critic=False, lr=float(args.lr), weight_decay=float(args.weight_decay))
    critic_groups, critic_params = _make_adamw_groups(student, select_critic=True, lr=float(args.lr), weight_decay=float(args.weight_decay))
    adam_kwargs = {"eps": 1e-5}
    if use_cuda:
        adam_kwargs["fused"] = True
    opt_actor = torch.optim.AdamW(actor_groups, **adam_kwargs)
    opt_critic = torch.optim.AdamW(critic_groups, **adam_kwargs)

    # Masks & swap helpers
    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)
    v4_swap_cols, tail_swap_cols = _make_v5_swap_cols(device)
    v4_s2r_mask = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype) if (args.sim2real and teacher_mode == "v4") else None
    v5_s2r_mask = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if args.sim2real else None
    v5_s2r_mask_f32 = build_v5_sim2real_mask(V5_OBS_DIM, device, torch.float32) if args.sim2real else None
    ext_p1_idx_gpu = torch.from_numpy(ext_p1_idx).to(device) if n_ext > 0 else None

    # Pinned CPU env buffers
    obs0_pin, obs0_np = _pin_np((N, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((N, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((N, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    cand0_pin, cand0_np = _pin_np((N, 3, 2), torch.int64, use_cuda, np.uint64)
    v4_tm0_pin, v4_tm0_np = (
        _pin_np((N, SPATIAL_NUM_TYPES), torch.bool, use_cuda)
        if teacher_mode == "v4"
        else (None, None)
    )
    rew_np = np.empty((N,), dtype=np.float32)
    done_np = np.empty((N,), dtype=np.float32)
    rnd_np = np.empty((N,), dtype=np.int32)
    win_np = np.empty((N,), dtype=np.int32)
    aw0_np = np.ones((N,), dtype=np.uint8)
    dt0_np = np.ones((N,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((N,), torch.int64, use_cuda)

    tea_at5_np = np.empty((N,), dtype=np.int64)
    tea_a15_np = np.empty((N,), dtype=np.int64)
    zeros_n = np.zeros((N,), dtype=np.int64)

    if n_ext > 0:
        obs1_pin, obs1_np = _pin_np((n_ext, V5_P1_COMPACT_DIM), torch.bfloat16, use_cuda, np.uint16)
        tm1_pin, tm1_np = _pin_np((n_ext, V5_NUM_TYPES), torch.bool, use_cuda)
        pm1_pin, pm1_np = _pin_np((n_ext, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
        cand1_pin, cand1_np = _pin_np((n_ext, 3, 2), torch.int64, use_cuda, np.uint64)
        v4_tm1_pin, v4_tm1_np = (
            _pin_np((n_ext, SPATIAL_NUM_TYPES), torch.bool, use_cuda)
            if (teacher_mode == "v4" and not opp_v5_models)
            else (None, None)
        )
        aw1_np = np.ones((n_ext,), dtype=np.uint8)
        dt1_np = np.ones((n_ext,), dtype=np.uint8)
        p1_at5_np = np.empty((n_ext,), dtype=np.int64)
        p1_a15_np = np.empty((n_ext,), dtype=np.int64)
        zeros_ext = np.zeros((n_ext,), dtype=np.int64)
    else:
        obs1_pin = tm1_pin = pm1_pin = cand1_pin = v4_tm1_pin = None
        obs1_np = tm1_np = pm1_np = cand1_np = v4_tm1_np = aw1_np = dt1_np = None
        p1_at5_np = p1_a15_np = zeros_ext = None

    env.reset_v5_into_bf16(
        obs0_np, tm0_np, pm0_np,
        place_mode="oracle_ptr",
        cand_bits_p0=cand0_np,
        obs_p1=obs1_np,
        type_mask_p1=tm1_np,
        ptr_mask_p1=pm1_np,
        cand_bits_p1=cand1_np,
        map_ids=mids_np,
    )

    is_forked_np = np.zeros((N,), dtype=np.uint8)
    burnin_rem = np.zeros((N,), dtype=np.int32)
    if fork_enabled and fork_snaps_list and hasattr(env, "restore_env") and hasattr(env, "extract_obs_v5_into_bf16"):
        init_eligible = np.arange(N, dtype=np.int64) if fork_include_bots else ext_p1_idx
        if init_eligible.size > 0:
            init_fork_rng = np.random.default_rng(int(args.seed) + 7919)
            init_mask = init_fork_rng.random(int(init_eligible.size)) < fork_prob
            init_fork_idx = init_eligible[init_mask]
            if init_fork_idx.size > 0:
                for ei_i in init_fork_idx.tolist():
                    fi = int(init_fork_rng.integers(0, len(fork_snaps_list)))
                    env.restore_env(ei_i, fork_snaps_list[fi])
                env.extract_obs_v5_into_bf16(
                    obs0_np, tm0_np, pm0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    map_ids=mids_np,
                    indices=init_fork_idx,
                )
                if fork_burnin > 0:
                    burnin_rem[init_fork_idx] = fork_burnin

    h_tea0 = teacher.init_hidden(N, device, dtype=amp_dtype) if teacher is not None else None
    hc_tea0 = (
        teacher.init_critic_hidden(N, device, dtype=amp_dtype)
        if (teacher is not None and tea_has_sep_critic)
        else None
    )
    h_tea1 = (
        teacher.init_hidden(n_ext, device, dtype=amp_dtype)
        if (teacher is not None and n_ext > 0 and not opp_v5_models)
        else None
    )
    h_stu1 = (
        stu_inf.init_hidden(n_ext, device, dtype=amp_dtype)
        if (teacher is None and n_ext > 0 and not opp_v5_models)
        else None
    )

    h_stu = stu_inf.init_hidden(N, device, dtype=amp_dtype)
    hc_stu = stu_inf.init_critic_hidden(N, device, dtype=amp_dtype)

    # Rollout buffers on GPU (T, N, ...)
    buf_obs = torch.empty((T, N, V5_OBS_DIM), dtype=amp_dtype, device=device)
    buf_tmask = torch.empty((T, N, V5_NUM_TYPES), dtype=torch.bool, device=device)
    buf_pmask = torch.empty((T, N, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
    buf_cand = torch.empty((T, N, 3, 2), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_at = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_a1 = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_val = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_val_mask = (
        torch.zeros((T, N), dtype=torch.float32, device=device)
        if (teacher_mode == "dfa_ref" or fork_burnin > 0)
        else None
    )
    buf_vg = torch.ones((T, N), dtype=torch.float32, device=device) if fork_burnin > 0 else None
    buf_vg_cpu = np.ones((T, N), dtype=np.bool_) if fork_burnin > 0 else None

    buf_tea_at_cpu = np.empty((T, N), dtype=np.int64)
    buf_tea_farm_upg_cpu = np.zeros((T, N), dtype=np.bool_)
    buf_tea_gz_cpu = np.zeros((T, N), dtype=np.bool_)
    buf_done_cpu = np.zeros((T, N), dtype=np.bool_)
    buf_win_cpu = np.full((T, N), 0.5, dtype=np.float32)
    buf_prev_done_cpu = np.zeros((T, N), dtype=np.bool_)

    # Minibatch & Rust planner buffers
    n_mbs = max(1, min(int(args.minibatches), N))
    while n_mbs > 1 and (N % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = N // n_mbs
    plan_flat_pin, plan_flat_np = _pin_np((T * mb_envs,), torch.int64, use_cuda)
    plan_bs_np = np.empty((T,), dtype=np.int64)
    plan_isrc_pin, plan_isrc_np = _pin_np((mb_envs,), torch.int64, use_cuda)
    plan_idst_pin, plan_idst_np = _pin_np((mb_envs,), torch.int64, use_cuda)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed) + 999)

    opp_desc = (
        ",".join(f"{Path(p).stem}(dmap={m.map_summary_dim})" for p, m in zip(opp_v5_ckpt_paths, opp_v5_models))
        if opp_v5_models
        else ("v4_teacher" if teacher is not None else "student_selfplay")
    )
    tea_desc = (
        f"v4:{args.teacher_ckpt}(upd={tea_ckpt.get('update', -1)})"
        if teacher_mode == "v4"
        else "dfa_ref(native_rust)"
    )
    s5_str = ""
    if farm_only_p2_neg_weight != 1.0:
        s5_str += f" fonly_p2_w={farm_only_p2_neg_weight:.1f}"
    if teacher_early_republic:
        s5_str += " early_rep=1"
    if rep30_ptr_weight != 1.0:
        s5_str += f" rep30_w={rep30_ptr_weight:.1f}"
    print(
        f"[V5 DAGGER] teacher={tea_desc} | map_sum={map_summary_dim} ls={label_smooth:.3f}"
        f"{'(wait_only)' if label_smooth_wait_only else ''} nw_w={nonwait_weight:.1f} mv_w={macro_verb_weight:.1f} p2farm_w={upg_p2_farm_ptr_weight:.1f}{s5_str} "
        f"| N={N} (ext={n_ext}, opp={opp_desc}) T={T} updates={args.updates} epochs={args.epochs} mbs={n_mbs}x{mb_envs} "
        f"| mode={args.mode} beta={args.beta_start:.2f}->{args.beta_end:.2f} lr={args.lr:.1e}->{args.lr_end:.1e} "
        f"| sim2real={args.sim2real} wait1_only={wait1_only} disable_reserve={disable_reserve} "
        f"| sim_hash={sim_hash_val[:12]} | device={device}",
        flush=True,
    )

    t0 = time.perf_counter()
    ep_wins_w: deque = deque(maxlen=400)
    ep_rnds_w: deque = deque(maxlen=400)
    total_steps = 0
    stu_map_sum_arg = map_summaries_gpu if map_summary_dim > 0 else None

    for upd in range(1, int(args.updates) + 1):
        t_u0 = time.perf_counter()
        prog = float(upd - 1) / float(max(1, int(args.updates) - 1))
        beta = float(args.beta_start) + (float(args.beta_end) - float(args.beta_start)) * prog
        cur_lr = float(args.lr_end) + (float(args.lr) - float(args.lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))

        _sync_bf16_copy(student, stu_inf)
        with torch.no_grad():
            stu_oracle_keys = stu_inf.encode_oracle_static_keys(cand_feats_gpu)

        h_stu_init = h_stu.clone()
        hc_stu_init = hc_stu.clone()
        tea_act_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
        tea_gz_cnt = 0
        tea_smfc_cnt = 0
        upd_n_fallbacks = 0
        upd_rep30_ov = 0
        upd_pre10_ov = 0

        # ---- Rollout Phase (T steps, ZERO RL!) ----
        with torch.no_grad():
            for t in range(T):
                obs0_priv_g = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                obs0_v5_act = apply_v5_sim2real(obs0_priv_g, v5_s2r_mask)

                tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                cand0_g = cand0_pin.to(device, non_blocking=use_cuda)
                mi0_g = mids_pin.to(device, non_blocking=use_cuda)

                # 1. Teacher labels (+ optional teacher privileged value in v4 mode)
                if teacher_mode == "v4":
                    assert teacher is not None and h_tea0 is not None and v4_tm0_pin is not None and v4_tm0_np is not None
                    obs0_v4_priv = v5_obs_to_v4_obs(obs0_priv_g)
                    obs0_v4_act = apply_v4_sim2real(obs0_v4_priv, v4_s2r_mask)
                    env.get_spatial_type_masks_into(0, v4_tm0_np)
                    v4_tm0_g = v4_tm0_pin.to(device, non_blocking=use_cuda)
                    at4, ac4, af4, _, _, _, _, val_t_raw, h_tea0, _, _ = act_spatial_batch(
                        teacher, env, 0, None, obs0_v4_act, v4_tm0_g, None, mi0_g,
                        tea_k_table, h_tea0, bit_masks_64, greedy=bool(args.teacher_greedy), amp_dtype=amp_dtype,
                    )
                    if tea_has_sep_critic and hc_tea0 is not None:
                        raw_v_tea, hc_tea0 = teacher.forward_critic_step(obs0_v4_priv, hc_tea0)
                        v_tea_prob = teacher.value_from_raw(raw_v_tea)
                    else:
                        v_tea_prob = teacher.value_from_raw(val_t_raw)
                    if getattr(teacher, "vf_loss", "bce") != "bce":
                        v_tea_prob = ((v_tea_prob * 0.1) + 1.0).mul(0.5).clamp(0.0, 1.0)
                    env.v4_actions_to_v5_labels_into(0, at4, ac4, af4, tea_at5_np, tea_a15_np)
                    buf_tea_val[t].copy_(v_tea_prob.clamp(0.0, 1.0))
                else:
                    env.expert_dfa_ref_v5_labels_into(0, tea_at5_np, tea_a15_np)
                    san_at, san_a1, n_fb = sanitize_v5_teacher_labels(
                        tea_at5_np, tea_a15_np, tm0_np, pm0_np, cand0_np
                    )
                    tea_at5_np[:] = san_at
                    tea_a15_np[:] = san_a1
                    upd_n_fallbacks += n_fb

                if teacher_early_republic:
                    ov_at, ov_a1, n_rep30_t, n_pre10_t = apply_early_republic_teacher_overlay(
                        obs0_np, tm0_np, pm0_np, tea_at5_np, tea_a15_np
                    )
                    tea_at5_np[:] = ov_at
                    tea_a15_np[:] = ov_a1
                    upd_rep30_ov += n_rep30_t
                    upd_pre10_ov += n_pre10_t

                tea_act_hist += np.bincount(tea_at5_np, minlength=V5_NUM_TYPES)
                is_fupg_t, is_gz_t, is_smfc_t = classify_teacher_farm_upg_and_abilities(
                    obs0_pin, tea_at5_np, tea_a15_np
                )
                buf_tea_farm_upg_cpu[t] = is_fupg_t
                buf_tea_gz_cpu[t] = is_gz_t
                tea_gz_cnt += int(is_gz_t.sum())
                tea_smfc_cnt += int(is_smfc_t.sum())

                if fork_burnin > 0:
                    assert buf_vg_cpu is not None
                    buf_vg_cpu[t] = burnin_rem <= 0
                    dec_b = burnin_rem > 0
                    if dec_b.any():
                        burnin_rem[dec_b] -= 1

                # 2. V5 student step (synchronizes h_stu/hc_stu along the live trajectory!)
                out_stu = act_v5_batch(
                    model=stu_inf,
                    env=env,
                    player_idx=0,
                    env_indices_np=None,
                    obs_actor_gpu=obs0_v5_act,
                    obs_priv_gpu=obs0_priv_g,
                    tmask_gpu=tm0_g,
                    pmask_gpu=pm0_g,
                    place_bits_gpu=cand0_g,
                    map_ids_gpu=mi0_g,
                    awake_mask_gpu=None,
                    h=h_stu,
                    hc=hc_stu,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    bit_masks_16=bit_masks_16,
                    oracle_static_keys=stu_oracle_keys,
                    oracle_cand_xy=cand_xy_gpu,
                    z_gpu=None,
                    greedy=False,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                    map_summaries=stu_map_sum_arg,
                )
                h_stu = out_stu["h"]
                hc_stu = out_stu["hc"]

                # Store supervised training targets
                buf_obs[t].copy_(obs0_priv_g)
                buf_tmask[t].copy_(tm0_g)
                buf_pmask[t].copy_(pm0_g)
                buf_cand[t].copy_(cand0_g)
                buf_mids[t].copy_(mi0_g)
                buf_tea_at[t].copy_(torch.from_numpy(tea_at5_np).to(device, non_blocking=use_cuda))
                buf_tea_a1[t].copy_(torch.from_numpy(tea_a15_np).to(device, non_blocking=use_cuda))
                buf_tea_at_cpu[t] = tea_at5_np

                # DAgger execution mix: teacher with prob `beta`, student with prob `1 - beta`
                if beta >= 0.999:
                    exec_at0 = tea_at5_np
                    exec_a10 = tea_a15_np
                elif beta <= 0.001:
                    exec_at0 = out_stu["at_np"]
                    exec_a10 = out_stu["arg1_np"]
                else:
                    use_tea = rng.random(N) < beta
                    exec_at0 = np.where(use_tea, tea_at5_np, out_stu["at_np"])
                    exec_a10 = np.where(use_tea, tea_a15_np, out_stu["arg1_np"])

                # External P1 slots: frozen V5 opponents (--opp-v5-ckpts), frozen V4 teacher, or student self-play
                if n_ext > 0:
                    assert ext_p1_idx_gpu is not None and obs1_pin is not None
                    obs1_comp_g = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    obs1_priv = reconstruct_v5_p1_from_compact(
                        obs0_priv_g.index_select(0, ext_p1_idx_gpu),
                        obs1_comp_g,
                        v4_swap_cols,
                        tail_swap_cols,
                    )
                    mi1_g = mi0_g.index_select(0, ext_p1_idx_gpu)
                    if opp_v5_models:
                        obs1_v5_act = apply_v5_sim2real(obs1_priv, v5_s2r_mask)
                        tm1_g = tm1_pin.to(device, non_blocking=use_cuda)
                        pm1_g = pm1_pin.to(device, non_blocking=use_cuda)
                        cand1_g = cand1_pin.to(device, non_blocking=use_cuda)
                        for op_i, (lo, hi) in enumerate(opp_v5_slices):
                            m_opp = opp_v5_models[op_i]
                            ck_opp = opp_v5_ckpts_meta[op_i]
                            n_s = hi - lo
                            tm1_sel = tm1_g[lo:hi].clone()
                            if bool(ck_opp.get("forbid_farm", False)):
                                tm1_sel[:, 4] = False
                                tm1_sel[:, 21] = False
                            if bool(ck_opp.get("disable_reserve", False)):
                                tm1_sel[:, 18:24] = False
                            if bool(ck_opp.get("wait1_only", False)):
                                tm1_sel[:, 1:3] = False
                            opp_z_role = str(ck_opp.get("strategy_z", "") or "")
                            opp_z_g = (
                                make_strategy_z_tensor(opp_z_role, n_s, m_opp.z_dim, device, amp_dtype)
                                if (opp_z_role and opp_z_role != "mix" and m_opp.z_dim > 0)
                                else None
                            )
                            out_opp = act_v5_batch(
                                model=m_opp,
                                env=env,
                                player_idx=1,
                                env_indices_np=ext_p1_idx[lo:hi],
                                obs_actor_gpu=obs1_v5_act[lo:hi],
                                obs_priv_gpu=None,
                                tmask_gpu=tm1_sel,
                                pmask_gpu=pm1_g[lo:hi],
                                place_bits_gpu=cand1_g[lo:hi],
                                map_ids_gpu=mi1_g[lo:hi],
                                awake_mask_gpu=None,
                                h=opp_v5_h[op_i],
                                hc=None,
                                bit_masks_64=bit_masks_64,
                                bit_masks_24=bit_masks_24,
                                bit_masks_16=bit_masks_16,
                                oracle_static_keys=opp_v5_oracle_keys[op_i],
                                oracle_cand_xy=cand_xy_gpu,
                                z_gpu=opp_z_g,
                                greedy=False,
                                compute_logp=False,
                                amp_dtype=amp_dtype,
                                map_summaries=(map_summaries_gpu if m_opp.map_summary_dim > 0 else None),
                            )
                            opp_v5_h[op_i] = out_opp["h"]
                            p1_at5_np[lo:hi] = out_opp["at_np"]
                            p1_a15_np[lo:hi] = out_opp["arg1_np"]
                    elif teacher is not None and h_tea1 is not None and v4_tm1_pin is not None and v4_tm1_np is not None:
                        obs1_v4_act = apply_v4_sim2real(v5_obs_to_v4_obs(obs1_priv), v4_s2r_mask)
                        env.get_spatial_type_masks_into(1, v4_tm1_np)
                        v4_tm1_g = v4_tm1_pin.to(device, non_blocking=use_cuda)
                        at4_1, ac4_1, af4_1, _, _, _, _, _, h_tea1, _, _ = act_spatial_batch(
                            teacher, env, 1, ext_p1_idx, obs1_v4_act, v4_tm1_g, None, mi1_g,
                            tea_k_table, h_tea1, bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                        )
                        env.v4_actions_to_v5_labels_into(1, at4_1, ac4_1, af4_1, p1_at5_np, p1_a15_np)
                    else:
                        assert h_stu1 is not None
                        obs1_v5_act = apply_v5_sim2real(obs1_priv, v5_s2r_mask)
                        tm1_g = tm1_pin.to(device, non_blocking=use_cuda)
                        pm1_g = pm1_pin.to(device, non_blocking=use_cuda)
                        cand1_g = cand1_pin.to(device, non_blocking=use_cuda)
                        out_sp = act_v5_batch(
                            model=stu_inf,
                            env=env,
                            player_idx=1,
                            env_indices_np=ext_p1_idx,
                            obs_actor_gpu=obs1_v5_act,
                            obs_priv_gpu=None,
                            tmask_gpu=tm1_g,
                            pmask_gpu=pm1_g,
                            place_bits_gpu=cand1_g,
                            map_ids_gpu=mi1_g,
                            awake_mask_gpu=None,
                            h=h_stu1,
                            hc=None,
                            bit_masks_64=bit_masks_64,
                            bit_masks_24=bit_masks_24,
                            bit_masks_16=bit_masks_16,
                            oracle_static_keys=stu_oracle_keys,
                            oracle_cand_xy=cand_xy_gpu,
                            z_gpu=None,
                            greedy=False,
                            compute_logp=False,
                            amp_dtype=amp_dtype,
                            map_summaries=stu_map_sum_arg,
                        )
                        h_stu1 = out_sp["h"]
                        p1_at5_np[:] = out_sp["at_np"]
                        p1_a15_np[:] = out_sp["arg1_np"]

                if use_cuda:
                    # Ensure all async H2D DMAs from pinned obs/mask buffers complete before Rust overwrites them.
                    torch.cuda.current_stream().synchronize()

                env.step_v5_into_bf16(
                    exec_at0, exec_a10, zeros_n,
                    p1_at5_np, p1_a15_np, zeros_ext,
                    obs0_np, tm0_np, pm0_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    awake_p1=aw1_np,
                    dt_p1=dt1_np,
                    map_ids=mids_np,
                    is_forked_out=(is_forked_np if fork_enabled else None),
                    force_wake=(t == T - 1),
                )

                d0_bool = done_np > 0.5
                buf_done_cpu[t] = d0_bool
                if d0_bool.any():
                    if fork_burnin > 0:
                        fk_d = d0_bool & (is_forked_np > 0)
                        nf_d = d0_bool & (is_forked_np == 0)
                        burnin_rem[fk_d] = fork_burnin
                        burnin_rem[nf_d] = 0
                    d0_g = torch.from_numpy(d0_bool).to(device, non_blocking=use_cuda)
                    if h_tea0 is not None:
                        h_tea0[:, d0_g, :] = 0.0
                    if hc_tea0 is not None:
                        hc_tea0[:, d0_g, :] = 0.0
                    h_stu[:, d0_g, :] = 0.0
                    hc_stu[:, d0_g, :] = 0.0
                    if n_ext > 0:
                        d_ext = d0_bool[ext_p1_idx]
                        if d_ext.any():
                            if opp_v5_models:
                                for op_i, (lo, hi) in enumerate(opp_v5_slices):
                                    d_sl = d_ext[lo:hi]
                                    if d_sl.any():
                                        opp_v5_h[op_i][:, torch.from_numpy(d_sl).to(device, non_blocking=use_cuda), :] = 0.0
                            elif h_tea1 is not None:
                                h_tea1[:, torch.from_numpy(d_ext).to(device, non_blocking=use_cuda), :] = 0.0
                            elif h_stu1 is not None:
                                h_stu1[:, torch.from_numpy(d_ext).to(device, non_blocking=use_cuda), :] = 0.0
                    for ei in np.flatnonzero(d0_bool):
                        ep_rnds_w.append(int(rnd_np[ei]))
                        wc = int(win_np[ei])
                        outcome_f = 1.0 if wc > 0 else (0.5 if wc == 0 else 0.0)
                        buf_win_cpu[t, ei] = outcome_f
                        ep_wins_w.append(outcome_f)

        # Copy fork burn-in valid_grad mask to GPU and combine with critic valid mask
        vg_cpu_flat = None
        if fork_burnin > 0:
            assert buf_vg is not None and buf_vg_cpu is not None
            vg_f32_np = buf_vg_cpu.astype(np.float32)
            buf_vg.copy_(torch.from_numpy(vg_f32_np).to(device, non_blocking=use_cuda))
            vg_cpu_flat = buf_vg_cpu.reshape(-1)

        # In dfa_ref mode, build exact MC finished-episode win-outcome targets for the privileged critic
        # (and intersect with fork burn-in mask so burn-in tokens NEVER contribute to critic BCE!)
        val_mask_cpu_flat = None
        if teacher_mode == "dfa_ref":
            assert buf_val_mask is not None
            mc_targets_np, mc_valid_np = compute_mc_win_targets(buf_done_cpu, buf_win_cpu)
            if fork_burnin > 0:
                assert buf_vg_cpu is not None
                mc_valid_np = mc_valid_np * buf_vg_cpu.astype(np.float32)
            buf_tea_val.copy_(torch.from_numpy(mc_targets_np).to(device, non_blocking=use_cuda))
            buf_val_mask.copy_(torch.from_numpy(mc_valid_np).to(device, non_blocking=use_cuda))
            val_mask_cpu_flat = mc_valid_np.reshape(-1)
        elif fork_burnin > 0:
            assert buf_val_mask is not None and buf_vg is not None and buf_vg_cpu is not None
            buf_val_mask.copy_(buf_vg)
            val_mask_cpu_flat = buf_vg_cpu.astype(np.float32).reshape(-1)

        # ---- Pure Supervised DAgger Update (ZERO RL!) ----
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_lr

        buf_prev_done_cpu[0, :] = False
        if T > 1:
            buf_prev_done_cpu[1:, :] = buf_done_cpu[:-1, :]

        obs_flat = buf_obs.view(-1, V5_OBS_DIM)
        tm_flat = buf_tmask.view(-1, V5_NUM_TYPES)
        pm_flat = buf_pmask.view(-1, V5_NUM_PTR_TYPES)
        cand_flat = buf_cand.view(-1, 3, 2)
        mi_flat = buf_mids.view(-1)
        tat_flat = buf_tea_at.view(-1)
        ta1_flat = buf_tea_a1.view(-1)
        tval_flat = buf_tea_val.view(-1)
        vmask_flat = buf_val_mask.view(-1) if buf_val_mask is not None else None
        vg_flat = buf_vg.view(-1) if buf_vg is not None else None
        tat_cpu_flat = buf_tea_at_cpu.reshape(-1)
        fupg_cpu_flat = buf_tea_farm_upg_cpu.reshape(-1)
        gz_cpu_flat = buf_tea_gz_cpu.reshape(-1)

        student.train()
        m_ce_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ce_ptr = torch.zeros((), dtype=torch.float32, device=device)
        m_ce_cand = torch.zeros((), dtype=torch.float32, device=device)
        m_bce_vf = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_nw = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_ptr = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_cand = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_fupg_num = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_gz_num = torch.zeros((), dtype=torch.float32, device=device)
        n_mb_ran = 0
        n_vf_mbs = 0
        n_ptr_mbs = 0
        n_cand_mbs = 0
        n_nw_mbs = 0
        n_fupg_tok = 0
        n_gz_tok = 0
        n_stu_p2_leak = 0
        n_stu_p2_tok = 0

        for _ep in range(int(args.epochs)):
            perm = np.random.permutation(N)
            for mb in range(n_mbs):
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                    buf_prev_done_cpu, mb_idx, plan_flat_np, plan_bs_np, plan_isrc_np, plan_idst_np
                )
                total_tok = T * mb_envs
                f_src_np = plan_flat_np[:total_tok]
                f_idx = plan_flat_pin[:total_tok].to(device)
                bs_cpu = torch.from_numpy(plan_bs_np[:max_len].copy())
                isrc_t = plan_isrc_pin[:n_init].to(device) if n_init > 0 else None
                idst_t = plan_idst_pin[:n_init].to(device) if n_init > 0 else None

                at_mb_cpu = tat_cpu_flat[f_src_np]
                fupg_mb_cpu = fupg_cpu_flat[f_src_np]
                gz_mb_cpu = gz_cpu_flat[f_src_np]
                if fork_burnin > 0 and vg_cpu_flat is not None:
                    vg_mb_cpu = vg_cpu_flat[f_src_np]
                    if float(vg_mb_cpu.sum()) < 0.5:
                        continue
                    ptr_loc_np = np.flatnonzero(
                        vg_mb_cpu & (at_mb_cpu >= V5_PTR_TYPE_START) & (at_mb_cpu < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                    )
                    pl_loc_np = np.flatnonzero(vg_mb_cpu & (at_mb_cpu >= 3) & (at_mb_cpu <= 5))
                    nw_loc_np = np.flatnonzero(vg_mb_cpu & (at_mb_cpu > 0))
                    fupg_loc_np = np.flatnonzero(vg_mb_cpu & fupg_mb_cpu)
                    gz_loc_np = np.flatnonzero(vg_mb_cpu & gz_mb_cpu)
                else:
                    ptr_loc_np = np.flatnonzero(
                        (at_mb_cpu >= V5_PTR_TYPE_START) & (at_mb_cpu < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                    )
                    pl_loc_np = np.flatnonzero((at_mb_cpu >= 3) & (at_mb_cpu <= 5))
                    nw_loc_np = np.flatnonzero(at_mb_cpu > 0)
                    fupg_loc_np = np.flatnonzero(fupg_mb_cpu)
                    gz_loc_np = np.flatnonzero(gz_mb_cpu)

                obs_priv = obs_flat.index_select(0, f_idx)
                obs_act = apply_v5_sim2real(obs_priv, v5_s2r_mask if use_cuda else v5_s2r_mask_f32)
                tm_p = tm_flat.index_select(0, f_idx)
                tat_p = tat_flat.index_select(0, f_idx)
                tval_p = tval_flat.index_select(0, f_idx)
                vg_p = vg_flat.index_select(0, f_idx) if vg_flat is not None else None
                ms_p = (
                    map_summaries_gpu.index_select(0, mi_flat.index_select(0, f_idx))
                    if map_summary_dim > 0
                    else None
                )

                h_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                hc_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    h_in[0].index_copy_(0, idst_t, h_stu_init[0].index_select(0, isrc_t))
                    hc_in[0].index_copy_(0, idst_t, hc_stu_init[0].index_select(0, isrc_t))

                opt_actor.zero_grad(set_to_none=True)
                opt_critic.zero_grad(set_to_none=True)

                t_logits, h_out = student.forward_actor_packed(
                    obs_act if use_cuda else obs_act.float(),
                    bs_cpu,
                    h_in if use_cuda else h_in.float(),
                    z_packed=None,
                    use_bf16=use_cuda,
                    map_summary=ms_p,
                )
                head1_tok_w: Optional[torch.Tensor] = None
                head1_sup_smooth: Optional[torch.Tensor] = None
                if farm_only_p2_neg_weight > 1.0:
                    p2_bits_mb = pm_flat.index_select(0, f_idx)[:, _UPG_P2_VERB_IDX]
                    p2_mask_mb = unpack_u32_bits_24(p2_bits_mb, bit_masks_24)
                    farm_only_p2_mb = detect_farm_only_p2_tokens(obs_act, tm_p, p2_mask_mb)
                    head1_sup_smooth = farm_only_p2_mb
                    neg_mask = farm_only_p2_mb & (tat_p != _UPG_P2_IDX)
                    ones_h1 = torch.ones((total_tok,), dtype=torch.float32, device=device)
                    head1_tok_w = torch.where(
                        neg_mask,
                        torch.full_like(ones_h1, farm_only_p2_neg_weight),
                        ones_h1,
                    )

                ce_type, acc_type = _masked_ce_and_acc(
                    t_logits,
                    tm_p,
                    tat_p,
                    label_smooth=label_smooth,
                    valid_grad=vg_p,
                    nonwait_weight=nonwait_weight,
                    macro_verb_weight=macro_verb_weight,
                    label_smooth_wait_only=label_smooth_wait_only,
                    token_weights=head1_tok_w,
                    suppress_smooth_mask=head1_sup_smooth,
                )
                total_loss = ce_type

                if nw_loc_np.size > 0:
                    nw_loc = torch.from_numpy(nw_loc_np).to(device, non_blocking=use_cuda)
                    nw_masked = t_logits.index_select(0, nw_loc).float().masked_fill(~tm_p.index_select(0, nw_loc), -1e9)
                    m_acc_nw = m_acc_nw + (nw_masked.argmax(dim=-1) == tat_p.index_select(0, nw_loc)).float().mean().detach()
                    n_nw_mbs += 1

                if fupg_loc_np.size > 0:
                    fupg_loc = torch.from_numpy(fupg_loc_np).to(device, non_blocking=use_cuda)
                    fupg_masked = t_logits.index_select(0, fupg_loc).float().masked_fill(~tm_p.index_select(0, fupg_loc), -1e9)
                    m_acc_fupg_num = m_acc_fupg_num + (fupg_masked.argmax(dim=-1) == tat_p.index_select(0, fupg_loc)).float().sum().detach()
                    n_fupg_tok += int(fupg_loc_np.size)

                if gz_loc_np.size > 0:
                    gz_loc = torch.from_numpy(gz_loc_np).to(device, non_blocking=use_cuda)
                    gz_masked = t_logits.index_select(0, gz_loc).float().masked_fill(~tm_p.index_select(0, gz_loc), -1e9)
                    m_acc_gz_num = m_acc_gz_num + (gz_masked.argmax(dim=-1) == tat_p.index_select(0, gz_loc)).float().sum().detach()
                    n_gz_tok += int(gz_loc_np.size)

                if ptr_loc_np.size > 0:
                    ptr_loc = torch.from_numpy(ptr_loc_np).to(device, non_blocking=use_cuda)
                    f_ptr = f_idx.index_select(0, ptr_loc)
                    tat_ptr = tat_p.index_select(0, ptr_loc)
                    verbs = tat_ptr - V5_PTR_TYPE_START
                    ta1_ptr = ta1_flat.index_select(0, f_ptr)
                    obs_ptr = obs_act.index_select(0, ptr_loc)
                    p_bits = pm_flat.index_select(0, f_ptr).gather(1, verbs.unsqueeze(1)).squeeze(1)
                    p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        p_logits = student.tower_ptr_logits(
                            h_out.index_select(0, ptr_loc),
                            obs_ptr,
                            verbs,
                        )
                    ptr_weights: Optional[torch.Tensor] = None
                    if upg_p2_farm_ptr_weight != 1.0:
                        ptr_weights = compute_upg_p2_farm_ptr_weights(
                            obs_ptr,
                            p_mask,
                            tat_ptr,
                            ta1_ptr,
                            upg_p2_farm_ptr_weight=upg_p2_farm_ptr_weight,
                        )
                    if rep30_ptr_weight != 1.0:
                        w_rep30 = compute_rep30_farm_ptr_weights(
                            obs_ptr,
                            tat_ptr,
                            ta1_ptr,
                            rep30_ptr_weight=rep30_ptr_weight,
                        )
                        ptr_weights = w_rep30 if ptr_weights is None else (ptr_weights * w_rep30)
                    ce_ptr, acc_ptr = _masked_ce_and_acc(
                        p_logits,
                        p_mask,
                        ta1_ptr,
                        label_smooth=0.0,
                        token_weights=ptr_weights,
                    )
                    total_loss = total_loss + 0.5 * ce_ptr
                    m_ce_ptr = m_ce_ptr + ce_ptr.detach()
                    m_acc_ptr = m_acc_ptr + acc_ptr.detach()
                    n_ptr_mbs += 1

                # Diagnostic telemetry: on ticks where student argmax Head-1 action is UpgradeP2 (7),
                # measure how often student's argmax pointer targets a sub-BRF Farm (0-1 trap).
                with torch.no_grad():
                    stu_p2_loc = select_stu_upg_p2_indices(t_logits.detach(), tm_p, valid_mask=vg_p)
                    if stu_p2_loc.numel() > 0:
                        f_sp2 = f_idx.index_select(0, stu_p2_loc)
                        p2_verbs = torch.full(
                            (int(stu_p2_loc.numel()),),
                            _UPG_P2_VERB_IDX,
                            dtype=torch.long,
                            device=device,
                        )
                        obs_sp2 = obs_act.index_select(0, stu_p2_loc)
                        p2_bits = pm_flat.index_select(0, f_sp2)[:, _UPG_P2_VERB_IDX]
                        p2_mask = unpack_u32_bits_24(p2_bits, bit_masks_24)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            p2_logits = student.tower_ptr_logits(
                                h_out.detach().index_select(0, stu_p2_loc),
                                obs_sp2,
                                p2_verbs,
                            )
                        lk_c, tot_c = count_sub_brf_ptr_leaks(obs_sp2, p2_logits, p2_mask)
                        n_stu_p2_leak += lk_c
                        n_stu_p2_tok += tot_c

                if pl_loc_np.size > 0:
                    pl_loc = torch.from_numpy(pl_loc_np).to(device, non_blocking=use_cuda)
                    f_pl = f_idx.index_select(0, pl_loc)
                    slots = tat_p.index_select(0, pl_loc) - 3
                    ta1_pl = ta1_flat.index_select(0, f_pl)
                    mids_pl = mi_flat.index_select(0, f_pl)
                    pb_all = cand_flat.index_select(0, f_pl)
                    pb_sel = pb_all.gather(1, slots.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
                    cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        o_static = student.encode_oracle_static_keys(cand_feats_gpu)
                        o_logits = student.oracle_place_logits(
                            h_out.index_select(0, pl_loc),
                            obs_act.index_select(0, pl_loc),
                            slots,
                            mids_pl,
                            o_static,
                            cand_xy_gpu,
                        )
                    ce_cand, acc_cand = _masked_ce_and_acc(o_logits, cmask, ta1_pl, label_smooth=0.0)
                    total_loss = total_loss + 0.5 * ce_cand
                    m_ce_cand = m_ce_cand + ce_cand.detach()
                    m_acc_cand = m_acc_cand + acc_cand.detach()
                    n_cand_mbs += 1

                # Privileged critic training:
                #   - v4 mode:      BCE(V_stu_priv, V_tea_priv) on all tokens
                #   - dfa_ref mode: MC BCE(raw_v, win_outcome) strictly on finished-episode trajectories
                run_critic = True
                vf_valid_cnt = float(total_tok)
                if val_mask_cpu_flat is not None:
                    vf_valid_cnt = float(val_mask_cpu_flat[f_src_np].sum())
                    run_critic = vf_valid_cnt >= 0.5

                if run_critic:
                    raw_val_stu = student.forward_critic_packed(
                        obs_priv if use_cuda else obs_priv.float(),
                        bs_cpu,
                        hc_in if use_cuda else hc_in.float(),
                        z_packed=None,
                        use_bf16=use_cuda,
                        map_summary=ms_p,
                    )
                    if vmask_flat is not None:
                        vm_p = vmask_flat.index_select(0, f_idx)
                        vf_per = F.binary_cross_entropy_with_logits(
                            raw_val_stu.float(),
                            tval_p.clamp(1e-4, 1.0 - 1e-4),
                            reduction="none",
                        )
                        bce_vf = (vf_per * vm_p).sum() / max(vf_valid_cnt, 1.0)
                    else:
                        bce_vf = F.binary_cross_entropy_with_logits(
                            raw_val_stu.float(),
                            tval_p.clamp(1e-4, 1.0 - 1e-4),
                        )
                    total_loss = total_loss + 0.5 * bce_vf
                    m_bce_vf = m_bce_vf + bce_vf.detach()
                    n_vf_mbs += 1

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                opt_actor.step()
                if run_critic:
                    torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                    opt_critic.step()

                m_ce_t = m_ce_t + ce_type.detach()
                m_acc_t = m_acc_t + acc_type.detach()
                n_mb_ran += 1

        total_steps += T * N
        dt_u = time.perf_counter() - t_u0

        if upd == 1 or upd % int(args.log_every) == 0 or upd == int(args.updates):
            inv = 1.0 / max(n_mb_ran, 1)
            ce_t_v = float(m_ce_t.item()) * inv
            ce_ptr_v = float(m_ce_ptr.item()) / max(n_ptr_mbs, 1)
            ce_cand_v = float(m_ce_cand.item()) / max(n_cand_mbs, 1)
            bce_vf_v = float(m_bce_vf.item()) / max(n_vf_mbs, 1) if n_vf_mbs > 0 else 0.0
            acc_t_v = 100.0 * float(m_acc_t.item()) * inv
            acc_nw_v = 100.0 * float(m_acc_nw.item()) / max(n_nw_mbs, 1)
            acc_ptr_v = 100.0 * float(m_acc_ptr.item()) / max(n_ptr_mbs, 1)
            acc_cand_v = 100.0 * float(m_acc_cand.item()) / max(n_cand_mbs, 1)
            acc_fupg_str = (
                f"{100.0 * float(m_acc_fupg_num.item()) / n_fupg_tok:5.1f}%"
                if n_fupg_tok > 0
                else "  n/a"
            )
            acc_gz_str = (
                f"{100.0 * float(m_acc_gz_num.item()) / n_gz_tok:5.1f}%"
                if n_gz_tok > 0
                else "  n/a"
            )
            sub_brf_p2_leak_str = (
                f"{100.0 * float(n_stu_p2_leak) / float(n_stu_p2_tok):.1f}%({n_stu_p2_leak}/{n_stu_p2_tok})"
                if n_stu_p2_tok > 0
                else "n/a(0/0)"
            )
            wr_w = 100.0 * (sum(ep_wins_w) / len(ep_wins_w)) if ep_wins_w else 0.0
            avgr_w = (sum(ep_rnds_w) / len(ep_rnds_w)) if ep_rnds_w else 0.0
            tot_tea = float(max(int(tea_act_hist.sum()), 1))
            farm_pct = 100.0 * float(tea_act_hist[_FARM_PLACE_IDX]) / tot_tea
            upgp1_pct = 100.0 * float(tea_act_hist[_UPG_P1_IDX]) / tot_tea
            smfc_pct = 100.0 * float(tea_smfc_cnt) / tot_tea
            gz_pct = 100.0 * float(tea_gz_cnt) / tot_tea
            send_pct = 100.0 * float(tea_act_hist[_SEND_TYPE_INDICES].sum()) / tot_tea
            wait_pct = 100.0 * float(tea_act_hist[_WAIT_TYPE_INDICES].sum()) / tot_tea
            fb_str = f" fb={upd_n_fallbacks}" if upd_n_fallbacks > 0 else ""
            ov_str = f" RepOv=({upd_rep30_ov}/{upd_pre10_ov})" if teacher_early_republic else ""
            el = time.perf_counter() - t0
            print(
                f"[DAGGER {upd:3d}/{args.updates}] beta={beta:.2f} lr={cur_lr:.1e} "
                f"| CE(t/ptr/cand)={ce_t_v:.4f}/{ce_ptr_v:.4f}/{ce_cand_v:.4f} VF_BCE={bce_vf_v:.4f} "
                f"| Acc(all/nw/ptr/cand)={acc_t_v:5.1f}/{acc_nw_v:5.1f}/{acc_ptr_v:5.1f}/{acc_cand_v:5.1f}% "
                f"Acc(FarmUpg/GZ)={acc_fupg_str}/{acc_gz_str} SubBrfP2Leak={sub_brf_p2_leak_str} "
                f"| ForkP={fork_prob:.2f} Tea(Farm/UpgP1/SMFC/GZ/Send/Wait)={farm_pct:.2f}/{upgp1_pct:.2f}/{smfc_pct:.2f}/{gz_pct:.2f}/{send_pct:.2f}/{wait_pct:.1f}%{ov_str}{fb_str} "
                f"| RollWR={wr_w:5.1f}% (n={len(ep_wins_w)}) R={avgr_w:4.1f} | dt={dt_u:.2f}s tot={el:.1f}s",
                flush=True,
            )

        if (args.save_every > 0 and upd % int(args.save_every) == 0) or upd == int(args.updates):
            save_v5_checkpoint(
                str(out_path),
                student,
                opt_actor,
                opt_critic,
                upd,
                total_steps,
                sim_hash_val,
                extra=build_dagger_checkpoint_extra(args, elapsed_s=(time.perf_counter() - t0)),
            )

    print(
        f"[V5 DAGGER DONE] teacher_mode={teacher_mode} updates={args.updates} | wall={time.perf_counter() - t0:.1f}s | saved={out_path}",
        flush=True,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Zero-RL Online Stateful DAgger Cloning: v4 Spatial or DfaReferenceBot -> V5 oracle_ptr"
    )
    p.add_argument(
        "--teacher-mode",
        choices=("v4", "dfa_ref"),
        default="v4",
        help="Teacher source: 'v4' (frozen v4 Spatial checkpoint) or 'dfa_ref' (native Rust DfaReferenceBot)",
    )
    p.add_argument(
        "--teacher-ckpt",
        "--v4-ckpt",
        dest="teacher_ckpt",
        default="checkpoints_gate2_m22/s303/spatial_latest.pt",
        help="Frozen v4 Spatial teacher checkpoint (optional/ignored when --teacher-mode dfa_ref)",
    )
    p.add_argument(
        "--opp-v5-ckpts",
        nargs="*",
        default=[],
        help="Optional frozen V5 opponent checkpoints for external P1 slots (D_map=0/48 auto-detected)",
    )
    p.add_argument("--out", default="checkpoints_gate3/v5min_clone_s303.pt")
    p.add_argument("--tag", default="v5min_clone_s303")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--mode", type=int, default=22)
    p.add_argument("--drill-mix", action="store_true")
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--beta-start", type=float, default=1.0)
    p.add_argument("--beta-end", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-end", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--label-smooth", type=float, default=0.0, help="Masked Head-1 legal-only label smoothing epsilon (e.g. 0.03)")
    p.add_argument(
        "--label-smooth-wait-only",
        action="store_true",
        default=False,
        help="Apply --label-smooth ONLY on Wait1 (target==0) tokens; exact 0.0 smoothing on all non-Wait tokens",
    )
    p.add_argument(
        "--nonwait-weight",
        type=float,
        default=1.0,
        help="Per-token Head-1 CE weight for non-Wait1 actions outside _MACRO_VERB_IDS (default: 1.0; Stage 3: 3.0)",
    )
    p.add_argument(
        "--macro-verb-weight",
        type=float,
        default=1.0,
        help="Per-token Head-1 CE weight for macro verbs {PlaceFarm, PlaceAce, UpgradeP1, UpgradeP2, Ability, SendBfb/FCBfb/Zomg/FCZomg} (default: 1.0; Stage 3: 8.0)",
    )
    p.add_argument(
        "--upg-p2-farm-ptr-weight",
        type=float,
        default=1.0,
        help="Pointer CE weight multiplier on UpgradeP2 (7) tokens where a legal sub-BRF Farm exists and teacher targets non-sub-BRF slot (default: 1.0; Stage 4: 4.0)",
    )
    p.add_argument(
        "--farm-only-p2-neg-weight",
        type=float,
        default=1.0,
        help="Head-1 CE negative weight on tokens where UpgradeP2(7) is legal ONLY for sub-BRF Farms and target != 7; also zeroes UpgradeP2 smoothing mass on those ticks when > 1.0 (default: 1.0; Stage 5: 6.0)",
    )
    p.add_argument(
        "--teacher-early-republic",
        action="store_true",
        default=False,
        help="Enable Stage 5 Early-Republic (R12-R19) & Pre-R10 Lead-Ready DAgger teacher overlay (ZERO Rust edit)",
    )
    p.add_argument(
        "--rep30-ptr-weight",
        type=float,
        default=1.0,
        help="Head-2 UpgradeP1(6) pointer CE weight multiplier when teacher targets a 2-0 Farm (default: 1.0; Stage 5: 6.0)",
    )
    p.add_argument("--z-dim", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gru-dim", type=int, default=384)
    p.add_argument("--ptr-dim", type=int, default=64)
    p.add_argument(
        "--map-summary-dim",
        type=int,
        choices=(0, CAND_MAP_SUMMARY_DIM),
        default=0,
        help="Static cand_feats map-summary residual dimension (0=disabled, 48=D_map=48)",
    )
    p.add_argument("--wait1-only", action="store_true", default=True, help="Mask out Wait4/Wait12 (default: True)")
    p.add_argument("--no-wait1-only", action="store_false", dest="wait1_only", help="Allow Wait4/Wait12 macro waits")
    p.add_argument("--disable-reserve", action="store_true", default=True, help="Mask out Reserve actions 18..=23 (default: True)")
    p.add_argument("--no-disable-reserve", action="store_false", dest="disable_reserve", help="Allow Reserve actions")
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--no-sim2real", action="store_false", dest="sim2real")
    p.add_argument("--fork-archive", default="", help="Optional path (or comma-separated paths) to stratified .btdbarch replay-fork archive(s)")
    p.add_argument("--fork-stages-json", default="", help="Optional JSON file specifying weighted fork archives ([{\"path\": ..., \"weight\": ...}])")
    p.add_argument("--fork-prob", type=float, default=0.0, help="Probability of forking from archive on episode reset (default: 0.0)")
    p.add_argument("--fork-include-bots", action="store_true", help="Pass include_bots=True to env.set_fork_archive so bot-mode slots fork too")
    p.add_argument("--fork-burnin", type=int, default=12, help="Mask out first N decision steps after a fork reset from actor CE and critic BCE loss")
    p.add_argument("--teacher-greedy", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=60)
    p.add_argument("--log-file", default="", help="Optional path to tee full CLI command, sim_hash, and stdout/stderr")
    return p.parse_args(argv)


class _TeeStream:
    def __init__(self, orig, fh):
        self._orig = orig
        self._fh = fh

    def write(self, data: str) -> int:
        self._orig.write(data)
        self._fh.write(data)
        self._fh.flush()
        return len(data)

    def flush(self) -> None:
        self._orig.flush()
        self._fh.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._orig, "isatty", lambda: False)())


def _main() -> None:
    args = parse_args()
    log_path = str(getattr(args, "log_file", "") or "").strip()
    if not log_path:
        run_dagger_clone(args)
        return
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    orig_out, orig_err = sys.stdout, sys.stderr
    with open(lp, "a", encoding="utf-8") as fh:
        sys.stdout = _TeeStream(orig_out, fh)
        sys.stderr = _TeeStream(orig_err, fh)
        try:
            sim_h = str(btdb_env.sim_hash(args.data_dir, args.map_paths)) if hasattr(btdb_env, "sim_hash") else ""
            print(f"[CLI] {' '.join(sys.argv)}", flush=True)
            print(f"[PROVENANCE] sim_hash={sim_h} SIM_PHYSICS_VERSION={getattr(btdb_env, 'SIM_PHYSICS_VERSION', 'unknown')}", flush=True)
            run_dagger_clone(args)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


if __name__ == "__main__":
    _main()
