"""
Stage-1 Cash-Ready Pre-Upgrade Transition BRF/GZ Fork Archive Harvester
(`scripts/harvest_multimap_brf_gz_ready_forks.py`).

Harvests mirror-balanced, strictly zero-leakage pre-upgrade cash-ready R19-R28 fork archives
across the 4 long endurance `TRAIN_R14` maps (`vortex`, `mondrian`, `race_track`, `marsh`)
in 3 high-leverage transition buckets:
  - Bucket 1 (40% = 100 pairs/map): `brf_ready`
      R19-R26, >= 1 3-0 Republic Farm (path1 == 3) AND cash >= $9,000
      (prioritizing $10,000-$16,000 so 3-0 -> 4-0 BRF is immediately legal or 1-2 ticks away),
      lives >= 50 both sides.
  - Bucket 2 (30% = 75 pairs/map): `gz_ready`
      R22-R28, >= 1 0-3/1-3 ODS Ace (or 0-2 Ace) AND cash >= $13,000
      (prioritizing $14,000-$24,000 under live MOAB/BFB/ZOMG pressure so 0-3 -> 0-4 GZ is
       immediately legal or 1 round away), lives >= 50 both sides.
  - Bucket 3 (30% = 75 pairs/map): `brf42_or_zomg`
      R22-R28, 4-0/4-1 BRF needing 4-2 upgrade (cash >= $2,500) OR live R24-R28 BFB/ZOMG
      defense with 4-2 BRF + Ace/GZ/SMFC, lives >= 50 both sides.

Outputs:
  1. `data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch` (2,000 snaps = 250 pairs x 2 x 4)
  2. `data/fork_archives/multimap_5map_brf_gz_ready_train.btdbarch` (2,500 snaps = 2,000 long4 + 500 Offside)
  3. `logs/multimap_league/multimap_brf_gz_ready_harvest_summary.json`

Usage:
  .venv/Scripts/python.exe scripts/harvest_multimap_brf_gz_ready_forks.py
  .venv/Scripts/python.exe scripts/harvest_multimap_brf_gz_ready_forks.py --smoke
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import (
    HELD_OUT_ALL_SET,
    TRAIN_R14_SET,
    assert_zero_leakage,
    resolve_map_paths,
)
from scripts.build_fork_archive import load_fork_archive
from scripts.harvest_multimap_long4_brf_gz_forks import (
    BURNIN_CONFIRM_STEPS,
    EXPECTED_OFFSIDE_SIM_HASH,
    LONG4_MAPS,
    MERGED5_MAPS,
    MIN_LIVES_AFTER_BURNIN,
    MIN_LIVES_CAPTURE,
    PendingCapture,
    TwinPairRecord,
    _sha256_file,
    _utc_now,
    compute_player_metrics,
    verify_live_multimap_match_map,
    write_multimap_mirrored_archive,
)
from scripts.harvest_r18_28_brf_gz_archive import (
    DEEP_LOCK_SEND_NAMES,
    EARLY_LOCK_SEND_NAMES,
    _decode_bf16_u16_to_f32,
    _resolve_send_and_v5_act_ids,
    canonical_state_bytes,
    swap_snapshot_bytes,
    unpack_env_snapshot_blob,
)

# =============================================================================
# Bucket Configuration (40% brf_ready, 30% gz_ready, 30% brf42_or_zomg)
# =============================================================================

BUCKET_BRF_READY = "brf_ready"
BUCKET_GZ_READY = "gz_ready"
BUCKET_BRF42_ZOMG = "brf42_or_zomg"
BUCKETS_ORDER: Tuple[str, ...] = (
    BUCKET_BRF_READY,
    BUCKET_GZ_READY,
    BUCKET_BRF42_ZOMG,
)
BUCKET_FRACS: Dict[str, float] = {
    BUCKET_BRF_READY: 0.40,
    BUCKET_GZ_READY: 0.30,
    BUCKET_BRF42_ZOMG: 0.30,
}

SOURCE_DFA_MIRROR = "dfa_ref_mirror"
SOURCE_DFA_GM = "dfa_ref_vs_gm"
SOURCE_DFA_PROFARM = "dfa_ref_vs_profarm"
SOURCE_WEIGHTS: Dict[str, float] = {
    SOURCE_DFA_MIRROR: 0.55,
    SOURCE_DFA_GM: 0.25,
    SOURCE_DFA_PROFARM: 0.20,
}

DATA_DIR_DEFAULT = "data"
OFFSIDE_ARCHIVE_DEFAULT = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
OUT_LONG4_DEFAULT = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
OUT_MERGED5_DEFAULT = "data/fork_archives/multimap_5map_brf_gz_ready_train.btdbarch"
OUT_SUMMARY_DEFAULT = "logs/multimap_league/multimap_brf_gz_ready_harvest_summary.json"


# =============================================================================
# Pre-Upgrade Transition Inspection & Bucket Classifier
# =============================================================================


def inspect_player_ready_flags(p: Mapping[str, Any]) -> Dict[str, float]:
    """Extracts exact pre-upgrade transition counts for a single player dict."""
    cash = float(p.get("cash", 0.0))
    n_farm_30_exact = 0
    n_farm_3x = 0
    n_brf_need_42 = 0
    n_brf_42 = 0
    n_ace_03 = 0
    n_ace_02 = 0
    n_ace_any = 0
    n_gz = 0
    n_smfc = 0

    for t in p.get("towers", []):
        kind = t.get("kind", "")
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))
        if kind == "BananaFarm":
            if p1 == 3:
                n_farm_3x += 1
                if p2 == 0:
                    n_farm_30_exact += 1
            elif p1 >= 4:
                if p2 < 2:
                    n_brf_need_42 += 1
                else:
                    n_brf_42 += 1
        elif kind == "MonkeyAce":
            n_ace_any += 1
            if p2 == 3:
                n_ace_03 += 1
            elif p2 == 2:
                n_ace_02 += 1
            elif p2 >= 4:
                n_gz += 1
        elif kind == "DartMonkey":
            if p2 >= 4:
                n_smfc += 1

    return {
        "cash": cash,
        "farm_30_exact": float(n_farm_30_exact),
        "farm_3x": float(n_farm_3x),
        "brf_need_42": float(n_brf_need_42),
        "brf_42": float(n_brf_42),
        "ace_03": float(n_ace_03),
        "ace_02": float(n_ace_02),
        "ace_any": float(n_ace_any),
        "gz": float(n_gz),
        "smfc": float(n_smfc),
    }


def evaluate_ready_buckets(
    state_dict: Mapping[str, Any],
    *,
    min_lives: float = MIN_LIVES_CAPTURE,
    max_nw_ratio: float = 4.0,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Checks which of the 3 pre-upgrade transition buckets a snapshot qualifies for, returning
    `(qualifying_bucket_to_richness, summary_info)`.
    """
    if state_dict.get("winner") is not None:
        return {}, {}
    players = state_dict.get("players", [])
    if len(players) != 2:
        return {}, {}

    m0 = compute_player_metrics(players[0])
    m1 = compute_player_metrics(players[1])
    if m0["non_dfa"] > 0 or m1["non_dfa"] > 0:
        return {}, {}

    l0, l1 = m0["lives"], m1["lives"]
    if l0 < min_lives or l1 < min_lives:
        return {}, {}
    if abs(l0 - l1) > 100.0:
        return {}, {}

    nw0, nw1 = m0["net_worth"], m1["net_worth"]
    lo_nw, hi_nw = min(nw0, nw1), max(nw0, nw1)
    if lo_nw <= 0.0 or hi_nw > max_nw_ratio * lo_nw:
        return {}, {}

    rnd = int(state_dict.get("round", 0))
    if rnd < 19 or rnd > 28:
        return {}, {}

    f0 = inspect_player_ready_flags(players[0])
    f1 = inspect_player_ready_flags(players[1])
    max_tot_m = max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])
    max_bfb_zomg = max(m0["bfb_zomg_count"], m1["bfb_zomg_count"])

    qual: Dict[str, float] = {}

    # Bucket 1: brf_ready (R19-R26, >=1 3-0 Republic Farm AND cash >= $9,000)
    if 19 <= rnd <= 26:
        best_b1 = -1.0
        for fi, mi in ((f0, m0), (f1, m1)):
            if fi["farm_3x"] >= 1.0 and fi["cash"] >= 9000.0:
                c = fi["cash"]
                # Sweet spot: $10,000-$16,000 (immediately legal or 1-2 ticks from $14k BRF)
                sweet = 3.0 if (10000.0 <= c <= 16500.0) else (2.0 if c > 16500.0 else 0.8)
                imm_legal = 2.5 if c >= 13500.0 else (1.2 if c >= 11500.0 else 0.0)
                exact_30 = 1.0 if fi["farm_30_exact"] >= 1.0 else 0.0
                score = sweet + imm_legal + exact_30 + 0.4 * min(fi["farm_3x"], 4.0) + 0.3 * min(mi["brf_4x"], 2.0)
                if score > best_b1:
                    best_b1 = score
        if best_b1 >= 0.0:
            qual[BUCKET_BRF_READY] = best_b1

    # Bucket 2: gz_ready (R22-R28, >=1 0-3/1-3 ODS Ace or 0-2 Ace AND cash >= $13,000)
    if 22 <= rnd <= 28:
        best_b2 = -1.0
        for fi, mi in ((f0, m0), (f1, m1)):
            has_ods = fi["ace_03"] >= 1.0
            has_02 = fi["ace_02"] >= 1.0
            if (has_ods or has_02) and fi["cash"] >= 13000.0:
                c = fi["cash"]
                sweet = 3.0 if (14000.0 <= c <= 24500.0) else (1.8 if c > 24500.0 else 0.8)
                ods_bonus = 3.0 if has_ods else 0.5
                imm_gz = 2.5 if (has_ods and c >= 14000.0) else (1.5 if (has_02 and c >= 17500.0) else 0.0)
                moab_press = 2.5 * min(mi["total_moab_hp_norm"], 1.5) + 1.5 * min(mi["bfb_zomg_count"], 2.0)
                score = sweet + ods_bonus + imm_gz + moab_press
                if score > best_b2:
                    best_b2 = score
        if best_b2 >= 0.0:
            qual[BUCKET_GZ_READY] = best_b2

    # Bucket 3: brf42_or_zomg (R22-R28, 4-0/4-1 BRF needing 4-2 w/ cash >= $2,500 OR R24-R28 BFB/ZOMG defense w/ 4-2 BRF + Ace/GZ/SMFC)
    if 22 <= rnd <= 28:
        best_b3 = -1.0
        for fi, mi in ((f0, m0), (f1, m1)):
            need_42 = (fi["brf_need_42"] >= 1.0) and (fi["cash"] >= 2500.0)
            zomg_def = (
                (rnd >= 24)
                and (fi["brf_42"] >= 1.0)
                and ((fi["ace_any"] >= 1.0) or (fi["gz"] >= 1.0) or (fi["smfc"] >= 1.0))
                and ((mi["bfb_zomg_count"] >= 1.0) or (mi["total_moab_hp_norm"] >= 0.35))
            )
            if need_42 or zomg_def:
                s = 0.0
                if need_42:
                    s += 4.0 + (1.5 if fi["cash"] >= 3500.0 else 0.5)
                if zomg_def:
                    s += 3.5 + 2.0 * min(mi["total_moab_hp_norm"], 1.5) + 1.5 * min(fi["gz"], 2.0) + 1.0 * min(fi["brf_42"], 3.0)
                if s > best_b3:
                    best_b3 = s
        if best_b3 >= 0.0:
            qual[BUCKET_BRF42_ZOMG] = best_b3

    info = {
        "round": float(rnd),
        "max_total_moab_hp_norm": float(max_tot_m),
        "max_bfb_zomg": float(max_bfb_zomg),
        "max_brf_4x": float(max(m0["brf_4x"], m1["brf_4x"])),
        "max_gz": float(max(m0["gz"], m1["gz"])),
    }
    return qual, info


def _obs_prefilter_ready(o32_row: np.ndarray, rnd: int) -> bool:
    """Fast O(1) float32 obs prefilter BEFORE `snapshot_env()` + JSON parse."""
    if rnd < 19 or rnd > 28:
        return False
    # Own lives (idx 9) and opp lives (idx 18) >= 50/150 (~0.325 with bf16 slack)
    if float(o32_row[9]) < 0.325 or float(o32_row[18]) < 0.325:
        return False

    # Cash indices: own=7, opp=16 (log-scaled: $2.5k ~ 0.65, $9k ~ 0.76, $13k ~ 0.79)
    c0 = float(o32_row[7])
    c1 = float(o32_row[16])

    tw = o32_row[220:796].reshape(48, 12)
    for side, c_s in ((0, c0), (1, c1)):
        sl = tw[:24] if side == 0 else tw[24:]
        pres = sl[:, 0] > 0.5
        if not np.any(pres):
            continue
        is_farm = pres & (sl[:, 2] > 0.5)
        is_ace = pres & (sl[:, 3] > 0.5)
        p1 = sl[:, 6] * 4.0
        p2 = sl[:, 7] * 4.0

        # Bucket 1 candidate: 3-x Farm + cash near >= $9k (obs >= 0.745)
        if rnd <= 26 and c_s >= 0.745 and bool(np.any(is_farm & (p1 >= 2.6) & (p1 < 3.6))):
            return True
        # Bucket 2 candidate: 0-2/0-3 Ace + cash near >= $13k (obs >= 0.775)
        if rnd >= 22 and c_s >= 0.775 and bool(np.any(is_ace & (p2 >= 1.6) & (p2 < 3.6))):
            return True
        # Bucket 3 candidate: 4-0/4-1 BRF + cash >= $2.5k (obs >= 0.635) OR R24+ 4-2 BRF + MOAB/BFB/ZOMG
        if rnd >= 22:
            if c_s >= 0.635 and bool(np.any(is_farm & (p1 >= 3.6) & (p2 < 1.6))):
                return True
            if rnd >= 24 and bool(np.any(is_farm & (p1 >= 3.6) & (p2 >= 1.6))):
                p_m = (
                    float(o32_row[28:124].reshape(16, 6)[:, 5].sum() + o32_row[802:898].reshape(16, 6)[:, 5].sum())
                    if side == 0
                    else float(o32_row[124:220].reshape(16, 6)[:, 5].sum() + o32_row[898:994].reshape(16, 6)[:, 5].sum())
                )
                if p_m >= 0.30:
                    return True
    return False


# =============================================================================
# Staging & Burn-In Confirmation Helpers
# =============================================================================


def _commit_pending_ready(
    pending: PendingCapture,
    expected_slug: str,
    records: List[TwinPairRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[str, int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    stats: Dict[str, int],
) -> Optional[Tuple[str, int]]:
    import btdb_env

    if local_counts[pending.bucket] >= local_caps[pending.bucket]:
        return None

    base_snap = btdb_env.EnvSnapshot.from_bytes(pending.base_blob)
    if str(base_snap.map_slug) != expected_slug:
        raise RuntimeError(f"map_slug mismatch on base snap: {base_snap.map_slug!r} != {expected_slug!r}")

    swap_blob = swap_snapshot_bytes(pending.base_blob)
    swap_snap = btdb_env.EnvSnapshot.from_bytes(swap_blob)
    if str(swap_snap.map_slug) != expected_slug:
        raise RuntimeError(f"map_slug mismatch on twin snap: {swap_snap.map_slug!r} != {expected_slug!r}")

    _, _, _, _, _, swap_state_bytes = unpack_env_snapshot_blob(swap_blob)
    swap_dict = json.loads(swap_state_bytes)

    h_base = hashlib.sha256(canonical_state_bytes(pending.state_dict)).hexdigest()
    h_swap = hashlib.sha256(canonical_state_bytes(swap_dict)).hexdigest()
    if h_base == h_swap:
        stats["sym_deg_skips"] += 1
        return None

    base_sha = hashlib.sha256(pending.base_blob).hexdigest()
    swap_sha = hashlib.sha256(swap_blob).hexdigest()
    key_b = (expected_slug, pending.round_num, pending.tick, base_sha)
    key_s = (expected_slug, pending.round_num, pending.tick, swap_sha)

    if h_base in seen_inner or h_swap in seen_inner or key_b in seen_rt_sha or key_s in seen_rt_sha:
        stats["dup_skips"] += 1
        return None

    seen_inner.add(h_base)
    seen_inner.add(h_swap)
    seen_rt_sha.add(key_b)
    seen_rt_sha.add(key_s)

    records.append(
        TwinPairRecord(
            map_slug=expected_slug,
            source_episode_id=pending.ep_id,
            source_group=pending.source_group,
            source_label=pending.source_label,
            bucket=pending.bucket,
            round_num=pending.round_num,
            tick=pending.tick,
            base_blob=pending.base_blob,
            swap_blob=swap_blob,
            base_snap_sha256=base_sha,
            swap_snap_sha256=swap_sha,
            h_base_inner=h_base,
            h_swap_inner=h_swap,
            richness=pending.richness,
            max_total_moab_hp_norm=pending.max_total_moab_hp_norm,
            max_brf_4x=pending.max_brf_4x,
            max_gz=pending.max_gz,
        )
    )
    local_counts[pending.bucket] += 1
    return pending.bucket, pending.round_num


def _try_stage_ready(
    env: Any,
    env_idx: int,
    step: int,
    ep_seq_val: int,
    ep_id: str,
    source_group: str,
    source_label: str,
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    ep_bucket_counts: Counter,
    max_per_ep_bucket: int,
    stats: Dict[str, int],
) -> Optional[PendingCapture]:
    snap_r = int(env.snapshot_env_round(env_idx))
    if snap_r < 19 or snap_r > 28:
        return None

    snap = env.snapshot_env(env_idx)
    base_blob = bytes(snap.to_bytes())
    _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(base_blob)
    state_dict = json.loads(state_bytes)

    qual, info = evaluate_ready_buckets(state_dict)
    if not qual:
        stats["filter_skips"] += 1
        return None

    # Pick the most needed qualifying bucket (lowest fill fraction)
    open_buckets = [
        b for b in qual
        if local_counts[b] < local_caps[b] and ep_bucket_counts[b] < max_per_ep_bucket
    ]
    if not open_buckets:
        return None
    open_buckets.sort(key=lambda b: (local_counts[b] / max(1.0, float(local_caps[b])), -qual[b]))
    chosen_b = open_buckets[0]

    return PendingCapture(
        ep_seq=int(ep_seq_val),
        step_captured=int(step),
        ep_id=ep_id,
        source_group=source_group,
        source_label=source_label,
        bucket=chosen_b,
        round_num=int(state_dict["round"]),
        tick=int(state_dict["tick"]),
        base_blob=base_blob,
        state_dict=state_dict,
        richness=float(qual[chosen_b]),
        max_total_moab_hp_norm=float(info["max_total_moab_hp_norm"]),
        max_brf_4x=float(info["max_brf_4x"]),
        max_gz=float(info["max_gz"]),
    )


def _harvest_ready_matchup(
    *,
    data_dir: str,
    map_slug: str,
    map_path: str,
    p1_mode: int,
    source_group: str,
    source_label: str,
    lock_profile: str,  # "none", "early" (U[21..24]), or "deep" (U[25..28])
    records: List[TwinPairRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[str, int, int, str]],
    local_caps: Dict[str, int],
    n_envs: int,
    max_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.06,
    max_per_ep_bucket: int = 2,
) -> Dict[str, int]:
    import btdb_env

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, int(p1_mode), 0.0, False, [map_path], 0, True, False, int(seed)
    )
    lock_acts: Set[int] = set()
    ep_locked = np.zeros((n_envs,), dtype=np.bool_)
    unlock_r = np.zeros((n_envs,), dtype=np.uint32)
    u_lo, u_hi = 0, 0
    if lock_profile == "deep":
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, DEEP_LOCK_SEND_NAMES)
        u_lo, u_hi = 25, 28
        ep_locked[:] = True
        unlock_r[:] = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
        env.set_rush_lock_filter(int(u_hi), lock_sends, ep_locked, unlock_r)
    elif lock_profile == "early":
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, EARLY_LOCK_SEND_NAMES)
        u_lo, u_hi = 21, 24
        ep_locked[:] = True
        unlock_r[:] = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
        env.set_rush_lock_filter(int(u_hi), lock_sends, ep_locked, unlock_r)

    obs0 = np.empty((n_envs, int(btdb_env.V5_OBS_DIM)), dtype=np.uint16)
    tm0 = np.empty((n_envs, int(btdb_env.V5_NUM_TYPES)), dtype=np.bool_)
    pm0 = np.empty((n_envs, int(btdb_env.V5_NUM_PTR_TYPES)), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.ones((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.empty((n_envs,), dtype=np.int64)

    at0 = np.zeros((n_envs,), dtype=np.int64)
    a10 = np.zeros((n_envs,), dtype=np.int64)
    a20 = np.zeros((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids)

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    ep_bucket_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    ep_last_cap_step = np.full((n_envs,), -100, dtype=np.int32)
    pending_slots: List[Optional[PendingCapture]] = [None] * n_envs

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[b] >= local_caps[b] for b in BUCKETS_ORDER)

    for step in range(int(max_steps)):
        if _done_caps():
            break

        env.expert_dfa_ref_v5_labels_into(0, at0, a10)
        if lock_acts:
            for i in range(n_envs):
                if ep_locked[i] and int(rnd[i]) < int(unlock_r[i]) and int(at0[i]) in lock_acts:
                    at0[i] = 0
                    a10[i] = 0

        # Before stepping, check cash-ready frames BEFORE DfaRef spends the cash!
        # Also apply modest jitter on R19-R28 so brief cash peaks persist across 1-2 ticks.
        if noop_jitter_prob > 0.0:
            r_in_win = (rnd >= 19) & (rnd <= 28)
            if r_in_win.any():
                jit = r_in_win & (rng.random(n_envs) < noop_jitter_prob)
                if jit.any():
                    at0[jit] = 0
                    a10[jit] = 0

        # Stage pre-upgrade candidates BEFORE stepping (critical so cash isn't spent yet!)
        cand_idx = np.flatnonzero((rnd >= 19) & (rnd <= 28))
        if cand_idx.size > 0:
            o32 = _decode_bf16_u16_to_f32(obs0)
            for idx_np in cand_idx:
                i = int(idx_np)
                if pending_slots[i] is not None:
                    continue
                if (step - int(ep_last_cap_step[i])) < 18:
                    continue
                r = int(rnd[i])
                if not _obs_prefilter_ready(o32[i], r):
                    continue
                ep_id = f"{map_slug}:{source_label}:e{i}:ep{int(ep_seq[i])}"
                pend = _try_stage_ready(
                    env, i, step, int(ep_seq[i]), ep_id, source_group, source_label,
                    local_counts, local_caps, ep_bucket_counts[i], max_per_ep_bucket, stats,
                )
                if pend is not None:
                    pending_slots[i] = pend

        env.step_v5_into_bf16(
            at0, a10, a20, None, None, None,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids,
        )

        d_mask = done > 0.5
        if d_mask.any():
            for i in np.flatnonzero(d_mask):
                ep_seq[i] += 1
                ep_bucket_counts[i].clear()
                ep_last_cap_step[i] = -100
                if u_hi > 0:
                    unlock_r[i] = np.uint32(rng.integers(u_lo, u_hi + 1))
            if u_hi > 0:
                env.set_rush_lock_per_env(ep_locked, unlock_r)

        # Confirm pending captures after 12-step burn-in survival check
        for i, pend in enumerate(pending_slots):
            if pend is None:
                continue
            if d_mask[i] or int(ep_seq[i]) != pend.ep_seq:
                pending_slots[i] = None
                stats["burnin_death_drops"] += 1
                continue
            if (step - pend.step_captured) < BURNIN_CONFIRM_STEPS:
                continue
            summ = env.get_env_summary(i)
            lives = summ.get("lives", [0, 0])
            if float(lives[0]) < MIN_LIVES_AFTER_BURNIN or float(lives[1]) < MIN_LIVES_AFTER_BURNIN:
                pending_slots[i] = None
                stats["burnin_low_lives_drops"] += 1
                continue
            res = _commit_pending_ready(
                pend, map_slug, records, seen_inner, seen_rt_sha,
                local_counts, local_caps, stats,
            )
            pending_slots[i] = None
            if res is not None:
                cap_b, _cap_r = res
                ep_bucket_counts[i][cap_b] += 1
                ep_last_cap_step[i] = step

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        # Fast reset once all slots passed R28 and no pending confirmations remain
        if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29 and all(p is None for p in pending_slots):
            env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids)
            ep_seq += 1
            for i in range(n_envs):
                ep_bucket_counts[i].clear()
            ep_last_cap_step[:] = -100
            if u_hi > 0:
                unlock_r[:] = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
                env.set_rush_lock_per_env(ep_locked, unlock_r)

    el = time.perf_counter() - t0
    print(
        f"  [READY ] {map_slug:10s} | {source_label:24s} ({lock_profile:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"brf_r={local_counts[BUCKET_BRF_READY]:3d}/{local_caps[BUCKET_BRF_READY]:3d} "
        f"gz_r={local_counts[BUCKET_GZ_READY]:3d}/{local_caps[BUCKET_GZ_READY]:3d} "
        f"b42z={local_counts[BUCKET_BRF42_ZOMG]:3d}/{local_caps[BUCKET_BRF42_ZOMG]:3d} | "
        f"filt={stats['filter_skips']} burn_drop={stats['burnin_death_drops'] + stats['burnin_low_lives_drops']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Stratified Selection & Cash-Ready Offside Slice
# =============================================================================


def select_map_ready_pairs(
    candidates: List[TwinPairRecord],
    pairs_target: int,
    rng: np.random.Generator,
) -> List[TwinPairRecord]:
    """Selects exact 40% brf_ready, 30% gz_ready, 30% brf42_or_zomg pairs per map."""
    n_b1 = int(round(pairs_target * BUCKET_FRACS[BUCKET_BRF_READY]))
    n_b2 = int(round(pairs_target * BUCKET_FRACS[BUCKET_GZ_READY]))
    n_b3 = pairs_target - n_b1 - n_b2
    b_targets = {
        BUCKET_BRF_READY: n_b1,
        BUCKET_GZ_READY: n_b2,
        BUCKET_BRF42_ZOMG: n_b3,
    }

    by_b: Dict[str, List[TwinPairRecord]] = {b: [] for b in BUCKETS_ORDER}
    for r in candidates:
        by_b[r.bucket].append(r)

    chosen: List[TwinPairRecord] = []
    chosen_ids: Set[str] = set()

    def _pick_k(items: List[TwinPairRecord], k: int) -> List[TwinPairRecord]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return list(items)
        by_grp: Dict[str, List[TwinPairRecord]] = defaultdict(list)
        for it in items:
            by_grp[it.source_group].append(it)

        def _rank(lst: List[TwinPairRecord]) -> List[TwinPairRecord]:
            noise = rng.uniform(0.0, 0.75, size=len(lst))
            order = np.argsort([-(lst[i].richness + float(noise[i])) for i in range(len(lst))])
            return [lst[int(i)] for i in order]

        ranked = {g: _rank(lst) for g, lst in by_grp.items()}
        picked: List[TwinPairRecord] = []
        used: Counter = Counter()
        tot_w = sum(SOURCE_WEIGHTS.get(g, 0.1) for g in ranked) or 1.0
        for g in sorted(ranked.keys()):
            q = int(round(k * (SOURCE_WEIGHTS.get(g, 0.1) / tot_w)))
            take = min(q, len(ranked[g]), k - len(picked))
            if take > 0:
                picked.extend(ranked[g][:take])
                used[g] = take
        rem = k - len(picked)
        if rem > 0:
            leftovers = [it for g in sorted(ranked.keys()) for it in ranked[g][used[g]:]]
            picked.extend(_rank(leftovers)[:rem])
        return picked

    for b in BUCKETS_ORDER:
        sel = _pick_k(by_b[b], b_targets[b])
        for r in sel:
            chosen.append(r)
            chosen_ids.add(r.h_base_inner)

    if len(chosen) < pairs_target:
        rem_pool = [r for r in candidates if r.h_base_inner not in chosen_ids]
        chosen.extend(_pick_k(rem_pool, pairs_target - len(chosen)))

    if len(chosen) != pairs_target:
        raise RuntimeError(f"Selected {len(chosen)} != target {pairs_target} (pool={len(candidates)})")
    return chosen


def extract_cash_ready_offside_pairs(
    offside_archive_path: Path,
    expected_sim_hash: str,
    target_pairs: int,
    rng: np.random.Generator,
) -> List[TwinPairRecord]:
    """
    Extracts `target_pairs` (250) mirror-balanced Offside twin pairs from
    `offside_v2026_5_r18_28_brf_gz_train.btdbarch`, strictly prioritizing healthy (lives >= 50)
    pre-upgrade cash-ready states (`brf_ready`, `gz_ready`, `brf42_or_zomg`), verified `map_slug == 'offside'`.
    """
    snaps, hdr = load_fork_archive(offside_archive_path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Offside archive count {n} not even!"
    metas = hdr["records_meta"]
    assert len(metas) == n, "Offside records_meta length mismatch!"

    for idx, sn in enumerate(snaps):
        if str(sn.map_slug) != "offside":
            raise ValueError(f"Offside archive snap[{idx}] has map_slug={sn.map_slug!r} != 'offside'")

    b_pools: Dict[str, List[TwinPairRecord]] = {b: [] for b in BUCKETS_ORDER}
    fallback_healthy: List[TwinPairRecord] = []
    fallback_other: List[TwinPairRecord] = []

    for k in range(n // 2):
        mb = metas[2 * k]
        mt = metas[2 * k + 1]
        assert mb.get("swapped_twin") is False and mt.get("swapped_twin") is True, (
            f"Offside archive pair {k} is not consecutive [base, twin]"
        )
        base_blob = bytes(snaps[2 * k].to_bytes())
        swap_blob = bytes(snaps[2 * k + 1].to_bytes())
        _, _, _, _, _, sb = unpack_env_snapshot_blob(base_blob)
        _, _, _, _, _, ss = unpack_env_snapshot_blob(swap_blob)
        st_b = json.loads(sb)
        st_s = json.loads(ss)
        m0 = compute_player_metrics(st_b["players"][0])
        m1 = compute_player_metrics(st_b["players"][1])
        healthy = (m0["lives"] >= MIN_LIVES_CAPTURE and m1["lives"] >= MIN_LIVES_CAPTURE)

        qual, _info = evaluate_ready_buckets(st_b) if healthy else ({}, {})
        # Priority assignment for Offside: gz_ready > brf_ready > brf42_or_zomg
        if BUCKET_GZ_READY in qual:
            assigned_b = BUCKET_GZ_READY
            score = qual[BUCKET_GZ_READY]
        elif BUCKET_BRF_READY in qual:
            assigned_b = BUCKET_BRF_READY
            score = qual[BUCKET_BRF_READY]
        elif BUCKET_BRF42_ZOMG in qual:
            assigned_b = BUCKET_BRF42_ZOMG
            score = qual[BUCKET_BRF42_ZOMG]
        else:
            assigned_b = "offside_near_ready"
            f0 = inspect_player_ready_flags(st_b["players"][0])
            f1 = inspect_player_ready_flags(st_b["players"][1])
            score = (
                0.0004 * max(f0["cash"], f1["cash"])
                + 2.0 * max(f0["ace_03"], f1["ace_03"])
                + 1.5 * max(f0["farm_3x"], f1["farm_3x"])
                + 1.5 * max(m0["brf_42"], m1["brf_42"])
                + 2.0 * max(m0["gz"], m1["gz"])
            )

        rec = TwinPairRecord(
            map_slug="offside",
            source_episode_id=str(mb.get("source_episode_id", f"offside_pair_{k}")),
            source_group="offside_v2026_5",
            source_label=str(mb.get("source", "offside_v2026_5")),
            bucket=assigned_b,
            round_num=int(st_b["round"]),
            tick=int(st_b["tick"]),
            base_blob=base_blob,
            swap_blob=swap_blob,
            base_snap_sha256=hashlib.sha256(base_blob).hexdigest(),
            swap_snap_sha256=hashlib.sha256(swap_blob).hexdigest(),
            h_base_inner=hashlib.sha256(canonical_state_bytes(st_b)).hexdigest(),
            h_swap_inner=hashlib.sha256(canonical_state_bytes(st_s)).hexdigest(),
            richness=float(score),
            max_total_moab_hp_norm=float(max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])),
            max_brf_4x=float(max(m0["brf_4x"], m1["brf_4x"])),
            max_gz=float(max(m0["gz"], m1["gz"])),
        )
        if assigned_b in b_pools:
            b_pools[assigned_b].append(rec)
        elif healthy:
            fallback_healthy.append(rec)
        else:
            fallback_other.append(rec)

    def _sort_rich(lst: List[TwinPairRecord]) -> List[TwinPairRecord]:
        if not lst:
            return []
        noise = rng.uniform(0.0, 0.35, size=len(lst))
        order = np.argsort([-(lst[i].richness + float(noise[i])) for i in range(len(lst))])
        return [lst[int(i)] for i in order]

    # Take all healthy brf_ready (up to 40%), all healthy gz_ready (up to 30%), then brf42_or_zomg + healthy near-ready
    selected: List[TwinPairRecord] = []
    cap_b1 = int(round(target_pairs * BUCKET_FRACS[BUCKET_BRF_READY]))
    cap_b2 = int(round(target_pairs * BUCKET_FRACS[BUCKET_GZ_READY]))
    selected.extend(_sort_rich(b_pools[BUCKET_BRF_READY])[:cap_b1])
    selected.extend(_sort_rich(b_pools[BUCKET_GZ_READY])[:cap_b2])
    rem = target_pairs - len(selected)
    if rem > 0:
        b3_sorted = _sort_rich(b_pools[BUCKET_BRF42_ZOMG])
        selected.extend(b3_sorted[:rem])
    rem = target_pairs - len(selected)
    if rem > 0:
        selected.extend(_sort_rich(fallback_healthy)[:rem])
    rem = target_pairs - len(selected)
    if rem > 0:
        selected.extend(_sort_rich(fallback_other)[:rem])

    assert len(selected) == target_pairs, f"Offside slice got {len(selected)} != {target_pairs}"
    return selected


# =============================================================================
# Strict Archive Audit (Including Cash-Ready Transition Metrics)
# =============================================================================


def audit_ready_archive(
    path: Path,
    expected_sim_hash: str,
    expected_slugs: Sequence[str],
    min_round: int,
    max_round: int,
) -> Dict[str, Any]:
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    metas = hdr["records_meta"]
    assert len(metas) == n, "records_meta length mismatch!"

    allowed_set = set(expected_slugs)
    metric_keys = (
        "cash", "lives", "net_worth", "towers", "farms", "farms_30_plus",
        "brf_4x", "brf_42", "ace_any", "ace_ods", "gz", "smfc",
        "bfb_zomg_count", "total_moab_hp_norm",
    )

    per_map_n: Counter = Counter()
    per_map_rounds: Dict[str, Counter] = defaultdict(Counter)
    per_map_buckets: Dict[str, Counter] = defaultdict(Counter)
    per_map_sources: Dict[str, Counter] = defaultdict(Counter)
    per_map_p0: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_p1: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_flags: Dict[str, Counter] = defaultdict(Counter)

    global_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    global_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}
    inner_hashes: Set[str] = set()
    ep_ids: Set[str] = set()

    for k in range(n // 2):
        mb = metas[2 * k]
        mt = metas[2 * k + 1]
        assert mb["swapped_twin"] is False and mt["swapped_twin"] is True, f"Pair {k} not [base, twin]"
        assert mb["pair_idx"] == mt["pair_idx"] == k, f"pair_idx mismatch at {k}"
        assert mb["map_slug"] == mt["map_slug"], f"map_slug mismatch inside pair {k}"
        assert int(mb["round"]) == int(mt["round"]), f"round mismatch inside pair {k}"

    for idx, snap in enumerate(snaps):
        meta = metas[idx]
        slug = str(snap.map_slug)
        assert slug == str(meta["map_slug"]), f"snap[{idx}].map_slug={slug!r} != meta={meta['map_slug']!r}"
        assert slug in allowed_set, f"Unexpected map_slug {slug!r} not in {sorted(allowed_set)}"
        assert slug not in HELD_OUT_ALL_SET, f"OOD25 LEAKAGE: {slug!r} found in {path}!"

        blob = bytes(snap.to_bytes())
        _, _, _, _, _, sb = unpack_env_snapshot_blob(blob)
        st = json.loads(sb)
        assert st.get("winner") is None, f"Finished game at idx {idx}"
        r = int(st["round"])
        assert min_round <= r <= max_round, f"Round {r} outside [{min_round}, {max_round}] at idx {idx}"

        h_in = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        inner_hashes.add(h_in)
        ep_ids.add(str(meta["source_episode_id"]))

        m0 = compute_player_metrics(st["players"][0])
        m1 = compute_player_metrics(st["players"][1])
        assert m0["non_dfa"] == 0 and m1["non_dfa"] == 0, f"Non-DFA tower at idx {idx}"
        assert m0["lives"] >= MIN_LIVES_CAPTURE and m1["lives"] >= MIN_LIVES_CAPTURE, (
            f"Lives < 50 at idx {idx} ({slug} R{r}): {m0['lives']}, {m1['lives']}"
        )

        f0 = inspect_player_ready_flags(st["players"][0])
        f1 = inspect_player_ready_flags(st["players"][1])

        per_map_n[slug] += 1
        per_map_rounds[slug][str(r)] += 1
        per_map_buckets[slug][str(meta["bucket"])] += 1
        per_map_sources[slug][str(meta["source_group"])] += 1
        for k in metric_keys:
            per_map_p0[slug][k] += m0[k]
            per_map_p1[slug][k] += m1[k]
            global_p0[k] += m0[k]
            global_p1[k] += m1[k]

        if (f0["farm_3x"] >= 1 and f0["cash"] >= 9000.0) or (f1["farm_3x"] >= 1 and f1["cash"] >= 9000.0):
            per_map_flags[slug]["brf_ready_9k"] += 1
        if (f0["farm_3x"] >= 1 and f0["cash"] >= 13500.0) or (f1["farm_3x"] >= 1 and f1["cash"] >= 13500.0):
            per_map_flags[slug]["brf_ready_13500"] += 1
        if ((f0["ace_03"] >= 1 or f0["ace_02"] >= 1) and f0["cash"] >= 13000.0) or (
            (f1["ace_03"] >= 1 or f1["ace_02"] >= 1) and f1["cash"] >= 13000.0
        ):
            per_map_flags[slug]["gz_ready_13k"] += 1
        if (f0["ace_03"] >= 1 and f0["cash"] >= 14000.0) or (f1["ace_03"] >= 1 and f1["cash"] >= 14000.0):
            per_map_flags[slug]["gz_ready_ods_14k"] += 1
        if (f0["brf_need_42"] >= 1 and f0["cash"] >= 2500.0) or (f1["brf_need_42"] >= 1 and f1["cash"] >= 2500.0):
            per_map_flags[slug]["brf_need_42_ready"] += 1
        if max(m0["brf_42"], m1["brf_42"]) >= 1.0:
            per_map_flags[slug]["any_brf_42"] += 1
        if max(m0["gz"], m1["gz"]) >= 1.0:
            per_map_flags[slug]["any_gz"] += 1

    assert len(inner_hashes) == n, f"Duplicate inner hashes detected: {len(inner_hashes)} != {n}"

    max_global_skew = 0.0
    global_means: Dict[str, float] = {}
    for k in metric_keys:
        a0 = global_p0[k] / n
        a1 = global_p1[k] / n
        sk = abs(a0 - a1)
        assert sk < 1e-9, f"Global seat skew on {k}: {a0} vs {a1}"
        max_global_skew = max(max_global_skew, sk)
        global_means[k] = round(0.5 * (a0 + a1), 4)

    per_map_stats: Dict[str, Any] = {}
    for slug in expected_slugs:
        cnt = int(per_map_n.get(slug, 0))
        assert cnt > 0 and cnt % 2 == 0, f"Map {slug} has invalid snapshot count {cnt}"
        m_skew = 0.0
        m_means: Dict[str, float] = {}
        for k in metric_keys:
            a0 = per_map_p0[slug][k] / cnt
            a1 = per_map_p1[slug][k] / cnt
            sk = abs(a0 - a1)
            assert sk < 1e-9, f"Per-map seat skew on {slug}.{k}: {a0} vs {a1}"
            m_skew = max(m_skew, sk)
            m_means[k] = round(0.5 * (a0 + a1), 4)
        fl = per_map_flags[slug]
        per_map_stats[slug] = {
            "num_snapshots": cnt,
            "num_twin_pairs": cnt // 2,
            "max_abs_seat_skew": round(m_skew, 8),
            "round_dist": {k: int(v) for k, v in sorted(per_map_rounds[slug].items(), key=lambda kv: int(kv[0]))},
            "buckets": dict(sorted(per_map_buckets[slug].items())),
            "source_groups": dict(sorted(per_map_sources[slug].items())),
            "mean_per_player": m_means,
            "pct_brf_ready_9k": round(100.0 * fl["brf_ready_9k"] / cnt, 2),
            "pct_brf_ready_13500": round(100.0 * fl["brf_ready_13500"] / cnt, 2),
            "pct_gz_ready_13k": round(100.0 * fl["gz_ready_13k"] / cnt, 2),
            "pct_gz_ready_ods_14k": round(100.0 * fl["gz_ready_ods_14k"] / cnt, 2),
            "pct_brf_need_42_ready": round(100.0 * fl["brf_need_42_ready"] / cnt, 2),
            "pct_any_brf_42": round(100.0 * fl["any_brf_42"] / cnt, 2),
            "pct_any_gz": round(100.0 * fl["any_gz"] / cnt, 2),
        }

    return {
        "path": str(path).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "sim_hash": str(hdr["sim_hash"]),
        "num_records": n,
        "base_pairs": n // 2,
        "consecutive_base_twin_pairs_verified": True,
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "max_abs_seat_skew": round(max_global_skew, 8),
        "mean_per_player": global_means,
        "per_map": per_map_stats,
        "_snaps": snaps,
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Harvest cash-ready pre-upgrade BRF/GZ fork archives across the 4 long TRAIN_R14 maps + Offside."
    )
    p.add_argument("--pairs-per-map", type=int, default=250, help="Twin pairs per long map (default 250 -> 500 snaps/map)")
    p.add_argument("--offside-pairs", type=int, default=250, help="Cash-ready Offside twin pairs (default 250 -> 500 snaps)")
    p.add_argument("--seed", type=int, default=202641, help="Master deterministic RNG seed")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--offside-archive", default=OFFSIDE_ARCHIVE_DEFAULT)
    p.add_argument("--out-long4", default=OUT_LONG4_DEFAULT)
    p.add_argument("--out-merged5", default=OUT_MERGED5_DEFAULT)
    p.add_argument("--out-summary", default=OUT_SUMMARY_DEFAULT)
    p.add_argument("--n-envs", type=int, default=64, help="Parallel envs per matchup pass (default 64)")
    p.add_argument("--max-steps", type=int, default=8000, help="Max macro steps per matchup pass (default 8000)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=54000)
    p.add_argument("--smoke", action="store_true", help="Fast tiny end-to-end smoke test in a temp directory")
    return p.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> int:
    import btdb_env
    from rl.train_v5 import V5_OBS_DIM

    t0 = time.perf_counter()

    # 1. Strict Zero-Leakage & Canonical Offside sim_hash Enforcement
    for slug in LONG4_MAPS:
        if slug not in TRAIN_R14_SET:
            raise ValueError(f"Map {slug!r} is not in TRAIN_R14_SET!")
    leak_audit = assert_zero_leakage(["vortex", "mondrian", "race_track", "marsh", "offside"], allow_held_out=False)

    offside_sim_hash = str(btdb_env.sim_hash(args.data_dir, [f"{args.data_dir}/maps/offside.toml"]))
    if offside_sim_hash != EXPECTED_OFFSIDE_SIM_HASH:
        raise RuntimeError(
            f"Canonical Offside sim_hash mismatch: got {offside_sim_hash}, expected {EXPECTED_OFFSIDE_SIM_HASH}"
        )

    long4_map_paths = resolve_map_paths(LONG4_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))
    merged5_map_paths = resolve_map_paths(MERGED5_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))
    per_map_sim_hashes: Dict[str, str] = {"offside": offside_sim_hash}
    for slug, mp in zip(LONG4_MAPS, long4_map_paths):
        per_map_sim_hashes[slug] = str(btdb_env.sim_hash(args.data_dir, [mp]))

    pairs_per_map = int(args.pairs_per_map)
    offside_pairs_target = int(args.offside_pairs)
    rng = np.random.default_rng(int(args.seed))

    n_b1_t = int(round(pairs_per_map * BUCKET_FRACS[BUCKET_BRF_READY]))
    n_b2_t = int(round(pairs_per_map * BUCKET_FRACS[BUCKET_GZ_READY]))
    n_b3_t = pairs_per_map - n_b1_t - n_b2_t
    over_mult = 1.60 if not args.smoke else 1.80
    harvest_b_totals = {
        BUCKET_BRF_READY: max(4 if args.smoke else 30, int(math.ceil(n_b1_t * over_mult))),
        BUCKET_GZ_READY: max(4 if args.smoke else 30, int(math.ceil(n_b2_t * over_mult))),
        BUCKET_BRF42_ZOMG: max(4 if args.smoke else 30, int(math.ceil(n_b3_t * over_mult))),
    }

    def _scale_caps(frac: float, floor_val: int = 1) -> Dict[str, int]:
        return {b: max(floor_val, int(math.ceil(harvest_b_totals[b] * frac))) for b in BUCKETS_ORDER}

    print(
        f"[HARVEST-READY] zero_leakage=PASS (OOD25 overlap=0) | offside_sim_hash={offside_sim_hash}\n"
        f"  maps={LONG4_MAPS} | target={pairs_per_map} pairs/map ({n_b1_t} brf_ready / {n_b2_t} gz_ready / {n_b3_t} brf42_zomg)\n"
        f"  5-map total={pairs_per_map * 8 + offside_pairs_target * 2} snaps | seed={args.seed}",
        flush=True,
    )

    all_long4_selected: List[TwinPairRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[str, int, int, str]] = set()
    raw_pool_by_map: Dict[str, Any] = {}
    max_per_ep = 1 if args.smoke else 2
    seed_cursor = int(args.seed) * 19 + 131

    # Matchup schedule per map: DfaRef vs DfaRef / GM / ProFarm with deep & early rush locks + unlocked
    matchups = (
        (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_deep", "deep", 0.35),
        (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_early", "early", 0.25),
        (21, SOURCE_DFA_GM, "DfaRef_vs_GM_deep", "deep", 0.20),
        (21, SOURCE_DFA_GM, "DfaRef_vs_GM_early", "early", 0.12),
        (5, SOURCE_DFA_PROFARM, "DfaRef_vs_ProFarm_deep", "deep", 0.18),
        (5, SOURCE_DFA_PROFARM, "DfaRef_vs_ProFarm_none", "none", 0.10),
    )

    for map_idx, (slug, mp) in enumerate(zip(LONG4_MAPS, long4_map_paths)):
        print(f"\n--- [{map_idx + 1}/4] Harvesting cash-ready transitions on: {slug} ({mp}) ---", flush=True)
        map_cands: List[TwinPairRecord] = []

        for p1m, grp, lbl, lprof, frac in matchups:
            _harvest_ready_matchup(
                data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=p1m,
                source_group=grp, source_label=lbl, lock_profile=lprof,
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(frac), n_envs=int(args.n_envs), max_steps=int(args.max_steps),
                frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                max_per_ep_bucket=max_per_ep,
            )
            seed_cursor += 41

        # Top-up any bucket below 1.25x target
        for top_i, (p1m, grp, lbl, lprof) in enumerate((
            (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_topup1", "deep"),
            (21, SOURCE_DFA_GM, "DfaRef_vs_GM_topup2", "deep"),
            (5, SOURCE_DFA_PROFARM, "DfaRef_vs_ProFarm_topup3", "deep"),
            (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_topup4", "early"),
        )):
            have_b = {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER}
            want_b = {
                BUCKET_BRF_READY: int(math.ceil(n_b1_t * 1.20)),
                BUCKET_GZ_READY: int(math.ceil(n_b2_t * 1.20)),
                BUCKET_BRF42_ZOMG: int(math.ceil(n_b3_t * 1.20)),
            }
            need_b = {b: max(0, want_b[b] - have_b[b]) for b in BUCKETS_ORDER}
            if all(v == 0 for v in need_b.values()):
                break
            print(f"  [TOP-UP {top_i + 1}] {slug}: shortfall {need_b} (have={have_b}); running {lbl}...", flush=True)
            _harvest_ready_matchup(
                data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=p1m,
                source_group=grp, source_label=lbl, lock_profile=lprof,
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=need_b, n_envs=int(args.n_envs), max_steps=int(args.max_steps * 1.6),
                frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                noop_jitter_prob=0.08, max_per_ep_bucket=max_per_ep + 1,
            )
            seed_cursor += 41

        sel_map = select_map_ready_pairs(map_cands, pairs_per_map, rng)
        raw_pool_by_map[slug] = {
            "raw_base_pairs": len(map_cands),
            "raw_buckets": {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER},
            "selected_base_pairs": len(sel_map),
            "selected_buckets": {b: sum(1 for r in sel_map if r.bucket == b) for b in BUCKETS_ORDER},
        }
        all_long4_selected.extend(sel_map)

    # 2. Write Long-4 Archive (2,000 snaps)
    out_long4 = Path(args.out_long4)
    write_multimap_mirrored_archive(
        out_long4,
        split_name="multimap_long4_brf_gz_ready_train",
        pair_records=all_long4_selected,
        sim_hash=offside_sim_hash,
        per_map_sim_hashes={k: per_map_sim_hashes[k] for k in LONG4_MAPS},
        obs_dim=int(V5_OBS_DIM),
        map_paths=long4_map_paths,
        rng=rng,
    )

    # 3. Extract Cash-Ready Offside Slice (250 twin pairs = 500 snaps) & Write Merged 5-Map Archive (2,500 snaps)
    offside_pairs = extract_cash_ready_offside_pairs(
        Path(args.offside_archive),
        expected_sim_hash=offside_sim_hash,
        target_pairs=offside_pairs_target,
        rng=rng,
    )
    out_merged5 = Path(args.out_merged5)
    write_multimap_mirrored_archive(
        out_merged5,
        split_name="multimap_5map_brf_gz_ready_train",
        pair_records=list(all_long4_selected) + list(offside_pairs),
        sim_hash=offside_sim_hash,
        per_map_sim_hashes=per_map_sim_hashes,
        obs_dim=int(V5_OBS_DIM),
        map_paths=merged5_map_paths,
        rng=rng,
    )

    # 4. Reload & Strictly Audit Both Archives + 32-Slot match_map=True Verification
    long4_audit = audit_ready_archive(
        out_long4,
        expected_sim_hash=offside_sim_hash,
        expected_slugs=LONG4_MAPS,
        min_round=19,
        max_round=28,
    )
    merged5_audit = audit_ready_archive(
        out_merged5,
        expected_sim_hash=offside_sim_hash,
        expected_slugs=MERGED5_MAPS,
        min_round=18,
        max_round=28,
    )

    expected_5map_counts = {slug: pairs_per_map * 2 for slug in LONG4_MAPS}
    expected_5map_counts["offside"] = offside_pairs_target * 2
    match_map_verif = verify_live_multimap_match_map(
        args.data_dir,
        merged5_audit["_snaps"],
        expected_5map_counts,
    )
    # Exact 32-slot assertion for canonical 250-pair run: [500]*13 + [0]*19
    if pairs_per_map == 250 and offside_pairs_target == 250:
        expected_slots = [500] * 13 + [0] * 19
        assert match_map_verif["slot_counts_32"] == expected_slots, (
            f"32-slot counts mismatch: {match_map_verif['slot_counts_32']} != {expected_slots}"
        )

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    summary = {
        "timestamp_utc": _utc_now(),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sim_hash": offside_sim_hash,
        "expected_offside_sim_hash": EXPECTED_OFFSIDE_SIM_HASH,
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "per_map_sim_hashes": per_map_sim_hashes,
        "zero_leakage_audit": leak_audit,
        "bucket_target_fracs": BUCKET_FRACS,
        "raw_pool_by_map": raw_pool_by_map,
        "long4_archive": _strip(long4_audit),
        "merged5_archive": _strip(merged5_audit),
        "match_map_32slot_verification": match_map_verif,
    }

    out_summary = Path(args.out_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    tmp_s = out_summary.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_s, out_summary)

    print("\n=========== CASH-READY BRF/GZ FORK HARVEST SUMMARY ===========", flush=True)
    print(f"  sim_hash      : {offside_sim_hash}", flush=True)
    print(f"  zero_leakage  : PASS (OOD25 overlap = 0)", flush=True)
    print(
        f"  long4 archive : {long4_audit['path']} ({long4_audit['size_mb']:.3f} MB) | "
        f"snaps={long4_audit['num_records']} ({long4_audit['base_pairs']} pairs) | "
        f"skew={long4_audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    print(
        f"  5-map archive : {merged5_audit['path']} ({merged5_audit['size_mb']:.3f} MB) | "
        f"snaps={merged5_audit['num_records']} ({merged5_audit['base_pairs']} pairs) | "
        f"skew={merged5_audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    for slug in MERGED5_MAPS:
        ms = merged5_audit["per_map"][slug]
        mp = ms["mean_per_player"]
        print(
            f"    - {slug:10s}: {ms['num_snapshots']:4d} snaps | cash=${mp['cash']:7.0f} | "
            f"brf_ready9k={ms['pct_brf_ready_9k']:5.1f}% (13.5k={ms['pct_brf_ready_13500']:5.1f}%) | "
            f"gz_ready13k={ms['pct_gz_ready_13k']:5.1f}% (ods14k={ms['pct_gz_ready_ods_14k']:5.1f}%) | "
            f"need42={ms['pct_brf_need_42_ready']:4.1f}% brf42={ms['pct_any_brf_42']:5.1f}% gz={ms['pct_any_gz']:5.1f}% | "
            f"buckets={ms['buckets']} | skew={ms['max_abs_seat_skew']:.6f}",
            flush=True,
        )
    print(
        f"  32-slot check : PASS | slots={match_map_verif['slot_counts_32']} | "
        f"dropped={match_map_verif['dropped_unmatched_snapshots']} | ood25_leak=0",
        flush=True,
    )
    print(f"  summary json  : {out_summary} ({time.perf_counter() - t0:.1f}s)", flush=True)
    print("==============================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="multimap_brf_gz_ready_smoke_"))
        try:
            args.pairs_per_map = 10
            args.offside_pairs = 10
            args.n_envs = 16
            args.max_steps = 4000
            args.out_long4 = str(tmp_dir / "smoke_long4.btdbarch")
            args.out_merged5 = str(tmp_dir / "smoke_merged5.btdbarch")
            args.out_summary = str(tmp_dir / "smoke_summary.json")
            rc = run_pipeline(args)
            print(f"[SMOKE-PASS] Cleaning up temp dir: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
