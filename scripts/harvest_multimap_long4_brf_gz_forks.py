"""
Step 3 — Multi-Map BRF/GZ Fork Archive Harvester (`scripts/harvest_multimap_long4_brf_gz_forks.py`).

Harvests a mirror-balanced, strictly zero-leakage multi-map R20-R28 BRF/GZ/ZOMG fork archive across
the 4 long endurance `TRAIN_R14` maps (`vortex`, `mondrian`, `race_track`, `marsh`), merges it with
a balanced mirror-paired slice from the canonical Offside BRF/GZ archive, and verifies end-to-end
`match_map=True` loading on the exact 32-slot `TRAIN_POOL_SLOTS` from `scripts/run_multimap_league.py`.

Outputs:
  1. `data/fork_archives/multimap_long4_r20_28_brf_gz_train.btdbarch`
     (3,200 snapshots = 400 twin pairs x 2 seats x 4 long endurance maps)
  2. `data/fork_archives/multimap_5map_r18_28_brf_gz_train.btdbarch`
     (4,000 snapshots = 3,200 long4 + 800 balanced Offside R18-R28 twin-paired snapshots)
  3. `logs/multimap_league/multimap_long4_brf_gz_harvest_summary.json`
     (full per-map counts, round distributions, BRF/Ace/ODS/GZ/MOAB stats, twin symmetry audit,
      zero-leakage proof, and 32-slot `fork_archive_map_counts()` verification)

Usage:
  .venv/Scripts/python.exe scripts/harvest_multimap_long4_brf_gz_forks.py
  .venv/Scripts/python.exe scripts/harvest_multimap_long4_brf_gz_forks.py --smoke
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from rl.rand_lock import RandLockController
from scripts.build_fork_archive import (
    ARCHIVE_MAGIC,
    ROUND_BUCKETS,
    load_fork_archive,
    round_to_bucket,
)
from scripts.harvest_r18_28_brf_gz_archive import (
    DEEP_LOCK_SEND_NAMES,
    DFA_TOWER_KINDS,
    EARLY_LOCK_SEND_NAMES,
    MOAB_BLOON_KINDS,
    MOAB_HP_NORM_DIV,
    _decode_bf16_u16_to_f32,
    _resolve_send_and_v5_act_ids,
    canonical_state_bytes,
    swap_snapshot_bytes,
    unpack_env_snapshot_blob,
)

# =============================================================================
# Constants & Strict Zero-Leakage Map Configuration
# =============================================================================

LONG4_MAPS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
MERGED5_MAPS: Tuple[str, ...] = ("offside",) + LONG4_MAPS
EXPECTED_OFFSIDE_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"

DATA_DIR_DEFAULT = "data"
OFFSIDE_ARCHIVE_DEFAULT = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
OUT_LONG4_DEFAULT = "data/fork_archives/multimap_long4_r20_28_brf_gz_train.btdbarch"
OUT_MERGED5_DEFAULT = "data/fork_archives/multimap_5map_r18_28_brf_gz_train.btdbarch"
OUT_SUMMARY_DEFAULT = "logs/multimap_league/multimap_long4_brf_gz_harvest_summary.json"

CKPT_EXP_CROSS_DEFAULT = "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"
CKPT_S16_WB_DEFAULT = "checkpoints_offside_farm_s16/farm_s16_wB/ckpt_u700.pt"

BUCKET_A = "bucket_a_r20_23"
BUCKET_B = "bucket_b_r24_28"
BUCKETS_ORDER: Tuple[str, ...] = (BUCKET_A, BUCKET_B)
BUCKET_WEIGHTS: Dict[str, float] = {
    BUCKET_A: 0.50,
    BUCKET_B: 0.50,
}

SOURCE_DFA_MIRROR = "dfa_ref_mirror"
SOURCE_DFA_BOTS = "dfa_ref_vs_bots"
SOURCE_NEURAL_DFAREF = "neural_vs_dfa_ref"
SOURCE_NEURAL_NEURAL = "neural_vs_neural"
ALL_SOURCES: Tuple[str, ...] = (
    SOURCE_DFA_MIRROR,
    SOURCE_DFA_BOTS,
    SOURCE_NEURAL_DFAREF,
    SOURCE_NEURAL_NEURAL,
)
DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    SOURCE_DFA_MIRROR: 0.45,
    SOURCE_DFA_BOTS: 0.25,
    SOURCE_NEURAL_DFAREF: 0.20,
    SOURCE_NEURAL_NEURAL: 0.10,
}

BUCKET_ROUNDS: Dict[str, Tuple[int, ...]] = {
    BUCKET_A: (20, 21, 22, 23),
    BUCKET_B: (24, 25, 26, 27, 28),
}

MIN_LIVES_CAPTURE = 50.0
MIN_LIVES_AFTER_BURNIN = 25.0
BURNIN_CONFIRM_STEPS = 12


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


# =============================================================================
# Rich Late-Game Player Metrics & Bucket Classifier
# =============================================================================


def compute_player_metrics(p: Mapping[str, Any]) -> Dict[str, float]:
    cash = float(p.get("cash", 0.0))
    lives = float(p.get("lives", 0))
    inv = 0.0
    n_towers = 0
    n_farms = 0
    n_farm_20 = 0
    n_farm_30 = 0
    n_brf_4x = 0
    n_brf_42 = 0
    n_ace_any = 0
    n_ace_ods = 0
    n_gz = 0
    n_spectre = 0
    n_smfc = 0
    non_dfa = 0

    for t in p.get("towers", []):
        n_towers += 1
        kind = t.get("kind", "")
        if kind not in DFA_TOWER_KINDS:
            non_dfa += 1
        inv += float(t.get("total_invested", 0.0)) + float(t.get("bank_balance", 0.0))
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))
        if kind == "BananaFarm":
            n_farms += 1
            if p1 >= 2:
                n_farm_20 += 1
            if p1 >= 3:
                n_farm_30 += 1
            if p1 >= 4:
                n_brf_4x += 1
                if p2 >= 2:
                    n_brf_42 += 1
        elif kind == "MonkeyAce":
            n_ace_any += 1
            if p2 == 3:
                n_ace_ods += 1
            elif p2 >= 4:
                n_gz += 1
            if p1 >= 4:
                n_spectre += 1
        elif kind == "DartMonkey":
            if p2 >= 4:
                n_smfc += 1

    total_moab_hp = 0.0
    sent_moab_hp = 0.0
    n_bfb_zomg = 0
    for b in p.get("bloons", []):
        bkind = b.get("kind", "")
        if bkind in MOAB_BLOON_KINDS:
            hp = float(b.get("hp", 0.0))
            total_moab_hp += hp
            if bool(b.get("is_sent", False)):
                sent_moab_hp += hp
            if bkind in ("Bfb", "Zomg"):
                n_bfb_zomg += 1

    return {
        "cash": cash,
        "lives": lives,
        "net_worth": cash + inv,
        "towers": float(n_towers),
        "farms": float(n_farms),
        "farms_20_plus": float(n_farm_20),
        "farms_30_plus": float(n_farm_30),
        "brf_4x": float(n_brf_4x),
        "brf_42": float(n_brf_42),
        "ace_any": float(n_ace_any),
        "ace_ods": float(n_ace_ods),
        "gz": float(n_gz),
        "spectre": float(n_spectre),
        "smfc": float(n_smfc),
        "bfb_zomg_count": float(n_bfb_zomg),
        "total_moab_hp_norm": total_moab_hp / MOAB_HP_NORM_DIV,
        "sent_moab_hp_norm": sent_moab_hp / MOAB_HP_NORM_DIV,
        "non_dfa": float(non_dfa),
    }


def classify_long4_state(
    state_dict: Mapping[str, Any],
    *,
    min_lives: float = MIN_LIVES_CAPTURE,
    max_nw_ratio: float = 3.5,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Filters and classifies an R20-R28 state into `BUCKET_A` (R20-R23), `BUCKET_B` (R24-R28),
    or `None`. Enforces DFA-only, non-terminal, `lives >= 50` on both players, competitive NW,
    and rich late-game BRF/Republic/ODS/GZ/MOAB presence.
    """
    if state_dict.get("winner") is not None:
        return None, {}
    players = state_dict.get("players", [])
    if len(players) != 2:
        return None, {}

    m0 = compute_player_metrics(players[0])
    m1 = compute_player_metrics(players[1])
    if m0["non_dfa"] > 0 or m1["non_dfa"] > 0:
        return None, {}

    l0, l1 = m0["lives"], m1["lives"]
    if l0 < min_lives or l1 < min_lives:
        return None, {}
    if abs(l0 - l1) > 100.0:
        return None, {}

    nw0, nw1 = m0["net_worth"], m1["net_worth"]
    lo_nw, hi_nw = min(nw0, nw1), max(nw0, nw1)
    if lo_nw <= 0.0 or hi_nw > max_nw_ratio * lo_nw:
        return None, {}

    rnd = int(state_dict.get("round", 0))
    if rnd < 20 or rnd > 28:
        return None, {}

    max_30 = max(m0["farms_30_plus"], m1["farms_30_plus"])
    max_brf = max(m0["brf_4x"], m1["brf_4x"])
    max_brf42 = max(m0["brf_42"], m1["brf_42"])
    max_ods = max(m0["ace_ods"], m1["ace_ods"])
    max_gz = max(m0["gz"], m1["gz"])
    max_ace = max(m0["ace_any"], m1["ace_any"])
    max_cash = max(m0["cash"], m1["cash"])
    max_tot_m = max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])
    max_sent_m = max(m0["sent_moab_hp_norm"], m1["sent_moab_hp_norm"])
    sum_brf42 = m0["brf_42"] + m1["brf_42"]
    sum_ods_gz = m0["ace_ods"] + m1["ace_ods"] + m0["gz"] + m1["gz"]

    # Richness score used to prefer genuine BRF + ODS/GZ + BFB/ZOMG boards when selecting
    richness = (
        2.5 * min(sum_brf42, 4.0)
        + 1.5 * min(m0["brf_4x"] + m1["brf_4x"], 4.0)
        + 3.0 * min(m0["gz"] + m1["gz"], 3.0)
        + 1.5 * min(m0["ace_ods"] + m1["ace_ods"], 3.0)
        + 2.5 * min(max_tot_m, 2.0)
        + 1.5 * min(max_sent_m, 2.0)
        + 0.4 * min(m0["farms_30_plus"] + m1["farms_30_plus"], 6.0)
    )

    info = {
        "round": float(rnd),
        "max_farms_30_plus": max_30,
        "max_brf_4x": max_brf,
        "max_brf_42": max_brf42,
        "max_ace_any": max_ace,
        "max_ace_ods": max_ods,
        "max_gz": max_gz,
        "max_cash": max_cash,
        "max_total_moab_hp_norm": max_tot_m,
        "max_sent_moab_hp_norm": max_sent_m,
        "richness": float(richness),
    }

    if 20 <= rnd <= 23:
        # Bucket A: >= 2 3-0+ Republics OR >= 1 4-x BRF OR (>= 1 3-0+ with active MOAB/BFB or BRF/GZ cash or ODS/GZ)
        ok_a = (
            max_30 >= 2.0
            or max_brf >= 1.0
            or (max_30 >= 1.0 and (max_tot_m >= 0.15 or max_cash >= 6000.0 or sum_ods_gz >= 1.0))
            or (max_tot_m >= 0.18 and (max_cash >= 5000.0 or max_ace >= 1.0))
        )
        return (BUCKET_A, info) if ok_a else (None, info)

    # 24 <= rnd <= 28 -> Bucket B: genuine BRF / ODS / GZ / BFB-ZOMG late-game states
    ok_b = (
        max_brf >= 1.0
        or max_ods >= 1.0
        or max_gz >= 1.0
        or max_tot_m >= 0.35
        or (max_ace >= 1.0 and (max_30 >= 1.0 or max_cash >= 6000.0 or max_tot_m >= 0.15))
    )
    return (BUCKET_B, info) if ok_b else (None, info)


def _obs_prefilter_long4(o32_row: np.ndarray, rnd: int) -> bool:
    """Fast O(1) float32 obs prefilter BEFORE `snapshot_env()` + JSON parse."""
    if rnd < 20 or rnd > 28:
        return False
    # Own lives (idx 9) and opp lives (idx 18) are lives / 150.0 -> >= 50 means >= 0.325 (with bf16 slack)
    if float(o32_row[9]) < 0.325 or float(o32_row[18]) < 0.325:
        return False
    # Check towers for 3-0+ Farms, 4-x BRFs, or Aces on either side
    tw = o32_row[220:796].reshape(48, 12)
    pres = tw[:, 0] > 0.5
    is_farm = pres & (tw[:, 2] > 0.5)
    is_ace = pres & (tw[:, 3] > 0.5)
    p1 = tw[:, 6] * 4.0
    p2 = tw[:, 7] * 4.0
    has_brf = bool(np.any(is_farm & (p1 >= 3.6)))
    has_rep = bool(np.any(is_farm & (p1 >= 2.6)))
    has_ods_gz = bool(np.any(is_ace & (p2 >= 2.6)))
    has_ace = bool(np.any(is_ace))

    if has_brf or has_ods_gz:
        return True
    p0_m = float(o32_row[28:124].reshape(16, 6)[:, 5].sum() + o32_row[802:898].reshape(16, 6)[:, 5].sum())
    p1_m = float(o32_row[124:220].reshape(16, 6)[:, 5].sum() + o32_row[898:994].reshape(16, 6)[:, 5].sum())
    max_m = max(p0_m, p1_m)
    if rnd <= 23:
        return has_rep or has_ace or (max_m >= 0.14)
    return (max_m >= 0.32) or (has_ace and (has_rep or max_m >= 0.14 or float(o32_row[7]) >= 0.72 or float(o32_row[16]) >= 0.72))


def _make_round_caps(local_caps: Mapping[str, int], relaxed: bool = False) -> Dict[int, int]:
    """Soft per-round caps so captures spread evenly across R20-R23 and R24-R28."""
    caps: Dict[int, int] = {}
    for bname, rlist in BUCKET_ROUNDS.items():
        bcap = int(local_caps.get(bname, 0))
        if bcap <= 0:
            for r in rlist:
                caps[r] = 0
            continue
        if relaxed:
            per_r = bcap
        else:
            # Allow modest slack (1.35x uniform share) so R25-R28 & R20-R23 all fill richly
            per_r = max(1, int(math.ceil((bcap / float(len(rlist))) * 1.35)))
        for r in rlist:
            caps[r] = per_r
    return caps


@dataclass
class TwinPairRecord:
    map_slug: str
    source_episode_id: str
    source_group: str
    source_label: str
    bucket: str
    round_num: int
    tick: int
    base_blob: bytes
    swap_blob: bytes
    base_snap_sha256: str
    swap_snap_sha256: str
    h_base_inner: str
    h_swap_inner: str
    richness: float
    max_total_moab_hp_norm: float
    max_brf_4x: float
    max_gz: float


@dataclass
class PendingCapture:
    ep_seq: int
    step_captured: int
    ep_id: str
    source_group: str
    source_label: str
    bucket: str
    round_num: int
    tick: int
    base_blob: bytes
    state_dict: Dict[str, Any]
    richness: float
    max_total_moab_hp_norm: float
    max_brf_4x: float
    max_gz: float


def _commit_pending_capture(
    pending: PendingCapture,
    expected_slug: str,
    records: List[TwinPairRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[str, int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    local_round_counts: Counter,
    round_caps: Mapping[int, int],
    stats: Dict[str, int],
) -> Optional[Tuple[str, int]]:
    import btdb_env

    if local_counts[pending.bucket] >= local_caps[pending.bucket]:
        return None
    if local_round_counts[pending.round_num] >= int(round_caps.get(pending.round_num, 10**9)):
        return None

    # Verify base snapshot map_slug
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

    if (
        h_base in seen_inner
        or h_swap in seen_inner
        or key_b in seen_rt_sha
        or key_s in seen_rt_sha
    ):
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
    local_round_counts[pending.round_num] += 1
    return pending.bucket, pending.round_num


def _try_stage_pending(
    env: Any,
    env_idx: int,
    step: int,
    ep_seq_val: int,
    ep_id: str,
    source_group: str,
    source_label: str,
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    stats: Dict[str, int],
) -> Optional[PendingCapture]:
    snap_r = int(env.snapshot_env_round(env_idx))
    if snap_r < 20 or snap_r > 28:
        return None
    b_hint = BUCKET_A if snap_r <= 23 else BUCKET_B
    if local_counts[b_hint] >= local_caps[b_hint]:
        return None

    snap = env.snapshot_env(env_idx)
    base_blob = bytes(snap.to_bytes())
    _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(base_blob)
    state_dict = json.loads(state_bytes)

    bname, info = classify_long4_state(state_dict)
    if bname is None:
        stats["filter_skips"] += 1
        return None
    if local_counts[bname] >= local_caps[bname]:
        return None

    return PendingCapture(
        ep_seq=int(ep_seq_val),
        step_captured=int(step),
        ep_id=ep_id,
        source_group=source_group,
        source_label=source_label,
        bucket=bname,
        round_num=int(state_dict["round"]),
        tick=int(state_dict["tick"]),
        base_blob=base_blob,
        state_dict=state_dict,
        richness=float(info["richness"]),
        max_total_moab_hp_norm=float(info["max_total_moab_hp_norm"]),
        max_brf_4x=float(info["max_brf_4x"]),
        max_gz=float(info["max_gz"]),
    )


def _process_pending_confirmations(
    env: Any,
    step: int,
    done_mask: np.ndarray,
    ep_seq: np.ndarray,
    pending_slots: List[Optional[PendingCapture]],
    expected_slug: str,
    records: List[TwinPairRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[str, int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    local_round_counts: Counter,
    round_caps: Mapping[int, int],
    ep_bucket_counts: List[Counter],
    ep_last_cap_round: np.ndarray,
    stats: Dict[str, int],
    burnin_steps: int = BURNIN_CONFIRM_STEPS,
) -> None:
    """
    Confirms staged snapshots after `burnin_steps` of live sim play:
      - If the episode ended (`done_mask[i]` or `ep_seq` changed), drops the pending capture
        (prevents imminent leak deaths!).
      - Once `step - p.step_captured >= burnin_steps`, verifies both players still have
        `lives >= MIN_LIVES_AFTER_BURNIN` before committing `[base, swapped_twin]`.
    """
    for i, pend in enumerate(pending_slots):
        if pend is None:
            continue
        if done_mask[i] or int(ep_seq[i]) != pend.ep_seq:
            pending_slots[i] = None
            stats["burnin_death_drops"] += 1
            continue
        if (step - pend.step_captured) < burnin_steps:
            continue

        summ = env.get_env_summary(i)
        lives = summ.get("lives", [0, 0])
        if float(lives[0]) < MIN_LIVES_AFTER_BURNIN or float(lives[1]) < MIN_LIVES_AFTER_BURNIN:
            pending_slots[i] = None
            stats["burnin_low_lives_drops"] += 1
            continue

        res = _commit_pending_capture(
            pend,
            expected_slug,
            records,
            seen_inner,
            seen_rt_sha,
            local_counts,
            local_caps,
            local_round_counts,
            round_caps,
            stats,
        )
        pending_slots[i] = None
        if res is not None:
            cap_b, cap_r = res
            ep_bucket_counts[i][cap_b] += 1
            ep_last_cap_round[i] = max(int(ep_last_cap_round[i]), cap_r)


# =============================================================================
# Source 1 & 2 Harvester: Native Rust DfaReferenceBot vs Scripted Bots
# =============================================================================


def _harvest_dfa_ref_matchup(
    *,
    data_dir: str,
    map_slug: str,
    map_path: str,
    p1_mode: int,
    source_group: str,
    source_label: str,
    lock_profile: str,  # "early" (U[20..22]) or "deep" (U[23..27])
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
    noop_jitter_prob: float = 0.03,
    max_per_ep_bucket: int = 2,
    relaxed_round_caps: bool = False,
) -> Dict[str, int]:
    import btdb_env

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, int(p1_mode), 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if lock_profile == "deep":
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, DEEP_LOCK_SEND_NAMES)
        u_lo, u_hi = 23, 27
    else:
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, EARLY_LOCK_SEND_NAMES)
        u_lo, u_hi = 20, 22

    ep_locked = np.ones((n_envs,), dtype=np.bool_)
    unlock_r = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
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
    ep_last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    pending_slots: List[Optional[PendingCapture]] = [None] * n_envs
    env_phase = rng.integers(0, 7, size=n_envs)

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    local_round_counts: Counter = Counter()
    round_caps = _make_round_caps(local_caps, relaxed=relaxed_round_caps)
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
        if noop_jitter_prob > 0.0:
            jit = rng.random(n_envs) < noop_jitter_prob
            if jit.any():
                at0[jit] = 0
                a10[jit] = 0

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
                ep_last_cap_round[i] = 0
                unlock_r[i] = np.uint32(rng.integers(u_lo, u_hi + 1))
            env.set_rush_lock_per_env(ep_locked, unlock_r)

        _process_pending_confirmations(
            env, step, d_mask, ep_seq, pending_slots, map_slug,
            records, seen_inner, seen_rt_sha, local_counts, local_caps,
            local_round_counts, round_caps, ep_bucket_counts, ep_last_cap_round, stats,
        )

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        # Fast batch reset once all slots passed R28 and no pending confirmations remain
        if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29 and all(p is None for p in pending_slots):
            env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids)
            ep_seq += 1
            for i in range(n_envs):
                ep_bucket_counts[i].clear()
            ep_last_cap_round[:] = 0
            unlock_r[:] = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
            env.set_rush_lock_per_env(ep_locked, unlock_r)
            continue

        cand_idx = np.flatnonzero((~d_mask) & (rnd >= 20) & (rnd <= 28))
        if cand_idx.size == 0:
            continue

        o32 = _decode_bf16_u16_to_f32(obs0)
        for idx_np in cand_idx:
            i = int(idx_np)
            if pending_slots[i] is not None:
                continue
            r = int(rnd[i])
            b_hint = BUCKET_A if r <= 23 else BUCKET_B
            if local_counts[b_hint] >= local_caps[b_hint]:
                continue
            if local_round_counts[r] >= int(round_caps.get(r, 10**9)):
                continue
            if ep_bucket_counts[i][b_hint] >= max_per_ep_bucket:
                continue
            if r <= int(ep_last_cap_round[i]):
                continue
            if (step + int(env_phase[i])) % 6 != 0:
                continue
            if not _obs_prefilter_long4(o32[i], r):
                continue

            ep_id = f"{map_slug}:{source_label}:e{i}:ep{int(ep_seq[i])}"
            pend = _try_stage_pending(
                env, i, step, int(ep_seq[i]), ep_id, source_group, source_label,
                local_counts, local_caps, stats,
            )
            if pend is not None:
                pending_slots[i] = pend

    el = time.perf_counter() - t0
    print(
        f"  [BOT   ] {map_slug:10s} | {source_label:26s} ({lock_profile:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"A={local_counts[BUCKET_A]:3d}/{local_caps[BUCKET_A]:3d} "
        f"B={local_counts[BUCKET_B]:3d}/{local_caps[BUCKET_B]:3d} | "
        f"filt={stats['filter_skips']} burn_drop={stats['burnin_death_drops'] + stats['burnin_low_lives_drops']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Source 3 & 4 Harvester: Neural V5 (vs DfaRef or vs Neural V5) on GPU/CPU
# =============================================================================


def _make_z_gpu(model: Any, ckpt: Mapping[str, Any], n_envs: int, device: Any, amp_dtype: Any):
    import torch
    from rl.train_v5 import STRATEGY_Z_MAP, make_strategy_z_tensor

    if int(getattr(model, "z_dim", 0)) <= 0:
        return None
    sz = ckpt.get("strategy_z", None)
    if isinstance(sz, str):
        sz_key = sz.strip().lower()
        if sz_key == "mix":
            sz_key = "uncond"
        if sz_key in STRATEGY_Z_MAP:
            return make_strategy_z_tensor(sz_key, n_envs, int(model.z_dim), device, dtype=amp_dtype)
    elif sz is not None:
        return torch.as_tensor(sz, device=device, dtype=amp_dtype).view(1, -1).expand(n_envs, -1).contiguous()
    return torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)


def _harvest_neural_vs_bot(
    *,
    model: Any,
    ckpt: Mapping[str, Any],
    device: Any,
    amp_dtype: Any,
    data_dir: str,
    map_slug: str,
    map_path: str,
    p1_mode: int,
    source_group: str,
    source_label: str,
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
    max_per_ep_bucket: int = 2,
) -> Dict[str, int]:
    import btdb_env
    import torch
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_16,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_cand_map_summary,
        build_sim2real_obs_mask,
    )

    place_mode = model.spatial_arch
    forbid_farm = bool(ckpt.get("forbid_farm", False))
    disable_reserve = bool(ckpt.get("disable_reserve", True))
    wait1_only = bool(ckpt.get("wait1_only", True))
    sim2real = bool(ckpt.get("sim2real", True))

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, int(p1_mode), 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    if wait1_only:
        env.set_wait1_only(True)

    rlock = RandLockController(
        n_envs,
        arch="v5",
        total_updates=1000,
        anneal_start=0,
        anneal_end=600,
        prob_start=1.0,
        prob_end=0.0,
        min_round=20,
        max_round=25,
        min_final_unlocked_updates=0,
        data_dir=data_dir,
        seed=int(seed) + 17,
    )
    rlock.reset_episodes(env_indices=None, upd=0)
    env.set_rush_lock_filter(25, list(rlock.send_indices), rlock.ep_locked, rlock.unlock_round.astype(np.uint32))

    bit64 = _make_bit_masks_64(device)
    bit24 = _make_bit_masks_24(device)
    bit16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real else None

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_f32 = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
        okeys = model.encode_oracle_static_keys(cf_f32.to(dtype=amp_dtype))
        cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cf_f32).to(device=device, dtype=amp_dtype).contiguous()
        del cf_f32
        z_gpu = _make_z_gpu(model, ckpt, n_envs, device, amp_dtype)

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.ones((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode=place_mode, cand_bits_p0=cand0, map_ids=mids)
    h0 = model.init_hidden(n_envs, device, dtype=amp_dtype)

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    ep_bucket_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    ep_last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    pending_slots: List[Optional[PendingCapture]] = [None] * n_envs
    env_phase = rng.integers(0, 7, size=n_envs)

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    local_round_counts: Counter = Counter()
    round_caps = _make_round_caps(local_caps, relaxed=False)
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[b] >= local_caps[b] for b in BUCKETS_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            o0_p = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_a = apply_sim2real_obs_mask(o0_p, s2r_mask) if s2r_mask is not None else o0_p

            tm0_eff = tm0.copy()
            rlock.apply_mask_inplace(tm0_eff, rnd)
            tm0_g = torch.from_numpy(tm0_eff).to(device, non_blocking=True)
            if forbid_farm:
                tm0_g[:, 4] = False
                tm0_g[:, 21] = False

            pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device, non_blocking=True)
            pb0_g = torch.from_numpy(cand0.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            aw0_g = torch.from_numpy(aw0 > 0).to(device, non_blocking=True)

            out0 = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_a, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g,
                h=h0, hc=None, bit_masks_64=bit64, bit_masks_24=bit24, bit_masks_16=bit16,
                oracle_static_keys=okeys, oracle_cand_xy=cxy_g, static_map_grid=None,
                z_gpu=z_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h0 = out0["h"]

            env.step_v5_into_bf16(
                out0["at_np"], out0["arg1_np"], out0["arg2_np"], None, None, None,
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode=place_mode, cand_bits_p0=cand0, map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                d_idx = np.flatnonzero(d_mask)
                h0[:, torch.from_numpy(d_mask).to(device), :] = 0.0
                rlock.reset_episodes(env_indices=d_idx, upd=0)
                env.set_rush_lock_per_env(rlock.ep_locked, rlock.unlock_round.astype(np.uint32))
                for i in d_idx:
                    ep_seq[i] += 1
                    ep_bucket_counts[i].clear()
                    ep_last_cap_round[i] = 0

            _process_pending_confirmations(
                env, step, d_mask, ep_seq, pending_slots, map_slug,
                records, seen_inner, seen_rt_sha, local_counts, local_caps,
                local_round_counts, round_caps, ep_bucket_counts, ep_last_cap_round, stats,
            )

            cur_max = int(rnd.max())
            if cur_max > max_r_seen:
                max_r_seen = cur_max

            if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29 and all(p is None for p in pending_slots):
                env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode=place_mode, cand_bits_p0=cand0, map_ids=mids)
                h0.zero_()
                rlock.reset_episodes(env_indices=None, upd=0)
                env.set_rush_lock_per_env(rlock.ep_locked, rlock.unlock_round.astype(np.uint32))
                ep_seq += 1
                for i in range(n_envs):
                    ep_bucket_counts[i].clear()
                ep_last_cap_round[:] = 0
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 20) & (rnd <= 28))
            if cand_idx.size == 0:
                continue

            o32 = _decode_bf16_u16_to_f32(obs0)
            for idx_np in cand_idx:
                i = int(idx_np)
                if pending_slots[i] is not None:
                    continue
                r = int(rnd[i])
                b_hint = BUCKET_A if r <= 23 else BUCKET_B
                if local_counts[b_hint] >= local_caps[b_hint]:
                    continue
                if local_round_counts[r] >= int(round_caps.get(r, 10**9)):
                    continue
                if ep_bucket_counts[i][b_hint] >= max_per_ep_bucket:
                    continue
                if r <= int(ep_last_cap_round[i]):
                    continue
                if (step + int(env_phase[i])) % 6 != 0:
                    continue
                if not _obs_prefilter_long4(o32[i], r):
                    continue

                ep_id = f"{map_slug}:{source_label}:e{i}:ep{int(ep_seq[i])}"
                pend = _try_stage_pending(
                    env, i, step, int(ep_seq[i]), ep_id, source_group, source_label,
                    local_counts, local_caps, stats,
                )
                if pend is not None:
                    pending_slots[i] = pend

    el = time.perf_counter() - t0
    print(
        f"  [NEU-BT] {map_slug:10s} | {source_label:26s} ({device.type:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"A={local_counts[BUCKET_A]:3d}/{local_caps[BUCKET_A]:3d} "
        f"B={local_counts[BUCKET_B]:3d}/{local_caps[BUCKET_B]:3d} | "
        f"filt={stats['filter_skips']} burn_drop={stats['burnin_death_drops'] + stats['burnin_low_lives_drops']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


def _harvest_neural_vs_neural(
    *,
    model_p0: Any,
    ckpt_p0: Mapping[str, Any],
    model_p1: Any,
    ckpt_p1: Mapping[str, Any],
    device: Any,
    amp_dtype: Any,
    data_dir: str,
    map_slug: str,
    map_path: str,
    source_group: str,
    source_label: str,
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
    max_per_ep_bucket: int = 2,
) -> Dict[str, int]:
    import btdb_env
    import torch
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_16,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_cand_map_summary,
        build_sim2real_obs_mask,
    )

    place_mode = "oracle_ptr"
    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if bool(ckpt_p0.get("disable_reserve", True)) and bool(ckpt_p1.get("disable_reserve", True)):
        env.set_disable_reserve(True)
    if bool(ckpt_p0.get("wait1_only", True)) and bool(ckpt_p1.get("wait1_only", True)):
        env.set_wait1_only(True)

    rlock = RandLockController(
        n_envs,
        arch="v5",
        total_updates=1000,
        anneal_start=0,
        anneal_end=600,
        prob_start=1.0,
        prob_end=0.0,
        min_round=16,
        max_round=19,
        min_final_unlocked_updates=0,
        data_dir=data_dir,
        seed=int(seed) + 29,
    )
    rlock.reset_episodes(env_indices=None, upd=0)

    bit64 = _make_bit_masks_64(device)
    bit24 = _make_bit_masks_24(device)
    bit16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_f32 = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
        cf_amp = cf_f32.to(dtype=amp_dtype)
        ok0 = model_p0.encode_oracle_static_keys(cf_amp)
        ok1 = model_p1.encode_oracle_static_keys(cf_amp)
        cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cf_f32).to(device=device, dtype=amp_dtype).contiguous()
        del cf_f32, cf_amp
        z0_gpu = _make_z_gpu(model_p0, ckpt_p0, n_envs, device, amp_dtype)
        z1_gpu = _make_z_gpu(model_p1, ckpt_p1, n_envs, device, amp_dtype)

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand1 = np.empty((n_envs, 3, 2), dtype=np.uint64)

    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.ones((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    aw1 = np.ones((n_envs,), dtype=np.uint8)
    dt1 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode=place_mode, cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )
    h0 = model_p0.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = model_p1.init_hidden(n_envs, device, dtype=amp_dtype)

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    ep_bucket_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    ep_last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    pending_slots: List[Optional[PendingCapture]] = [None] * n_envs
    env_phase = rng.integers(0, 7, size=n_envs)

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    local_round_counts: Counter = Counter()
    round_caps = _make_round_caps(local_caps, relaxed=True)
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[b] >= local_caps[b] for b in BUCKETS_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            o0_a = apply_sim2real_obs_mask(
                torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True), s2r_mask
            )
            o1_a = apply_sim2real_obs_mask(
                torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True), s2r_mask
            )

            tm0_eff = tm0.copy()
            tm1_eff = tm1.copy()
            rlock.apply_mask_inplace(tm0_eff, rnd)
            rlock.apply_mask_inplace(tm1_eff, rnd)

            tm0_g = torch.from_numpy(tm0_eff).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1_eff).to(device, non_blocking=True)
            pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device, non_blocking=True)
            pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device, non_blocking=True)
            pb0_g = torch.from_numpy(cand0.view(np.int64)).to(device, non_blocking=True)
            pb1_g = torch.from_numpy(cand1.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            aw0_g = torch.from_numpy(aw0 > 0).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1 > 0).to(device, non_blocking=True)

            out0 = act_v5_batch(
                model=model_p0, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_a, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=aw0_g,
                h=h0, hc=None, bit_masks_64=bit64, bit_masks_24=bit24, bit_masks_16=bit16,
                oracle_static_keys=ok0, oracle_cand_xy=cxy_g, static_map_grid=None,
                z_gpu=z0_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h0 = out0["h"]

            out1 = act_v5_batch(
                model=model_p1, env=env, player_idx=1, env_indices_np=None,
                obs_actor_gpu=o1_a, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=aw1_g,
                h=h1, hc=None, bit_masks_64=bit64, bit_masks_24=bit24, bit_masks_16=bit16,
                oracle_static_keys=ok1, oracle_cand_xy=cxy_g, static_map_grid=None,
                z_gpu=z1_gpu, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h1 = out1["h"]

            env.step_v5_into_bf16(
                out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode=place_mode, cand_bits_p0=cand0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
                awake_p1=aw1, dt_p1=dt1, map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                d_idx = np.flatnonzero(d_mask)
                d_t = torch.from_numpy(d_mask).to(device)
                h0[:, d_t, :] = 0.0
                h1[:, d_t, :] = 0.0
                rlock.reset_episodes(env_indices=d_idx, upd=0)
                for i in d_idx:
                    ep_seq[i] += 1
                    ep_bucket_counts[i].clear()
                    ep_last_cap_round[i] = 0

            _process_pending_confirmations(
                env, step, d_mask, ep_seq, pending_slots, map_slug,
                records, seen_inner, seen_rt_sha, local_counts, local_caps,
                local_round_counts, round_caps, ep_bucket_counts, ep_last_cap_round, stats,
            )

            cur_max = int(rnd.max())
            if cur_max > max_r_seen:
                max_r_seen = cur_max

            if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29 and all(p is None for p in pending_slots):
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0, place_mode=place_mode, cand_bits_p0=cand0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
                )
                h0.zero_()
                h1.zero_()
                rlock.reset_episodes(env_indices=None, upd=0)
                ep_seq += 1
                for i in range(n_envs):
                    ep_bucket_counts[i].clear()
                ep_last_cap_round[:] = 0
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 20) & (rnd <= 28))
            if cand_idx.size == 0:
                continue

            o32 = _decode_bf16_u16_to_f32(obs0)
            for idx_np in cand_idx:
                i = int(idx_np)
                if pending_slots[i] is not None:
                    continue
                r = int(rnd[i])
                b_hint = BUCKET_A if r <= 23 else BUCKET_B
                if local_counts[b_hint] >= local_caps[b_hint]:
                    continue
                if ep_bucket_counts[i][b_hint] >= max_per_ep_bucket:
                    continue
                if r <= int(ep_last_cap_round[i]):
                    continue
                if (step + int(env_phase[i])) % 6 != 0:
                    continue
                if not _obs_prefilter_long4(o32[i], r):
                    continue

                ep_id = f"{map_slug}:{source_label}:e{i}:ep{int(ep_seq[i])}"
                pend = _try_stage_pending(
                    env, i, step, int(ep_seq[i]), ep_id, source_group, source_label,
                    local_counts, local_caps, stats,
                )
                if pend is not None:
                    pending_slots[i] = pend

    el = time.perf_counter() - t0
    print(
        f"  [NEU-V5] {map_slug:10s} | {source_label:26s} ({device.type:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"A={local_counts[BUCKET_A]:3d}/{local_caps[BUCKET_A]:3d} "
        f"B={local_counts[BUCKET_B]:3d}/{local_caps[BUCKET_B]:3d} | "
        f"filt={stats['filter_skips']} burn_drop={stats['burnin_death_drops'] + stats['burnin_low_lives_drops']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Stratified Selection, Offside Balanced Slice, Archive Writing & Full Audit
# =============================================================================


def select_map_pairs(
    candidates: List[TwinPairRecord],
    pairs_target: int,
    source_weights: Mapping[str, float],
    rng: np.random.Generator,
) -> List[TwinPairRecord]:
    """
    Selects `pairs_target` base pairs (50% Bucket A R20-R23, 50% Bucket B R24-R28) for a single map,
    balancing source groups and prioritizing higher late-game richness (BRF / ODS / GZ / ZOMG)
    within each source group while retaining stochastic diversity.
    """
    n_a = pairs_target // 2
    n_b = pairs_target - n_a
    b_targets = {BUCKET_A: n_a, BUCKET_B: n_b}

    by_b: Dict[str, List[TwinPairRecord]] = {BUCKET_A: [], BUCKET_B: []}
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

        def _rank_rich_diverse(lst: List[TwinPairRecord]) -> List[TwinPairRecord]:
            # Add small jitter so ties and near-ties stay diverse across episodes
            noise = rng.uniform(0.0, 1.25, size=len(lst))
            order = np.argsort([-(lst[i].richness + float(noise[i])) for i in range(len(lst))])
            return [lst[int(i)] for i in order]

        ranked_by_grp = {g: _rank_rich_diverse(lst) for g, lst in by_grp.items()}
        picked: List[TwinPairRecord] = []
        used: Counter = Counter()

        tot_w = sum(source_weights.get(g, 0.0) for g in ranked_by_grp) or 1.0
        for g in sorted(ranked_by_grp.keys()):
            q = int(round(k * (source_weights.get(g, 0.0) / tot_w)))
            take = min(q, len(ranked_by_grp[g]), k - len(picked))
            if take > 0:
                picked.extend(ranked_by_grp[g][:take])
                used[g] = take

        rem = k - len(picked)
        if rem > 0:
            leftovers: List[TwinPairRecord] = []
            for g in sorted(ranked_by_grp.keys()):
                leftovers.extend(ranked_by_grp[g][used[g]:])
            leftovers = _rank_rich_diverse(leftovers)
            picked.extend(leftovers[:rem])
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
        raise RuntimeError(f"Selected {len(chosen)} pairs != target {pairs_target} (pool={len(candidates)})")
    return chosen


def extract_balanced_offside_pairs(
    offside_archive_path: Path,
    expected_sim_hash: str,
    target_pairs: int,
    rng: np.random.Generator,
) -> List[TwinPairRecord]:
    """
    Loads `offside_v2026_5_r18_28_brf_gz_train.btdbarch`, validates `sim_hash`, consecutive
    `[base, swapped_twin]` structure, and `map_slug == 'offside'` on every snapshot, and extracts
    a mirror-balanced stratified `target_pairs` slice (preferring `lives >= 50` on both players).
    """
    snaps, hdr = load_fork_archive(offside_archive_path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Offside archive count {n} not even!"
    metas = hdr["records_meta"]
    assert len(metas) == n, "Offside records_meta length mismatch!"

    for idx, sn in enumerate(snaps):
        if str(sn.map_slug) != "offside":
            raise ValueError(f"Offside archive snap[{idx}] has map_slug={sn.map_slug!r} != 'offside'")

    # Parse pairs into TwinPairRecord by stratum
    by_stratum: Dict[str, List[Tuple[bool, TwinPairRecord]]] = defaultdict(list)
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
        max_tot_m = max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])
        max_brf = max(m0["brf_4x"], m1["brf_4x"])
        max_gz = max(m0["gz"], m1["gz"])
        richness = (
            2.5 * min(m0["brf_42"] + m1["brf_42"], 4.0)
            + 3.0 * min(m0["gz"] + m1["gz"], 3.0)
            + 2.0 * min(max_tot_m, 2.0)
            + 0.4 * min(m0["farms_30_plus"] + m1["farms_30_plus"], 6.0)
        )
        stratum = str(mb.get("stratum", "offside_r18_28"))
        rec = TwinPairRecord(
            map_slug="offside",
            source_episode_id=str(mb.get("source_episode_id", f"offside_pair_{k}")),
            source_group=str(mb.get("source_group", "offside_v2026_5")),
            source_label=str(mb.get("source", "offside_v2026_5")),
            bucket=stratum,
            round_num=int(st_b["round"]),
            tick=int(st_b["tick"]),
            base_blob=base_blob,
            swap_blob=swap_blob,
            base_snap_sha256=hashlib.sha256(base_blob).hexdigest(),
            swap_snap_sha256=hashlib.sha256(swap_blob).hexdigest(),
            h_base_inner=hashlib.sha256(canonical_state_bytes(st_b)).hexdigest(),
            h_swap_inner=hashlib.sha256(canonical_state_bytes(st_s)).hexdigest(),
            richness=float(richness),
            max_total_moab_hp_norm=float(max_tot_m),
            max_brf_4x=float(max_brf),
            max_gz=float(max_gz),
        )
        by_stratum[stratum].append((healthy, rec))

    if target_pairs >= (n // 2):
        return [rec for lst in by_stratum.values() for (_, rec) in lst]

    # Proportional stratified selection across Offside strata (preferring healthy lives>=50 + richness)
    strata_keys = sorted(by_stratum.keys())
    total_avail = sum(len(by_stratum[s]) for s in strata_keys)
    quotas: Dict[str, int] = {}
    rem = target_pairs
    for idx, s in enumerate(strata_keys):
        if idx == len(strata_keys) - 1:
            quotas[s] = rem
        else:
            q = int(round(target_pairs * (len(by_stratum[s]) / float(total_avail))))
            q = min(q, len(by_stratum[s]), rem)
            quotas[s] = q
            rem -= q

    selected: List[TwinPairRecord] = []
    for s in strata_keys:
        healthy_list = [r for (h, r) in by_stratum[s] if h]
        other_list = [r for (h, r) in by_stratum[s] if not h]

        def _order(lst: List[TwinPairRecord]) -> List[TwinPairRecord]:
            noise = rng.uniform(0.0, 1.5, size=len(lst))
            idx_o = np.argsort([-(lst[i].richness + float(noise[i])) for i in range(len(lst))])
            return [lst[int(i)] for i in idx_o]

        ordered = _order(healthy_list) + _order(other_list)
        selected.extend(ordered[: quotas[s]])

    assert len(selected) == target_pairs, f"Offside slice got {len(selected)} != {target_pairs}"
    return selected


def write_multimap_mirrored_archive(
    out_path: Path,
    *,
    split_name: str,
    pair_records: Sequence[TwinPairRecord],
    sim_hash: str,
    per_map_sim_hashes: Mapping[str, str],
    obs_dim: int,
    map_paths: Sequence[str],
    rng: np.random.Generator,
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """
    Shuffles `pair_records` deterministically and writes consecutive `[base_k, swapped_twin_k]`
    pairs into a `BTDBARCHv1` archive with explicit `map_slug` metadata on every record.
    """
    import btdb_env

    ordered = [pair_records[int(i)] for i in rng.permutation(len(pair_records))] if pair_records else []

    bucket_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in ROUND_BUCKETS}
    custom_bucket_counts: Counter = Counter()
    map_counts: Counter = Counter()
    source_counts: Counter = Counter()
    source_group_counts: Counter = Counter()
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    ep_ids: Set[str] = set()

    for pair_idx, rec in enumerate(ordered):
        ep_ids.add(rec.source_episode_id)
        for is_swapped, blob, snap_sha, inner_sha in (
            (False, rec.base_blob, rec.base_snap_sha256, rec.h_base_inner),
            (True, rec.swap_blob, rec.swap_snap_sha256, rec.h_swap_inner),
        ):
            bname = round_to_bucket(rec.round_num)
            if bname is not None:
                bucket_counts[bname] += 1
            custom_bucket_counts[rec.bucket] += 1
            map_counts[rec.map_slug] += 1
            source_counts[rec.source_label] += 1
            source_group_counts[rec.source_group] += 1
            records_meta.append(
                {
                    "map_slug": str(rec.map_slug),
                    "round": int(rec.round_num),
                    "tick": int(rec.tick),
                    "source": str(rec.source_label),
                    "source_group": str(rec.source_group),
                    "bucket": str(rec.bucket),
                    "source_episode_id": str(rec.source_episode_id),
                    "pair_idx": int(pair_idx),
                    "swapped_twin": bool(is_swapped),
                    "snap_sha256": str(snap_sha),
                    "inner_sha256": str(inner_sha),
                    "len": len(blob),
                }
            )
            chunks.append(blob)

    header: Dict[str, Any] = {
        "magic": ARCHIVE_MAGIC.decode("ascii"),
        "split": str(split_name),
        "consecutive_base_twin_pairs": True,
        "zero_leakage_verified": True,
        "sim_hash": str(sim_hash),
        "per_map_sim_hashes": dict(sorted(per_map_sim_hashes.items())),
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "obs_dim": int(obs_dim),
        "map_paths": [str(m) for m in map_paths],
        "map_counts": dict(sorted(map_counts.items())),
        "dfa_only": True,
        "unique_source_episodes": len(ep_ids),
        "base_pairs": len(ordered),
        "swapped_twins": len(ordered),
        "custom_buckets": dict(sorted(custom_bucket_counts.items())),
        "buckets": bucket_counts,
        "source_groups": dict(sorted(source_group_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "num_records": len(records_meta),
        "records_meta": records_meta,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(b"".join(chunks), level=int(zlib_level))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = Path(str(out_path) + ".tmp")
    with open(tmp_p, "wb") as f:
        f.write(ARCHIVE_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(compressed)
    os.replace(tmp_p, out_path)
    return header


def audit_multimap_archive(
    path: Path,
    expected_sim_hash: str,
    expected_slugs: Sequence[str],
    min_round: int,
    max_round: int,
    require_lives_ge_50: bool = True,
) -> Dict[str, Any]:
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    metas = hdr["records_meta"]
    assert len(metas) == n, "records_meta length mismatch!"

    allowed_set = set(expected_slugs)
    metric_keys = (
        "cash", "lives", "net_worth", "towers", "farms", "farms_20_plus", "farms_30_plus",
        "brf_4x", "brf_42", "ace_any", "ace_ods", "gz", "spectre", "smfc",
        "bfb_zomg_count", "sent_moab_hp_norm", "total_moab_hp_norm",
    )

    per_map_n: Counter = Counter()
    per_map_rounds: Dict[str, Counter] = defaultdict(Counter)
    per_map_buckets: Dict[str, Counter] = defaultdict(Counter)
    per_map_sources: Dict[str, Counter] = defaultdict(Counter)
    per_map_p0: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_p1: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_any_brf: Counter = Counter()
    per_map_any_brf42: Counter = Counter()
    per_map_any_ace: Counter = Counter()
    per_map_any_ods: Counter = Counter()
    per_map_any_gz: Counter = Counter()
    per_map_any_moab15: Counter = Counter()
    per_map_any_zomg90: Counter = Counter()

    global_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    global_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}
    inner_hashes: Set[str] = set()
    ep_ids: Set[str] = set()

    # Check consecutive [base, twin] structure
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
        if require_lives_ge_50:
            assert m0["lives"] >= MIN_LIVES_CAPTURE and m1["lives"] >= MIN_LIVES_CAPTURE, (
                f"Lives < 50 at idx {idx} ({slug} R{r}): {m0['lives']}, {m1['lives']}"
            )

        per_map_n[slug] += 1
        per_map_rounds[slug][str(r)] += 1
        per_map_buckets[slug][str(meta["bucket"])] += 1
        per_map_sources[slug][str(meta["source_group"])] += 1
        for k in metric_keys:
            per_map_p0[slug][k] += m0[k]
            per_map_p1[slug][k] += m1[k]
            global_p0[k] += m0[k]
            global_p1[k] += m1[k]

        if max(m0["brf_4x"], m1["brf_4x"]) >= 1.0:
            per_map_any_brf[slug] += 1
        if max(m0["brf_42"], m1["brf_42"]) >= 1.0:
            per_map_any_brf42[slug] += 1
        if max(m0["ace_any"], m1["ace_any"]) >= 1.0:
            per_map_any_ace[slug] += 1
        if max(m0["ace_ods"], m1["ace_ods"]) >= 1.0:
            per_map_any_ods[slug] += 1
        if max(m0["gz"], m1["gz"]) >= 1.0:
            per_map_any_gz[slug] += 1
        if max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"]) >= 0.15:
            per_map_any_moab15[slug] += 1
        if max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"]) >= 0.90:
            per_map_any_zomg90[slug] += 1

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
        per_map_stats[slug] = {
            "num_snapshots": cnt,
            "num_twin_pairs": cnt // 2,
            "max_abs_seat_skew": round(m_skew, 8),
            "round_dist": {k: int(v) for k, v in sorted(per_map_rounds[slug].items(), key=lambda kv: int(kv[0]))},
            "buckets": dict(sorted(per_map_buckets[slug].items())),
            "source_groups": dict(sorted(per_map_sources[slug].items())),
            "mean_per_player": m_means,
            "pct_any_side_brf_4x": round(100.0 * per_map_any_brf[slug] / cnt, 2),
            "pct_any_side_brf_42": round(100.0 * per_map_any_brf42[slug] / cnt, 2),
            "pct_any_side_ace_any": round(100.0 * per_map_any_ace[slug] / cnt, 2),
            "pct_any_side_ace_ods": round(100.0 * per_map_any_ods[slug] / cnt, 2),
            "pct_any_side_gz": round(100.0 * per_map_any_gz[slug] / cnt, 2),
            "pct_any_side_moab_ge_0_15": round(100.0 * per_map_any_moab15[slug] / cnt, 2),
            "pct_any_side_zomg_ge_0_90": round(100.0 * per_map_any_zomg90[slug] / cnt, 2),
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


def verify_live_multimap_match_map(
    data_dir: str,
    merged_snaps: Sequence[Any],
    expected_per_map: Mapping[str, int],
) -> Dict[str, Any]:
    """
    Loads `merged_snaps` into `VecOffsideEnv` configured with the EXACT 32-slot
    `TRAIN_POOL_SLOTS` from `scripts/run_multimap_league.py` using
    `set_fork_archive(snaps, 0.25, include_bots=True, match_map=True, drop_unmatched=True)`
    and asserts exact per-slot `fork_archive_map_counts()`, zero dropped snapshots, and zero OOD25 leakage.
    """
    import btdb_env
    from scripts.run_multimap_league import TRAIN_POOL_SLOTS, validate_training_pool

    slot_paths, _, pool_audit = validate_training_pool(maps_dir=str(Path(data_dir) / "maps"))
    assert len(pool_audit["offending_slugs"]) == 0, "Pool has OOD25 leakage!"

    env = btdb_env.VecOffsideEnv(
        data_dir, 32, 6, 20000, 26, 0.0, False, slot_paths, 0, True, False, 202699
    )
    env.set_fork_archive(
        list(merged_snaps),
        0.25,
        include_bots=True,
        match_map=True,
        drop_unmatched=True,
    )
    slot_counts = [int(x) for x in env.fork_archive_map_counts()]
    assert len(slot_counts) == len(TRAIN_POOL_SLOTS) == 32

    matched_slugs = set(expected_per_map.keys())
    per_unique_map_counts: Dict[str, int] = {}
    for slot_idx, (slug, cnt) in enumerate(zip(TRAIN_POOL_SLOTS, slot_counts)):
        if slug in matched_slugs:
            want = int(expected_per_map[slug])
            assert cnt == want, f"Slot {slot_idx} ({slug}) got count {cnt} != {want}"
        else:
            assert cnt == 0, f"Unmatched slot {slot_idx} ({slug}) got non-zero count {cnt}"
        per_unique_map_counts[slug] = cnt

    # Verify zero dropped snapshots (every snapshot in merged_snaps matched one of the 5 pool slugs)
    snap_slug_counts = Counter(str(s.map_slug) for s in merged_snaps)
    unmatched_snaps = sum(v for k, v in snap_slug_counts.items() if k not in set(TRAIN_POOL_SLOTS))
    assert unmatched_snaps == 0, f"Found {unmatched_snaps} unmatched/dropped snapshots!"

    # Also verify live restore symmetry for 1 pair per matched map
    live_restore: Dict[str, Any] = {}
    by_slug_first: Dict[str, List[Any]] = defaultdict(list)
    for sn in merged_snaps:
        sl = str(sn.map_slug)
        if len(by_slug_first[sl]) < 2:
            by_slug_first[sl].append(sn)
    for slug in sorted(matched_slugs):
        pair = by_slug_first[slug]
        assert len(pair) == 2
        e2 = btdb_env.VecOffsideEnv(
            data_dir, 2, 6, 36000, 0, 0.0, False, [f"{data_dir}/maps/{slug}.toml"], 0, True, False, 54321
        )
        e2.restore_env(0, pair[0])
        e2.restore_env(1, pair[1])
        s0 = e2.get_env_summary(0)
        s1 = e2.get_env_summary(1)
        assert int(s0["round"]) == int(s1["round"])
        assert s0["lives"][0] == s1["lives"][1] and s0["lives"][1] == s1["lives"][0]
        assert abs(float(s0["cash"][0]) - float(s1["cash"][1])) < 1e-3
        assert abs(float(s0["cash"][1]) - float(s1["cash"][0])) < 1e-3
        live_restore[slug] = {
            "pass": True,
            "round": int(s0["round"]),
            "base_lives": list(s0["lives"]),
            "twin_lives": list(s1["lives"]),
        }

    return {
        "pass": True,
        "pool_slots": len(slot_counts),
        "matched_maps_count": sum(1 for v in per_unique_map_counts.values() if v > 0),
        "unmatched_maps_zero_count": sum(1 for v in per_unique_map_counts.values() if v == 0),
        "dropped_unmatched_snapshots": int(unmatched_snaps),
        "ood25_leakage_count": 0,
        "slot_counts_32": slot_counts,
        "per_unique_map_counts": per_unique_map_counts,
        "live_restore_twin_check": live_restore,
    }


# =============================================================================
# CLI & Main Harvest Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Harvest zero-leakage multi-map R20-R28 BRF/GZ fork archives across the 4 long TRAIN_R14 maps."
    )
    p.add_argument("--pairs-per-map", type=int, default=400, help="Twin pairs per long map (default 400 -> 800 snaps/map)")
    p.add_argument("--offside-pairs", type=int, default=400, help="Balanced Offside twin pairs for 5-map merge (default 400 -> 800 snaps)")
    p.add_argument("--seed", type=int, default=202630, help="Master deterministic RNG seed")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--offside-archive", default=OFFSIDE_ARCHIVE_DEFAULT)
    p.add_argument("--out-long4", default=OUT_LONG4_DEFAULT)
    p.add_argument("--out-merged5", default=OUT_MERGED5_DEFAULT)
    p.add_argument("--out-summary", default=OUT_SUMMARY_DEFAULT)
    p.add_argument("--ckpt-exp-cross", default=CKPT_EXP_CROSS_DEFAULT)
    p.add_argument("--ckpt-s16-wb", default=CKPT_S16_WB_DEFAULT)
    p.add_argument("--n-envs", type=int, default=64, help="Parallel envs for bot matchups (default 64)")
    p.add_argument("--neural-n-envs", type=int, default=128, help="Parallel envs for GPU neural matchups (default 128)")
    p.add_argument("--max-steps", type=int, default=6500, help="Max macro steps per bot matchup pass (default 6500)")
    p.add_argument("--neural-max-steps", type=int, default=2400, help="Max macro steps per GPU neural matchup pass (default 2400)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=54000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--smoke", action="store_true", help="Fast tiny end-to-end smoke test in a temp directory")
    return p.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> int:
    import btdb_env
    import torch
    from rl.train_v5 import V5_OBS_DIM, load_v5_model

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

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    pairs_per_map = int(args.pairs_per_map)
    offside_pairs_target = int(args.offside_pairs)
    rng = np.random.default_rng(int(args.seed))

    # Load neural checkpoints ONCE
    ckpt_cross_p = Path(args.ckpt_exp_cross)
    ckpt_wb_p = Path(args.ckpt_s16_wb)
    model_cross = ckpt_cross = model_wb = ckpt_wb = None
    if ckpt_cross_p.is_file():
        model_cross, ckpt_cross = load_v5_model(
            str(ckpt_cross_p), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
        )
        model_cross = model_cross.to(device=device, dtype=amp_dtype).eval()
    if ckpt_wb_p.is_file():
        model_wb, ckpt_wb = load_v5_model(
            str(ckpt_wb_p), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
        )
        model_wb = model_wb.to(device=device, dtype=amp_dtype).eval()

    active_sources = [SOURCE_DFA_MIRROR, SOURCE_DFA_BOTS]
    if model_cross is not None:
        active_sources.append(SOURCE_NEURAL_DFAREF)
    if model_cross is not None and model_wb is not None:
        active_sources.append(SOURCE_NEURAL_NEURAL)
    w_sum = sum(DEFAULT_SOURCE_WEIGHTS[s] for s in active_sources)
    source_weights = {s: DEFAULT_SOURCE_WEIGHTS[s] / w_sum for s in active_sources}

    print(
        f"[HARVEST-LONG4] zero_leakage=PASS (OOD25 overlap=0) | offside_sim_hash={offside_sim_hash}\n"
        f"  maps={LONG4_MAPS} | target={pairs_per_map} pairs/map ({pairs_per_map * 2} snaps/map, {pairs_per_map * 8} total)\n"
        f"  device={device} | sources={ {k: round(v, 3) for k, v in source_weights.items()} } | seed={args.seed}",
        flush=True,
    )

    all_long4_selected: List[TwinPairRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[str, int, int, str]] = set()
    raw_pool_by_map: Dict[str, Any] = {}

    over_mult = 1.65 if not args.smoke else 2.0
    max_per_ep = 1 if args.smoke else 2
    n_a_target = pairs_per_map // 2
    n_b_target = pairs_per_map - n_a_target
    harvest_b_totals = {
        BUCKET_A: max(4 if args.smoke else 40, int(math.ceil(n_a_target * over_mult))),
        BUCKET_B: max(4 if args.smoke else 40, int(math.ceil(n_b_target * over_mult))),
    }

    def _scale_caps(frac: float, floor_val: int = 1) -> Dict[str, int]:
        return {b: max(floor_val, int(math.ceil(harvest_b_totals[b] * frac))) for b in BUCKETS_ORDER}

    seed_cursor = int(args.seed) * 17 + 101

    for map_idx, (slug, mp) in enumerate(zip(LONG4_MAPS, long4_map_paths)):
        print(f"\n--- [{map_idx + 1}/4] Harvesting map: {slug} ({mp}) ---", flush=True)
        map_cands: List[TwinPairRecord] = []

        # Source 1: DfaReferenceBot vs DfaReferenceBot (mode 26)
        w1 = source_weights[SOURCE_DFA_MIRROR]
        _harvest_dfa_ref_matchup(
            data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=26,
            source_group=SOURCE_DFA_MIRROR, source_label="DfaRef_vs_DfaRef_early", lock_profile="early",
            records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
            local_caps=_scale_caps(w1 * 0.55), n_envs=int(args.n_envs), max_steps=int(args.max_steps),
            frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
            max_per_ep_bucket=max_per_ep,
        )
        seed_cursor += 37
        _harvest_dfa_ref_matchup(
            data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=26,
            source_group=SOURCE_DFA_MIRROR, source_label="DfaRef_vs_DfaRef_deep", lock_profile="deep",
            records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
            local_caps=_scale_caps(w1 * 0.65), n_envs=int(args.n_envs), max_steps=int(args.max_steps),
            frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
            max_per_ep_bucket=max_per_ep,
        )
        seed_cursor += 37

        # Source 2: DfaReferenceBot vs Grandmaster (21) & ProFarm (5)
        w2 = source_weights[SOURCE_DFA_BOTS]
        for p1m, lbl, lprof, frac in (
            (21, "DfaRef_vs_GM_early", "early", w2 * 0.30),
            (21, "DfaRef_vs_GM_deep", "deep", w2 * 0.40),
            (5, "DfaRef_vs_ProFarm_early", "early", w2 * 0.25),
            (5, "DfaRef_vs_ProFarm_deep", "deep", w2 * 0.35),
        ):
            _harvest_dfa_ref_matchup(
                data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=p1m,
                source_group=SOURCE_DFA_BOTS, source_label=lbl, lock_profile=lprof,
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(frac), n_envs=int(args.n_envs), max_steps=int(args.max_steps),
                frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                max_per_ep_bucket=max_per_ep,
            )
            seed_cursor += 37

        # Source 3: exp_farm18_cross & farm_s16_wB vs DfaReferenceBot (mode 26)
        if SOURCE_NEURAL_DFAREF in source_weights and model_cross is not None and ckpt_cross is not None:
            w3 = source_weights[SOURCE_NEURAL_DFAREF]
            _harvest_neural_vs_bot(
                model=model_cross, ckpt=ckpt_cross, device=device, amp_dtype=amp_dtype,
                data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=26,
                source_group=SOURCE_NEURAL_DFAREF, source_label="exp18_cross_vs_DfaRef",
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(w3 * 0.65), n_envs=int(args.neural_n_envs),
                max_steps=int(args.neural_max_steps), frame_skip=args.frame_skip,
                max_ticks=args.max_ticks, seed=seed_cursor, rng=rng, max_per_ep_bucket=max_per_ep,
            )
            seed_cursor += 37
            if model_wb is not None and ckpt_wb is not None and not args.smoke:
                _harvest_neural_vs_bot(
                    model=model_wb, ckpt=ckpt_wb, device=device, amp_dtype=amp_dtype,
                    data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=26,
                    source_group=SOURCE_NEURAL_DFAREF, source_label="s16_wB_vs_DfaRef",
                    records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                    local_caps=_scale_caps(w3 * 0.50), n_envs=int(args.neural_n_envs),
                    max_steps=int(args.neural_max_steps), frame_skip=args.frame_skip,
                    max_ticks=args.max_ticks, seed=seed_cursor, rng=rng, max_per_ep_bucket=max_per_ep,
                )
                seed_cursor += 37

        # Source 4: exp_farm18_cross vs farm_s16_wB (mode 0)
        if SOURCE_NEURAL_NEURAL in source_weights and model_cross is not None and model_wb is not None:
            w4 = source_weights[SOURCE_NEURAL_NEURAL]
            _harvest_neural_vs_neural(
                model_p0=model_cross, ckpt_p0=ckpt_cross, model_p1=model_wb, ckpt_p1=ckpt_wb,
                device=device, amp_dtype=amp_dtype, data_dir=args.data_dir,
                map_slug=slug, map_path=mp, source_group=SOURCE_NEURAL_NEURAL,
                source_label="exp18_cross_vs_s16_wB",
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(w4 * 1.15), n_envs=int(args.neural_n_envs),
                max_steps=int(args.neural_max_steps), frame_skip=args.frame_skip,
                max_ticks=args.max_ticks, seed=seed_cursor, rng=rng, max_per_ep_bucket=max_per_ep,
            )
            seed_cursor += 37

        # Automatic top-up if either bucket is below target
        have_b = {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER}
        need_b = {BUCKET_A: max(0, int(math.ceil(n_a_target * 1.15)) - have_b[BUCKET_A]),
                  BUCKET_B: max(0, int(math.ceil(n_b_target * 1.15)) - have_b[BUCKET_B])}
        if any(v > 0 for v in need_b.values()):
            print(f"  [TOP-UP] {slug}: shortfall {need_b}; running DfaRef top-up...", flush=True)
            for p1m, grp, lbl, lprof in (
                (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_topup", "deep"),
                (21, SOURCE_DFA_BOTS, "DfaRef_vs_GM_topup", "deep"),
                (26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_early_topup", "early"),
            ):
                have_b = {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER}
                need_b = {BUCKET_A: max(0, int(math.ceil(n_a_target * 1.15)) - have_b[BUCKET_A]),
                          BUCKET_B: max(0, int(math.ceil(n_b_target * 1.15)) - have_b[BUCKET_B])}
                if all(v == 0 for v in need_b.values()):
                    break
                _harvest_dfa_ref_matchup(
                    data_dir=args.data_dir, map_slug=slug, map_path=mp, p1_mode=p1m,
                    source_group=grp, source_label=lbl, lock_profile=lprof,
                    records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                    local_caps=need_b, n_envs=int(args.n_envs), max_steps=int(args.max_steps * 1.5),
                    frame_skip=args.frame_skip, max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                    max_per_ep_bucket=max_per_ep + 1, relaxed_round_caps=True,
                )
                seed_cursor += 37

        sel_map = select_map_pairs(map_cands, pairs_per_map, source_weights, rng)
        raw_pool_by_map[slug] = {
            "raw_base_pairs": len(map_cands),
            "raw_buckets": {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER},
            "selected_base_pairs": len(sel_map),
        }
        all_long4_selected.extend(sel_map)

    # 2. Write Long-4 Archive
    out_long4 = Path(args.out_long4)
    write_multimap_mirrored_archive(
        out_long4,
        split_name="multimap_long4_r20_28_brf_gz_train",
        pair_records=all_long4_selected,
        sim_hash=offside_sim_hash,
        per_map_sim_hashes={k: per_map_sim_hashes[k] for k in LONG4_MAPS},
        obs_dim=int(V5_OBS_DIM),
        map_paths=long4_map_paths,
        rng=rng,
    )

    # 3. Extract Balanced Offside Slice & Write Merged 5-Map Archive
    offside_pairs = extract_balanced_offside_pairs(
        Path(args.offside_archive),
        expected_sim_hash=offside_sim_hash,
        target_pairs=offside_pairs_target,
        rng=rng,
    )
    out_merged5 = Path(args.out_merged5)
    write_multimap_mirrored_archive(
        out_merged5,
        split_name="multimap_5map_r18_28_brf_gz_train",
        pair_records=list(all_long4_selected) + list(offside_pairs),
        sim_hash=offside_sim_hash,
        per_map_sim_hashes=per_map_sim_hashes,
        obs_dim=int(V5_OBS_DIM),
        map_paths=merged5_map_paths,
        rng=rng,
    )

    # 4. Reload & Strictly Audit Both Archives + 32-Slot match_map=True Verification
    long4_audit = audit_multimap_archive(
        out_long4,
        expected_sim_hash=offside_sim_hash,
        expected_slugs=LONG4_MAPS,
        min_round=20,
        max_round=28,
        require_lives_ge_50=True,
    )
    merged5_audit = audit_multimap_archive(
        out_merged5,
        expected_sim_hash=offside_sim_hash,
        expected_slugs=MERGED5_MAPS,
        min_round=18,
        max_round=28,
        require_lives_ge_50=True,
    )

    expected_5map_counts = {slug: pairs_per_map * 2 for slug in LONG4_MAPS}
    expected_5map_counts["offside"] = offside_pairs_target * 2
    match_map_verif = verify_live_multimap_match_map(
        args.data_dir,
        merged5_audit["_snaps"],
        expected_5map_counts,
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
        "source_weights": {k: round(v, 4) for k, v in source_weights.items()},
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

    print("\n================ MULTI-MAP BRF/GZ HARVEST SUMMARY ================", flush=True)
    print(f"  sim_hash      : {offside_sim_hash}", flush=True)
    print(f"  zero_leakage  : PASS (OOD25 overlap = 0)", flush=True)
    print(
        f"  long4 archive : {long4_audit['path']} ({long4_audit['size_mb']:.3f} MB) | "
        f"snaps={long4_audit['num_records']} ({long4_audit['base_pairs']} pairs) | "
        f"max_seat_skew={long4_audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    print(
        f"  5-map archive : {merged5_audit['path']} ({merged5_audit['size_mb']:.3f} MB) | "
        f"snaps={merged5_audit['num_records']} ({merged5_audit['base_pairs']} pairs) | "
        f"max_seat_skew={merged5_audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    for slug in MERGED5_MAPS:
        ms = merged5_audit["per_map"][slug]
        mp = ms["mean_per_player"]
        print(
            f"    - {slug:10s}: {ms['num_snapshots']:4d} snaps ({ms['num_twin_pairs']:3d} pairs) | "
            f"3-0+={mp['farms_30_plus']:.2f} BRF={mp['brf_4x']:.2f}(4-2:{mp['brf_42']:.2f}) "
            f"Ace={mp['ace_any']:.2f}(ODS:{mp['ace_ods']:.2f},GZ:{mp['gz']:.2f}) "
            f"anyBRF={ms['pct_any_side_brf_4x']:.1f}% anyAce={ms['pct_any_side_ace_any']:.1f}% "
            f"anyGZ={ms['pct_any_side_gz']:.1f}% anyMOAB={ms['pct_any_side_moab_ge_0_15']:.1f}% "
            f"skew={ms['max_abs_seat_skew']:.6f}",
            flush=True,
        )
    print(
        f"  32-slot check : PASS | matched_maps={match_map_verif['matched_maps_count']} | "
        f"zero_maps={match_map_verif['unmatched_maps_zero_count']} | "
        f"dropped={match_map_verif['dropped_unmatched_snapshots']}",
        flush=True,
    )
    print(f"  summary json  : {out_summary} ({time.perf_counter() - t0:.1f}s)", flush=True)
    print("==================================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="multimap_brf_gz_smoke_"))
        try:
            args.pairs_per_map = 8
            args.offside_pairs = 8
            args.n_envs = 16
            args.neural_n_envs = 32
            args.max_steps = 3000
            args.neural_max_steps = 2000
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
