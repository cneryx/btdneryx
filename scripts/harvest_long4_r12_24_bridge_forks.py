"""
Megaswarm Track F — R12–R24 Long-4 Bridge Fork Archive Harvester (STRICTLY CPU-ONLY)
(`scripts/harvest_long4_r12_24_bridge_forks.py`).

Council Step 4 recommendation:
  "Seed the Bank/BIA valley with R12 to R24 snapshots from `redteam_long4_endurance_s18`."

Harvests a mirror-balanced, strictly zero-leakage R12–R24 bridge fork archive across the 4
Long-4 `TRAIN_R14` maps (`vortex`, `mondrian`, `race_track`, `marsh`) using CPU-only neural
rollouts (`sim2real=True`, `max_ticks=42000`, `frame_skip=6`, pure `mode=0`) of mirrored games:
  - `redteam_long4_endurance_s18` (`checkpoints_phase2_v6/redteam_long4_endurance/best.pt`) vs `s19`
  - `redteam_long4_endurance_s19` (`checkpoints_phase2_v7/redteam_long4_endurance/best.pt`) vs `s19`
  (both P0/P1 seat directions in live play + exact consecutive `[base, swapped_twin]` mirroring
   in the archive -> mathematically 0.0 seat skew globally and per map).

3 balanced round buckets across `round in [12, 24]`:
  - Bucket 1 (`r12_17`, 30% = 600 snaps / 150 per map):
      Pre-MOAB scaling states where `max(p0_farms, p1_farms) >= 2` and `lives >= 80` (both seats).
  - Bucket 2 (`r18_20`, 35% = 700 snaps / 176 or 174 per map):
      R18–R20 MOAB farm-retention states where at least one seat holds `>= 1` upgraded
      (`2-0`/`2-2`/`3-0`/`Bank`/`BIA`/`4-0`) Farm and `lives >= 50` (both seats).
  - Bucket 3 (`r21_24`, 35% = 700 snaps / 174 or 176 per map):
      Post-MOAB re-farm & Bank/BIA/Republic/BRF transition states where at least one seat holds
      `>= 2` Farms (`>= 1` upgraded) and `lives >= 50` (both seats), strongly prioritizing
      `2-3` Bank, `2-4` BIA, `2-2` Valuable Bananas, `3-0` Republic, and `4-0` BRF boards.

Output:
  - `data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch`
    (2,000 snapshots = 250 twin pairs x 2 seats x 4 Long-4 maps)

Usage (Windows PowerShell 5.1, strictly CPU-only):
  $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="4"
  .\\.venv\\Scripts\\python.exe scripts/harvest_long4_r12_24_bridge_forks.py
  .\\.venv\\Scripts\\python.exe scripts/harvest_long4_r12_24_bridge_forks.py --smoke
"""

from __future__ import annotations

import os

# Strictly CPU-only guard BEFORE importing torch or btdb_env.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import argparse
import datetime as _dt
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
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
from scripts.build_fork_archive import load_fork_archive
from scripts.harvest_multimap_long4_brf_gz_forks import (
    BURNIN_CONFIRM_STEPS,
    EXPECTED_OFFSIDE_SIM_HASH,
    LONG4_MAPS,
    MIN_LIVES_AFTER_BURNIN,
    TwinPairRecord,
    _make_z_gpu,
    _sha256_file,
    _utc_now,
    write_multimap_mirrored_archive,
)
from scripts.harvest_r18_28_brf_gz_archive import (
    DFA_TOWER_KINDS,
    MOAB_BLOON_KINDS,
    MOAB_HP_NORM_DIV,
    _decode_bf16_u16_to_f32,
    canonical_state_bytes,
    swap_snapshot_bytes,
    unpack_env_snapshot_blob,
)

# =============================================================================
# Constants & Bucket Configuration
# =============================================================================

DATA_DIR_DEFAULT = "data"
OUT_ARCHIVE_DEFAULT = "data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch"

CKPT_REDTEAM_S18_DEFAULT = "checkpoints_phase2_v6/redteam_long4_endurance/best.pt"
CKPT_REDTEAM_S19_DEFAULT = "checkpoints_phase2_v7/redteam_long4_endurance/best.pt"
CKPT_MAIN_S19_DEFAULT = "checkpoints_phase2_v7/main_s19_search_v7.pt"

BUCKET_R12_17 = "r12_17"
BUCKET_R18_20 = "r18_20"
BUCKET_R21_24 = "r21_24"
BUCKETS_ORDER: Tuple[str, ...] = (
    BUCKET_R12_17,
    BUCKET_R18_20,
    BUCKET_R21_24,
)
BUCKET_FRACS: Dict[str, float] = {
    BUCKET_R12_17: 0.30,
    BUCKET_R18_20: 0.35,
    BUCKET_R21_24: 0.35,
}
BUCKET_ROUNDS: Dict[str, Tuple[int, ...]] = {
    BUCKET_R12_17: (12, 13, 14, 15, 16, 17),
    BUCKET_R18_20: (18, 19, 20),
    BUCKET_R21_24: (21, 22, 23, 24),
}

SOURCE_RT18_VS_S19 = "redteam_s18_vs_s19"
SOURCE_RT19_VS_S19 = "redteam_s19_vs_s19"
SOURCE_WEIGHTS: Dict[str, float] = {
    SOURCE_RT18_VS_S19: 0.60,
    SOURCE_RT19_VS_S19: 0.40,
}

MIN_ROUND_BRIDGE = 12
MAX_ROUND_BRIDGE = 24
MIN_LIVES_B1 = 80.0
MIN_LIVES_B23 = 50.0
MIN_CAPTURE_COOLDOWN_STEPS = 12
DEFAULT_COOLDOWN_STEPS = 16
FRAME_SKIP_DEFAULT = 6
MAX_TICKS_DEFAULT = 42000


def compute_map_bucket_targets(pairs_per_map: int, map_idx: int) -> Dict[str, int]:
    """
    Exact 30% / 35% / 35% per-map bucket pair targets.
    For `pairs_per_map=250`, alternating map_idx yields (75, 88, 87) and (75, 87, 88),
    which sums across the 4 Long-4 maps to exact 600 / 700 / 700 snapshots (30% / 35% / 35%).
    """
    n_b1 = int(round(pairs_per_map * BUCKET_FRACS[BUCKET_R12_17]))
    rem = pairs_per_map - n_b1
    if map_idx % 2 == 0:
        n_b2 = (rem + 1) // 2
        n_b3 = rem - n_b2
    else:
        n_b2 = rem // 2
        n_b3 = rem - n_b2
    return {
        BUCKET_R12_17: n_b1,
        BUCKET_R18_20: n_b2,
        BUCKET_R21_24: n_b3,
    }


# =============================================================================
# Bridge Metrics & Snapshot Filter (R12–R24 Bank/BIA Valley)
# =============================================================================


def inspect_bridge_player_metrics(p: Mapping[str, Any]) -> Dict[str, float]:
    """
    Extracts detailed R12–R24 economy, farm tier (all / early / 2-0 / 2-2 / 3-0 / Bank / BIA / 4-0),
    dart/SMFC, ace/ODS/GZ, and MOAB pressure metrics for a single player dict.

    Note: `farms_early + farms_20 + farms_30 + farms_bank + farms_bia + farms_40 == farms_all`
    (mutually exclusive partition of BananaFarm towers).
    """
    cash = float(p.get("cash", 0.0))
    lives = float(p.get("lives", 0.0))
    inv = 0.0
    n_towers = 0
    non_dfa = 0

    farms_all = 0
    farms_early = 0
    farms_20 = 0
    farms_22 = 0
    farms_30 = 0
    farms_bank = 0
    farms_bia = 0
    farms_40 = 0
    farms_upgraded = 0

    darts_all = 0
    smfc = 0
    aces_all = 0
    ace_ods = 0
    gz = 0

    for t in p.get("towers", []):
        n_towers += 1
        kind = t.get("kind", "")
        if kind not in DFA_TOWER_KINDS:
            non_dfa += 1
        inv += float(t.get("total_invested", 0.0)) + float(t.get("bank_balance", 0.0))
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))

        if kind == "BananaFarm":
            farms_all += 1
            if p1 >= 2 or p2 >= 2:
                farms_upgraded += 1
            if p1 >= 4:
                farms_40 += 1
            elif p1 == 3:
                farms_30 += 1
            elif p2 >= 4:
                farms_bia += 1
            elif p2 == 3:
                farms_bank += 1
            elif p1 == 2:
                farms_20 += 1
                if p2 == 2:
                    farms_22 += 1
            else:
                farms_early += 1
                if p2 == 2:
                    farms_22 += 1
        elif kind == "DartMonkey":
            darts_all += 1
            if p2 >= 4:
                smfc += 1
        elif kind == "MonkeyAce":
            aces_all += 1
            if p2 == 3:
                ace_ods += 1
            elif p2 >= 4:
                gz += 1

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
        "non_dfa": float(non_dfa),
        "farms_all": float(farms_all),
        "farms_early": float(farms_early),
        "farms_20": float(farms_20),
        "farms_22": float(farms_22),
        "farms_30": float(farms_30),
        "farms_bank": float(farms_bank),
        "farms_bia": float(farms_bia),
        "farms_40": float(farms_40),
        "farms_upgraded": float(farms_upgraded),
        "darts_all": float(darts_all),
        "smfc": float(smfc),
        "aces_all": float(aces_all),
        "ace_ods": float(ace_ods),
        "gz": float(gz),
        "bfb_zomg_count": float(n_bfb_zomg),
        "total_moab_hp_norm": total_moab_hp / MOAB_HP_NORM_DIV,
        "sent_moab_hp_norm": sent_moab_hp / MOAB_HP_NORM_DIV,
    }


def classify_bridge_state(
    state_dict: Mapping[str, Any],
    *,
    max_nw_ratio: float = 4.0,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Classifies a live game state into one of the 3 R12–R24 bridge buckets (`r12_17`, `r18_20`,
    `r21_24`) or `None`.

    Note: The filter is symmetric across P0 and P1 so `[base, swapped_twin]` pairs always satisfy
    the exact same bucket membership with 0.0 seat skew.
    """
    if state_dict.get("winner") is not None:
        return None, {}
    players = state_dict.get("players", [])
    if len(players) != 2:
        return None, {}

    m0 = inspect_bridge_player_metrics(players[0])
    m1 = inspect_bridge_player_metrics(players[1])
    if m0["non_dfa"] > 0 or m1["non_dfa"] > 0:
        return None, {}

    rnd = int(state_dict.get("round", 0))
    if rnd < MIN_ROUND_BRIDGE or rnd > MAX_ROUND_BRIDGE:
        return None, {}

    l0, l1 = m0["lives"], m1["lives"]
    if abs(l0 - l1) > 100.0:
        return None, {}

    nw0, nw1 = m0["net_worth"], m1["net_worth"]
    lo_nw, hi_nw = min(nw0, nw1), max(nw0, nw1)
    if lo_nw <= 0.0 or hi_nw > max_nw_ratio * lo_nw:
        return None, {}

    max_farms = max(m0["farms_all"], m1["farms_all"])
    min_farms = min(m0["farms_all"], m1["farms_all"])
    max_upg = max(m0["farms_upgraded"], m1["farms_upgraded"])
    min_upg = min(m0["farms_upgraded"], m1["farms_upgraded"])
    sum_20 = m0["farms_20"] + m1["farms_20"]
    sum_22 = m0["farms_22"] + m1["farms_22"]
    sum_30 = m0["farms_30"] + m1["farms_30"]
    sum_bank = m0["farms_bank"] + m1["farms_bank"]
    sum_bia = m0["farms_bia"] + m1["farms_bia"]
    sum_40 = m0["farms_40"] + m1["farms_40"]
    max_tot_m = max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])

    info = {
        "round": float(rnd),
        "max_total_moab_hp_norm": float(max_tot_m),
        "max_brf_4x": float(max(m0["farms_40"], m1["farms_40"])),
        "max_gz": float(max(m0["gz"], m1["gz"])),
        "richness": 0.0,
    }

    # Bucket 1: R12–R17 pre-MOAB scaling states (>= 2 farms on at least one seat, lives >= 80 both)
    if 12 <= rnd <= 17:
        if l0 < MIN_LIVES_B1 or l1 < MIN_LIVES_B1:
            return None, info
        if max_farms < 2.0:
            return None, info
        richness = (
            (2.0 if min_farms >= 2.0 else 0.0)
            + 0.6 * min(sum_20, 6.0)
            + 1.6 * min(sum_30, 4.0)
            + 3.0 * min(sum_22, 3.0)
            + 6.0 * min(sum_bank, 3.0)
            + 0.35 * min(m0["farms_all"] + m1["farms_all"], 8.0)
            + 0.25 * min(m0["cash"] + m1["cash"], 8000.0) / 1000.0
        )
        info["richness"] = float(richness)
        return BUCKET_R12_17, info

    # Bucket 2: R18–R20 MOAB farm-retention states (>= 1 upgraded farm, lives >= 50 both)
    if 18 <= rnd <= 20:
        if l0 < MIN_LIVES_B23 or l1 < MIN_LIVES_B23:
            return None, info
        if max_upg < 1.0:
            return None, info
        richness = (
            (2.5 if min_upg >= 1.0 else 0.0)
            + 0.9 * min(sum_20, 4.0)
            + 1.8 * min(sum_30, 4.0)
            + 3.5 * min(sum_22, 3.0)
            + 8.0 * min(sum_bank, 3.0)
            + 12.0 * min(sum_bia, 2.0)
            + 4.0 * min(sum_40, 2.0)
            + 1.5 * min(max_tot_m, 1.0)
        )
        info["richness"] = float(richness)
        return BUCKET_R18_20, info

    # Bucket 3: R21–R24 post-MOAB re-farm & Bank/BIA/Republic/BRF transition states
    # (>= 2 farms and >= 1 upgraded farm on at least one seat, lives >= 50 both)
    if l0 < MIN_LIVES_B23 or l1 < MIN_LIVES_B23:
        return None, info
    if max_farms < 2.0 or max_upg < 1.0:
        return None, info
    richness = (
        (2.0 if min_farms >= 2.0 else (0.8 if min_farms >= 1.0 else 0.0))
        + 1.0 * min(sum_20, 5.0)
        + 2.2 * min(sum_30, 5.0)
        + 4.5 * min(sum_22, 3.0)
        + 10.0 * min(sum_bank, 4.0)
        + 14.0 * min(sum_bia, 3.0)
        + 5.0 * min(sum_40, 3.0)
        + 0.4 * float(rnd - 21)
        + 0.2 * min(max(m0["cash"], m1["cash"]), 12000.0) / 1000.0
    )
    info["richness"] = float(richness)
    return BUCKET_R21_24, info


def _obs_prefilter_bridge(o32_row: np.ndarray, rnd: int) -> bool:
    """Fast O(1) float32 obs prefilter BEFORE `snapshot_env()` + JSON parse."""
    if rnd < MIN_ROUND_BRIDGE or rnd > MAX_ROUND_BRIDGE:
        return False
    min_l_norm = 0.515 if rnd <= 17 else 0.315  # 80/150=0.533, 50/150=0.333 with bf16 slack
    if float(o32_row[9]) < min_l_norm or float(o32_row[18]) < min_l_norm:
        return False

    tw = o32_row[220:796].reshape(48, 12)
    f0 = int(np.sum((tw[:24, 0] > 0.5) & (tw[:24, 2] > 0.5)))
    f1 = int(np.sum((tw[24:, 0] > 0.5) & (tw[24:, 2] > 0.5)))
    max_f = max(f0, f1)
    if rnd <= 17:
        return max_f >= 2
    if rnd <= 20:
        return max_f >= 1
    return max_f >= 2


def _make_bridge_round_caps(local_caps: Mapping[str, int], relaxed: bool = False) -> Dict[int, int]:
    """Soft per-round caps so captures cover R12–R17, R18–R20, and R21–R24 evenly."""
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
            per_r = max(1, int(math.ceil((bcap / float(len(rlist))) * 1.25)))
        for r in rlist:
            caps[r] = per_r
    return caps


@dataclass
class BridgePendingCapture:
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


def _commit_pending_bridge(
    pending: BridgePendingCapture,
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


def _try_stage_bridge(
    env: Any,
    env_idx: int,
    step: int,
    ep_seq_val: int,
    ep_id: str,
    source_group: str,
    source_label: str,
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    local_round_counts: Counter,
    round_caps: Mapping[int, int],
    ep_bucket_counts: Counter,
    max_per_ep_bucket: int,
    stats: Dict[str, int],
) -> Optional[BridgePendingCapture]:
    snap_r = int(env.snapshot_env_round(env_idx))
    if snap_r < MIN_ROUND_BRIDGE or snap_r > MAX_ROUND_BRIDGE:
        return None
    b_hint = BUCKET_R12_17 if snap_r <= 17 else (BUCKET_R18_20 if snap_r <= 20 else BUCKET_R21_24)
    if local_counts[b_hint] >= local_caps[b_hint]:
        return None
    if local_round_counts[snap_r] >= int(round_caps.get(snap_r, 10**9)):
        return None
    if ep_bucket_counts[b_hint] >= max_per_ep_bucket:
        return None

    snap = env.snapshot_env(env_idx)
    base_blob = bytes(snap.to_bytes())
    _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(base_blob)
    state_dict = json.loads(state_bytes)

    bname, info = classify_bridge_state(state_dict)
    if bname is None:
        stats["filter_skips"] += 1
        return None
    if local_counts[bname] >= local_caps[bname]:
        return None
    if ep_bucket_counts[bname] >= max_per_ep_bucket:
        return None

    return BridgePendingCapture(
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


# =============================================================================
# CPU-Only Neural vs Neural Matchup Harvester (`sim2real=True`, `max_ticks=42000`)
# =============================================================================


def _harvest_bridge_neural_matchup(
    *,
    model_p0: Any,
    ckpt_p0: Mapping[str, Any],
    model_p1: Any,
    ckpt_p1: Mapping[str, Any],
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
    cooldown_steps: int = DEFAULT_COOLDOWN_STEPS,
    max_per_ep_bucket: int = 2,
    relaxed_round_caps: bool = False,
) -> Dict[str, int]:
    """
    Runs a strictly CPU-only `mode=0` neural-vs-neural matchup with `sim2real=True`,
    `disable_reserve=True`, `wait1_only=True`, `frame_skip=6`, `max_ticks=42000`, capturing
    burn-in-confirmed R12–R24 snapshots with strict per-episode cooldown (`>= 12` macro steps).
    """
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

    if cooldown_steps < MIN_CAPTURE_COOLDOWN_STEPS:
        raise ValueError(f"cooldown_steps={cooldown_steps} must be >= {MIN_CAPTURE_COOLDOWN_STEPS}")

    device = torch.device("cpu")
    amp_dtype = torch.float32
    place_mode = "oracle_ptr"

    env = btdb_env.VecOffsideEnv(
        data_dir,
        int(n_envs),
        int(frame_skip),
        int(max_ticks),
        0,
        0.0,
        False,
        [map_path],
        0,
        True,
        False,
        int(seed),
    )
    if bool(ckpt_p0.get("disable_reserve", True)) and bool(ckpt_p1.get("disable_reserve", True)):
        env.set_disable_reserve(True)
    if bool(ckpt_p0.get("wait1_only", True)) and bool(ckpt_p1.get("wait1_only", True)):
        env.set_wait1_only(True)

    bit64 = _make_bit_masks_64(device)
    bit24 = _make_bit_masks_24(device)
    bit16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_f32 = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
        ok0 = model_p0.encode_oracle_static_keys(cf_f32)
        ok1 = model_p1.encode_oracle_static_keys(cf_f32)
        cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cf_f32).to(device=device, dtype=amp_dtype).contiguous()
        del cf_f32
        z0_gpu = _make_z_gpu(model_p0, ckpt_p0, int(n_envs), device, amp_dtype)
        z1_gpu = _make_z_gpu(model_p1, ckpt_p1, int(n_envs), device, amp_dtype)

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
    ep_last_cap_step = np.full((n_envs,), -1000, dtype=np.int32)
    pending_slots: List[Optional[BridgePendingCapture]] = [None] * n_envs
    env_phase = rng.integers(0, 5, size=n_envs)

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    local_round_counts: Counter = Counter()
    round_caps = _make_bridge_round_caps(local_caps, relaxed=relaxed_round_caps)
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    batch_resets = 0
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[b] >= local_caps[b] for b in BUCKETS_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            o0_a = apply_sim2real_obs_mask(
                torch.from_numpy(obs0).view(torch.bfloat16).to(device=device, dtype=amp_dtype),
                s2r_mask,
            )
            o1_a = apply_sim2real_obs_mask(
                torch.from_numpy(obs1).view(torch.bfloat16).to(device=device, dtype=amp_dtype),
                s2r_mask,
            )

            tm0_g = torch.from_numpy(tm0)
            tm1_g = torch.from_numpy(tm1)
            pm0_g = torch.from_numpy(pm0.view(np.int32))
            pm1_g = torch.from_numpy(pm1.view(np.int32))
            pb0_g = torch.from_numpy(cand0.view(np.int64))
            pb1_g = torch.from_numpy(cand1.view(np.int64))
            mi_g = torch.from_numpy(mids)
            aw0_g = torch.from_numpy(aw0 > 0)
            aw1_g = torch.from_numpy(aw1 > 0)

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
                d_t = torch.from_numpy(d_mask)
                h0[:, d_t, :] = 0.0
                h1[:, d_t, :] = 0.0
                for i in d_idx:
                    ep_seq[i] += 1
                    ep_bucket_counts[i].clear()
                    ep_last_cap_step[i] = -1000

            # Confirm staged pending captures after burn-in survival check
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
                res = _commit_pending_bridge(
                    pend, map_slug, records, seen_inner, seen_rt_sha,
                    local_counts, local_caps, local_round_counts, round_caps, stats,
                )
                pending_slots[i] = None
                if res is not None:
                    cap_b, _cap_r = res
                    ep_bucket_counts[i][cap_b] += 1
                    ep_last_cap_step[i] = pend.step_captured

            cur_max = int(rnd.max())
            if cur_max > max_r_seen:
                max_r_seen = cur_max

            # Fast reset once >= 87.5% of envs have passed R24 and no pending captures remain
            if (
                step > 0
                and (step % 25 == 0)
                and float(np.mean(rnd >= (MAX_ROUND_BRIDGE + 1))) >= 0.875
                and all(p is None for p in pending_slots)
            ):
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0, place_mode=place_mode, cand_bits_p0=cand0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
                )
                h0.zero_()
                h1.zero_()
                ep_seq += 1
                for i in range(n_envs):
                    ep_bucket_counts[i].clear()
                ep_last_cap_step[:] = -1000
                batch_resets += 1
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= MIN_ROUND_BRIDGE) & (rnd <= MAX_ROUND_BRIDGE))
            if cand_idx.size == 0:
                continue

            o32 = _decode_bf16_u16_to_f32(obs0)
            for idx_np in cand_idx:
                i = int(idx_np)
                if pending_slots[i] is not None:
                    continue
                if (step - int(ep_last_cap_step[i])) < int(cooldown_steps):
                    continue
                r = int(rnd[i])
                b_hint = BUCKET_R12_17 if r <= 17 else (BUCKET_R18_20 if r <= 20 else BUCKET_R21_24)
                if local_counts[b_hint] >= local_caps[b_hint]:
                    continue
                if local_round_counts[r] >= int(round_caps.get(r, 10**9)):
                    continue
                if ep_bucket_counts[i][b_hint] >= max_per_ep_bucket:
                    continue
                # Light phase thinning for R12–R17/R18–R20; check every eligible step for R21–R24
                if r <= 20 and ((step + int(env_phase[i])) % 4 != 0):
                    continue
                if not _obs_prefilter_bridge(o32[i], r):
                    continue

                ep_id = f"{map_slug}:{source_label}:e{i}:ep{int(ep_seq[i])}"
                pend = _try_stage_bridge(
                    env, i, step, int(ep_seq[i]), ep_id, source_group, source_label,
                    local_counts, local_caps, local_round_counts, round_caps,
                    ep_bucket_counts[i], max_per_ep_bucket, stats,
                )
                if pend is not None:
                    pending_slots[i] = pend

    el = time.perf_counter() - t0
    print(
        f"  [BRIDGE] {map_slug:10s} | {source_label:24s} (cpu) | {el:5.1f}s | resets={batch_resets:2d} max_R={max_r_seen:2d} | "
        f"B1(12-17)={local_counts[BUCKET_R12_17]:3d}/{local_caps[BUCKET_R12_17]:3d} "
        f"B2(18-20)={local_counts[BUCKET_R18_20]:3d}/{local_caps[BUCKET_R18_20]:3d} "
        f"B3(21-24)={local_counts[BUCKET_R21_24]:3d}/{local_caps[BUCKET_R21_24]:3d} | "
        f"filt={stats['filter_skips']} burn_drop={stats['burnin_death_drops'] + stats['burnin_low_lives_drops']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Stratified Selection Across Buckets & Source Matchups
# =============================================================================


def select_map_bridge_pairs(
    candidates: List[TwinPairRecord],
    bucket_targets: Mapping[str, int],
    rng: np.random.Generator,
) -> List[TwinPairRecord]:
    """
    Selects exact per-bucket pair counts (`r12_17`, `r18_20`, `r21_24`) for one map, balancing
    source matchups (`redteam_s18_vs_s19` / `redteam_s19_vs_s19`) and prioritizing Bank/BIA/2-2/
    3-0/BRF richness while maintaining episode diversity.
    """
    pairs_target = sum(int(bucket_targets[b]) for b in BUCKETS_ORDER)
    by_b: Dict[str, List[TwinPairRecord]] = {b: [] for b in BUCKETS_ORDER}
    for r in candidates:
        if r.bucket in by_b:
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
            noise = rng.uniform(0.0, 0.85, size=len(lst))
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
        target_b = int(bucket_targets[b])
        if len(by_b[b]) < target_b:
            raise RuntimeError(
                f"Insufficient candidates in bucket {b}: have {len(by_b[b])} < target {target_b}"
            )
        sel = _pick_k(by_b[b], target_b)
        for r in sel:
            chosen.append(r)
            chosen_ids.add(r.h_base_inner)

    if len(chosen) != pairs_target:
        raise RuntimeError(f"Selected {len(chosen)} != target {pairs_target} (pool={len(candidates)})")
    return chosen


# =============================================================================
# Strict Archive Audit & Live `match_map=True` Verification
# =============================================================================


def audit_bridge_archive(
    path: Path,
    expected_sim_hash: str = EXPECTED_OFFSIDE_SIM_HASH,
    expected_slugs: Sequence[str] = LONG4_MAPS,
    frame_skip: int = FRAME_SKIP_DEFAULT,
    min_cooldown_steps: int = MIN_CAPTURE_COOLDOWN_STEPS,
) -> Dict[str, Any]:
    """
    Reloads a bridge `.btdbarch` archive and enforces:
      - `assert_zero_leakage` (0 OOD25 maps, strictly subset of `expected_slugs`)
      - Exact consecutive `[base, swapped_twin]` pairs & 0.0 seat skew globally and per map
      - Bucket membership invariants (`R12-17`: lives>=80 & >=2 farms; `R18-20`: lives>=50 & >=1 upg farm;
        `R21-24`: lives>=50 & >=2 farms & >=1 upg farm)
      - Per-episode cooldown (`>= min_cooldown_steps * frame_skip` ticks between base captures)
    Returns detailed per-map, per-bucket, and global statistics (cash mean/p50/p90, farm breakdown,
    darts/SMFC, aces/ODS/GZ).
    """
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    metas = hdr["records_meta"]
    assert len(metas) == n, "records_meta length mismatch!"

    snap_slugs = [str(s.map_slug) for s in snaps]
    leak_audit = assert_zero_leakage(snap_slugs, allow_held_out=False)
    allowed_set = set(expected_slugs)

    metric_keys = (
        "cash", "lives", "net_worth", "towers",
        "farms_all", "farms_early", "farms_20", "farms_22", "farms_30",
        "farms_bank", "farms_bia", "farms_40", "farms_upgraded",
        "darts_all", "smfc", "aces_all", "ace_ods", "gz",
        "total_moab_hp_norm",
    )

    per_map_n: Counter = Counter()
    per_map_rounds: Dict[str, Counter] = defaultdict(Counter)
    per_map_buckets: Dict[str, Counter] = defaultdict(Counter)
    per_map_sources: Dict[str, Counter] = defaultdict(Counter)
    per_map_p0: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_p1: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_map_cash: Dict[str, List[float]] = defaultdict(list)

    per_bucket_n: Counter = Counter()
    per_bucket_p0: Dict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in metric_keys})
    per_bucket_cash: Dict[str, List[float]] = defaultdict(list)

    global_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    global_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}
    global_cash: List[float] = []
    global_rounds: Counter = Counter()
    global_buckets: Counter = Counter()
    global_sources: Counter = Counter()
    global_flags: Counter = Counter()

    inner_hashes: Set[str] = set()
    ep_ids: Set[str] = set()
    ep_base_ticks: Dict[str, List[int]] = defaultdict(list)

    for k in range(n // 2):
        mb = metas[2 * k]
        mt = metas[2 * k + 1]
        assert mb["swapped_twin"] is False and mt["swapped_twin"] is True, f"Pair {k} not [base, twin]"
        assert mb["pair_idx"] == mt["pair_idx"] == k, f"pair_idx mismatch at {k}"
        assert mb["map_slug"] == mt["map_slug"], f"map_slug mismatch inside pair {k}"
        assert int(mb["round"]) == int(mt["round"]), f"round mismatch inside pair {k}"
        assert str(mb["bucket"]) == str(mt["bucket"]), f"bucket mismatch inside pair {k}"
        ep_base_ticks[str(mb["source_episode_id"])].append(int(mb["tick"]))

    min_tick_gap = int(min_cooldown_steps) * int(frame_skip)
    min_observed_ep_tick_gap: Optional[int] = None
    for ep_id, ticks in ep_base_ticks.items():
        if len(ticks) > 1:
            ts = sorted(ticks)
            for a, b in zip(ts, ts[1:]):
                gap = b - a
                if min_observed_ep_tick_gap is None or gap < min_observed_ep_tick_gap:
                    min_observed_ep_tick_gap = gap
                assert gap >= min_tick_gap, (
                    f"Episode cooldown violation in {ep_id}: tick gap {gap} < {min_tick_gap} "
                    f"(min {min_cooldown_steps} macro steps x frame_skip {frame_skip})"
                )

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
        assert MIN_ROUND_BRIDGE <= r <= MAX_ROUND_BRIDGE, (
            f"Round {r} outside [{MIN_ROUND_BRIDGE}, {MAX_ROUND_BRIDGE}] at idx {idx}"
        )

        bucket = str(meta["bucket"])
        expected_b = BUCKET_R12_17 if r <= 17 else (BUCKET_R18_20 if r <= 20 else BUCKET_R21_24)
        assert bucket == expected_b, f"Bucket mismatch at idx {idx}: meta={bucket!r} vs round={r} ({expected_b!r})"

        h_in = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        inner_hashes.add(h_in)
        ep_ids.add(str(meta["source_episode_id"]))

        m0 = inspect_bridge_player_metrics(st["players"][0])
        m1 = inspect_bridge_player_metrics(st["players"][1])
        assert m0["non_dfa"] == 0 and m1["non_dfa"] == 0, f"Non-DFA tower at idx {idx}"

        # Enforce exact bucket filter criteria
        if bucket == BUCKET_R12_17:
            assert m0["lives"] >= MIN_LIVES_B1 and m1["lives"] >= MIN_LIVES_B1, (
                f"B1 lives < 80 at idx {idx}: {m0['lives']}, {m1['lives']}"
            )
            assert max(m0["farms_all"], m1["farms_all"]) >= 2.0, f"B1 max_farms < 2 at idx {idx}"
        elif bucket == BUCKET_R18_20:
            assert m0["lives"] >= MIN_LIVES_B23 and m1["lives"] >= MIN_LIVES_B23, (
                f"B2 lives < 50 at idx {idx}: {m0['lives']}, {m1['lives']}"
            )
            assert max(m0["farms_upgraded"], m1["farms_upgraded"]) >= 1.0, (
                f"B2 max_upgraded_farms < 1 at idx {idx}"
            )
        else:
            assert m0["lives"] >= MIN_LIVES_B23 and m1["lives"] >= MIN_LIVES_B23, (
                f"B3 lives < 50 at idx {idx}: {m0['lives']}, {m1['lives']}"
            )
            assert max(m0["farms_all"], m1["farms_all"]) >= 2.0 and max(m0["farms_upgraded"], m1["farms_upgraded"]) >= 1.0, (
                f"B3 farms filter failed at idx {idx}"
            )

        per_map_n[slug] += 1
        per_map_rounds[slug][str(r)] += 1
        per_map_buckets[slug][bucket] += 1
        per_map_sources[slug][str(meta["source_group"])] += 1
        per_map_cash[slug].append(m0["cash"])

        per_bucket_n[bucket] += 1
        per_bucket_cash[bucket].append(m0["cash"])

        global_rounds[str(r)] += 1
        global_buckets[bucket] += 1
        global_sources[str(meta["source_group"])] += 1
        global_cash.append(m0["cash"])

        for k in metric_keys:
            per_map_p0[slug][k] += m0[k]
            per_map_p1[slug][k] += m1[k]
            per_bucket_p0[bucket][k] += m0[k]
            global_p0[k] += m0[k]
            global_p1[k] += m1[k]

        if max(m0["farms_bank"], m1["farms_bank"]) >= 1.0:
            global_flags["any_bank"] += 1
        if max(m0["farms_bia"], m1["farms_bia"]) >= 1.0:
            global_flags["any_bia"] += 1
        if max(m0["farms_22"], m1["farms_22"]) >= 1.0:
            global_flags["any_farm_22"] += 1
        if max(m0["farms_30"], m1["farms_30"]) >= 1.0:
            global_flags["any_farm_30"] += 1
        if max(m0["farms_40"], m1["farms_40"]) >= 1.0:
            global_flags["any_farm_40"] += 1
        if max(m0["smfc"], m1["smfc"]) >= 1.0:
            global_flags["any_smfc"] += 1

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

    cash_arr = np.asarray(global_cash, dtype=np.float64)
    cash_quantiles = {
        "mean": round(float(np.mean(cash_arr)), 2),
        "p50": round(float(np.percentile(cash_arr, 50)), 2),
        "p90": round(float(np.percentile(cash_arr, 90)), 2),
    }

    per_bucket_stats: Dict[str, Any] = {}
    for b in BUCKETS_ORDER:
        cnt = int(per_bucket_n.get(b, 0))
        c_arr = np.asarray(per_bucket_cash[b], dtype=np.float64) if cnt > 0 else np.zeros((1,))
        per_bucket_stats[b] = {
            "num_snapshots": cnt,
            "pct": round(100.0 * cnt / n, 2),
            "cash_mean": round(float(np.mean(c_arr)), 2) if cnt > 0 else 0.0,
            "cash_p50": round(float(np.percentile(c_arr, 50)), 2) if cnt > 0 else 0.0,
            "cash_p90": round(float(np.percentile(c_arr, 90)), 2) if cnt > 0 else 0.0,
            "mean_per_player": {
                k: round(per_bucket_p0[b][k] / cnt, 4) if cnt > 0 else 0.0 for k in metric_keys
            },
        }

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
        mc_arr = np.asarray(per_map_cash[slug], dtype=np.float64)
        per_map_stats[slug] = {
            "num_snapshots": cnt,
            "num_twin_pairs": cnt // 2,
            "max_abs_seat_skew": round(m_skew, 8),
            "cash_mean": round(float(np.mean(mc_arr)), 2),
            "cash_p50": round(float(np.percentile(mc_arr, 50)), 2),
            "cash_p90": round(float(np.percentile(mc_arr, 90)), 2),
            "round_dist": {k: int(v) for k, v in sorted(per_map_rounds[slug].items(), key=lambda kv: int(kv[0]))},
            "buckets": {b: int(per_map_buckets[slug].get(b, 0)) for b in BUCKETS_ORDER},
            "source_groups": dict(sorted(per_map_sources[slug].items())),
            "mean_per_player": m_means,
        }

    return {
        "path": str(path).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "sim_hash": str(hdr["sim_hash"]),
        "num_records": n,
        "base_pairs": n // 2,
        "consecutive_base_twin_pairs_verified": True,
        "zero_leakage_audit": leak_audit,
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "min_observed_ep_tick_gap": min_observed_ep_tick_gap,
        "max_abs_seat_skew": round(max_global_skew, 8),
        "cash_quantiles": cash_quantiles,
        "round_dist": {k: int(v) for k, v in sorted(global_rounds.items(), key=lambda kv: int(kv[0]))},
        "bucket_counts": {b: int(global_buckets.get(b, 0)) for b in BUCKETS_ORDER},
        "bucket_pcts": {b: round(100.0 * int(global_buckets.get(b, 0)) / n, 2) for b in BUCKETS_ORDER},
        "source_groups": dict(sorted(global_sources.items())),
        "pct_any_side": {k: round(100.0 * int(v) / n, 2) for k, v in sorted(global_flags.items())},
        "mean_per_player": global_means,
        "per_bucket": per_bucket_stats,
        "per_map": per_map_stats,
        "_snaps": snaps,
    }


def verify_live_bridge_match_map(
    data_dir: str,
    snaps: Sequence[Any],
    expected_per_map: Mapping[str, int],
) -> Dict[str, Any]:
    """
    Verifies on CPU that `snaps` loads cleanly into `btdb_env.VecOffsideEnv.set_fork_archive(...,
    match_map=True)` across:
      1. Direct 4-map Long-4 env (`vortex`, `mondrian`, `race_track`, `marsh`) + live forked reset & step.
      2. Full 32-slot `TRAIN_POOL_SLOTS` env (exact per-slot counts, 0 dropped, 0 OOD25 leakage).
      3. Live twin-pair restore symmetry check for all 4 Long-4 maps.
    """
    import btdb_env
    from scripts.run_multimap_league import TRAIN_POOL_SLOTS, validate_training_pool

    long4_paths = resolve_map_paths(LONG4_MAPS, maps_dir=str(Path(data_dir) / "maps"))
    assert_zero_leakage(long4_paths, allow_held_out=False)

    # 1. Direct 4-map Long-4 VecOffsideEnv verification + live auto-reset forked rollout
    env4 = btdb_env.VecOffsideEnv(
        data_dir, 8, FRAME_SKIP_DEFAULT, 12, 0, 0.0, False, long4_paths, 0, True, False, 202701
    )
    env4.set_fork_archive(
        list(snaps),
        1.0,
        include_bots=True,
        match_map=True,
        drop_unmatched=True,
    )
    fa_len = env4.fork_archive_len() if callable(env4.fork_archive_len) else env4.fork_archive_len
    fa_mm = env4.fork_match_map() if callable(env4.fork_match_map) else env4.fork_match_map
    assert int(fa_len) == len(snaps), (
        f"fork_archive_len mismatch: {fa_len} != {len(snaps)}"
    )
    assert bool(fa_mm) is True, "fork_match_map should be True"
    long4_counts = [int(x) for x in env4.fork_archive_map_counts()]
    want4 = [int(expected_per_map[slug]) for slug in LONG4_MAPS]
    assert long4_counts == want4, f"Long-4 fork_archive_map_counts mismatch: {long4_counts} != {want4}"

    # Trigger auto-reset with max_ticks=12 & fork_prob=1.0 to verify live forked states in R12-R24
    obs0 = np.empty((8, int(btdb_env.V5_OBS_DIM)), dtype=np.uint16)
    tm0 = np.empty((8, int(btdb_env.V5_NUM_TYPES)), dtype=np.bool_)
    pm0 = np.empty((8, int(btdb_env.V5_NUM_PTR_TYPES)), dtype=np.uint32)
    cand0 = np.empty((8, 3, 2), dtype=np.uint64)
    rew = np.empty((8,), dtype=np.float32)
    done = np.empty((8,), dtype=np.float32)
    rnd = np.empty((8,), dtype=np.int32)
    win = np.empty((8,), dtype=np.int32)
    aw0 = np.ones((8,), dtype=np.uint8)
    dt0 = np.ones((8,), dtype=np.uint8)
    mids = np.empty((8,), dtype=np.int64)
    z_act = np.zeros((8,), dtype=np.int64)

    env4.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids)
    # 2 steps reach tick 12 -> done=1 -> auto-reset forks from archive into R12-R24
    for _ in range(2):
        env4.step_v5_into_bf16(
            z_act, z_act, z_act, z_act, z_act, z_act,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids,
        )
    forked_start_rounds = [int(env4.snapshot_env_round(i)) for i in range(8)]
    forked_start_maps = [str(env4.snapshot_env(i).map_slug) for i in range(8)]
    for r_i, m_i in zip(forked_start_rounds, forked_start_maps):
        assert MIN_ROUND_BRIDGE <= r_i <= MAX_ROUND_BRIDGE, (
            f"Forked auto-reset started outside R12-R24: {forked_start_rounds}"
        )
        assert m_i in set(LONG4_MAPS), f"Forked auto-reset map {m_i!r} not in LONG4_MAPS"
    # Step 2 more times cleanly from the forked states
    for _ in range(2):
        env4.step_v5_into_bf16(
            z_act, z_act, z_act, z_act, z_act, z_act,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids,
        )

    # 2. Full 32-slot TRAIN_POOL_SLOTS match_map=True check
    slot_paths, _, pool_audit = validate_training_pool(maps_dir=str(Path(data_dir) / "maps"))
    assert len(pool_audit["offending_slugs"]) == 0, "Pool has OOD25 leakage!"
    env32 = btdb_env.VecOffsideEnv(
        data_dir, 32, FRAME_SKIP_DEFAULT, MAX_TICKS_DEFAULT, 26, 0.0, False, slot_paths, 0, True, False, 202702
    )
    env32.set_fork_archive(
        list(snaps),
        0.25,
        include_bots=True,
        match_map=True,
        drop_unmatched=True,
    )
    slot_counts = [int(x) for x in env32.fork_archive_map_counts()]
    assert len(slot_counts) == len(TRAIN_POOL_SLOTS) == 32
    matched_slugs = set(expected_per_map.keys())
    for slot_idx, (slug, cnt) in enumerate(zip(TRAIN_POOL_SLOTS, slot_counts)):
        want = int(expected_per_map[slug]) if slug in matched_slugs else 0
        assert cnt == want, f"Slot {slot_idx} ({slug}) got count {cnt} != {want}"

    snap_slug_counts = Counter(str(s.map_slug) for s in snaps)
    unmatched_snaps = sum(v for k, v in snap_slug_counts.items() if k not in set(TRAIN_POOL_SLOTS))
    assert unmatched_snaps == 0, f"Found {unmatched_snaps} unmatched/dropped snapshots!"

    # 3. Live restore symmetry check on 1 twin pair per map
    live_restore: Dict[str, Any] = {}
    by_slug_first: Dict[str, List[Any]] = defaultdict(list)
    for sn in snaps:
        sl = str(sn.map_slug)
        if len(by_slug_first[sl]) < 2:
            by_slug_first[sl].append(sn)
    for slug in LONG4_MAPS:
        pair = by_slug_first[slug]
        assert len(pair) == 2
        e2 = btdb_env.VecOffsideEnv(
            data_dir, 2, FRAME_SKIP_DEFAULT, MAX_TICKS_DEFAULT, 0, 0.0, False,
            [f"{data_dir}/maps/{slug}.toml"], 0, True, False, 54321,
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
        "long4_map_counts": dict(zip(LONG4_MAPS, long4_counts)),
        "forked_start_rounds_sample": forked_start_rounds,
        "pool32_slot_counts": slot_counts,
        "dropped_unmatched_snapshots": int(unmatched_snaps),
        "ood25_leakage_count": 0,
        "live_restore_twin_check": live_restore,
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CPU-only R12–R24 Long-4 Bridge Fork Archive Harvester."
    )
    p.add_argument("--pairs-per-map", type=int, default=250, help="Twin pairs per Long-4 map (default 250 -> 500 snaps/map, 2,000 total)")
    p.add_argument("--seed", type=int, default=202701, help="Master deterministic RNG seed")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--out-archive", default=OUT_ARCHIVE_DEFAULT)
    p.add_argument("--ckpt-redteam-s18", default=CKPT_REDTEAM_S18_DEFAULT)
    p.add_argument("--ckpt-redteam-s19", default=CKPT_REDTEAM_S19_DEFAULT)
    p.add_argument("--ckpt-main-s19", default=CKPT_MAIN_S19_DEFAULT)
    p.add_argument("--n-envs", type=int, default=24, help="Parallel envs per CPU matchup pass (default 24)")
    p.add_argument("--max-steps", type=int, default=5200, help="Max macro steps per matchup pass (default 5200)")
    p.add_argument("--frame-skip", type=int, default=FRAME_SKIP_DEFAULT)
    p.add_argument("--max-ticks", type=int, default=MAX_TICKS_DEFAULT)
    p.add_argument("--cooldown-steps", type=int, default=DEFAULT_COOLDOWN_STEPS, help="Min macro steps between captures in same episode (>= 12)")
    p.add_argument("--cpu-threads", type=int, default=4, help="PyTorch CPU intra-op threads (default 4)")
    p.add_argument("--smoke", action="store_true", help="Fast tiny end-to-end smoke test in a temp directory")
    return p.parse_args(argv)


def _print_audit_report(audit: Mapping[str, Any], verif: Mapping[str, Any], elapsed_s: float) -> None:
    mp_g = audit["mean_per_player"]
    cq = audit["cash_quantiles"]
    print("\n================ LONG-4 R12–R24 BRIDGE HARVEST SUMMARY ================", flush=True)
    print(f"  archive       : {audit['path']} ({audit['size_mb']:.3f} MB)", flush=True)
    print(f"  sha256        : {audit['sha256']}", flush=True)
    print(f"  sim_hash      : {audit['sim_hash']}", flush=True)
    print(
        f"  zero_leakage  : PASS (OOD25 overlap = {len(audit['zero_leakage_audit']['offending_slugs'])})",
        flush=True,
    )
    print(
        f"  total snaps   : {audit['num_records']} ({audit['base_pairs']} twin pairs) | "
        f"unique_eps={audit['unique_source_episodes']} | max_seat_skew={audit['max_abs_seat_skew']:.6f} | "
        f"min_ep_tick_gap={audit['min_observed_ep_tick_gap']}",
        flush=True,
    )
    print(
        f"  buckets       : R12-17={audit['bucket_counts'][BUCKET_R12_17]} ({audit['bucket_pcts'][BUCKET_R12_17]:.2f}%) | "
        f"R18-20={audit['bucket_counts'][BUCKET_R18_20]} ({audit['bucket_pcts'][BUCKET_R18_20]:.2f}%) | "
        f"R21-24={audit['bucket_counts'][BUCKET_R21_24]} ({audit['bucket_pcts'][BUCKET_R21_24]:.2f}%)",
        flush=True,
    )
    print(
        f"  cash (p0=p1)  : mean=${cq['mean']:.0f} | p50=${cq['p50']:.0f} | p90=${cq['p90']:.0f}",
        flush=True,
    )
    print(
        f"  farms/player  : all={mp_g['farms_all']:.3f} | 2-0={mp_g['farms_20']:.3f} (2-2={mp_g['farms_22']:.3f}) | "
        f"3-0={mp_g['farms_30']:.3f} | Bank={mp_g['farms_bank']:.3f} | BIA={mp_g['farms_bia']:.3f} | "
        f"4-0={mp_g['farms_40']:.3f}",
        flush=True,
    )
    print(
        f"  darts/aces    : darts={mp_g['darts_all']:.3f} | SMFC={mp_g['smfc']:.3f} | "
        f"aces={mp_g['aces_all']:.3f} (ODS={mp_g['ace_ods']:.3f}, GZ={mp_g['gz']:.3f})",
        flush=True,
    )
    print(f"  any-side %    : {audit['pct_any_side']}", flush=True)
    print(f"  source groups : {audit['source_groups']}", flush=True)
    print(f"  round dist    : {audit['round_dist']}", flush=True)
    print("  per-bucket:", flush=True)
    for b in BUCKETS_ORDER:
        bs = audit["per_bucket"][b]
        bmp = bs["mean_per_player"]
        print(
            f"    - {b:7s}: {bs['num_snapshots']:4d} ({bs['pct']:5.2f}%) | "
            f"cash mean=${bs['cash_mean']:6.0f} p50=${bs['cash_p50']:6.0f} p90=${bs['cash_p90']:6.0f} | "
            f"farms all={bmp['farms_all']:.2f} 2-0={bmp['farms_20']:.2f} 3-0={bmp['farms_30']:.2f} "
            f"Bank={bmp['farms_bank']:.3f} BIA={bmp['farms_bia']:.3f} 4-0={bmp['farms_40']:.3f} | "
            f"darts={bmp['darts_all']:.2f} SMFC={bmp['smfc']:.3f}",
            flush=True,
        )
    print("  per-map:", flush=True)
    for slug in LONG4_MAPS:
        ms = audit["per_map"][slug]
        mmp = ms["mean_per_player"]
        print(
            f"    - {slug:10s}: {ms['num_snapshots']:4d} snaps | buckets={ms['buckets']} | "
            f"cash=${ms['cash_mean']:6.0f} (p50=${ms['cash_p50']:6.0f}, p90=${ms['cash_p90']:6.0f}) | "
            f"farms all={mmp['farms_all']:.2f} 2-0={mmp['farms_20']:.2f} 3-0={mmp['farms_30']:.2f} "
            f"Bank={mmp['farms_bank']:.3f} BIA={mmp['farms_bia']:.3f} 4-0={mmp['farms_40']:.3f} | "
            f"darts={mmp['darts_all']:.2f} SMFC={mmp['smfc']:.3f} | skew={ms['max_abs_seat_skew']:.6f}",
            flush=True,
        )
    print(
        f"  match_map=True: PASS | long4={verif['long4_map_counts']} | "
        f"dropped={verif['dropped_unmatched_snapshots']} | ood25_leak={verif['ood25_leakage_count']}",
        flush=True,
    )
    print(f"  elapsed       : {elapsed_s:.1f}s (STRICTLY CPU-ONLY)", flush=True)
    print("=======================================================================\n", flush=True)


def run_pipeline(args: argparse.Namespace) -> int:
    import btdb_env
    import torch
    from rl.train_v5 import V5_OBS_DIM, load_v5_model

    t0 = time.perf_counter()

    # Enforce CPU-only execution
    torch.set_num_threads(max(1, int(args.cpu_threads)))
    device = torch.device("cpu")
    amp_dtype = torch.float32

    # 1. Strict Zero-Leakage & Canonical Offside sim_hash Enforcement
    for slug in LONG4_MAPS:
        if slug not in TRAIN_R14_SET:
            raise ValueError(f"Map {slug!r} is not in TRAIN_R14_SET!")
    assert_zero_leakage(LONG4_MAPS, allow_held_out=False)

    offside_sim_hash = str(btdb_env.sim_hash(args.data_dir, [f"{args.data_dir}/maps/offside.toml"]))
    if offside_sim_hash != EXPECTED_OFFSIDE_SIM_HASH:
        raise RuntimeError(
            f"Canonical Offside sim_hash mismatch: got {offside_sim_hash}, expected {EXPECTED_OFFSIDE_SIM_HASH}"
        )

    long4_map_paths = resolve_map_paths(LONG4_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))
    assert_zero_leakage(long4_map_paths, allow_held_out=False)
    per_map_sim_hashes: Dict[str, str] = {
        slug: str(btdb_env.sim_hash(args.data_dir, [mp]))
        for slug, mp in zip(LONG4_MAPS, long4_map_paths)
    }

    # 2. Load the 3 Neural Checkpoints onto CPU
    for ck_p in (args.ckpt_redteam_s18, args.ckpt_redteam_s19, args.ckpt_main_s19):
        if not Path(ck_p).is_file():
            raise FileNotFoundError(f"Required checkpoint not found: {ck_p}")

    model_rt18, ckpt_rt18 = load_v5_model(
        str(args.ckpt_redteam_s18), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
    )
    model_rt19, ckpt_rt19 = load_v5_model(
        str(args.ckpt_redteam_s19), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
    )
    model_s19, ckpt_s19 = load_v5_model(
        str(args.ckpt_main_s19), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
    )
    model_rt18 = model_rt18.to(device=device, dtype=amp_dtype).eval()
    model_rt19 = model_rt19.to(device=device, dtype=amp_dtype).eval()
    model_s19 = model_s19.to(device=device, dtype=amp_dtype).eval()

    pairs_per_map = int(args.pairs_per_map)
    rng = np.random.default_rng(int(args.seed))

    print(
        f"[HARVEST-LONG4-BRIDGE] CPU-ONLY (torch_threads={torch.get_num_threads()}) | "
        f"zero_leakage=PASS (OOD25=0) | sim_hash={offside_sim_hash}\n"
        f"  maps={LONG4_MAPS} | target={pairs_per_map} twin pairs/map ({pairs_per_map * 2} snaps/map, "
        f"{pairs_per_map * 8} total) | cooldown>={args.cooldown_steps} steps | "
        f"frame_skip={args.frame_skip} max_ticks={args.max_ticks} | seed={args.seed}",
        flush=True,
    )

    all_selected: List[TwinPairRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[str, int, int, str]] = set()
    seed_cursor = int(args.seed) * 23 + 17
    over_mult = 1.45 if not args.smoke else 1.50
    max_per_ep = 3 if not args.smoke else 2

    # Mirrored matchup schedule:
    #   - redteam_s18 vs s19 (mirrored P0/P1): drives 60% of B1/B2 and 85% of B3 (R21–R24 Bank/BIA/re-farm!)
    #   - redteam_s19 vs s19 (mirrored P0/P1): drives 40% of B1/B2 and opportunistic B3 (capped at 15% + shorter max_steps)
    matchups = (
        (
            model_rt18, ckpt_rt18, model_s19, ckpt_s19, SOURCE_RT18_VS_S19, "rt18_p0_vs_s19_p1",
            {BUCKET_R12_17: 0.32, BUCKET_R18_20: 0.32, BUCKET_R21_24: 0.48}, 1.0,
        ),
        (
            model_s19, ckpt_s19, model_rt18, ckpt_rt18, SOURCE_RT18_VS_S19, "s19_p0_vs_rt18_p1",
            {BUCKET_R12_17: 0.32, BUCKET_R18_20: 0.32, BUCKET_R21_24: 0.48}, 1.0,
        ),
        (
            model_rt19, ckpt_rt19, model_s19, ckpt_s19, SOURCE_RT19_VS_S19, "rt19_p0_vs_s19_p1",
            {BUCKET_R12_17: 0.22, BUCKET_R18_20: 0.22, BUCKET_R21_24: 0.08}, 0.65,
        ),
        (
            model_s19, ckpt_s19, model_rt19, ckpt_rt19, SOURCE_RT19_VS_S19, "s19_p0_vs_rt19_p1",
            {BUCKET_R12_17: 0.22, BUCKET_R18_20: 0.22, BUCKET_R21_24: 0.08}, 0.65,
        ),
    )

    for map_idx, (slug, mp) in enumerate(zip(LONG4_MAPS, long4_map_paths)):
        b_targets = compute_map_bucket_targets(pairs_per_map, map_idx)
        harvest_totals = {
            b: max(2 if args.smoke else 20, int(math.ceil(b_targets[b] * over_mult)))
            for b in BUCKETS_ORDER
        }

        def _scale_caps(b_fracs: Mapping[str, float]) -> Dict[str, int]:
            return {
                b: (0 if b_fracs[b] <= 0.0 else max(1, int(math.ceil(harvest_totals[b] * b_fracs[b]))))
                for b in BUCKETS_ORDER
            }

        print(
            f"\n--- [{map_idx + 1}/4] Harvesting R12–R24 bridge on {slug} ({mp}) | "
            f"target_pairs={b_targets} ---",
            flush=True,
        )
        map_cands: List[TwinPairRecord] = []

        for m0, ck0, m1, ck1, grp, lbl, b_fracs, step_mult in matchups:
            _harvest_bridge_neural_matchup(
                model_p0=m0, ckpt_p0=ck0, model_p1=m1, ckpt_p1=ck1,
                data_dir=args.data_dir, map_slug=slug, map_path=mp,
                source_group=grp, source_label=lbl,
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(b_fracs),
                n_envs=int(args.n_envs), max_steps=max(1200, int(args.max_steps * step_mult)),
                frame_skip=int(args.frame_skip), max_ticks=int(args.max_ticks),
                seed=seed_cursor, rng=rng,
                cooldown_steps=int(args.cooldown_steps),
                max_per_ep_bucket=max_per_ep,
                relaxed_round_caps=False,
            )
            seed_cursor += 43

        # Automatic top-up if any bucket fell short of 1.10x target (prioritizing redteam_s18 mirrored)
        topup_schedule = (
            (model_rt18, ckpt_rt18, model_s19, ckpt_s19, SOURCE_RT18_VS_S19, "rt18_p0_vs_s19_top1"),
            (model_s19, ckpt_s19, model_rt18, ckpt_rt18, SOURCE_RT18_VS_S19, "s19_p0_vs_rt18_top2"),
            (model_rt19, ckpt_rt19, model_s19, ckpt_s19, SOURCE_RT19_VS_S19, "rt19_p0_vs_s19_top3"),
            (model_s19, ckpt_s19, model_rt19, ckpt_rt19, SOURCE_RT19_VS_S19, "s19_p0_vs_rt19_top4"),
            (model_rt18, ckpt_rt18, model_s19, ckpt_s19, SOURCE_RT18_VS_S19, "rt18_p0_vs_s19_top5"),
            (model_s19, ckpt_s19, model_rt18, ckpt_rt18, SOURCE_RT18_VS_S19, "s19_p0_vs_rt18_top6"),
        )
        for top_i, (m0, ck0, m1, ck1, grp, lbl) in enumerate(topup_schedule):
            have_b = {b: sum(1 for r in map_cands if r.bucket == b) for b in BUCKETS_ORDER}
            want_b = {b: int(math.ceil(b_targets[b] * 1.10)) for b in BUCKETS_ORDER}
            need_b = {b: max(0, want_b[b] - have_b[b]) for b in BUCKETS_ORDER}
            if all(have_b[b] >= b_targets[b] for b in BUCKETS_ORDER) and all(v == 0 for v in need_b.values()):
                break
            if all(have_b[b] >= b_targets[b] for b in BUCKETS_ORDER) and top_i >= 2:
                break
            print(
                f"  [TOP-UP {top_i + 1}] {slug}: shortfall {need_b} (have={have_b}, target={b_targets}); running {lbl}...",
                flush=True,
            )
            _harvest_bridge_neural_matchup(
                model_p0=m0, ckpt_p0=ck0, model_p1=m1, ckpt_p1=ck1,
                data_dir=args.data_dir, map_slug=slug, map_path=mp,
                source_group=grp, source_label=lbl,
                records=map_cands, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=need_b,
                n_envs=int(args.n_envs), max_steps=int(args.max_steps * 1.5),
                frame_skip=int(args.frame_skip), max_ticks=int(args.max_ticks),
                seed=seed_cursor, rng=rng,
                cooldown_steps=int(args.cooldown_steps),
                max_per_ep_bucket=max_per_ep + 1,
                relaxed_round_caps=True,
            )
            seed_cursor += 43

        sel_map = select_map_bridge_pairs(map_cands, b_targets, rng)
        all_selected.extend(sel_map)

    # 3. Write Mirror-Balanced Long-4 Bridge Archive
    out_path = Path(args.out_archive)
    write_multimap_mirrored_archive(
        out_path,
        split_name="multimap_long4_r12_24_bridge_train",
        pair_records=all_selected,
        sim_hash=offside_sim_hash,
        per_map_sim_hashes=per_map_sim_hashes,
        obs_dim=int(V5_OBS_DIM),
        map_paths=long4_map_paths,
        rng=rng,
    )

    # 4. Reload, Strictly Audit, and Verify `match_map=True` on CPU
    audit = audit_bridge_archive(
        out_path,
        expected_sim_hash=offside_sim_hash,
        expected_slugs=LONG4_MAPS,
        frame_skip=int(args.frame_skip),
        min_cooldown_steps=MIN_CAPTURE_COOLDOWN_STEPS,
    )
    expected_counts = {slug: pairs_per_map * 2 for slug in LONG4_MAPS}
    verif = verify_live_bridge_match_map(
        args.data_dir,
        audit["_snaps"],
        expected_counts,
    )
    _print_audit_report(audit, verif, time.perf_counter() - t0)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="long4_r12_24_bridge_smoke_"))
        try:
            args.pairs_per_map = 10
            args.n_envs = 8
            args.max_steps = 2400
            args.out_archive = str(tmp_dir / "smoke_long4_bridge.btdbarch")
            rc = run_pipeline(args)
            print(f"[SMOKE-PASS] Cleaning up temp dir: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
