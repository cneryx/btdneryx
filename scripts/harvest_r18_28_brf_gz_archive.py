"""
Offside-Farm Stage 3.0C — Clean `R18-R28` BRF + Stacked-ZOMG Fork Archive Harvester
(`scripts/harvest_r18_28_brf_gz_archive.py`).

Harvests TWO completely disjoint, episode-split, exact mirror-balanced (`[base, swapped_twin]`
consecutive pairs), `sim_hash`-matched Offside (`data/maps/offside.toml`) `BTDBARCHv1` archives:
  - Train: `data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch`
      (default `--train-snaps 3000` = 1,500 base + 1,500 swapped twins)
  - Eval:  `data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch`
      (default `--eval-snaps 600` = 300 base + 300 swapped twins)

Stratified Buckets (All Offside, 100% DFA-only):
  - Stratum A (20% — R18-R19 Republic -> BRF Transition):
      R18-R19 where >= 1 side has >= 2 `2-0+` Plantations OR >= 1 `3-0+` Republic.
  - Stratum B (40% — R20-R24 BRF + Active BFB/ZOMG Pressure):
      R20-R24 where >= 1 side has >= 1 `3-0+` Republic / `4-2` BRF OR active MOAB/BFB/ZOMG
      (`moab_hp_norm >= 0.15`) OR `$5k+` cash for BRF / `0-4` GZ buys.
  - Stratum C (40% — R25-R28 High-Pressure Stacked ZOMG/FC-BFB GZ Stress):
      R25-R28 with active BFB/ZOMG/stacked-ZOMG pressure (`moab_hp_norm >= 0.50`),
      strictly prioritizing `>= 1.0` ZOMG+ states (and `sent_moab_hp_norm >= 0.90`).

Diverse Source Matchups (`--sources`):
  1. `dfa_ref_mirror` (~45%): `DfaReferenceBot` (`expert_dfa_ref_v5_labels_into` P0 vs `mode=26` P1)
  2. `dfa_ref_vs_bots` (~35%): `DfaReferenceBot` P0 vs `GrandmasterDfaBot` (`mode=21`) & `ProFarmBot` (`mode=5`)
  3. `neural_vs_bots` (~20%): `farm_s2_combat` (`ckpt_u1000.pt`, with R1-R17+ RandLock) vs `DfaReferenceBot`/`GrandmasterDfaBot`

Strict Hygiene & Mirror Balance:
  - Splits strictly by `source_episode_id` (~83% train / ~17% eval) BEFORE mirroring.
  - Hard-asserts `0` shared `episode_id`s, `0` shared canonical inner state hashes, and `0` shared
    `(round, tick, snap_sha256)` keys across train and eval.
  - Stores consecutive `[base, swapped_twin]` pairs in BOTH train and eval archives (exact `0.0000`
    P0/P1 starting balance across every metric, including every even-length prefix).
  - Reloads both archives via `load_fork_archive(..., expected_sim_hash=...)`, verifies live P0<->P1
    restore symmetry in `VecOffsideEnv`, and writes a full JSON audit summary.

Usage:
  .venv/Scripts/python.exe scripts/harvest_r18_28_brf_gz_archive.py
  .venv/Scripts/python.exe scripts/harvest_r18_28_brf_gz_archive.py --smoke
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.rand_lock import RandLockController, parse_sends_toml
from scripts.build_fork_archive import (
    ARCHIVE_MAGIC,
    ROUND_BUCKETS,
    load_fork_archive,
    round_to_bucket,
)

# =============================================================================
# Constants & Stratification Specification
# =============================================================================

DATA_DIR_DEFAULT = "data"
MAP_PATH_DEFAULT = "data/maps/offside.toml"
OUT_TRAIN_DEFAULT = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
OUT_EVAL_DEFAULT = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
OUT_SUMMARY_DEFAULT = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_summary.json"
NEURAL_CKPT_DEFAULT = "checkpoints_offside_farm_s2/farm_s2_combat/ckpt_u1000.pt"

ENV_SNAP_MAGIC = b"BTDBSNAP\x01"
SWAP_RNG_XOR = 0x9E3779B97F4A7C15
DFA_TOWER_KINDS = frozenset({"DartMonkey", "BananaFarm", "MonkeyAce"})
MOAB_BLOON_KINDS = frozenset({"Moab", "Bfb", "Zomg"})
MOAB_HP_NORM_DIV = 4000.0  # Exact match to crates/btdb-sim/src/obs.rs (ZOMG base HP = 4000 -> 1.0)

STRATUM_A = "stratum_a_r18_19"
STRATUM_B = "stratum_b_r20_24"
STRATUM_C = "stratum_c_r25_28"
STRATA_ORDER: Tuple[str, ...] = (STRATUM_A, STRATUM_B, STRATUM_C)
STRATA_WEIGHTS: Dict[str, float] = {
    STRATUM_A: 0.20,
    STRATUM_B: 0.40,
    STRATUM_C: 0.40,
}
STRATA_ROUND_BOUNDS: Dict[str, Tuple[int, int]] = {
    STRATUM_A: (18, 19),
    STRATUM_B: (20, 24),
    STRATUM_C: (25, 28),
}

SOURCE_DFA_MIRROR = "dfa_ref_mirror"
SOURCE_DFA_BOTS = "dfa_ref_vs_bots"
SOURCE_NEURAL_BOTS = "neural_vs_bots"
ALL_SOURCES: Tuple[str, ...] = (SOURCE_DFA_MIRROR, SOURCE_DFA_BOTS, SOURCE_NEURAL_BOTS)
DEFAULT_SOURCE_WEIGHTS: Dict[str, float] = {
    SOURCE_DFA_MIRROR: 0.45,
    SOURCE_DFA_BOTS: 0.35,
    SOURCE_NEURAL_BOTS: 0.20,
}

# Early rush sends (R1-R19 rush threats; leaves BFB/ZOMG unlocked once R20+ arrives)
EARLY_LOCK_SEND_NAMES: Tuple[str, ...] = (
    "SpacedLeads",
    "CamoLeads",
    "GroupedZebras",
    "RegrowRainbows",
    "CamoRegrowRainbows",
    "GroupedRainbows",
    "FastCooldownCeramic",
    "Moab",
    "FastCooldownMoab",
)

# Deep rush sends (also holds BFB/ZOMG until unlock_round so games reach R25-R28 cleanly,
# then immediately unleashes stacked ZOMG / FC-BFB waves!)
DEEP_LOCK_SEND_NAMES: Tuple[str, ...] = EARLY_LOCK_SEND_NAMES + (
    "Bfb",
    "FastCooldownBfb",
    "Zomg",
    "FastCooldownZomg",
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _decode_bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


# =============================================================================
# Snapshot Parsing, Hygiene Filters & Exact P0<->P1 Swapping
# =============================================================================


def unpack_env_snapshot_blob(blob: bytes) -> Tuple[int, int, int, int, bytes, bytes]:
    """Unpacks `EnvSnapshot.to_bytes()` (`BTDBSNAP\\x01`) into header fields + JSON state bytes."""
    if len(blob) < 33 or blob[: len(ENV_SNAP_MAGIC)] != ENV_SNAP_MAGIC:
        raise ValueError(f"Invalid EnvSnapshot header/magic (len={len(blob)})")
    map_idx, start_round, prev_round, rng_state, slug_len = struct.unpack_from("<IIIQI", blob, 9)
    off = 33 + slug_len
    if off >= len(blob):
        raise ValueError(f"Truncated EnvSnapshot payload (off={off}, len={len(blob)})")
    slug_bytes = blob[33:off]
    state_bytes = blob[off:]
    return map_idx, start_round, prev_round, rng_state, slug_bytes, state_bytes


def pack_env_snapshot_blob(
    map_idx: int,
    start_round: int,
    prev_round: int,
    rng_state: int,
    slug_bytes: bytes,
    state_bytes: bytes,
) -> bytes:
    header = (
        ENV_SNAP_MAGIC
        + struct.pack("<IIIQI", map_idx, start_round, prev_round, rng_state & 0xFFFFFFFFFFFFFFFF, len(slug_bytes))
        + slug_bytes
    )
    return header + state_bytes


def canonical_state_bytes(state_dict: Dict[str, Any]) -> bytes:
    return json.dumps(state_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")


def swap_snapshot_bytes(blob: bytes) -> bytes:
    """
    Produces the exact P0<->P1 swapped twin of a serialized `EnvSnapshot` blob.
    Uses `btdb_env.swap_snapshot_bytes` if exposed by the installed Rust extension,
    otherwise swaps `players[0] <-> players[1]` (and `winner`) inside `BTDBSNAP\\x01`
    and validates via `btdb_env.EnvSnapshot.from_bytes`.
    """
    import btdb_env

    native_swap = getattr(btdb_env, "swap_snapshot_bytes", None)
    if callable(native_swap):
        swapped = bytes(native_swap(blob))
        btdb_env.EnvSnapshot.from_bytes(swapped)
        return swapped

    map_idx, start_round, prev_round, rng_state, slug_bytes, state_bytes = unpack_env_snapshot_blob(blob)
    state_dict = json.loads(state_bytes)
    swapped_dict = dict(state_dict)
    swapped_dict["players"] = [state_dict["players"][1], state_dict["players"][0]]
    w = swapped_dict.get("winner")
    if w == "Player0":
        swapped_dict["winner"] = "Player1"
    elif w == "Player1":
        swapped_dict["winner"] = "Player0"
    swap_state_bytes = json.dumps(swapped_dict, separators=(",", ":")).encode("utf-8")
    swapped = pack_env_snapshot_blob(
        map_idx,
        start_round,
        prev_round,
        rng_state ^ SWAP_RNG_XOR,
        slug_bytes,
        swap_state_bytes,
    )
    btdb_env.EnvSnapshot.from_bytes(swapped)
    return swapped


def _player_metrics(p: Dict[str, Any]) -> Dict[str, float]:
    cash = float(p.get("cash", 0.0))
    lives = float(p.get("lives", 0))
    inv = 0.0
    n_farms = 0
    n_farm_20 = 0
    n_farm_30 = 0
    n_brf_4x = 0
    n_brf_42 = 0
    n_gz = 0
    n_smfc = 0
    non_dfa = 0

    for t in p.get("towers", []):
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
            if p2 >= 4:
                n_gz += 1
        elif kind == "DartMonkey":
            if p2 >= 4:
                n_smfc += 1

    total_moab_hp = 0.0
    sent_moab_hp = 0.0
    for b in p.get("bloons", []):
        if b.get("kind", "") in MOAB_BLOON_KINDS:
            hp = float(b.get("hp", 0.0))
            total_moab_hp += hp
            if bool(b.get("is_sent", False)):
                sent_moab_hp += hp

    return {
        "cash": cash,
        "lives": lives,
        "net_worth": cash + inv,
        "farms": float(n_farms),
        "farms_20_plus": float(n_farm_20),
        "farms_30_plus": float(n_farm_30),
        "brf_4x": float(n_brf_4x),
        "brf_42": float(n_brf_42),
        "gz": float(n_gz),
        "smfc": float(n_smfc),
        "total_moab_hp_norm": total_moab_hp / MOAB_HP_NORM_DIV,
        "sent_moab_hp_norm": sent_moab_hp / MOAB_HP_NORM_DIV,
        "non_dfa": float(non_dfa),
    }


def analyze_state_and_classify(
    state_dict: Dict[str, Any],
    *,
    max_nw_ratio: float = 3.0,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Validates DFA-only & competitive board hygiene and classifies `state_dict` into
    `STRATUM_A`, `STRATUM_B`, `STRATUM_C`, or `None`.
    """
    if state_dict.get("winner") is not None:
        return None, {}
    players = state_dict.get("players", [])
    if len(players) != 2:
        return None, {}

    m0 = _player_metrics(players[0])
    m1 = _player_metrics(players[1])
    if m0["non_dfa"] > 0 or m1["non_dfa"] > 0:
        return None, {}

    l0, l1 = m0["lives"], m1["lives"]
    if l0 <= 0 or l1 <= 0:
        return None, {}
    if abs(l0 - l1) > 100:
        return None, {}
    if (l0 < 20 and l1 >= 150) or (l1 < 20 and l0 >= 150):
        return None, {}

    nw0, nw1 = m0["net_worth"], m1["net_worth"]
    lo_nw, hi_nw = min(nw0, nw1), max(nw0, nw1)
    if lo_nw <= 0.0 or hi_nw > max_nw_ratio * lo_nw:
        return None, {}

    rnd = int(state_dict.get("round", 0))
    max_20 = max(m0["farms_20_plus"], m1["farms_20_plus"])
    max_30 = max(m0["farms_30_plus"], m1["farms_30_plus"])
    max_brf = max(m0["brf_4x"], m1["brf_4x"])
    max_cash = max(m0["cash"], m1["cash"])
    max_total_moab = max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"])
    max_sent_moab = max(m0["sent_moab_hp_norm"], m1["sent_moab_hp_norm"])

    summary = {
        "round": float(rnd),
        "max_farms_20_plus": max_20,
        "max_farms_30_plus": max_30,
        "max_brf_4x": max_brf,
        "max_cash": max_cash,
        "max_total_moab_hp_norm": max_total_moab,
        "max_sent_moab_hp_norm": max_sent_moab,
        "p0_farms_20_plus": m0["farms_20_plus"],
        "p1_farms_20_plus": m1["farms_20_plus"],
        "p0_farms_30_plus": m0["farms_30_plus"],
        "p1_farms_30_plus": m1["farms_30_plus"],
        "p0_brf_4x": m0["brf_4x"],
        "p1_brf_4x": m1["brf_4x"],
        "p0_brf_42": m0["brf_42"],
        "p1_brf_42": m1["brf_42"],
        "p0_gz": m0["gz"],
        "p1_gz": m1["gz"],
        "p0_smfc": m0["smfc"],
        "p1_smfc": m1["smfc"],
        "p0_cash": m0["cash"],
        "p1_cash": m1["cash"],
        "p0_sent_moab_hp_norm": m0["sent_moab_hp_norm"],
        "p1_sent_moab_hp_norm": m1["sent_moab_hp_norm"],
        "p0_total_moab_hp_norm": m0["total_moab_hp_norm"],
        "p1_total_moab_hp_norm": m1["total_moab_hp_norm"],
    }

    # Stratum A (R18-R19): Republic -> BRF transition
    if 18 <= rnd <= 19:
        if max_20 >= 2.0 or max_30 >= 1.0:
            return STRATUM_A, summary
        return None, summary

    # Stratum B (R20-R24): BRF + Active BFB/ZOMG Pressure
    if 20 <= rnd <= 24:
        if max_30 >= 1.0 or max_brf >= 1.0 or max_total_moab >= 0.15 or max_cash >= 5000.0:
            return STRATUM_B, summary
        return None, summary

    # Stratum C (R25-R28): High-Pressure Stacked ZOMG / FC-BFB GZ Stress
    if 25 <= rnd <= 28:
        if max_total_moab >= 0.50:
            return STRATUM_C, summary
        return None, summary

    return None, summary


@dataclass
class CandidateBaseRecord:
    source_episode_id: str
    source_group: str
    source_label: str
    stratum: str
    round_num: int
    tick: int
    base_blob: bytes
    swap_blob: bytes
    base_snap_sha256: str
    swap_snap_sha256: str
    h_base_inner: str
    h_swap_inner: str
    max_total_moab_hp_norm: float
    max_sent_moab_hp_norm: float
    max_brf_4x: float
    max_gz: float
    is_zomg_priority: bool  # True if max_total_moab_hp_norm >= 1.0 or max_sent_moab_hp_norm >= 0.90


def _obs_prefilter_pass(o32_row: np.ndarray, rnd: int) -> Tuple[bool, bool]:
    """
    Fast pre-filter from decoded float32 V5 obs row BEFORE calling `snapshot_env(i)` + JSON parse.
    Returns `(passes_basic, is_zomg_priority)`.
    """
    if rnd < 18 or rnd > 28:
        return False, False
    p0_ai_m = float(o32_row[28:124].reshape(16, 6)[:, 5].sum())
    p1_ai_m = float(o32_row[124:220].reshape(16, 6)[:, 5].sum())
    p0_se_m = float(o32_row[802:898].reshape(16, 6)[:, 5].sum())
    p1_se_m = float(o32_row[898:994].reshape(16, 6)[:, 5].sum())
    max_tot = max(p0_ai_m + p0_se_m, p1_ai_m + p1_se_m)
    max_sent = max(p0_se_m, p1_se_m)

    if 25 <= rnd <= 28:
        # Leave tiny bf16 tolerance (0.48) before exact JSON check (>= 0.50)
        return (max_tot >= 0.48), (max_tot >= 0.98 or max_sent >= 0.88)

    if 20 <= rnd <= 24:
        return True, (max_tot >= 0.98 or max_sent >= 0.88)

    # 18 <= rnd <= 19
    return True, False


def _try_collect_candidate(
    env: Any,
    env_idx: int,
    ep_id: str,
    source_group: str,
    source_label: str,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    stats: Dict[str, int],
) -> Optional[Tuple[str, int, bool]]:
    """
    Snapshots `env_idx`, verifies DFA-only/competitive/stratum rules, creates exact swapped twin,
    and deduplicates both base and twin inner state hashes.
    Returns `(stratum, exact_round, is_zomg_priority)` on success, else `None`.
    """
    snap_r = int(env.snapshot_env_round(env_idx))
    if snap_r < 18 or snap_r > 28:
        return None

    # Quick stratum cap check before serializing
    if 18 <= snap_r <= 19 and local_counts[STRATUM_A] >= local_caps[STRATUM_A]:
        return None
    if 20 <= snap_r <= 24 and local_counts[STRATUM_B] >= local_caps[STRATUM_B]:
        return None
    if 25 <= snap_r <= 28 and local_counts[STRATUM_C] >= local_caps[STRATUM_C]:
        return None

    snap = env.snapshot_env(env_idx)
    base_blob = bytes(snap.to_bytes())
    _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(base_blob)
    state_dict = json.loads(state_bytes)

    sname, metrics = analyze_state_and_classify(state_dict)
    if sname is None:
        stats["filter_skips"] += 1
        return None
    if local_counts[sname] >= local_caps[sname]:
        return None

    r_exact = int(state_dict["round"])
    tick = int(state_dict["tick"])

    swap_blob = swap_snapshot_bytes(base_blob)
    _, _, _, _, _, swap_state_bytes = unpack_env_snapshot_blob(swap_blob)
    swap_dict = json.loads(swap_state_bytes)

    h_base = hashlib.sha256(canonical_state_bytes(state_dict)).hexdigest()
    h_swap = hashlib.sha256(canonical_state_bytes(swap_dict)).hexdigest()
    if h_base == h_swap:
        stats["sym_deg_skips"] += 1
        return None

    base_sha = hashlib.sha256(base_blob).hexdigest()
    swap_sha = hashlib.sha256(swap_blob).hexdigest()
    key_b = (r_exact, tick, base_sha)
    key_s = (r_exact, tick, swap_sha)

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

    max_tot_m = float(metrics["max_total_moab_hp_norm"])
    max_sent_m = float(metrics["max_sent_moab_hp_norm"])
    is_zomg_prio = bool(max_tot_m >= 1.0 or max_sent_m >= 0.90)

    records.append(
        CandidateBaseRecord(
            source_episode_id=ep_id,
            source_group=source_group,
            source_label=source_label,
            stratum=sname,
            round_num=r_exact,
            tick=tick,
            base_blob=base_blob,
            swap_blob=swap_blob,
            base_snap_sha256=base_sha,
            swap_snap_sha256=swap_sha,
            h_base_inner=h_base,
            h_swap_inner=h_swap,
            max_total_moab_hp_norm=max_tot_m,
            max_sent_moab_hp_norm=max_sent_m,
            max_brf_4x=float(metrics["max_brf_4x"]),
            max_gz=float(max(metrics["p0_gz"], metrics["p1_gz"])),
            is_zomg_priority=is_zomg_prio,
        )
    )
    local_counts[sname] += 1
    if sname == STRATUM_C and is_zomg_prio:
        stats["c_zomg_prio"] += 1
    return sname, r_exact, is_zomg_prio


# =============================================================================
# Rush-Lock Helpers
# =============================================================================


def _resolve_send_and_v5_act_ids(data_dir: str, send_names: Sequence[str]) -> Tuple[List[int], Set[int]]:
    import btdb_env

    sends_toml = parse_sends_toml(data_dir)
    toml_idx = {nm: i for i, nm in enumerate(sends_toml)}
    v5_act_idx = {str(nm): i for i, nm in enumerate(btdb_env.V5_ACTION_NAMES)}
    s_ids: List[int] = []
    a_ids: Set[int] = set()
    for nm in send_names:
        if nm in toml_idx:
            s_ids.append(int(toml_idx[nm]))
        act_name = f"Send{nm}"
        if act_name in v5_act_idx:
            a_ids.add(int(v5_act_idx[act_name]))
    return s_ids, a_ids


# =============================================================================
# Source 1 & 2 Harvester: Native Rust DfaReferenceBot P0 vs Scripted Bots P1
# =============================================================================


def _harvest_dfa_ref_matchup(
    *,
    data_dir: str,
    map_path: str,
    p1_mode: int,
    source_group: str,
    source_label: str,
    lock_profile: str,  # "early" (U[18..21]) or "deep" (U[22..26])
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    local_caps: Dict[str, int],
    n_envs: int,
    max_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    noop_jitter_prob: float = 0.03,
    max_per_ep_stratum: int = 2,
) -> Dict[str, int]:
    """
    Runs native Rust `DfaReferenceBot` P0 (`expert_dfa_ref_v5_labels_into`) vs scripted P1
    (`mode=26` DfaReferenceBot, `mode=21` GrandmasterDfaBot, or `mode=5` ProFarmBot) with
    configurable rush-lock window so games reliably reach R18-R28 with rich BRF + ZOMG + GZ states.
    """
    import btdb_env

    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, int(p1_mode), 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if not hasattr(env, "expert_dfa_ref_v5_labels_into"):
        raise RuntimeError("btdb_env.VecOffsideEnv missing `expert_dfa_ref_v5_labels_into`!")

    if lock_profile == "deep":
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, DEEP_LOCK_SEND_NAMES)
        u_lo, u_hi = 22, 26
    else:
        lock_sends, lock_acts = _resolve_send_and_v5_act_ids(data_dir, EARLY_LOCK_SEND_NAMES)
        u_lo, u_hi = 18, 21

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
    ep_stratum_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    ep_last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    ep_got_c_zomg = np.zeros((n_envs,), dtype=np.bool_)
    env_phase = rng.integers(0, 8, size=n_envs)

    local_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[s] >= local_caps[s] for s in STRATA_ORDER)

    for step in range(int(max_steps)):
        if _done_caps():
            break

        env.expert_dfa_ref_v5_labels_into(0, at0, a10)
        # Apply matching P0 rush-lock & small stochastic noop jitter for trajectory diversity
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
                ep_stratum_counts[i].clear()
                ep_last_cap_round[i] = 0
                ep_got_c_zomg[i] = False
                unlock_r[i] = np.uint32(rng.integers(u_lo, u_hi + 1))
            env.set_rush_lock_per_env(ep_locked, unlock_r)

        cur_max = int(rnd.max())
        if cur_max > max_r_seen:
            max_r_seen = cur_max

        # Fast-reset whole batch once every active slot has passed R28
        if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29:
            env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0, map_ids=mids)
            ep_seq += 1
            for i in range(n_envs):
                ep_stratum_counts[i].clear()
            ep_last_cap_round[:] = 0
            ep_got_c_zomg[:] = False
            unlock_r[:] = rng.integers(u_lo, u_hi + 1, size=n_envs, dtype=np.uint32)
            env.set_rush_lock_per_env(ep_locked, unlock_r)
            continue

        cand_idx = np.flatnonzero((~d_mask) & (rnd >= 18) & (rnd <= 28))
        if cand_idx.size == 0:
            continue

        o32 = _decode_bf16_u16_to_f32(obs0)
        for idx_np in cand_idx:
            i = int(idx_np)
            r = int(rnd[i])
            sname_hint = STRATUM_A if r <= 19 else (STRATUM_B if r <= 24 else STRATUM_C)
            if local_counts[sname_hint] >= local_caps[sname_hint]:
                continue

            passes_pre, is_zomg_pre = _obs_prefilter_pass(o32[i], r)
            if not passes_pre:
                continue

            # Allow capturing an extra ZOMG+ (>=1.0) state in Stratum C even if we already saw <1.0!
            allow_zomg_upgrade = (sname_hint == STRATUM_C and is_zomg_pre and not bool(ep_got_c_zomg[i]))
            if ep_stratum_counts[i][sname_hint] >= max_per_ep_stratum and not allow_zomg_upgrade:
                continue
            if r <= int(ep_last_cap_round[i]) and not allow_zomg_upgrade:
                continue
            # Stagger within-round capture tick (check every step for Stratum C ZOMG peaks!)
            if not (sname_hint == STRATUM_C and is_zomg_pre):
                if (step + int(env_phase[i])) % 5 != 0:
                    continue

            ep_id = f"{source_label}:e{i}:ep{int(ep_seq[i])}"
            res = _try_collect_candidate(
                env, i, ep_id, source_group, source_label,
                records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
            )
            if res is not None:
                cap_s, cap_r, cap_z = res
                ep_stratum_counts[i][cap_s] += 1
                ep_last_cap_round[i] = max(int(ep_last_cap_round[i]), cap_r)
                if cap_s == STRATUM_C and cap_z:
                    ep_got_c_zomg[i] = True

    el = time.perf_counter() - t0
    print(
        f"  [BOT   ] {source_label:28s} ({lock_profile:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"A={local_counts[STRATUM_A]:4d}/{local_caps[STRATUM_A]:4d} "
        f"B={local_counts[STRATUM_B]:4d}/{local_caps[STRATUM_B]:4d} "
        f"C={local_counts[STRATUM_C]:4d}/{local_caps[STRATUM_C]:4d} (ZOMG+={stats['c_zomg_prio']:4d}) | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Source 3 Harvester: Neural `farm_s2_combat` P0 vs Scripted Bots P1 (RandLock)
# =============================================================================


def _harvest_neural_vs_bot(
    *,
    ckpt_path: Path,
    data_dir: str,
    map_path: str,
    p1_mode: int,
    source_group: str,
    source_label: str,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    local_caps: Dict[str, int],
    n_envs: int,
    max_steps: int,
    frame_skip: int,
    max_ticks: int,
    seed: int,
    rng: np.random.Generator,
    device_str: str = "cpu",
    max_per_ep_stratum: int = 2,
) -> Dict[str, int]:
    """
    Runs V5 `oracle_ptr` neural checkpoint (`farm_s2_combat`) P0 vs `DfaReferenceBot` (`mode=26`)
    or `GrandmasterDfaBot` (`mode=21`) P1 with R1-R17+ `RandLock` (`U[18..22]`) so authentic
    neural-board states cleanly reach R18-R28!
    """
    import torch
    import btdb_env
    from rl.train_v5 import (
        STRATEGY_Z_MAP,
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
        load_v5_model,
        make_strategy_z_tensor,
    )

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sim_h = str(btdb_env.sim_hash(data_dir, [map_path]))
    model, ckpt = load_v5_model(
        str(ckpt_path),
        device,
        expected_sim_hash=sim_h,
        allow_hash_mismatch=True,
    )
    model = model.to(device=device, dtype=amp_dtype).eval()
    place_mode = model.spatial_arch
    forbid_farm = bool(ckpt.get("forbid_farm", False))
    disable_reserve = bool(ckpt.get("disable_reserve", False))
    wait1_only = bool(ckpt.get("wait1_only", False))
    sim2real = bool(ckpt.get("sim2real", True))
    has_ep_locked_feat = bool(ckpt.get("has_ep_locked_feature", False))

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
        min_round=18,
        max_round=22,
        min_final_unlocked_updates=0,
        data_dir=data_dir,
        seed=int(seed) + 17,
    )
    rlock.reset_episodes(env_indices=None, upd=0)
    env.set_rush_lock_filter(22, list(rlock.send_indices), rlock.ep_locked, rlock.unlock_round.astype(np.uint32))

    bit64 = _make_bit_masks_64(device)
    bit24 = _make_bit_masks_24(device)
    bit16 = _make_bit_masks_16(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real else None

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        if place_mode == "oracle_ptr":
            cf_f32 = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            okeys = model.encode_oracle_static_keys(cf_f32.to(dtype=amp_dtype))
            cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            map_summaries_g = build_cand_map_summary(cf_f32).to(device=device, dtype=amp_dtype).contiguous()
            del cf_f32
            static_grid = None
        else:
            okeys = None
            cxy_g = None
            map_summaries_g = None
            static_grid = model.build_static_map_grid(
                torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)
            )

        z_gpu = None
        if int(getattr(model, "z_dim", 0)) > 0:
            sz = ckpt.get("strategy_z", None)
            if isinstance(sz, str):
                sz_key = sz.strip().lower()
                if sz_key == "mix":
                    sz_key = "uncond"
                if sz_key in STRATEGY_Z_MAP:
                    z_gpu = make_strategy_z_tensor(sz_key, n_envs, int(model.z_dim), device, dtype=amp_dtype)
                else:
                    z_gpu = torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)
            elif sz is not None:
                z_vec = torch.as_tensor(sz, device=device, dtype=amp_dtype).view(1, -1)
                z_gpu = z_vec.expand(n_envs, -1).contiguous()
            else:
                z_gpu = torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb0 = np.empty((n_envs, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.ones((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    mids = np.empty((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0,
        place_mode=place_mode,
        cand_bits_p0=cand0,
        coarse_bits_p0=cb0,
        map_ids=mids,
    )
    h0 = model.init_hidden(n_envs, device, dtype=amp_dtype)

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    ep_stratum_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    ep_last_cap_round = np.zeros((n_envs,), dtype=np.int32)
    ep_got_c_zomg = np.zeros((n_envs,), dtype=np.bool_)
    env_phase = rng.integers(0, 8, size=n_envs)

    local_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stats: Dict[str, int] = defaultdict(int)
    max_r_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[s] >= local_caps[s] for s in STRATA_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            o0_p = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_a = apply_sim2real_obs_mask(o0_p, s2r_mask) if s2r_mask is not None else o0_p
            if has_ep_locked_feat:
                ep_feat = torch.from_numpy(rlock.ep_locked_feature(rnd)).to(device=device, dtype=amp_dtype).unsqueeze(1)
                o0_a = torch.cat([o0_a, ep_feat], dim=1)

            tm0_eff = tm0.copy()
            rlock.apply_mask_inplace(tm0_eff, rnd)
            tm0_g = torch.from_numpy(tm0_eff).to(device, non_blocking=True)
            if forbid_farm:
                tm0_g[:, 4] = False
                tm0_g[:, 21] = False

            pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device, non_blocking=True)
            pb0_src = cand0 if place_mode == "oracle_ptr" else cb0
            pb0_g = torch.from_numpy(pb0_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            aw0_g = torch.from_numpy(aw0 > 0).to(device, non_blocking=True)

            out0 = act_v5_batch(
                model=model,
                env=env,
                player_idx=0,
                env_indices_np=None,
                obs_actor_gpu=o0_a,
                obs_priv_gpu=None,
                tmask_gpu=tm0_g,
                pmask_gpu=pm0_g,
                place_bits_gpu=pb0_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g,
                h=h0,
                hc=None,
                bit_masks_64=bit64,
                bit_masks_24=bit24,
                bit_masks_16=bit16,
                oracle_static_keys=okeys,
                oracle_cand_xy=cxy_g,
                static_map_grid=static_grid,
                z_gpu=z_gpu,
                greedy=False,
                compute_logp=False,
                amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h0 = out0["h"]

            env.step_v5_into_bf16(
                out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                None, None, None,
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode=place_mode,
                cand_bits_p0=cand0,
                coarse_bits_p0=cb0,
                map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                d_idx = np.flatnonzero(d_mask)
                h0[:, torch.from_numpy(d_mask).to(device), :] = 0.0
                rlock.reset_episodes(env_indices=d_idx, upd=0)
                env.set_rush_lock_per_env(rlock.ep_locked, rlock.unlock_round.astype(np.uint32))
                for i in d_idx:
                    ep_seq[i] += 1
                    ep_stratum_counts[i].clear()
                    ep_last_cap_round[i] = 0
                    ep_got_c_zomg[i] = False

            cur_max = int(rnd.max())
            if cur_max > max_r_seen:
                max_r_seen = cur_max

            if step > 0 and (step % 40 == 0) and int(rnd.min()) >= 29:
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0,
                    place_mode=place_mode,
                    cand_bits_p0=cand0,
                    coarse_bits_p0=cb0,
                    map_ids=mids,
                )
                h0.zero_()
                rlock.reset_episodes(env_indices=None, upd=0)
                env.set_rush_lock_per_env(rlock.ep_locked, rlock.unlock_round.astype(np.uint32))
                ep_seq += 1
                for i in range(n_envs):
                    ep_stratum_counts[i].clear()
                ep_last_cap_round[:] = 0
                ep_got_c_zomg[:] = False
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 18) & (rnd <= 28))
            if cand_idx.size == 0:
                continue

            o32 = _decode_bf16_u16_to_f32(obs0)
            for idx_np in cand_idx:
                i = int(idx_np)
                r = int(rnd[i])
                sname_hint = STRATUM_A if r <= 19 else (STRATUM_B if r <= 24 else STRATUM_C)
                if local_counts[sname_hint] >= local_caps[sname_hint]:
                    continue

                passes_pre, is_zomg_pre = _obs_prefilter_pass(o32[i], r)
                if not passes_pre:
                    continue

                allow_zomg_upgrade = (sname_hint == STRATUM_C and is_zomg_pre and not bool(ep_got_c_zomg[i]))
                if ep_stratum_counts[i][sname_hint] >= max_per_ep_stratum and not allow_zomg_upgrade:
                    continue
                if r <= int(ep_last_cap_round[i]) and not allow_zomg_upgrade:
                    continue
                if not (sname_hint == STRATUM_C and is_zomg_pre):
                    if (step + int(env_phase[i])) % 5 != 0:
                        continue

                ep_id = f"{source_label}:e{i}:ep{int(ep_seq[i])}"
                res = _try_collect_candidate(
                    env, i, ep_id, source_group, source_label,
                    records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
                )
                if res is not None:
                    cap_s, cap_r, cap_z = res
                    ep_stratum_counts[i][cap_s] += 1
                    ep_last_cap_round[i] = max(int(ep_last_cap_round[i]), cap_r)
                    if cap_s == STRATUM_C and cap_z:
                        ep_got_c_zomg[i] = True

    el = time.perf_counter() - t0
    print(
        f"  [NEURAL] {source_label:28s} ({device.type:5s}) | {el:5.1f}s | max_R={max_r_seen:2d} | "
        f"A={local_counts[STRATUM_A]:4d}/{local_caps[STRATUM_A]:4d} "
        f"B={local_counts[STRATUM_B]:4d}/{local_caps[STRATUM_B]:4d} "
        f"C={local_counts[STRATUM_C]:4d}/{local_caps[STRATUM_C]:4d} (ZOMG+={stats['c_zomg_prio']:4d}) | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Allocation, Episode-Level Splitting & Consecutive [base, twin] Writing
# =============================================================================


def allocate_stratum_targets(total_base: int) -> Dict[str, int]:
    """Allocates `total_base` into 20% Stratum A, 40% Stratum B, 40% Stratum C."""
    if total_base <= 0:
        return {s: 0 for s in STRATA_ORDER}
    n_a = int(round(total_base * STRATA_WEIGHTS[STRATUM_A]))
    n_b = int(round(total_base * STRATA_WEIGHTS[STRATUM_B]))
    n_c = total_base - n_a - n_b
    # Ensure non-negative even for tiny smoke totals
    if n_c < 0:
        n_b += n_c
        n_c = 0
    return {STRATUM_A: n_a, STRATUM_B: n_b, STRATUM_C: n_c}


def split_episodes_disjoint(
    candidates: List[CandidateBaseRecord],
    eval_frac: float,
    rng: np.random.Generator,
) -> Tuple[List[CandidateBaseRecord], List[CandidateBaseRecord], Set[str], Set[str]]:
    """
    Partitions ALL harvested candidates strictly by `source_episode_id` (stratified by
    `(source_group, deepest_stratum)`) BEFORE mirroring, guaranteeing ZERO shared episodes
    and balanced stratum/source representation in BOTH train and eval.
    """
    ep_to_group: Dict[str, str] = {}
    ep_to_deepest: Dict[str, int] = {}
    stratum_rank = {STRATUM_A: 0, STRATUM_B: 1, STRATUM_C: 2}

    for rec in candidates:
        ep = rec.source_episode_id
        ep_to_group[ep] = rec.source_group
        r_s = stratum_rank[rec.stratum]
        if ep not in ep_to_deepest or r_s > ep_to_deepest[ep]:
            ep_to_deepest[ep] = r_s

    buckets: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    for ep, grp in ep_to_group.items():
        buckets[(grp, ep_to_deepest[ep])].append(ep)

    train_eps: Set[str] = set()
    eval_eps: Set[str] = set()

    for key in sorted(buckets.keys()):
        ep_list = sorted(buckets[key])
        perm = rng.permutation(len(ep_list))
        ep_shuf = [ep_list[int(i)] for i in perm]
        if len(ep_shuf) == 1:
            # Prefer train when a tiny bucket only has 1 episode
            train_eps.add(ep_shuf[0])
            continue
        n_eval = max(1, int(round(len(ep_shuf) * eval_frac)))
        if n_eval >= len(ep_shuf):
            n_eval = len(ep_shuf) - 1
        eval_eps.update(ep_shuf[:n_eval])
        train_eps.update(ep_shuf[n_eval:])

    assert train_eps.isdisjoint(eval_eps), "FATAL: episode overlap inside split_episodes_disjoint!"
    train_cands = [r for r in candidates if r.source_episode_id in train_eps]
    eval_cands = [r for r in candidates if r.source_episode_id in eval_eps]
    return train_cands, eval_cands, train_eps, eval_eps


def select_stratified_base(
    pool: List[CandidateBaseRecord],
    stratum_targets: Dict[str, int],
    source_weights: Dict[str, float],
    rng: np.random.Generator,
) -> List[CandidateBaseRecord]:
    """
    Selects up to `stratum_targets[s]` base records per stratum from `pool`:
      - Preserves source-group proportions where available.
      - For Stratum C (`R25-R28`), STRICTLY prioritizes `is_zomg_priority` (`>= 1.0` ZOMG+
        or `>= 0.90` sent ZOMG+) states first before taking `0.50 <= moab_hp_norm < 1.0` states!
      - Backfills any stratum shortfall proportionally from other strata in `pool` ONLY if
        strictly needed so total base count stays exact when a stratum is scarce.
    """
    by_s: Dict[str, List[CandidateBaseRecord]] = {s: [] for s in STRATA_ORDER}
    for r in pool:
        by_s[r.stratum].append(r)

    chosen: List[CandidateBaseRecord] = []
    chosen_ids: Set[str] = set()

    def _pick_from_list(items: List[CandidateBaseRecord], k: int, prio_zomg: bool) -> List[CandidateBaseRecord]:
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return list(items)

        # Group by source_group and allocate proportionally
        by_grp: Dict[str, List[CandidateBaseRecord]] = defaultdict(list)
        for it in items:
            by_grp[it.source_group].append(it)

        def _order_candidates(lst: List[CandidateBaseRecord]) -> List[CandidateBaseRecord]:
            idx_perm = rng.permutation(len(lst))
            shuf = [lst[int(i)] for i in idx_perm]
            if prio_zomg:
                # Tier 1: sent ZOMG+ (>= 0.90), Tier 2: total MOAB+ >= 1.0, Tier 3: 0.50..1.0
                t1 = [x for x in shuf if x.max_sent_moab_hp_norm >= 0.90]
                t2 = [x for x in shuf if x.max_sent_moab_hp_norm < 0.90 and x.max_total_moab_hp_norm >= 1.0]
                t3 = [x for x in shuf if x.max_sent_moab_hp_norm < 0.90 and x.max_total_moab_hp_norm < 1.0]
                # Sort within Tier 1/2 slightly randomized by keeping shuffled order
                return t1 + t2 + t3
            return shuf

        ordered_by_grp = {g: _order_candidates(lst) for g, lst in by_grp.items()}
        picked: List[CandidateBaseRecord] = []
        used_g: Counter = Counter()

        # Pass 1: proportional source quotas
        tot_w = sum(source_weights.get(g, 0.0) for g in ordered_by_grp) or 1.0
        for g in sorted(ordered_by_grp.keys()):
            q_g = int(round(k * (source_weights.get(g, 0.0) / tot_w)))
            take = min(q_g, len(ordered_by_grp[g]), k - len(picked))
            if take > 0:
                picked.extend(ordered_by_grp[g][:take])
                used_g[g] = take

        # Pass 2: fill remainder from leftover candidates (prioritizing ZOMG+ if prio_zomg!)
        rem_need = k - len(picked)
        if rem_need > 0:
            leftovers: List[CandidateBaseRecord] = []
            for g in sorted(ordered_by_grp.keys()):
                leftovers.extend(ordered_by_grp[g][used_g[g] :])
            leftovers = _order_candidates(leftovers)
            picked.extend(leftovers[:rem_need])
        return picked

    for s in STRATA_ORDER:
        sel = _pick_from_list(by_s[s], stratum_targets[s], prio_zomg=(s == STRATUM_C))
        for r in sel:
            chosen.append(r)
            chosen_ids.add(r.h_base_inner)

    # Backfill if total_base still short due to a scarce stratum
    want_total = sum(stratum_targets.values())
    if len(chosen) < want_total:
        rem_pool = [r for r in pool if r.h_base_inner not in chosen_ids]
        extra = _pick_from_list(rem_pool, want_total - len(chosen), prio_zomg=True)
        chosen.extend(extra)

    return chosen


def write_consecutive_mirrored_archive(
    out_path: Path,
    split_name: str,
    base_records: List[CandidateBaseRecord],
    sim_hash: str,
    obs_dim: int,
    map_path: str,
    rng: np.random.Generator,
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """
    Shuffles `base_records` deterministically, then writes consecutive `[base_k, swapped_twin_k]`
    pairs into a `BTDBARCHv1` archive so BOTH the full archive and any even-length prefix
    have exact `0.0000` P0/P1 seat balance!
    """
    import btdb_env

    if base_records:
        perm = rng.permutation(len(base_records))
        ordered_bases = [base_records[int(i)] for i in perm]
    else:
        ordered_bases = []

    bucket_counts: Dict[str, int] = {nm: 0 for (_, _, nm) in ROUND_BUCKETS}
    strata_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    source_counts: Dict[str, int] = defaultdict(int)
    source_group_counts: Dict[str, int] = defaultdict(int)
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    ep_ids: Set[str] = set()

    for pair_idx, rec in enumerate(ordered_bases):
        ep_ids.add(rec.source_episode_id)
        for is_swapped, blob, snap_sha, inner_sha in (
            (False, rec.base_blob, rec.base_snap_sha256, rec.h_base_inner),
            (True, rec.swap_blob, rec.swap_snap_sha256, rec.h_swap_inner),
        ):
            bname = round_to_bucket(rec.round_num)
            if bname is not None:
                bucket_counts[bname] += 1
            strata_counts[rec.stratum] += 1
            source_counts[rec.source_label] += 1
            source_group_counts[rec.source_group] += 1
            records_meta.append(
                {
                    "round": int(rec.round_num),
                    "tick": int(rec.tick),
                    "source": str(rec.source_label),
                    "source_group": str(rec.source_group),
                    "stratum": str(rec.stratum),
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
        "episode_split_before_mirror": True,
        "consecutive_base_twin_pairs": True,
        "sim_hash": str(sim_hash),
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "obs_dim": int(obs_dim),
        "map_paths": [str(map_path)],
        "dfa_only": True,
        "unique_source_episodes": len(ep_ids),
        "base_pairs": len(ordered_bases),
        "swapped_twins": len(ordered_bases),
        "strata": strata_counts,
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


# =============================================================================
# Full Audit & Live Restore Symmetry Verification
# =============================================================================


def audit_archive(path: Path, expected_sim_hash: str) -> Dict[str, Any]:
    """
    Reloads `path` via `load_fork_archive`, asserts consecutive `[base, swapped_twin]`
    pairing, DFA-only integrity, inner deduplication, and computes exact per-stratum and
    starting-state summary statistics.
    """
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    assert str(hdr["sim_hash"]) == str(expected_sim_hash), "sim_hash mismatch in header!"
    metas = hdr["records_meta"]
    assert len(metas) == n, "records_meta length mismatch!"

    # Assert consecutive [base, twin] pairing
    for k in range(n // 2):
        m_b = metas[2 * k]
        m_t = metas[2 * k + 1]
        assert m_b["swapped_twin"] is False, f"Even index {2*k} is not base!"
        assert m_t["swapped_twin"] is True, f"Odd index {2*k+1} is not swapped_twin!"
        assert m_b["pair_idx"] == m_t["pair_idx"] == k, f"pair_idx mismatch at pair {k}!"
        assert m_b["source_episode_id"] == m_t["source_episode_id"], f"episode mismatch at pair {k}!"
        assert int(m_b["round"]) == int(m_t["round"]), f"round mismatch at pair {k}!"

    ep_ids: Set[str] = set()
    inner_hashes: Set[str] = set()
    rt_sha_keys: Set[Tuple[int, int, str]] = set()
    strata_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}

    metric_keys = (
        "cash", "lives", "net_worth", "farms_20_plus", "farms_30_plus",
        "brf_4x", "brf_42", "gz", "smfc", "sent_moab_hp_norm", "total_moab_hp_norm",
    )
    sums_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    sums_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}

    any_sent_moab_15 = 0
    any_sent_zomg_90 = 0
    any_total_moab_100 = 0
    p0_sent_moab_15 = 0
    p1_sent_moab_15 = 0
    p0_sent_zomg_90 = 0
    p1_sent_zomg_90 = 0
    stratum_sent_moab_15: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stratum_sent_zomg_90: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stratum_total_moab_100: Dict[str, int] = {s: 0 for s in STRATA_ORDER}

    for idx, snap in enumerate(snaps):
        meta = metas[idx]
        ep_ids.add(str(meta["source_episode_id"]))
        sname = str(meta["stratum"])
        strata_counts[sname] += 1

        blob = bytes(snap.to_bytes())
        _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(blob)
        st = json.loads(state_bytes)
        assert st.get("winner") is None, f"Finished game at index {idx}!"

        r = int(st["round"])
        tick = int(st["tick"])
        assert 18 <= r <= 28, f"Round {r} outside [18, 28] at index {idx}!"

        h_inner = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        rt_key = (r, tick, hashlib.sha256(blob).hexdigest())
        inner_hashes.add(h_inner)
        rt_sha_keys.add(rt_key)

        m0 = _player_metrics(st["players"][0])
        m1 = _player_metrics(st["players"][1])
        assert m0["non_dfa"] == 0 and m1["non_dfa"] == 0, f"Non-DFA tower at index {idx}!"

        for k in metric_keys:
            sums_p0[k] += m0[k]
            sums_p1[k] += m1[k]

        if m0["sent_moab_hp_norm"] >= 0.15:
            p0_sent_moab_15 += 1
        if m1["sent_moab_hp_norm"] >= 0.15:
            p1_sent_moab_15 += 1
        if m0["sent_moab_hp_norm"] >= 0.90:
            p0_sent_zomg_90 += 1
        if m1["sent_moab_hp_norm"] >= 0.90:
            p1_sent_zomg_90 += 1

        if max(m0["sent_moab_hp_norm"], m1["sent_moab_hp_norm"]) >= 0.15:
            any_sent_moab_15 += 1
            stratum_sent_moab_15[sname] += 1
        if max(m0["sent_moab_hp_norm"], m1["sent_moab_hp_norm"]) >= 0.90:
            any_sent_zomg_90 += 1
            stratum_sent_zomg_90[sname] += 1
        if max(m0["total_moab_hp_norm"], m1["total_moab_hp_norm"]) >= 1.0:
            any_total_moab_100 += 1
            stratum_total_moab_100[sname] += 1

    assert len(inner_hashes) == n, f"Inner hash dedup failed: {len(inner_hashes)} != {n}"
    assert len(rt_sha_keys) == n, f"(round,tick,sha) dedup failed: {len(rt_sha_keys)} != {n}"
    assert p0_sent_moab_15 == p1_sent_moab_15, "P0/P1 sent MOAB+ skew!"
    assert p0_sent_zomg_90 == p1_sent_zomg_90, "P0/P1 sent ZOMG+ skew!"

    means_per_player: Dict[str, float] = {}
    symmetry: Dict[str, Dict[str, float]] = {}
    max_abs_skew = 0.0
    for k in metric_keys:
        a0 = sums_p0[k] / n
        a1 = sums_p1[k] / n
        skew = abs(a0 - a1)
        assert skew < 1e-9, f"P0/P1 mirror skew on {k}: p0={a0} vs p1={a1}"
        max_abs_skew = max(max_abs_skew, skew)
        means_per_player[k] = round(0.5 * (a0 + a1), 4)
        symmetry[k] = {"p0_mean": round(a0, 4), "p1_mean": round(a1, 4), "abs_skew": round(skew, 8)}

    return {
        "path": str(path).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "sim_hash": str(hdr["sim_hash"]),
        "sim_physics_version": str(hdr.get("sim_physics_version", "unknown")),
        "num_records": n,
        "base_pairs": n // 2,
        "consecutive_base_twin_pairs_verified": True,
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "unique_round_tick_sha": len(rt_sha_keys),
        "strata": strata_counts,
        "source_groups": hdr.get("source_groups", {}),
        "sources": hdr.get("sources", {}),
        "mean_starting_per_player": means_per_player,
        "pct_sent_moab_ge_0_15_any_side": round(100.0 * any_sent_moab_15 / n, 2),
        "pct_sent_zomg_ge_0_90_any_side": round(100.0 * any_sent_zomg_90 / n, 2),
        "pct_total_moab_ge_1_00_any_side": round(100.0 * any_total_moab_100 / n, 2),
        "pct_sent_moab_ge_0_15_per_player": round(100.0 * p0_sent_moab_15 / n, 2),
        "pct_sent_zomg_ge_0_90_per_player": round(100.0 * p0_sent_zomg_90 / n, 2),
        "per_stratum_pressure_pct": {
            s: {
                "count": strata_counts[s],
                "sent_moab_ge_0_15_pct": round(100.0 * stratum_sent_moab_15[s] / max(strata_counts[s], 1), 2),
                "sent_zomg_ge_0_90_pct": round(100.0 * stratum_sent_zomg_90[s] / max(strata_counts[s], 1), 2),
                "total_moab_ge_1_00_pct": round(100.0 * stratum_total_moab_100[s] / max(strata_counts[s], 1), 2),
            }
            for s in STRATA_ORDER
        },
        "max_abs_seat_skew": round(max_abs_skew, 8),
        "symmetry_p0_p1": symmetry,
        "_ep_ids": ep_ids,
        "_inner_hashes": inner_hashes,
        "_rt_sha_keys": rt_sha_keys,
        "_snaps": snaps,
    }


def verify_live_twin_restore(data_dir: str, map_path: str, snaps: Sequence[Any]) -> Dict[str, Any]:
    """
    Restores consecutive pair `[snaps[0], snaps[1]]` into `VecOffsideEnv` and verifies exact
    P0<->P1 cash/lives/tower mirror equality in the live Rust engine!
    """
    import btdb_env

    assert len(snaps) >= 2
    env = btdb_env.VecOffsideEnv(
        data_dir, 2, 6, 36000, 0, 0.0, False, [map_path], 0, True, False, 12345
    )
    env.restore_env(0, snaps[0])
    env.restore_env(1, snaps[1])
    s0 = env.get_env_summary(0)
    s1 = env.get_env_summary(1)
    assert int(s0["round"]) == int(s1["round"]), f"Restore round mismatch: {s0} vs {s1}"
    assert s0["lives"][0] == s1["lives"][1] and s0["lives"][1] == s1["lives"][0], (
        f"Restore lives mirror mismatch: {s0['lives']} vs {s1['lives']}"
    )
    assert abs(float(s0["cash"][0]) - float(s1["cash"][1])) < 1e-3, (
        f"Restore cash mirror mismatch: {s0['cash']} vs {s1['cash']}"
    )
    assert abs(float(s0["cash"][1]) - float(s1["cash"][0])) < 1e-3, (
        f"Restore cash mirror mismatch: {s0['cash']} vs {s1['cash']}"
    )
    assert s0["num_towers"][0] == s1["num_towers"][1] and s0["num_towers"][1] == s1["num_towers"][0], (
        f"Restore tower count mirror mismatch: {s0['num_towers']} vs {s1['num_towers']}"
    )
    return {
        "live_restore_twin_pass": True,
        "sample_pair_round": int(s0["round"]),
        "base_cash": [round(float(x), 1) for x in s0["cash"]],
        "twin_cash": [round(float(x), 1) for x in s1["cash"]],
        "base_lives": list(s0["lives"]),
        "twin_lives": list(s1["lives"]),
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Harvest clean, episode-split, consecutive [base, swapped_twin] R18-R28 BRF + "
            "Stacked-ZOMG Offside fork archives (.btdbarch)."
        )
    )
    p.add_argument("--train-snaps", type=int, default=3000, help="Total mirrored train snapshots (even; default 3000 = 1500 pairs)")
    p.add_argument("--eval-snaps", type=int, default=600, help="Total mirrored eval snapshots (even; default 600 = 300 pairs)")
    p.add_argument("--seed", type=int, default=202605, help="Master deterministic RNG seed")
    p.add_argument("--out-train", default=OUT_TRAIN_DEFAULT, help="Output train .btdbarch path")
    p.add_argument("--out-eval", default=OUT_EVAL_DEFAULT, help="Output eval .btdbarch path")
    p.add_argument("--out-summary", default=OUT_SUMMARY_DEFAULT, help="Output audit summary JSON path")
    p.add_argument(
        "--sources",
        nargs="+",
        default=list(ALL_SOURCES),
        choices=list(ALL_SOURCES),
        help="Enabled harvest source groups (default: dfa_ref_mirror dfa_ref_vs_bots neural_vs_bots)",
    )
    p.add_argument("--neural-ckpt", default=NEURAL_CKPT_DEFAULT, help="Neural V5 checkpoint for `neural_vs_bots` source")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--map-path", default=MAP_PATH_DEFAULT)
    p.add_argument("--n-envs", type=int, default=64, help="Parallel envs per bot harvest batch (default 64)")
    p.add_argument("--neural-n-envs", type=int, default=32, help="Parallel envs for neural harvest batch (default 32)")
    p.add_argument("--max-steps", type=int, default=6000, help="Max macro steps per harvest pass (default 6000)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=54000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device for neural source (default auto)")
    p.add_argument(
        "--smoke",
        "--dry-smoke",
        dest="smoke",
        action="store_true",
        help="Tiny 12-snap end-to-end verification (8 train + 4 eval) in an auto-cleaned temp dir",
    )
    return p.parse_args(argv)


def _run_harvest(args: argparse.Namespace) -> int:
    import btdb_env

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(args.seed))

    train_snaps = int(args.train_snaps)
    eval_snaps = int(args.eval_snaps)
    if train_snaps <= 0 or train_snaps % 2 != 0:
        raise ValueError(f"--train-snaps must be a positive even integer, got {train_snaps}")
    if eval_snaps <= 0 or eval_snaps % 2 != 0:
        raise ValueError(f"--eval-snaps must be a positive even integer, got {eval_snaps}")

    train_base_target = train_snaps // 2
    eval_base_target = eval_snaps // 2
    total_base_target = train_base_target + eval_base_target
    eval_frac = float(eval_base_target) / float(total_base_target)

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    obs_dim = int(btdb_env.V5_OBS_DIM)

    # Normalize enabled source weights
    enabled_sources = list(dict.fromkeys(args.sources))
    neural_ckpt = Path(args.neural_ckpt)
    if SOURCE_NEURAL_BOTS in enabled_sources and not neural_ckpt.exists():
        print(
            f"[WARN] Neural checkpoint not found ({neural_ckpt}); disabling '{SOURCE_NEURAL_BOTS}' source.",
            file=sys.stderr,
            flush=True,
        )
        enabled_sources = [s for s in enabled_sources if s != SOURCE_NEURAL_BOTS]
    if not enabled_sources:
        raise ValueError("No valid harvest sources enabled!")

    raw_w = {s: DEFAULT_SOURCE_WEIGHTS[s] for s in enabled_sources}
    w_sum = sum(raw_w.values())
    source_weights = {s: raw_w[s] / w_sum for s in enabled_sources}

    train_s_targets = allocate_stratum_targets(train_base_target)
    eval_s_targets = allocate_stratum_targets(eval_base_target)
    total_s_targets = {s: train_s_targets[s] + eval_s_targets[s] for s in STRATA_ORDER}

    # Over-collect buffer so episode-level split + ZOMG+ prioritization always hit exact quotas!
    over_mult = 2.0 if not args.smoke else 3.0
    harvest_s_totals = {
        s: max(4 if args.smoke else 20, int(math.ceil(total_s_targets[s] * (over_mult * (1.35 if s == STRATUM_C else 1.0)))))
        for s in STRATA_ORDER
    }

    print(
        f"[HARVEST-R18-28] sim_hash={sim_hash_val} ({phys_ver}) | map={args.map_path}\n"
        f"  targets: train={train_snaps} ({train_base_target} pairs: {train_s_targets}) | "
        f"eval={eval_snaps} ({eval_base_target} pairs: {eval_s_targets})\n"
        f"  sources: { {k: round(v, 3) for k, v in source_weights.items()} } | "
        f"smoke={bool(args.smoke)} | seed={args.seed}",
        flush=True,
    )

    candidates: List[CandidateBaseRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[int, int, str]] = set()
    n_envs_bot = int(args.n_envs)
    n_envs_neu = int(args.neural_n_envs)
    max_steps = int(args.max_steps)
    max_per_ep = 1 if args.smoke else 2
    seed_cursor = int(args.seed) * 13 + 101

    def _scale_caps(frac: float, floor_val: int = 1) -> Dict[str, int]:
        return {s: max(floor_val, int(math.ceil(harvest_s_totals[s] * frac))) for s in STRATA_ORDER}

    # -------------------------------------------------------------------------
    # Source 1 (~45%): DfaReferenceBot (P0) vs DfaReferenceBot (mode=26 P1)
    # -------------------------------------------------------------------------
    if SOURCE_DFA_MIRROR in source_weights:
        w1 = source_weights[SOURCE_DFA_MIRROR]
        # Split between early-unlock (R18-R21) for Stratum A/B and deep-unlock (R22-R26) for Stratum B/C
        _harvest_dfa_ref_matchup(
            data_dir=args.data_dir, map_path=args.map_path, p1_mode=26,
            source_group=SOURCE_DFA_MIRROR, source_label="DfaRef_vs_DfaRef_early",
            lock_profile="early",
            records=candidates, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
            local_caps=_scale_caps(w1 * 0.55),
            n_envs=n_envs_bot, max_steps=max_steps, frame_skip=args.frame_skip,
            max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
            max_per_ep_stratum=max_per_ep,
        )
        seed_cursor += 37
        _harvest_dfa_ref_matchup(
            data_dir=args.data_dir, map_path=args.map_path, p1_mode=26,
            source_group=SOURCE_DFA_MIRROR, source_label="DfaRef_vs_DfaRef_deep",
            lock_profile="deep",
            records=candidates, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
            local_caps=_scale_caps(w1 * 0.65),
            n_envs=n_envs_bot, max_steps=max_steps, frame_skip=args.frame_skip,
            max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
            max_per_ep_stratum=max_per_ep,
        )
        seed_cursor += 37

    # -------------------------------------------------------------------------
    # Source 2 (~35%): DfaReferenceBot (P0) vs Grandmaster (21) & ProFarm (5)
    # -------------------------------------------------------------------------
    if SOURCE_DFA_BOTS in source_weights:
        w2 = source_weights[SOURCE_DFA_BOTS]
        sub_jobs = [
            (21, "DfaRef_vs_GM_early", "early", w2 * 0.28),
            (21, "DfaRef_vs_GM_deep", "deep", w2 * 0.42),
            (5, "DfaRef_vs_ProFarm_early", "early", w2 * 0.22),
            (5, "DfaRef_vs_ProFarm_deep", "deep", w2 * 0.30),
        ]
        for p1m, lbl, lprof, frac in sub_jobs:
            _harvest_dfa_ref_matchup(
                data_dir=args.data_dir, map_path=args.map_path, p1_mode=p1m,
                source_group=SOURCE_DFA_BOTS, source_label=lbl,
                lock_profile=lprof,
                records=candidates, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(frac),
                n_envs=n_envs_bot, max_steps=max_steps, frame_skip=args.frame_skip,
                max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                max_per_ep_stratum=max_per_ep,
            )
            seed_cursor += 37

    # -------------------------------------------------------------------------
    # Source 3 (~20%): Neural `farm_s2_combat` (P0) vs DfaRef (26) / GM (21)
    # -------------------------------------------------------------------------
    if SOURCE_NEURAL_BOTS in source_weights:
        w3 = source_weights[SOURCE_NEURAL_BOTS]
        neu_jobs = [
            (26, "farm_s2_vs_DfaRef", w3 * 0.55),
            (21, "farm_s2_vs_GM", w3 * 0.55),
        ]
        # In smoke mode run one fast matchup to keep runtime ~5s on CPU
        if args.smoke:
            neu_jobs = [(21, "farm_s2_vs_GM", w3)]
        for p1m, lbl, frac in neu_jobs:
            _harvest_neural_vs_bot(
                ckpt_path=neural_ckpt,
                data_dir=args.data_dir,
                map_path=args.map_path,
                p1_mode=p1m,
                source_group=SOURCE_NEURAL_BOTS,
                source_label=lbl,
                records=candidates,
                seen_inner=seen_inner,
                seen_rt_sha=seen_rt_sha,
                local_caps=_scale_caps(frac),
                n_envs=n_envs_neu,
                max_steps=max_steps if not args.smoke else min(max_steps, 2600),
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                seed=seed_cursor,
                rng=rng,
                device_str=args.device,
                max_per_ep_stratum=max_per_ep,
            )
            seed_cursor += 37

    # -------------------------------------------------------------------------
    # Automatic Top-Up Pass if any stratum is below 1.25x target (e.g. Stratum C!)
    # -------------------------------------------------------------------------
    have_by_s = {s: sum(1 for r in candidates if r.stratum == s) for s in STRATA_ORDER}
    min_need_by_s = {
        s: max(total_s_targets[s] + (2 if args.smoke else 16), int(math.ceil(total_s_targets[s] * 1.25)))
        for s in STRATA_ORDER
    }
    short_by_s = {s: max(0, min_need_by_s[s] - have_by_s[s]) for s in STRATA_ORDER}
    if any(v > 0 for v in short_by_s.values()):
        print(f"  [TOP-UP] Stratum shortfall {short_by_s}; running deep late-game top-up passes...", flush=True)
        topup_jobs: List[Tuple[int, str, str, str]] = []
        if SOURCE_DFA_BOTS in source_weights:
            topup_jobs.append((21, SOURCE_DFA_BOTS, "DfaRef_vs_GM_topup", "deep"))
            topup_jobs.append((5, SOURCE_DFA_BOTS, "DfaRef_vs_ProFarm_topup", "deep"))
        if SOURCE_DFA_MIRROR in source_weights:
            topup_jobs.append((26, SOURCE_DFA_MIRROR, "DfaRef_vs_DfaRef_topup", "deep"))
        if not topup_jobs:
            topup_jobs.append((21, SOURCE_DFA_BOTS, "DfaRef_vs_GM_topup", "deep"))

        for p1m, grp, lbl, lprof in topup_jobs:
            have_by_s = {s: sum(1 for r in candidates if r.stratum == s) for s in STRATA_ORDER}
            short_by_s = {s: max(0, min_need_by_s[s] - have_by_s[s]) for s in STRATA_ORDER}
            if all(v == 0 for v in short_by_s.values()):
                break
            _harvest_dfa_ref_matchup(
                data_dir=args.data_dir, map_path=args.map_path, p1_mode=p1m,
                source_group=grp, source_label=lbl, lock_profile=lprof,
                records=candidates, seen_inner=seen_inner, seen_rt_sha=seen_rt_sha,
                local_caps=short_by_s,
                n_envs=n_envs_bot, max_steps=int(max_steps * 1.25), frame_skip=args.frame_skip,
                max_ticks=args.max_ticks, seed=seed_cursor, rng=rng,
                max_per_ep_stratum=max_per_ep + 1,
            )
            seed_cursor += 37

    raw_by_s = {s: sum(1 for r in candidates if r.stratum == s) for s in STRATA_ORDER}
    raw_eps = {r.source_episode_id for r in candidates}
    raw_c_zomg = sum(1 for r in candidates if r.stratum == STRATUM_C and r.is_zomg_priority)
    print(
        f"\n[HARVEST-POOL] {len(candidates)} unique base states across {len(raw_eps)} episodes | "
        f"strata={raw_by_s} | Stratum C ZOMG+={raw_c_zomg}",
        flush=True,
    )
    if len(candidates) < total_base_target:
        raise RuntimeError(
            f"Insufficient harvested base states ({len(candidates)}) for target {total_base_target} "
            f"(train_base={train_base_target} + eval_base={eval_base_target}). Increase --max-steps or --n-envs."
        )

    # -------------------------------------------------------------------------
    # Strict Episode-Level Train/Eval Split BEFORE Mirroring!
    # -------------------------------------------------------------------------
    train_pool, eval_pool, train_eps, eval_eps = split_episodes_disjoint(candidates, eval_frac, rng)
    assert train_eps.isdisjoint(eval_eps), "Episode leakage detected between train and eval splits!"

    train_base = select_stratified_base(train_pool, train_s_targets, source_weights, rng)
    eval_base = select_stratified_base(eval_pool, eval_s_targets, source_weights, rng)

    if len(train_base) != train_base_target:
        raise RuntimeError(
            f"Train split yielded {len(train_base)} base states != target {train_base_target} "
            f"(train_pool={len(train_pool)}, eval_pool={len(eval_pool)})"
        )
    if len(eval_base) != eval_base_target:
        raise RuntimeError(
            f"Eval split yielded {len(eval_base)} base states != target {eval_base_target} "
            f"(train_pool={len(train_pool)}, eval_pool={len(eval_pool)})"
        )

    out_train = Path(args.out_train)
    out_eval = Path(args.out_eval)
    out_summary = Path(args.out_summary)

    write_consecutive_mirrored_archive(
        out_train, "train", train_base, sim_hash_val, obs_dim, args.map_path, rng
    )
    write_consecutive_mirrored_archive(
        out_eval, "eval", eval_base, sim_hash_val, obs_dim, args.map_path, rng
    )

    # -------------------------------------------------------------------------
    # Hard Verification: Reload, Zero-Leakage, Mirror Balance & Live Restore
    # -------------------------------------------------------------------------
    train_audit = audit_archive(out_train, sim_hash_val)
    eval_audit = audit_archive(out_eval, sim_hash_val)

    ep_overlap = train_audit["_ep_ids"] & eval_audit["_ep_ids"]
    inner_overlap = train_audit["_inner_hashes"] & eval_audit["_inner_hashes"]
    rt_overlap = train_audit["_rt_sha_keys"] & eval_audit["_rt_sha_keys"]

    assert len(ep_overlap) == 0, f"LEAKAGE: {len(ep_overlap)} shared episode_ids!"
    assert len(inner_overlap) == 0, f"LEAKAGE: {len(inner_overlap)} shared inner state hashes!"
    assert len(rt_overlap) == 0, f"LEAKAGE: {len(rt_overlap)} shared (round,tick,sha) keys!"
    assert train_audit["num_records"] == train_snaps
    assert eval_audit["num_records"] == eval_snaps

    live_restore_train = verify_live_twin_restore(args.data_dir, args.map_path, train_audit["_snaps"])
    live_restore_eval = verify_live_twin_restore(args.data_dir, args.map_path, eval_audit["_snaps"])

    def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    summary = {
        "timestamp_utc": _utc_now(),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "sim_hash": sim_hash_val,
        "sim_physics_version": phys_ver,
        "obs_dim": obs_dim,
        "map_path": str(args.map_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "source_weights": {k: round(v, 4) for k, v in source_weights.items()},
        "raw_harvest_pool": {
            "total_unique_base_states": len(candidates),
            "total_unique_episodes": len(raw_eps),
            "train_split_episodes": len(train_eps),
            "eval_split_episodes": len(eval_eps),
            "raw_strata_base": raw_by_s,
            "raw_stratum_c_zomg_priority": int(raw_c_zomg),
        },
        "anti_leakage": {
            "episode_split_before_mirror": True,
            "shared_episode_ids": len(ep_overlap),
            "shared_inner_state_hashes": len(inner_overlap),
            "shared_round_tick_sha_keys": len(rt_overlap),
            "zero_leakage_pass": True,
        },
        "live_twin_restore_check": {
            "train": live_restore_train,
            "eval": live_restore_eval,
        },
        "train": _strip_private(train_audit),
        "eval": _strip_private(eval_audit),
    }

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    tmp_s = out_summary.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_s, out_summary)

    # Concise, comprehensive stdout audit report
    print("\n================ R18-R28 BRF + STACKED-ZOMG ARCHIVE AUDIT ================", flush=True)
    print(f"  sim_hash : {sim_hash_val} ({phys_ver})", flush=True)
    for tag, aud in (("TRAIN", train_audit), ("EVAL ", eval_audit)):
        mp = aud["mean_starting_per_player"]
        print(
            f"  [{tag}] {aud['path']} ({aud['size_mb']:.3f} MB) | "
            f"snaps={aud['num_records']} ({aud['base_pairs']} consecutive [base, twin] pairs) | "
            f"eps={aud['unique_source_episodes']} | max_seat_skew={aud['max_abs_seat_skew']:.6f}",
            flush=True,
        )
        print(f"          strata        : {aud['strata']}", flush=True)
        print(
            f"          mean starting : 2-0+={mp['farms_20_plus']:.2f} | 3-0+={mp['farms_30_plus']:.2f} | "
            f"BRF(4-x)={mp['brf_4x']:.2f} (4-2={mp['brf_42']:.2f}) | GZ={mp['gz']:.2f} | "
            f"SMFC={mp['smfc']:.2f} | cash=${mp['cash']:.0f}",
            flush=True,
        )
        print(
            f"          pressure      : Sent MOAB+(>=0.15)={aud['pct_sent_moab_ge_0_15_any_side']:.1f}% "
            f"(per-seat {aud['pct_sent_moab_ge_0_15_per_player']:.1f}%) | "
            f"Sent ZOMG+(>=0.90)={aud['pct_sent_zomg_ge_0_90_any_side']:.1f}% | "
            f"Total MOAB+(>=1.0)={aud['pct_total_moab_ge_1_00_any_side']:.1f}%",
            flush=True,
        )
        print(f"          source_groups : {aud['source_groups']}", flush=True)
    print(
        f"  [HYGIENE] shared_ep_ids={len(ep_overlap)} | shared_inner_hashes={len(inner_overlap)} | "
        f"shared_rt_sha={len(rt_overlap)} | live_twin_restore=PASS",
        flush=True,
    )
    print(f"  [SUMMARY] {out_summary} ({time.perf_counter() - t0:.1f}s)", flush=True)
    print("==========================================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="r18_28_smoke_"))
        try:
            args.train_snaps = 8   # 4 base + 4 twins
            args.eval_snaps = 4    # 2 base + 2 twins (total = 12 snaps)
            args.n_envs = min(int(args.n_envs), 16)
            args.neural_n_envs = min(int(args.neural_n_envs), 4)
            args.max_steps = min(int(args.max_steps), 4200)
            args.out_train = str(tmp_dir / "smoke_train.btdbarch")
            args.out_eval = str(tmp_dir / "smoke_eval.btdbarch")
            args.out_summary = str(tmp_dir / "smoke_summary.json")
            rc = _run_harvest(args)
            print(f"[SMOKE-PASS] Cleaning up temporary directory: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return _run_harvest(args)


if __name__ == "__main__":
    raise SystemExit(main())
