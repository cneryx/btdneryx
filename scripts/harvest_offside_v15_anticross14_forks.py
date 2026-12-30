"""
Offside-Farm Stage 15.0B — `R11.0-R15.8` Anti-Cross14 (`exp_farm14_cross` Liquidation Rainbow
& `r16_s6_counter_b` CamoRegrowRainbow) Fork Archive Harvester
(`scripts/harvest_offside_v15_anticross14_forks.py`).

Harvests a clean, exact mirror-balanced (`[base, swapped_twin]` consecutive pairs),
canonical `sim_hash`-matched (`1978f5d7...`) Offside (`data/maps/offside.toml`) `BTDBARCHv1`
archive covering Stage-14 defenders against Stage-14 cross/self exploiters and legacy
`r16_s6_counter_b` across `R11.0-R15.8` with smart zero-stall routing.

Output files:
  - `data/fork_archives/offside_v2026_15_r11_16_anticross14_train.btdbarch`
    (default `--num-snaps 2400` = 1,200 base + 1,200 swapped twins)
  - `logs/offside_farm_s15/harvest_v15_summary.json`

Attackers (100% = 1,200 base pairs = 2,400 snaps):
  1. `exp_farm14_cross` (`checkpoints_offside_farm_s14/exp_farm14_cross/latest.pt`, `decoupled_v1`, `wait1_only=True`):
     65% (780 pairs = 1,560 snaps)
  2. `r16_s6_counter_b` (`checkpoints_offside_farm_s14/league_core_14/r16_s6_counter_b.pt`, `flat`, `wait1_only=False`):
     20% (240 pairs = 480 snaps) — runs via split `set_wait1_only_split(True, False)`!
  3. `exp_farm14_self` (`checkpoints_offside_farm_s14/exp_farm14_self/latest.pt`, `decoupled_v1`, `wait1_only=True`):
     15% (180 pairs = 360 snaps, routed strictly to Strata 1, 2, 4)

Defenders (100% canonical `decoupled_v1`, `wait1_only=True`, `forbid_subbrf_farm_p2=False`):
  1. `farm_s14_counter`          (`checkpoints_offside_farm_s14/farm_s14_counter/ckpt_u750.pt`, farmer):              35% (420 pairs)
  2. `farm_s14_wB`               (`checkpoints_offside_farm_s14/farm_s14_wB/ckpt_u700.pt`, farmer):                   25% (300 pairs)
  3. `farm_s14_flagship`         (`checkpoints_offside_farm_s14/farm_s14_flagship/ckpt_u750.pt`, farmer):             15% (180 pairs)
  4. `offside_s14_jugg_defender` (`checkpoints_offside_farm_s14/offside_s14_jugg_defender/ckpt_u450.pt`, jugg):       15% (180 pairs)
  5. `offside_s12_rush_defender` (`checkpoints_offside_farm_s14/league_core_14/offside_s12_rush_defender.pt`, rush):  10% (120 pairs)

4-Stratum Round Allocation (`R11.0-R15.8`, DFA-only, both players `lives >= 40`):
  1. `r11_boosted_zebra_bait`        (25% = 600 snaps = 300 pairs): R11, elapsed [0.5..12.0]s (farmer defenders require `def_farms >= 1`)
  2. `r12_pre_liquidation_setup`     (20% = 480 snaps = 240 pairs): R12, elapsed [0.5..12.0]s
  3. `r13_liquidation_rainbow_allin` (35% = 840 snaps = 420 pairs): R13, elapsed [0.2..13.5]s
  4. `r14_15_second_wave_and_punish` (20% = 480 snaps = 240 pairs): R14-R15, elapsed [0.2..14.0]s
     (graceful R13.5-R14.5 fallback if any cell is scarce)

Zero-Stall Routing:
  - Stratum 4 (`R14-R15`) is routed exclusively to `farm_s14_counter` (55% = 132 pairs) + `farm_s14_wB` (45% = 108 pairs).
  - `farm_s14_flagship`, `offside_s14_jugg_defender`, and `offside_s12_rush_defender` are routed exclusively to Strata 1-3 (`R11-R13`).
  - `exp_farm14_self` is routed exclusively to Strata 1, 2, 4 (0 quota in Stratum 3).

Usage:
  .venv/Scripts/python.exe scripts/harvest_offside_v15_anticross14_forks.py --device cuda --n-envs 128
  .venv/Scripts/python.exe scripts/harvest_offside_v15_anticross14_forks.py --device cuda --n-envs 64 --smoke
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

from scripts.build_fork_archive import (
    ARCHIVE_MAGIC,
    ROUND_BUCKETS,
    load_fork_archive,
    round_to_bucket,
)

# =============================================================================
# Constants, Agent Specs & 4-Stratum Routing Specification
# =============================================================================

DATA_DIR_DEFAULT = "data"
MAP_PATH_DEFAULT = "data/maps/offside.toml"
OUT_ARCHIVE_DEFAULT = "data/fork_archives/offside_v2026_15_r11_16_anticross14_train.btdbarch"
OUT_SUMMARY_DEFAULT = "logs/offside_farm_s15/harvest_v15_summary.json"
EXPECTED_SIM_HASH_DEFAULT = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"

ENV_SNAP_MAGIC = b"BTDBSNAP\x01"
SWAP_RNG_XOR = 0x9E3779B97F4A7C15
DFA_TOWER_KINDS = frozenset({"DartMonkey", "BananaFarm", "MonkeyAce"})
HIGH_RUSH_BLOON_KINDS = frozenset({"Rainbow", "Ceramic"})
ZEBRA_BLOON_KINDS = frozenset({"Zebra"})
LEAD_BLOON_KINDS = frozenset({"Lead"})
RUSH_BLOON_KINDS = frozenset({"Rainbow", "Ceramic", "Zebra", "Lead", "White", "Black"})

MIN_LIVES = 40.0
R11_MIN_ELAPSED_S = 0.5
R11_MAX_ELAPSED_S = 12.0
R12_MIN_ELAPSED_S = 0.5
R12_MAX_ELAPSED_S = 12.0
R13_MIN_ELAPSED_S = 0.2
R13_MAX_ELAPSED_S = 13.5
R14_15_MIN_ELAPSED_S = 0.2
R14_15_MAX_ELAPSED_S = 14.0
R13_FALLBACK_MIN_ELAPSED_S = 7.0  # R13.5+ fallback window for scarce S4 cells

STRATUM_R11 = "r11_boosted_zebra_bait"
STRATUM_R12 = "r12_pre_liquidation_setup"
STRATUM_R13 = "r13_liquidation_rainbow_allin"
STRATUM_R14_15 = "r14_15_second_wave_and_punish"

STRATA_ORDER: Tuple[str, ...] = (
    STRATUM_R11,
    STRATUM_R12,
    STRATUM_R13,
    STRATUM_R14_15,
)
STRATA_WEIGHTS: Dict[str, float] = {
    STRATUM_R11: 0.25,     # 300 pairs = 600 snaps
    STRATUM_R12: 0.20,     # 240 pairs = 480 snaps
    STRATUM_R13: 0.35,     # 420 pairs = 840 snaps
    STRATUM_R14_15: 0.20,  # 240 pairs = 480 snaps
}
VALID_ARCHIVE_ROUNDS = frozenset({11, 12, 13, 14, 15})


@dataclass(frozen=True)
class DefenderSpec:
    label: str
    ckpt_path: str
    weight: float
    is_farmer: bool
    wait1_only: bool = True
    expected_encoder: str = "decoupled_v1"
    allow_hash_mismatch: bool = False


@dataclass(frozen=True)
class AttackerSpec:
    label: str
    ckpt_path: str
    weight: float
    wait1_only: bool = True
    expected_encoder: str = "decoupled_v1"
    allow_hash_mismatch: bool = False


DEFENDER_SPECS: Tuple[DefenderSpec, ...] = (
    DefenderSpec(
        label="farm_s14_counter",
        ckpt_path="checkpoints_offside_farm_s14/farm_s14_counter/ckpt_u750.pt",
        weight=0.35,
        is_farmer=True,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
    DefenderSpec(
        label="farm_s14_wB",
        ckpt_path="checkpoints_offside_farm_s14/farm_s14_wB/ckpt_u700.pt",
        weight=0.25,
        is_farmer=True,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
    DefenderSpec(
        label="farm_s14_flagship",
        ckpt_path="checkpoints_offside_farm_s14/farm_s14_flagship/ckpt_u750.pt",
        weight=0.15,
        is_farmer=True,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
    DefenderSpec(
        label="offside_s14_jugg_defender",
        ckpt_path="checkpoints_offside_farm_s14/offside_s14_jugg_defender/ckpt_u450.pt",
        weight=0.15,
        is_farmer=False,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
    DefenderSpec(
        label="offside_s12_rush_defender",
        ckpt_path="checkpoints_offside_farm_s14/league_core_14/offside_s12_rush_defender.pt",
        weight=0.10,
        is_farmer=False,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
)

ATTACKER_SPECS: Tuple[AttackerSpec, ...] = (
    AttackerSpec(
        label="exp_farm14_cross",
        ckpt_path="checkpoints_offside_farm_s14/exp_farm14_cross/latest.pt",
        weight=0.65,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
    AttackerSpec(
        label="r16_s6_counter_b",
        ckpt_path="checkpoints_offside_farm_s14/league_core_14/r16_s6_counter_b.pt",
        weight=0.20,
        wait1_only=False,
        expected_encoder="flat",
        allow_hash_mismatch=True,
    ),
    AttackerSpec(
        label="exp_farm14_self",
        ckpt_path="checkpoints_offside_farm_s14/exp_farm14_self/latest.pt",
        weight=0.15,
        wait1_only=True,
        expected_encoder="decoupled_v1",
        allow_hash_mismatch=False,
    ),
)

DEFENDER_BY_LABEL: Dict[str, DefenderSpec] = {d.label: d for d in DEFENDER_SPECS}
ATTACKER_BY_LABEL: Dict[str, AttackerSpec] = {a.label: a for a in ATTACKER_SPECS}

# Exact Attacker x Stratum base weights (fractions of total_base_target = 1,200 pairs):
#   Row sums (Attackers): exp_farm14_cross = 780/1200 (65%), r16_s6_counter_b = 240/1200 (20%), exp_farm14_self = 180/1200 (15%)
#   Col sums (Strata):    S1 = 300/1200 (25%), S2 = 240/1200 (20%), S3 = 420/1200 (35%), S4 = 240/1200 (20%)
#   `exp_farm14_self` has 0 quota in Stratum 3 (routed strictly to Strata 1, 2, 4).
ATTACKER_STRATUM_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    STRATUM_R11: [
        ("exp_farm14_cross", 200.0 / 300.0),
        ("r16_s6_counter_b", 40.0 / 300.0),
        ("exp_farm14_self", 60.0 / 300.0),
    ],
    STRATUM_R12: [
        ("exp_farm14_cross", 160.0 / 240.0),
        ("r16_s6_counter_b", 40.0 / 240.0),
        ("exp_farm14_self", 40.0 / 240.0),
    ],
    STRATUM_R13: [
        ("exp_farm14_cross", 300.0 / 420.0),
        ("r16_s6_counter_b", 120.0 / 420.0),
    ],
    STRATUM_R14_15: [
        ("exp_farm14_cross", 120.0 / 240.0),
        ("r16_s6_counter_b", 40.0 / 240.0),
        ("exp_farm14_self", 80.0 / 240.0),
    ],
}

# Exact Defender weights per stratum group:
#   - Stratum 4 (20% = 240 pairs): EXCLUSIVELY `farm_s14_counter` (55% = 132) + `farm_s14_wB` (45% = 108)
#   - Strata 1-3 (80% = 960 pairs):
#       `farm_s14_counter`:          288 / 960 = 0.3000  (total 288 + 132 = 420 = 35.0%)
#       `farm_s14_wB`:               192 / 960 = 0.2000  (total 192 + 108 = 300 = 25.0%)
#       `farm_s14_flagship`:         180 / 960 = 0.1875  (total 180 +   0 = 180 = 15.0%)
#       `offside_s14_jugg_defender`: 180 / 960 = 0.1875  (total 180 +   0 = 180 = 15.0%)
#       `offside_s12_rush_defender`: 120 / 960 = 0.1250  (total 120 +   0 = 120 = 10.0%)
S123_DEFENDER_WEIGHTS: List[Tuple[str, float]] = [
    ("farm_s14_counter", 0.3000),
    ("farm_s14_wB", 0.2000),
    ("farm_s14_flagship", 0.1875),
    ("offside_s14_jugg_defender", 0.1875),
    ("offside_s12_rush_defender", 0.1250),
]
S4_DEFENDER_WEIGHTS: List[Tuple[str, float]] = [
    ("farm_s14_counter", 0.55),
    ("farm_s14_wB", 0.45),
]


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _round_to_stratum_hint(r: int) -> Optional[str]:
    if r == 11:
        return STRATUM_R11
    if r == 12:
        return STRATUM_R12
    if r == 13:
        return STRATUM_R13
    if r in (14, 15):
        return STRATUM_R14_15
    return None


# =============================================================================
# Snapshot Parsing, Exact P0<->P1 Swapping & Anti-Cross14 Classification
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
    Uses `btdb_env.swap_snapshot_bytes` if exposed, otherwise swaps `players[0] <-> players[1]`
    (and `winner`) inside `BTDBSNAP\\x01` and validates via `btdb_env.EnvSnapshot.from_bytes`.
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
    eco = float(p.get("eco", 0.0))
    total_sent_cost = float(p.get("total_sent_cost", 0.0))
    bloon_boost_active_s = float(p.get("bloon_boost_active_s", 0.0))
    tower_boost_active_s = float(p.get("tower_boost_active_s", 0.0))
    tower_boosts_left = float(p.get("tower_boosts_left", 0))
    inv = 0.0
    n_farms = 0
    n_farm_20 = 0
    n_farm_30 = 0
    n_jug = 0
    n_jug_42 = 0
    n_spult = 0
    n_trip = 0
    n_smfc = 0
    n_ace = 0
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
        elif kind == "DartMonkey":
            if p1 >= 4:
                n_jug += 1
                if p2 >= 2:
                    n_jug_42 += 1
            elif p1 >= 3:
                n_spult += 1
            if p2 >= 4:
                n_smfc += 1
            elif p2 >= 3:
                n_trip += 1
        elif kind == "MonkeyAce":
            n_ace += 1

    sent_high_rush = 0
    sent_zebra = 0
    sent_lead = 0
    sent_rush_all = 0
    sent_boosted_rush = 0
    sent_camo_regrow = 0
    sent_camo_or_regrow = 0
    for b in p.get("bloons", []):
        if bool(b.get("is_sent", False)):
            bk = str(b.get("kind", ""))
            orig_bk = str(b.get("original_kind", bk))
            is_boosted = bool(b.get("boosted", False))
            is_camo = bool(b.get("camo", False))
            is_regrow = bool(b.get("regrow", False))
            if is_camo and is_regrow:
                sent_camo_regrow += 1
            if is_camo or is_regrow:
                sent_camo_or_regrow += 1
            if bk in HIGH_RUSH_BLOON_KINDS or orig_bk in HIGH_RUSH_BLOON_KINDS:
                sent_high_rush += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in ZEBRA_BLOON_KINDS or orig_bk in ZEBRA_BLOON_KINDS:
                sent_zebra += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in LEAD_BLOON_KINDS or orig_bk in LEAD_BLOON_KINDS:
                sent_lead += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in RUSH_BLOON_KINDS or orig_bk in RUSH_BLOON_KINDS:
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1

    inc_list = p.get("incoming_sends", [])
    incoming_sends = len(inc_list)
    queued_camo_regrow = 0
    for s in inc_list:
        if bool(s.get("camo", False)) and bool(s.get("regrow", False)):
            queued_camo_regrow += 1

    return {
        "cash": cash,
        "lives": lives,
        "eco": eco,
        "net_worth": cash + inv,
        "total_sent_cost": total_sent_cost,
        "bloon_boost_active_s": bloon_boost_active_s,
        "tower_boost_active_s": tower_boost_active_s,
        "tower_boosts_left": tower_boosts_left,
        "farms": float(n_farms),
        "farms_20_plus": float(n_farm_20),
        "farms_30_plus": float(n_farm_30),
        "jugg": float(n_jug),
        "jugg_42": float(n_jug_42),
        "spult": float(n_spult),
        "trip": float(n_trip),
        "smfc": float(n_smfc),
        "ace": float(n_ace),
        "sent_high_rush": float(sent_high_rush),
        "sent_zebra": float(sent_zebra),
        "sent_lead": float(sent_lead),
        "sent_rush_all": float(sent_rush_all),
        "sent_boosted_rush": float(sent_boosted_rush),
        "sent_camo_regrow": float(sent_camo_regrow + queued_camo_regrow),
        "sent_camo_or_regrow": float(sent_camo_or_regrow + queued_camo_regrow),
        "incoming_sends": float(incoming_sends),
        "non_dfa": float(non_dfa),
    }


def classify_anticross14_state(
    state_dict: Dict[str, Any],
    *,
    defender_seat: int = 0,
    defender_is_farmer: bool = True,
    min_lives: float = MIN_LIVES,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Validates DFA-only, live-both (`lives >= min_lives`), and R11.0-R15.8 Stage-15 anti-cross14 criteria.
    `defender_seat` is 0 (P0=Defender, P1=Attacker).
    Returns `(stratum_name_or_None, metrics)`.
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

    if m0["lives"] < min_lives or m1["lives"] < min_lives:
        return None, {}

    def_m = m1 if defender_seat == 1 else m0
    atk_m = m0 if defender_seat == 1 else m1

    rnd = int(state_dict.get("round", 0))
    el_s = float(state_dict.get("round_elapsed_s", 0.0))

    # Active play sanity guard (allows full-liquidation attackers via `total_sent_cost`)
    min_def_nw = 1500.0 if rnd == 11 else 2000.0
    min_atk_act = 1200.0 if rnd == 11 else 1600.0
    if def_m["net_worth"] < min_def_nw:
        return None, {}
    if (atk_m["net_worth"] + atk_m["total_sent_cost"]) < min_atk_act:
        return None, {}

    def_high_rush = def_m["sent_high_rush"]
    def_zebra = def_m["sent_zebra"]
    def_lead = def_m["sent_lead"]
    def_rush_all = def_m["sent_rush_all"]
    def_boosted_rush = def_m["sent_boosted_rush"]
    def_camo_regrow = def_m["sent_camo_regrow"]
    def_camo_or_regrow = def_m["sent_camo_or_regrow"]
    def_inc = def_m["incoming_sends"]
    atk_bb_active = 1.0 if (atk_m["bloon_boost_active_s"] > 0.0 or def_boosted_rush > 0.0) else 0.0
    has_active_rush = (def_rush_all > 0.0) or (def_inc > 0.0) or (def_camo_or_regrow > 0.0)

    metrics = {
        "round": float(rnd),
        "round_elapsed_s": el_s,
        "def_farms": def_m["farms"],
        "def_farms_20_plus": def_m["farms_20_plus"],
        "def_farms_30_plus": def_m["farms_30_plus"],
        "def_jugg": def_m["jugg"],
        "def_jugg_42": def_m["jugg_42"],
        "def_smfc": def_m["smfc"],
        "def_ace": def_m["ace"],
        "def_cash": def_m["cash"],
        "def_eco": def_m["eco"],
        "def_nw": def_m["net_worth"],
        "def_tb_left": def_m["tower_boosts_left"],
        "atk_cash": atk_m["cash"],
        "atk_nw": atk_m["net_worth"],
        "atk_total_sent_cost": atk_m["total_sent_cost"],
        "def_sent_high_rush": def_high_rush,
        "def_sent_zebra": def_zebra,
        "def_sent_lead": def_lead,
        "def_sent_rush_all": def_rush_all,
        "def_sent_boosted_rush": def_boosted_rush,
        "def_sent_camo_regrow": def_camo_regrow,
        "def_sent_camo_or_regrow": def_camo_or_regrow,
        "atk_bb_active": atk_bb_active,
        "def_incoming_sends": def_inc,
    }

    # Stratum 1: R11 (`r11_boosted_zebra_bait`), elapsed [0.5..12.0]s
    # Farmer defenders require `def_farms >= 1`.
    if rnd == 11 and R11_MIN_ELAPSED_S <= el_s <= R11_MAX_ELAPSED_S:
        if (not defender_is_farmer) or (def_m["farms"] >= 1.0):
            return STRATUM_R11, metrics
        return None, metrics

    # Stratum 2: R12 (`r12_pre_liquidation_setup`), elapsed [0.5..12.0]s
    if rnd == 12 and R12_MIN_ELAPSED_S <= el_s <= R12_MAX_ELAPSED_S:
        if (
            (not defender_is_farmer)
            or (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["cash"] >= 2000.0)
            or has_active_rush
        ):
            return STRATUM_R12, metrics
        return None, metrics

    # Stratum 3: R13 (`r13_liquidation_rainbow_allin`), elapsed [0.2..13.5]s
    if rnd == 13 and R13_MIN_ELAPSED_S <= el_s <= R13_MAX_ELAPSED_S:
        if (
            (not defender_is_farmer)
            or (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["cash"] >= 2000.0)
            or has_active_rush
        ):
            return STRATUM_R13, metrics
        return None, metrics

    # Stratum 4: R14-R15 (`r14_15_second_wave_and_punish`), elapsed [0.2..14.0]s
    if rnd in (14, 15) and R14_15_MIN_ELAPSED_S <= el_s <= R14_15_MAX_ELAPSED_S:
        if (
            (not defender_is_farmer)
            or (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["cash"] >= 2000.0)
            or has_active_rush
        ):
            return STRATUM_R14_15, metrics
        return None, metrics

    return None, metrics


@dataclass
class CandidateBaseRecord:
    source_episode_id: str
    defender_label: str
    defender_wait1_only: bool
    opp_label: str
    opp_wait1_only: bool
    stratum: str
    round_num: int
    round_elapsed_s: float
    tick: int
    base_blob: bytes          # P0 = Defender, P1 = Attacker
    twin_blob: bytes          # P0 = Attacker, P1 = Defender
    base_snap_sha256: str
    twin_snap_sha256: str
    h_base_inner: str
    h_twin_inner: str
    def_farms: float
    def_farms_20_plus: float
    def_jugg: float
    def_cash: float
    def_tb_left: float
    def_sent_high_rush: float
    def_sent_zebra: float
    def_sent_lead: float
    def_sent_rush_all: float
    def_sent_boosted_rush: float
    def_sent_camo_regrow: float
    def_sent_camo_or_regrow: float
    atk_bb_active: float
    atk_total_sent_cost: float
    def_incoming_sends: float
    s4_r13_fallback: bool = False


def _try_collect_candidate(
    env: Any,
    env_idx: int,
    ep_id: str,
    defender: DefenderSpec,
    opp: AttackerSpec,
    defender_seat: int,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    stats: Dict[str, int],
    *,
    min_round_elapsed_s: float = 0.0,
    allow_r13_fallback_for_s4: bool = False,
) -> Optional[Tuple[str, int]]:
    snap_r = int(env.snapshot_env_round(env_idx))
    sname_hint = _round_to_stratum_hint(snap_r)
    if sname_hint is None:
        return None
    can_use_r13_fb = (
        allow_r13_fallback_for_s4
        and snap_r == 13
        and local_counts[STRATUM_R14_15] < local_caps[STRATUM_R14_15]
    )
    if local_counts[sname_hint] >= local_caps[sname_hint] and not can_use_r13_fb:
        return None

    snap = env.snapshot_env(env_idx)
    raw_blob = bytes(snap.to_bytes())
    _, _, _, _, _, raw_state_bytes = unpack_env_snapshot_blob(raw_blob)
    raw_dict = json.loads(raw_state_bytes)

    el_s = float(raw_dict.get("round_elapsed_s", 0.0))
    sname, metrics = classify_anticross14_state(
        raw_dict,
        defender_seat=defender_seat,
        defender_is_farmer=defender.is_farmer,
        min_lives=MIN_LIVES,
    )
    if sname is None:
        stats["filter_skips"] += 1
        return None

    used_r13_fallback = False
    if local_counts[sname] >= local_caps[sname]:
        if (
            allow_r13_fallback_for_s4
            and sname == STRATUM_R13
            and el_s >= R13_FALLBACK_MIN_ELAPSED_S
            and local_counts[STRATUM_R14_15] < local_caps[STRATUM_R14_15]
        ):
            sname = STRATUM_R14_15
            used_r13_fallback = True
        else:
            return None

    # Allow slightly earlier capture when a live rush wave is already active on screen
    if (not used_r13_fallback) and el_s < float(min_round_elapsed_s):
        live_wave = (
            (
                sname in (STRATUM_R13, STRATUM_R14_15)
                and el_s >= 0.4
                and (
                    metrics["def_sent_high_rush"] > 0.0
                    or metrics["def_sent_camo_regrow"] > 0.0
                    or metrics["atk_bb_active"] > 0.0
                )
                and el_s >= 0.55 * float(min_round_elapsed_s)
            )
            or (
                sname == STRATUM_R12
                and el_s >= 1.0
                and (
                    metrics["def_sent_zebra"] > 0.0
                    or metrics["def_sent_camo_or_regrow"] > 0.0
                    or metrics["atk_bb_active"] > 0.0
                )
                and el_s >= 0.65 * float(min_round_elapsed_s)
            )
            or (
                sname == STRATUM_R11
                and el_s >= 1.0
                and (metrics["def_sent_zebra"] > 0.0 or metrics["atk_bb_active"] > 0.0)
                and el_s >= 0.65 * float(min_round_elapsed_s)
            )
        )
        if not live_wave:
            return None

    r_exact = int(raw_dict["round"])
    tick = int(raw_dict["tick"])

    # Standardize `base` = (P0=Defender, P1=Attacker) and `twin` = (P0=Attacker, P1=Defender)
    if defender_seat == 0:
        base_blob = raw_blob
        twin_blob = swap_snapshot_bytes(raw_blob)
        base_dict = raw_dict
        _, _, _, _, _, twin_state_bytes = unpack_env_snapshot_blob(twin_blob)
        twin_dict = json.loads(twin_state_bytes)
    else:
        base_blob = swap_snapshot_bytes(raw_blob)
        twin_blob = raw_blob
        _, _, _, _, _, base_state_bytes = unpack_env_snapshot_blob(base_blob)
        base_dict = json.loads(base_state_bytes)
        twin_dict = raw_dict

    h_base = hashlib.sha256(canonical_state_bytes(base_dict)).hexdigest()
    h_twin = hashlib.sha256(canonical_state_bytes(twin_dict)).hexdigest()
    if h_base == h_twin:
        stats["sym_deg_skips"] += 1
        return None

    base_sha = hashlib.sha256(base_blob).hexdigest()
    twin_sha = hashlib.sha256(twin_blob).hexdigest()
    key_b = (r_exact, tick, base_sha)
    key_t = (r_exact, tick, twin_sha)

    if (
        h_base in seen_inner
        or h_twin in seen_inner
        or key_b in seen_rt_sha
        or key_t in seen_rt_sha
    ):
        stats["dup_skips"] += 1
        return None

    seen_inner.add(h_base)
    seen_inner.add(h_twin)
    seen_rt_sha.add(key_b)
    seen_rt_sha.add(key_t)

    records.append(
        CandidateBaseRecord(
            source_episode_id=ep_id,
            defender_label=defender.label,
            defender_wait1_only=defender.wait1_only,
            opp_label=opp.label,
            opp_wait1_only=opp.wait1_only,
            stratum=sname,
            round_num=r_exact,
            round_elapsed_s=el_s,
            tick=tick,
            base_blob=base_blob,
            twin_blob=twin_blob,
            base_snap_sha256=base_sha,
            twin_snap_sha256=twin_sha,
            h_base_inner=h_base,
            h_twin_inner=h_twin,
            def_farms=float(metrics["def_farms"]),
            def_farms_20_plus=float(metrics["def_farms_20_plus"]),
            def_jugg=float(metrics["def_jugg"]),
            def_cash=float(metrics["def_cash"]),
            def_tb_left=float(metrics["def_tb_left"]),
            def_sent_high_rush=float(metrics["def_sent_high_rush"]),
            def_sent_zebra=float(metrics["def_sent_zebra"]),
            def_sent_lead=float(metrics["def_sent_lead"]),
            def_sent_rush_all=float(metrics["def_sent_rush_all"]),
            def_sent_boosted_rush=float(metrics["def_sent_boosted_rush"]),
            def_sent_camo_regrow=float(metrics["def_sent_camo_regrow"]),
            def_sent_camo_or_regrow=float(metrics["def_sent_camo_or_regrow"]),
            atk_bb_active=float(metrics["atk_bb_active"]),
            atk_total_sent_cost=float(metrics["atk_total_sent_cost"]),
            def_incoming_sends=float(metrics["def_incoming_sends"]),
            s4_r13_fallback=bool(used_r13_fallback),
        )
    )
    local_counts[sname] += 1
    if metrics["def_farms_20_plus"] >= 2.0:
        stats["f20_ge_2"] += 1
    if metrics["def_sent_zebra"] > 0.0:
        stats["sent_zebra_pos"] += 1
    if metrics["def_sent_high_rush"] > 0.0:
        stats["sent_rb_pos"] += 1
    if metrics["def_sent_camo_regrow"] > 0.0:
        stats["sent_cr_pos"] += 1
    if metrics["atk_bb_active"] > 0.0:
        stats["bb_active_pos"] += 1
    if r_exact == 15:
        stats["r15_caps"] += 1
    if used_r13_fallback:
        stats["s4_r13_fb_caps"] += 1
    return sname, r_exact


# =============================================================================
# Shared V5 Model Loader & Policy Helpers
# =============================================================================


def _build_z_tensor(
    model: Any,
    ckpt: Dict[str, Any],
    n_envs: int,
    device: Any,
    amp_dtype: Any,
) -> Optional[Any]:
    import torch
    from rl.train_v5 import STRATEGY_Z_MAP, make_strategy_z_tensor

    if int(getattr(model, "z_dim", 0)) <= 0:
        return None
    sz = ckpt.get("strategy_z", None)
    if isinstance(sz, str):
        sz_key = sz.strip().lower()
        if sz_key in ("mix", "zero"):
            return torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)
        if sz_key in STRATEGY_Z_MAP:
            return make_strategy_z_tensor(sz_key, n_envs, int(model.z_dim), device, dtype=amp_dtype)
        return torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)
    if sz is not None:
        z_vec = torch.as_tensor(sz, device=device, dtype=amp_dtype).view(1, -1)
        return z_vec.expand(n_envs, -1).contiguous()
    return torch.zeros((n_envs, int(model.z_dim)), device=device, dtype=amp_dtype)


def _sample_elapsed_targets(
    rng: np.random.Generator,
    n: int,
    opp_label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Randomized per-episode capture targets covering R11.0-R15.8:
      - R11: [0.5..11.5]s (weighted toward R11.1-R11.8 Boosted Zebra bait window)
      - R12: [0.5..11.5]s (pre-liquidation setup & Camo/Zebra pressure)
      - R13: [0.2..13.2]s (70% dense focus in [0.2..8.5]s liquidation Rainbow/CamoRegrow wave)
      - R14-15:
          * vs `exp_farm14_cross`: heavily targets R14.0-R14.5 (`[0.2..6.5]s`, 85% R14 / 15% R15)
            to capture `farm_s14_counter`'s exact unspent-TB death window with zero stall!
          * vs `r16_s6_counter_b` / `exp_farm14_self`: spans [0.2..13.5]s across R14 (55%) & R15 (45%).
    """
    u11 = rng.random(size=n)
    r11 = np.where(
        u11 < 0.65,
        rng.uniform(R11_MIN_ELAPSED_S, 8.0, size=n),
        rng.uniform(7.0, 11.5, size=n),
    )
    u12 = rng.random(size=n)
    r12 = np.where(
        u12 < 0.55,
        rng.uniform(R12_MIN_ELAPSED_S, 7.5, size=n),
        rng.uniform(6.5, 11.5, size=n),
    )
    u13 = rng.random(size=n)
    r13 = np.where(
        u13 < 0.70,
        rng.uniform(R13_MIN_ELAPSED_S, 8.5, size=n),
        rng.uniform(8.0, 13.2, size=n),
    )
    u14 = rng.random(size=n)
    if opp_label == "exp_farm14_cross":
        r14_15 = np.where(
            u14 < 0.65,
            rng.uniform(R14_15_MIN_ELAPSED_S, 4.5, size=n),
            np.where(
                u14 < 0.90,
                rng.uniform(3.5, 8.0, size=n),
                rng.uniform(7.5, 12.5, size=n),
            ),
        )
        r14_15_round = np.where(rng.random(size=n) < 0.85, 14, 15).astype(np.int32)
    else:
        r14_15 = np.where(
            u14 < 0.35,
            rng.uniform(R14_15_MIN_ELAPSED_S, 4.5, size=n),
            np.where(
                u14 < 0.80,
                rng.uniform(4.0, 9.5, size=n),
                rng.uniform(9.0, 13.5, size=n),
            ),
        )
        r14_15_round = np.where(rng.random(size=n) < 0.55, 14, 15).astype(np.int32)
    return r11, r12, r13, r14_15, r14_15_round


# =============================================================================
# Neural Defender (P0) vs Neural Attacker (P1) Harvester
# =============================================================================


def _harvest_neural_def_vs_opponent(
    *,
    defender: DefenderSpec,
    opp: AttackerSpec,
    data_dir: str,
    map_path: str,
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
    device_str: str = "cuda",
    max_per_ep_stratum: int = 1,
    cached_def_model: Optional[Tuple[Any, Dict[str, Any]]] = None,
    cached_opp_model: Optional[Tuple[Any, Dict[str, Any]]] = None,
    r14_15_stall_steps: int = 2400,
    no_r14_abort_steps: int = 3200,
    allow_r13_fallback_for_s4: bool = False,
) -> Dict[str, int]:
    """
    Rolls out V5 neural defender (P0, `wait1_only=True`, `forbid_subbrf_farm_p2=False`)
    against V5 neural attacker (P1, `wait1_only=opp.wait1_only`, `forbid_subbrf_farm_p2=False`)
    via `p1_mode=0`. Automatically handles mixed `decoupled_v1` vs `flat` tower encoders and
    exact per-seat `set_wait1_only_split(defender.wait1_only, opp.wait1_only)`.
    """
    import torch
    import btdb_env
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
        load_v5_model,
    )

    def_ckpt_path = Path(defender.ckpt_path)
    opp_ckpt_path = Path(opp.ckpt_path)
    if not def_ckpt_path.exists():
        raise FileNotFoundError(f"Defender checkpoint not found: {def_ckpt_path}")
    if not opp_ckpt_path.exists():
        raise FileNotFoundError(f"Attacker checkpoint not found: {opp_ckpt_path}")

    device = torch.device(
        "cuda"
        if (device_str == "auto" and torch.cuda.is_available())
        else ("cpu" if device_str == "auto" else device_str)
    )
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sim_h = str(btdb_env.sim_hash(data_dir, [map_path]))
    if cached_def_model is not None:
        m0, ck0 = cached_def_model
    else:
        m0, ck0 = load_v5_model(
            str(def_ckpt_path),
            device,
            expected_sim_hash=sim_h,
            allow_hash_mismatch=bool(defender.allow_hash_mismatch),
        )
        m0 = m0.to(device=device, dtype=amp_dtype).eval()

    if cached_opp_model is not None:
        m1, ck1 = cached_opp_model
    else:
        m1, ck1 = load_v5_model(
            str(opp_ckpt_path),
            device,
            expected_sim_hash=sim_h,
            allow_hash_mismatch=bool(opp.allow_hash_mismatch),
        )
        m1 = m1.to(device=device, dtype=amp_dtype).eval()

    if m0.spatial_arch != m1.spatial_arch:
        raise ValueError(f"Mismatched spatial_arch: {m0.spatial_arch} vs {m1.spatial_arch}")
    place_mode = m0.spatial_arch

    forbid_farm0 = bool(ck0.get("forbid_farm", False))
    forbid_farm1 = bool(ck1.get("forbid_farm", False))
    disable_reserve = bool(ck0.get("disable_reserve", True)) or bool(ck1.get("disable_reserve", True))
    sim2real0 = bool(ck0.get("sim2real", True))
    sim2real1 = bool(ck1.get("sim2real", True))

    # p1_mode=0 -> neural P1; explicit forbid_subbrf_farm_p2=False; per-seat wait1_only split
    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    env.set_wait1_only_split(bool(defender.wait1_only), bool(opp.wait1_only))
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)
    elif hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(False, False)

    bit64 = _make_bit_masks_64(device)
    bit24 = _make_bit_masks_24(device)
    bit16 = _make_bit_masks_16(device)
    s2r_mask0 = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real0 else None
    s2r_mask1 = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if sim2real1 else None

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        if place_mode == "oracle_ptr":
            cf_f32 = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            cf_amp = cf_f32.to(dtype=amp_dtype)
            okeys0 = m0.encode_oracle_static_keys(cf_amp)
            okeys1 = m1.encode_oracle_static_keys(cf_amp)
            cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            map_summaries_g = build_cand_map_summary(cf_f32).to(device=device, dtype=amp_dtype).contiguous()
            del cf_f32, cf_amp
            static_grid0 = None
            static_grid1 = None
        else:
            okeys0 = okeys1 = None
            cxy_g = None
            map_summaries_g = None
            sp_t = torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)
            static_grid0 = m0.build_static_map_grid(sp_t)
            static_grid1 = m1.build_static_map_grid(sp_t)
        z0_gpu = _build_z_tensor(m0, ck0, n_envs, device, amp_dtype)
        z1_gpu = _build_z_tensor(m1, ck1, n_envs, device, amp_dtype)

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cand1 = np.empty((n_envs, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb0 = np.empty((n_envs, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None
    cb1 = np.empty((n_envs, 3, int(btdb_env.SPATIAL_WORDS)), dtype=np.uint64) if place_mode != "oracle_ptr" else None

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
        obs0, tm0, pm0,
        place_mode=place_mode,
        cand_bits_p0=cand0,
        coarse_bits_p0=cb0,
        obs_p1=obs1,
        type_mask_p1=tm1,
        ptr_mask_p1=pm1,
        cand_bits_p1=cand1,
        coarse_bits_p1=cb1,
        map_ids=mids,
    )
    h0 = m0.init_hidden(n_envs, device, dtype=amp_dtype)
    h1 = m1.init_hidden(n_envs, device, dtype=amp_dtype)

    ep_seq = np.zeros((n_envs,), dtype=np.int32)
    ep_stratum_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    env_phase = rng.integers(0, 12, size=n_envs)
    env_r11_min_el, env_r12_min_el, env_r13_min_el, env_r14_15_min_el, env_r14_15_target_r = (
        _sample_elapsed_targets(rng, n_envs, opp.label)
    )
    poll_stride = 2

    local_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    round_cap_counts: Counter = Counter()
    early_el_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stratum_mid_el: Dict[str, float] = {
        STRATUM_R11: 5.0,
        STRATUM_R12: 5.0,
        STRATUM_R13: 5.0,
        STRATUM_R14_15: 3.0 if opp.label == "exp_farm14_cross" else 5.5,
    }
    early_el_subcaps: Dict[str, int] = {
        s: (int(math.ceil(0.60 * local_caps[s])) if local_caps[s] >= 4 else local_caps[s])
        for s in STRATA_ORDER
    }
    # Reserve ~40% of Stratum 4 for R15 on `exp_farm14_self` and `r16_s6_counter_b` (dynamically relaxed if slow)
    r14_subcap = (
        int(math.ceil(0.60 * local_caps[STRATUM_R14_15]))
        if (opp.label != "exp_farm14_cross" and local_caps[STRATUM_R14_15] >= 4)
        else local_caps[STRATUM_R14_15]
    )

    stats: Dict[str, int] = defaultdict(int)
    last_progress_by_s: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    seen_round_step: Dict[str, Optional[int]] = {s: None for s in STRATA_ORDER}
    stratum_start_round: Dict[str, int] = {
        STRATUM_R11: 11,
        STRATUM_R12: 12,
        STRATUM_R13: 13,
        STRATUM_R14_15: 14,
    }
    last_r14_15_progress_step = 0
    early_strata_done_step: Optional[int] = None
    seen_r14_step: Optional[int] = None
    max_round_seen = 1
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[s] >= local_caps[s] for s in STRATA_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            cur_max_r = int(rnd.max())
            if cur_max_r > max_round_seen:
                max_round_seen = cur_max_r
            for s_k, sr in stratum_start_round.items():
                if seen_round_step[s_k] is None and cur_max_r >= sr:
                    seen_round_step[s_k] = step
            if seen_r14_step is None and cur_max_r >= 14:
                seen_r14_step = step

            early_done = (
                local_counts[STRATUM_R11] >= local_caps[STRATUM_R11]
                and local_counts[STRATUM_R12] >= local_caps[STRATUM_R12]
                and local_counts[STRATUM_R13] >= local_caps[STRATUM_R13]
            )
            if early_done and local_caps[STRATUM_R14_15] > local_counts[STRATUM_R14_15]:
                if early_strata_done_step is None:
                    early_strata_done_step = step
                if seen_r14_step is not None:
                    stall_anchor = max(last_r14_15_progress_step, early_strata_done_step, seen_r14_step)
                    if r14_15_stall_steps > 0 and (step - stall_anchor) >= r14_15_stall_steps:
                        stats["r14_15_stall_exit"] = 1
                        break
                elif no_r14_abort_steps > 0 and (step - early_strata_done_step) >= no_r14_abort_steps:
                    stats["r14_never_reached_exit"] = 1
                    break

            o0_p = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_p = torch.from_numpy(obs1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_a = apply_sim2real_obs_mask(o0_p, s2r_mask0) if s2r_mask0 is not None else o0_p
            o1_a = apply_sim2real_obs_mask(o1_p, s2r_mask1) if s2r_mask1 is not None else o1_p

            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
            if forbid_farm0:
                tm0_g[:, 4] = False
                tm0_g[:, 21] = False
            if forbid_farm1:
                tm1_g[:, 4] = False
                tm1_g[:, 21] = False

            pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device, non_blocking=True)
            pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device, non_blocking=True)
            pb0_src = cand0 if place_mode == "oracle_ptr" else cb0
            pb1_src = cand1 if place_mode == "oracle_ptr" else cb1
            pb0_g = torch.from_numpy(pb0_src.view(np.int64)).to(device, non_blocking=True)
            pb1_g = torch.from_numpy(pb1_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids).to(device, non_blocking=True)
            aw0_g = torch.from_numpy(aw0 > 0).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1 > 0).to(device, non_blocking=True)

            out0 = act_v5_batch(
                model=m0,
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
                oracle_static_keys=okeys0,
                oracle_cand_xy=cxy_g,
                static_map_grid=static_grid0,
                z_gpu=z0_gpu,
                greedy=False,
                compute_logp=False,
                amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h0 = out0["h"]

            out1 = act_v5_batch(
                model=m1,
                env=env,
                player_idx=1,
                env_indices_np=None,
                obs_actor_gpu=o1_a,
                obs_priv_gpu=None,
                tmask_gpu=tm1_g,
                pmask_gpu=pm1_g,
                place_bits_gpu=pb1_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw1_g,
                h=h1,
                hc=None,
                bit_masks_64=bit64,
                bit_masks_24=bit24,
                bit_masks_16=bit16,
                oracle_static_keys=okeys1,
                oracle_cand_xy=cxy_g,
                static_map_grid=static_grid1,
                z_gpu=z1_gpu,
                greedy=False,
                compute_logp=False,
                amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h1 = out1["h"]

            env.step_v5_into_bf16(
                out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                place_mode=place_mode,
                cand_bits_p0=cand0,
                coarse_bits_p0=cb0,
                obs_p1=obs1,
                type_mask_p1=tm1,
                ptr_mask_p1=pm1,
                cand_bits_p1=cand1,
                coarse_bits_p1=cb1,
                awake_p1=aw1,
                dt_p1=dt1,
                map_ids=mids,
            )

            d_mask = done > 0.5
            if d_mask.any():
                d_idx = np.flatnonzero(d_mask)
                d_g = torch.from_numpy(d_mask).to(device)
                h0[:, d_g, :] = 0.0
                h1[:, d_g, :] = 0.0
                r11_n, r12_n, r13_n, r14_15_n, r14_15_r_n = _sample_elapsed_targets(
                    rng, int(d_idx.size), opp.label
                )
                for k_i, i in enumerate(d_idx):
                    ep_seq[i] += 1
                    ep_stratum_counts[i].clear()
                    env_r11_min_el[i] = float(r11_n[k_i])
                    env_r12_min_el[i] = float(r12_n[k_i])
                    env_r13_min_el[i] = float(r13_n[k_i])
                    env_r14_15_min_el[i] = float(r14_15_n[k_i])
                    env_r14_15_target_r[i] = int(r14_15_r_n[k_i])

            # Fast batch reset once >= 80% of envs have passed the highest still-needed round
            need_r14_15 = local_counts[STRATUM_R14_15] < local_caps[STRATUM_R14_15]
            need_r13 = local_counts[STRATUM_R13] < local_caps[STRATUM_R13]
            need_r12 = local_counts[STRATUM_R12] < local_caps[STRATUM_R12]
            reset_round_thresh = 16 if need_r14_15 else (14 if need_r13 else (13 if need_r12 else 12))
            if step > 0 and (step % 20 == 0) and float((rnd >= reset_round_thresh).mean()) >= 0.80:
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0,
                    place_mode=place_mode,
                    cand_bits_p0=cand0,
                    coarse_bits_p0=cb0,
                    obs_p1=obs1,
                    type_mask_p1=tm1,
                    ptr_mask_p1=pm1,
                    cand_bits_p1=cand1,
                    coarse_bits_p1=cb1,
                    map_ids=mids,
                )
                aw0.fill(1)
                aw1.fill(1)
                h0.zero_()
                h1.zero_()
                ep_seq += 1
                for i in range(n_envs):
                    ep_stratum_counts[i].clear()
                env_r11_min_el, env_r12_min_el, env_r13_min_el, env_r14_15_min_el, env_r14_15_target_r = (
                    _sample_elapsed_targets(rng, n_envs, opp.label)
                )
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 11) & (rnd <= 15))
            if cand_idx.size == 0:
                continue

            # Dynamic target-round & elapsed-window relaxation if any stratum slows down
            relax_by_s: Dict[str, bool] = {}
            for s_k, thresh in (
                (STRATUM_R11, 350),
                (STRATUM_R12, 350),
                (STRATUM_R13, 350),
                (STRATUM_R14_15, 400),
            ):
                s_seen = seen_round_step[s_k]
                relax_by_s[s_k] = (s_seen is not None) and ((step - max(last_progress_by_s[s_k], s_seen)) >= thresh)

            relax_r15_target = relax_by_s[STRATUM_R14_15] or (
                early_done
                and seen_r14_step is not None
                and (step - max(last_r14_15_progress_step, early_strata_done_step or 0, seen_r14_step)) >= 350
            )

            for idx_np in cand_idx:
                i = int(idx_np)
                r = int(rnd[i])
                sname_hint = _round_to_stratum_hint(r)
                if sname_hint is None:
                    continue
                can_r13_fb = (
                    allow_r13_fallback_for_s4
                    and r == 13
                    and local_counts[STRATUM_R14_15] < local_caps[STRATUM_R14_15]
                    and ep_stratum_counts[i][STRATUM_R14_15] < max_per_ep_stratum
                )
                if local_counts[sname_hint] >= local_caps[sname_hint] and not can_r13_fb:
                    continue
                if local_counts[sname_hint] < local_caps[sname_hint]:
                    if ep_stratum_counts[i][sname_hint] >= max_per_ep_stratum:
                        continue
                if sname_hint == STRATUM_R14_15 and (not relax_r15_target):
                    if r == 14 and (
                        round_cap_counts[14] >= r14_subcap
                        or int(env_r14_15_target_r[i]) == 15
                    ):
                        continue
                if poll_stride > 1 and ((step + int(env_phase[i])) % poll_stride != 0):
                    continue

                if r == 11:
                    min_el_req = float(env_r11_min_el[i])
                elif r == 12:
                    min_el_req = float(env_r12_min_el[i])
                elif r == 13:
                    min_el_req = float(env_r13_min_el[i])
                else:
                    min_el_req = float(env_r14_15_min_el[i])

                if (not relax_by_s[sname_hint]) and early_el_counts[sname_hint] >= early_el_subcaps[sname_hint]:
                    min_el_req = max(min_el_req, stratum_mid_el[sname_hint])

                ep_id = f"{defender.label}_vs_{opp.label}:s{seed}:e{i}:ep{int(ep_seq[i])}"
                res = _try_collect_candidate(
                    env, i, ep_id, defender, opp, 0,
                    records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
                    min_round_elapsed_s=min_el_req,
                    allow_r13_fallback_for_s4=allow_r13_fallback_for_s4,
                )
                if res is not None:
                    cap_s, cap_r = res
                    ep_stratum_counts[i][cap_s] += 1
                    round_cap_counts[cap_r] += 1
                    if records[-1].round_elapsed_s < stratum_mid_el[cap_s]:
                        early_el_counts[cap_s] += 1
                    last_progress_by_s[cap_s] = step
                    if cap_s == STRATUM_R14_15:
                        last_r14_15_progress_step = step

    el = time.perf_counter() - t0
    stall_tag = ""
    if stats.get("r14_15_stall_exit"):
        stall_tag = " [R14-15-STALL-EXIT]"
    elif stats.get("r14_never_reached_exit"):
        stall_tag = " [R14-NEVER-REACHED]"
    m0_enc = str(getattr(m0, "tower_encoder_mode", "flat"))
    m1_enc = str(getattr(m1, "tower_encoder_mode", "flat"))
    print(
        f"  [NN-DEF] {defender.label:25s} ({m0_enc:12s}, w1={int(defender.wait1_only)}) vs "
        f"{opp.label:16s} ({m1_enc:12s}, w1={int(opp.wait1_only)}) | {el:5.1f}s (maxR={max_round_seen:2d}) | "
        f"R11={local_counts[STRATUM_R11]:3d}/{local_caps[STRATUM_R11]:3d} "
        f"R12={local_counts[STRATUM_R12]:3d}/{local_caps[STRATUM_R12]:3d} "
        f"R13={local_counts[STRATUM_R13]:3d}/{local_caps[STRATUM_R13]:3d} "
        f"R14-15={local_counts[STRATUM_R14_15]:3d}/{local_caps[STRATUM_R14_15]:3d} "
        f"(R15={stats['r15_caps']:2d}, fb13={stats['s4_r13_fb_caps']:2d}) | "
        f"zbr={stats['sent_zebra_pos']:3d} rb={stats['sent_rb_pos']:3d} "
        f"cr={stats['sent_cr_pos']:3d} bb={stats['bb_active_pos']:3d} | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}{stall_tag}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Exact Quota Allocation, Priority Selection & Consecutive [base, twin] Writer
# =============================================================================


def allocate_exact_quotas(total: int, weights: Sequence[Tuple[str, float]]) -> Dict[str, int]:
    """Largest-remainder exact integer allocation summing to `total`."""
    w_sum = sum(w for _, w in weights) or 1.0
    raw = [(k, total * (w / w_sum)) for k, w in weights]
    floors = {k: int(math.floor(v)) for k, v in raw}
    rem = total - sum(floors.values())
    order = sorted(raw, key=lambda kv: (kv[1] - floors[kv[0]]), reverse=True)
    for idx in range(rem):
        floors[order[idx % len(order)][0]] += 1
    return floors


def allocate_exact_2d_table(
    row_totals: Dict[str, int],
    col_totals: Dict[str, int],
    row_keys: Sequence[str],
    col_keys: Sequence[str],
) -> Dict[Tuple[str, str], int]:
    """Exact integer matrix allocation matching both row_totals and col_totals simultaneously."""
    grand = sum(row_totals[r] for r in row_keys)
    assert grand == sum(col_totals[c] for c in col_keys)
    if grand == 0:
        return {(r, c): 0 for r in row_keys for c in col_keys}

    exp_val = {
        (r, c): (row_totals[r] * col_totals[c]) / float(grand)
        for r in row_keys
        for c in col_keys
    }
    mat = {(r, c): int(math.floor(exp_val[(r, c)])) for r in row_keys for c in col_keys}
    row_rem = {r: row_totals[r] - sum(mat[(r, c)] for c in col_keys) for r in row_keys}
    col_rem = {c: col_totals[c] - sum(mat[(r, c)] for r in row_keys) for c in col_keys}

    while sum(row_rem.values()) > 0:
        cands = [
            (exp_val[(r, c)] - mat[(r, c)], r, c)
            for r in row_keys
            for c in col_keys
            if row_rem[r] > 0 and col_rem[c] > 0
        ]
        if not cands:
            raise RuntimeError(f"2D exact allocation stuck: row_rem={row_rem}, col_rem={col_rem}")
        cands.sort(key=lambda t: t[0], reverse=True)
        _, br, bc = cands[0]
        mat[(br, bc)] += 1
        row_rem[br] -= 1
        col_rem[bc] -= 1

    assert all(v == 0 for v in row_rem.values()) and all(v == 0 for v in col_rem.values())
    return mat


def allocate_matchup_strata_quotas(
    total_base_target: int,
) -> Dict[Tuple[str, str], Dict[str, int]]:
    """
    Computes exact integer base-pair quotas for every `(defender_label, opp_label) -> {stratum: q}`:
      - Exact Strata totals:    25% S1 / 20% S2 / 35% S3 / 20% S4
      - Exact Attacker totals:  65% exp_farm14_cross / 20% r16_s6_counter_b / 15% exp_farm14_self
      - Exact Defender totals:  35% farm_s14_counter / 25% farm_s14_wB / 15% farm_s14_flagship /
                                15% offside_s14_jugg_defender / 10% offside_s12_rush_defender
      - Zero-Stall Routing:
          * Stratum 4 (R14-R15) goes 100% to `farm_s14_counter` (55%) + `farm_s14_wB` (45%)
          * `farm_s14_flagship`, `offside_s14_jugg_defender`, `offside_s12_rush_defender` get 0 in Stratum 4
          * `exp_farm14_self` gets 0 in Stratum 3 (routed strictly to Strata 1, 2, 4)
    """
    def_keys = [d.label for d in DEFENDER_SPECS]
    opp_keys = [o.label for o in ATTACKER_SPECS]

    str_quotas = allocate_exact_quotas(
        total_base_target, [(s, STRATA_WEIGHTS[s]) for s in STRATA_ORDER]
    )
    def_quotas = allocate_exact_quotas(
        total_base_target, [(d.label, d.weight) for d in DEFENDER_SPECS]
    )

    # 1. Allocate Stratum 4 across (farm_s14_counter 55% + farm_s14_wB 45%) x attackers
    s4_tot = int(str_quotas[STRATUM_R14_15])
    s4_def_totals = allocate_exact_quotas(s4_tot, S4_DEFENDER_WEIGHTS)
    s4_atk_totals = allocate_exact_quotas(s4_tot, ATTACKER_STRATUM_WEIGHTS[STRATUM_R14_15])
    s4_d_keys = [k for k, _ in S4_DEFENDER_WEIGHTS]
    s4_a_keys = [k for k, _ in ATTACKER_STRATUM_WEIGHTS[STRATUM_R14_15]]
    s4_mat = allocate_exact_2d_table(s4_def_totals, s4_atk_totals, s4_d_keys, s4_a_keys)

    # 2. Allocate remaining defender quotas across Strata 1-3 so total defender weights stay EXACT
    s123_keys = [STRATUM_R11, STRATUM_R12, STRATUM_R13]
    s123_str_totals = {s: int(str_quotas[s]) for s in s123_keys}
    s123_def_totals = {
        d: int(def_quotas[d]) - int(s4_def_totals.get(d, 0)) for d in def_keys
    }
    assert all(v >= 0 for v in s123_def_totals.values()), f"Negative S1-3 defender quota: {s123_def_totals}"
    def_s123_mat = allocate_exact_2d_table(s123_def_totals, s123_str_totals, def_keys, s123_keys)

    result: Dict[Tuple[str, str], Dict[str, int]] = {
        (d, o): {s: 0 for s in STRATA_ORDER} for d in def_keys for o in opp_keys
    }

    for d in s4_d_keys:
        for o in s4_a_keys:
            result[(d, o)][STRATUM_R14_15] = int(s4_mat[(d, o)])

    for s in s123_keys:
        st = int(str_quotas[s])
        if st <= 0:
            continue
        d_col = {d: int(def_s123_mat[(d, s)]) for d in def_keys}
        a_weights = ATTACKER_STRATUM_WEIGHTS[s]
        a_keys = [k for k, _ in a_weights]
        a_col = allocate_exact_quotas(st, a_weights)
        mat = allocate_exact_2d_table(d_col, a_col, def_keys, a_keys)
        for d in def_keys:
            for o in a_keys:
                result[(d, o)][s] = int(mat[(d, o)])

    # Verify all invariants
    assert sum(result[(d, o)][s] for d in def_keys for o in opp_keys for s in STRATA_ORDER) == total_base_target
    for d in def_keys:
        assert sum(result[(d, o)][s] for o in opp_keys for s in STRATA_ORDER) == def_quotas[d]
    for s in STRATA_ORDER:
        assert sum(result[(d, o)][s] for d in def_keys for o in opp_keys) == str_quotas[s]
    for d in ("farm_s14_flagship", "offside_s14_jugg_defender", "offside_s12_rush_defender"):
        for o in opp_keys:
            assert result[(d, o)][STRATUM_R14_15] == 0
    for d in def_keys:
        assert result[(d, "exp_farm14_self")][STRATUM_R13] == 0

    return result


def _priority_order(
    items: List[CandidateBaseRecord], stratum: str, rng: np.random.Generator
) -> List[CandidateBaseRecord]:
    if not items:
        return []
    perm = rng.permutation(len(items))
    shuf = [items[int(i)] for i in perm]

    if stratum == STRATUM_R11:
        t1, t2, t3, t4 = [], [], [], []
        for x in shuf:
            if x.def_sent_zebra > 0.0 or (x.def_sent_rush_all > 0.0 and x.atk_bb_active > 0.0):
                t1.append(x)
            elif x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0:
                t2.append(x)
            elif x.def_farms_20_plus >= 1.0 or x.def_farms >= 2.0:
                t3.append(x)
            else:
                t4.append(x)
        return t1 + t2 + t3 + t4

    if stratum == STRATUM_R12:
        t1, t2, t3 = [], [], []
        for x in shuf:
            if x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0 or x.atk_bb_active > 0.0:
                t1.append(x)
            elif x.def_farms_20_plus >= 1.0 or x.def_jugg >= 1.0 or x.def_cash >= 2500.0:
                t2.append(x)
            else:
                t3.append(x)
        return t1 + t2 + t3

    if stratum == STRATUM_R13:
        # Core liquidation Rainbow & CamoRegrowRainbow all-in window
        t1, t2, t3, t4, t5 = [], [], [], [], []
        for x in shuf:
            if (x.atk_bb_active > 0.0 or x.def_sent_camo_regrow > 0.0) and x.def_sent_high_rush > 0.0:
                t1.append(x)
            elif x.def_sent_high_rush > 0.0 or x.def_sent_camo_regrow > 0.0 or x.atk_bb_active > 0.0:
                t2.append(x)
            elif x.def_sent_rush_all >= 3.0 or x.def_incoming_sends > 0.0:
                t3.append(x)
            elif x.def_jugg >= 1.0 or x.def_farms_20_plus >= 1.0:
                t4.append(x)
            else:
                t5.append(x)
        return t1 + t2 + t3 + t4 + t5

    # STRATUM_R14_15: ALWAYS prefer genuine R14-R15 over any R13.5+ fallback,
    # and within genuine R14-R15 prioritize active second-wave Rainbow/CamoRegrow/BB & unspent-TB pressure!
    genuine = [x for x in shuf if not x.s4_r13_fallback]
    fallbacks = [x for x in shuf if x.s4_r13_fallback]

    def _rank_s4(pool: List[CandidateBaseRecord]) -> List[CandidateBaseRecord]:
        t1, t2, t3, t4, t5 = [], [], [], [], []
        for x in pool:
            if (x.def_sent_high_rush > 0.0 or x.def_sent_camo_regrow > 0.0) and (
                x.atk_bb_active > 0.0 or x.def_tb_left >= 1.0
            ):
                t1.append(x)
            elif x.def_sent_high_rush > 0.0 or x.def_sent_camo_regrow > 0.0 or x.atk_bb_active > 0.0:
                t2.append(x)
            elif x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0 or x.def_sent_camo_or_regrow > 0.0:
                t3.append(x)
            elif x.def_jugg >= 1.0 or x.def_farms_20_plus >= 1.0:
                t4.append(x)
            else:
                t5.append(x)
        return t1 + t2 + t3 + t4 + t5

    return _rank_s4(genuine) + _rank_s4(fallbacks)


def select_matchup_stratified(
    candidates: List[CandidateBaseRecord],
    matchup_strata_quotas: Dict[Tuple[str, str], Dict[str, int]],
    rng: np.random.Generator,
) -> Tuple[List[CandidateBaseRecord], Dict[str, int]]:
    by_pair: Dict[Tuple[str, str], List[CandidateBaseRecord]] = defaultdict(list)
    for c in candidates:
        by_pair[(c.defender_label, c.opp_label)].append(c)

    chosen: List[CandidateBaseRecord] = []
    s4_r13_fallback_counts: Dict[str, int] = {}

    for defender in DEFENDER_SPECS:
        for opp in ATTACKER_SPECS:
            key = (defender.label, opp.label)
            s_quotas = dict(matchup_strata_quotas[key])
            q_pair = sum(int(s_quotas[s]) for s in STRATA_ORDER)
            if q_pair <= 0:
                continue
            pool = by_pair[key]
            by_s: Dict[str, List[CandidateBaseRecord]] = {s: [] for s in STRATA_ORDER}
            for rec in pool:
                by_s[rec.stratum].append(rec)

            pair_sel: List[CandidateBaseRecord] = []
            for s in STRATA_ORDER:
                qs = int(s_quotas[s])
                if qs <= 0:
                    continue
                ordered = _priority_order(by_s[s], s, rng)
                if len(ordered) < qs:
                    raise RuntimeError(
                        f"Cell ({defender.label} vs {opp.label}, {s}) yielded {len(ordered)} < quota {qs}!"
                    )
                picked = ordered[:qs]
                if s == STRATUM_R14_15:
                    fb_n = sum(1 for r in picked if r.s4_r13_fallback)
                    if fb_n > 0:
                        s4_r13_fallback_counts[f"{defender.label}_vs_{opp.label}"] = fb_n
                pair_sel.extend(picked)

            assert len(pair_sel) == q_pair
            chosen.extend(pair_sel)

    return chosen, s4_r13_fallback_counts


def write_consecutive_mirrored_archive(
    out_path: Path,
    base_records: List[CandidateBaseRecord],
    sim_hash: str,
    obs_dim: int,
    map_path: str,
    rng: np.random.Generator,
    zlib_level: int = 6,
) -> Dict[str, Any]:
    """
    Shuffles `base_records` deterministically, then writes consecutive `[base_k, swapped_twin_k]`
    pairs into a `BTDBARCHv1` archive so BOTH the full archive and any even-length prefix have
    exact `0.000000` P0/P1 seat balance.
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
    defender_counts: Dict[str, int] = defaultdict(int)
    opponent_counts: Dict[str, int] = defaultdict(int)
    round_counts: Dict[str, int] = defaultdict(int)
    records_meta: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    ep_ids: Set[str] = set()

    for pair_idx, rec in enumerate(ordered_bases):
        ep_ids.add(rec.source_episode_id)
        src_label = f"{rec.defender_label}_vs_{rec.opp_label}"
        for is_swapped, blob, snap_sha, inner_sha in (
            (False, rec.base_blob, rec.base_snap_sha256, rec.h_base_inner),
            (True, rec.twin_blob, rec.twin_snap_sha256, rec.h_twin_inner),
        ):
            bname = round_to_bucket(rec.round_num)
            if bname is not None:
                bucket_counts[bname] += 1
            strata_counts[rec.stratum] += 1
            source_counts[src_label] += 1
            defender_counts[rec.defender_label] += 1
            opponent_counts[rec.opp_label] += 1
            round_counts[f"R{rec.round_num}"] += 1
            records_meta.append(
                {
                    "round": int(rec.round_num),
                    "round_elapsed_s": round(float(rec.round_elapsed_s), 2),
                    "tick": int(rec.tick),
                    "source": src_label,
                    "defender": str(rec.defender_label),
                    "defender_wait1_only": bool(rec.defender_wait1_only),
                    "opponent": str(rec.opp_label),
                    "opp_wait1_only": bool(rec.opp_wait1_only),
                    "stratum": str(rec.stratum),
                    "s4_r13_fallback": bool(rec.s4_r13_fallback),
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
        "split": "train",
        "archive_version": "v2026_15_r11_16_anticross14",
        "episode_split_before_mirror": True,
        "consecutive_base_twin_pairs": True,
        "sim_hash": str(sim_hash),
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "obs_dim": int(obs_dim),
        "map_paths": [str(map_path)],
        "dfa_only": True,
        "forbid_subbrf_farm_p2": False,
        "wait1_only": True,
        "wait1_only_split_used_for_legacy_r16_s6_counter_b": True,
        "unique_source_episodes": len(ep_ids),
        "base_pairs": len(ordered_bases),
        "swapped_twins": len(ordered_bases),
        "rounds": dict(sorted(round_counts.items(), key=lambda kv: int(kv[0][1:]))),
        "strata": strata_counts,
        "buckets": bucket_counts,
        "defenders": dict(sorted(defender_counts.items())),
        "opponents": dict(sorted(opponent_counts.items())),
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
# Full Audit, Live Restore Symmetry & 20-Step VecOffsideEnv Verification Gate
# =============================================================================


def audit_archive(path: Path, expected_sim_hash: str) -> Dict[str, Any]:
    snaps, hdr = load_fork_archive(path, expected_sim_hash=expected_sim_hash)
    n = len(snaps)
    assert n > 0 and n % 2 == 0, f"Invalid snapshot count {n} in {path}"
    assert str(hdr["sim_hash"]) == str(expected_sim_hash), "sim_hash mismatch in header!"
    metas = hdr["records_meta"]
    assert len(metas) == n, "records_meta length mismatch!"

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
    defender_counts: Counter = Counter()
    opponent_counts: Counter = Counter()
    round_counts: Counter = Counter()

    metric_keys = (
        "cash", "lives", "eco", "net_worth", "farms", "farms_20_plus", "farms_30_plus",
        "jugg", "jugg_42", "spult", "trip", "smfc", "ace",
        "sent_high_rush", "sent_zebra", "sent_lead", "sent_rush_all", "sent_boosted_rush",
        "sent_camo_regrow", "sent_camo_or_regrow",
    )
    sums_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    sums_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}

    def_f20_vals: List[float] = []
    def_farms_vals: List[float] = []
    def_jugg_vals: List[float] = []
    def_cash_vals: List[float] = []
    def_nw_vals: List[float] = []
    def_has_rb = 0
    def_has_zebra = 0
    def_has_cr = 0
    def_has_bb = 0
    def_has_any_rush = 0
    def_has_2_plant = 0
    def_has_1_plant = 0
    min_lives_seen = 1e9

    by_def_f20: Dict[str, List[float]] = defaultdict(list)
    by_def_farms: Dict[str, List[float]] = defaultdict(list)
    by_def_nw: Dict[str, List[float]] = defaultdict(list)
    by_def_rb: Counter = Counter()
    by_def_zebra: Counter = Counter()
    by_def_cr: Counter = Counter()
    by_def_bb: Counter = Counter()
    by_def_any_rush: Counter = Counter()
    by_def_pairs: Counter = Counter()

    by_stratum_rb: Counter = Counter()
    by_stratum_zebra: Counter = Counter()
    by_stratum_cr: Counter = Counter()
    by_stratum_bb: Counter = Counter()
    by_stratum_any_rush: Counter = Counter()
    by_stratum_pairs: Counter = Counter()
    by_stratum_el: Dict[str, List[float]] = defaultdict(list)
    by_stratum_farms: Dict[str, List[float]] = defaultdict(list)
    by_stratum_jugg: Counter = Counter()
    by_stratum_tb_gt0: Counter = Counter()
    by_opp_stratum: Dict[str, Counter] = defaultdict(Counter)
    by_def_stratum: Dict[str, Counter] = defaultdict(Counter)

    for idx, snap in enumerate(snaps):
        meta = metas[idx]
        ep_ids.add(str(meta["source_episode_id"]))
        sname = str(meta["stratum"])
        d_lbl = str(meta["defender"])
        o_lbl = str(meta["opponent"])
        strata_counts[sname] += 1
        defender_counts[d_lbl] += 1
        opponent_counts[o_lbl] += 1
        by_opp_stratum[o_lbl][sname] += 1
        by_def_stratum[d_lbl][sname] += 1

        blob = bytes(snap.to_bytes())
        _, _, _, _, _, state_bytes = unpack_env_snapshot_blob(blob)
        st = json.loads(state_bytes)
        assert st.get("winner") is None, f"Finished game at index {idx}!"

        r = int(st["round"])
        el_s = float(st["round_elapsed_s"])
        tick = int(st["tick"])
        assert r in VALID_ARCHIVE_ROUNDS, f"Round {r} outside [11, 15] at index {idx}!"
        if r == 11:
            assert R11_MIN_ELAPSED_S <= el_s <= R11_MAX_ELAPSED_S, f"R11 elapsed {el_s} out of range!"
        elif r == 12:
            assert R12_MIN_ELAPSED_S <= el_s <= R12_MAX_ELAPSED_S, f"R12 elapsed {el_s} out of range!"
        elif r == 13:
            assert R13_MIN_ELAPSED_S <= el_s <= R13_MAX_ELAPSED_S, f"R13 elapsed {el_s} out of range!"
        else:
            assert R14_15_MIN_ELAPSED_S <= el_s <= R14_15_MAX_ELAPSED_S, f"R{r} elapsed {el_s} out of range!"
        round_counts[f"R{r}"] += 1

        h_inner = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        rt_key = (r, tick, hashlib.sha256(blob).hexdigest())
        inner_hashes.add(h_inner)
        rt_sha_keys.add(rt_key)

        m0 = _player_metrics(st["players"][0])
        m1 = _player_metrics(st["players"][1])
        assert m0["non_dfa"] == 0 and m1["non_dfa"] == 0, f"Non-DFA tower at index {idx}!"
        min_lives_seen = min(min_lives_seen, m0["lives"], m1["lives"])
        assert m0["lives"] >= MIN_LIVES and m1["lives"] >= MIN_LIVES, (
            f"Lives below {MIN_LIVES} at index {idx}: {m0['lives']}, {m1['lives']}"
        )

        if not meta["swapped_twin"] and r == 11 and DEFENDER_BY_LABEL[d_lbl].is_farmer:
            assert m0["farms"] >= 1.0, f"Farmer cell {d_lbl} R11 snap {idx} has 0 farms!"

        for k in metric_keys:
            sums_p0[k] += m0[k]
            sums_p1[k] += m1[k]

        if not meta["swapped_twin"]:
            has_rb = m0["sent_high_rush"] > 0.0
            has_zebra = m0["sent_zebra"] > 0.0
            has_cr = m0["sent_camo_regrow"] > 0.0
            has_bb = (m0["sent_boosted_rush"] > 0.0) or (m1["bloon_boost_active_s"] > 0.0)
            has_any = (
                (m0["sent_rush_all"] > 0.0)
                or (m0["incoming_sends"] > 0.0)
                or (m0["sent_camo_or_regrow"] > 0.0)
                or has_bb
            )
            def_f20_vals.append(m0["farms_20_plus"])
            def_farms_vals.append(m0["farms"])
            def_jugg_vals.append(m0["jugg"])
            def_cash_vals.append(m0["cash"])
            def_nw_vals.append(m0["net_worth"])
            if m0["farms_20_plus"] >= 1.0:
                def_has_1_plant += 1
            if m0["farms_20_plus"] >= 2.0:
                def_has_2_plant += 1
            if has_rb:
                def_has_rb += 1
            if has_zebra:
                def_has_zebra += 1
            if has_cr:
                def_has_cr += 1
            if has_bb:
                def_has_bb += 1
            if has_any:
                def_has_any_rush += 1

            by_def_f20[d_lbl].append(m0["farms_20_plus"])
            by_def_farms[d_lbl].append(m0["farms"])
            by_def_nw[d_lbl].append(m0["net_worth"])
            by_def_pairs[d_lbl] += 1
            if has_rb:
                by_def_rb[d_lbl] += 1
            if has_zebra:
                by_def_zebra[d_lbl] += 1
            if has_cr:
                by_def_cr[d_lbl] += 1
            if has_bb:
                by_def_bb[d_lbl] += 1
            if has_any:
                by_def_any_rush[d_lbl] += 1

            by_stratum_pairs[sname] += 1
            by_stratum_el[sname].append(el_s)
            by_stratum_farms[sname].append(m0["farms"])
            if m0["jugg"] >= 1.0:
                by_stratum_jugg[sname] += 1
            if m0["tower_boosts_left"] >= 1.0:
                by_stratum_tb_gt0[sname] += 1
            if has_rb:
                by_stratum_rb[sname] += 1
            if has_zebra:
                by_stratum_zebra[sname] += 1
            if has_cr:
                by_stratum_cr[sname] += 1
            if has_bb:
                by_stratum_bb[sname] += 1
            if has_any:
                by_stratum_any_rush[sname] += 1

    duplicate_inner_states = n - len(inner_hashes)
    assert duplicate_inner_states == 0, f"Inner hash dedup failed: {len(inner_hashes)} != {n}"
    assert len(rt_sha_keys) == n, f"(round,tick,sha) dedup failed: {len(rt_sha_keys)} != {n}"

    means_per_player: Dict[str, float] = {}
    max_abs_skew = 0.0
    for k in metric_keys:
        a0 = sums_p0[k] / n
        a1 = sums_p1[k] / n
        skew = abs(a0 - a1)
        assert skew < 1e-9, f"P0/P1 mirror skew on {k}: p0={a0} vs p1={a1}"
        max_abs_skew = max(max_abs_skew, skew)
        means_per_player[k] = round(0.5 * (a0 + a1), 4)

    n_pairs = n // 2
    per_defender_stats: Dict[str, Any] = {}
    for d in DEFENDER_SPECS:
        dl = d.label
        dp = max(int(by_def_pairs[dl]), 1)
        per_defender_stats[dl] = {
            "snaps": int(defender_counts[dl]),
            "base_pairs": int(by_def_pairs[dl]),
            "mean_farms": round(float(np.mean(by_def_farms[dl])) if by_def_farms[dl] else 0.0, 4),
            "mean_farms_20_plus": round(float(np.mean(by_def_f20[dl])) if by_def_f20[dl] else 0.0, 4),
            "mean_net_worth": round(float(np.mean(by_def_nw[dl])) if by_def_nw[dl] else 0.0, 2),
            "pct_active_any_rush": round(100.0 * by_def_any_rush[dl] / dp, 2),
            "pct_active_zebra": round(100.0 * by_def_zebra[dl] / dp, 2),
            "pct_active_rb_ceram": round(100.0 * by_def_rb[dl] / dp, 2),
            "pct_active_camo_regrow": round(100.0 * by_def_cr[dl] / dp, 2),
            "pct_active_bb": round(100.0 * by_def_bb[dl] / dp, 2),
        }

    per_stratum_stats: Dict[str, Any] = {}
    for s in STRATA_ORDER:
        sp = max(int(by_stratum_pairs[s]), 1)
        els = by_stratum_el[s]
        per_stratum_stats[s] = {
            "snaps": int(strata_counts[s]),
            "base_pairs": int(by_stratum_pairs[s]),
            "elapsed_min_s": round(float(min(els)) if els else 0.0, 2),
            "elapsed_mean_s": round(float(np.mean(els)) if els else 0.0, 2),
            "elapsed_max_s": round(float(max(els)) if els else 0.0, 2),
            "mean_def_farms": round(float(np.mean(by_stratum_farms[s])) if by_stratum_farms[s] else 0.0, 4),
            "pct_def_jugg": round(100.0 * by_stratum_jugg[s] / sp, 2),
            "pct_def_tb_left_ge_1": round(100.0 * by_stratum_tb_gt0[s] / sp, 2),
            "pct_active_any_rush": round(100.0 * by_stratum_any_rush[s] / sp, 2),
            "pct_active_zebra": round(100.0 * by_stratum_zebra[s] / sp, 2),
            "pct_active_rb_ceram": round(100.0 * by_stratum_rb[s] / sp, 2),
            "pct_active_camo_regrow": round(100.0 * by_stratum_cr[s] / sp, 2),
            "pct_active_bb": round(100.0 * by_stratum_bb[s] / sp, 2),
        }

    return {
        "path": str(path).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "size_bytes": int(path.stat().st_size),
        "sim_hash": str(hdr["sim_hash"]),
        "sim_physics_version": str(hdr.get("sim_physics_version", "unknown")),
        "dfa_only": True,
        "num_records": n,
        "base_pairs": n_pairs,
        "consecutive_base_twin_pairs_verified": True,
        "min_lives_seen": float(min_lives_seen),
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "duplicate_inner_states": int(duplicate_inner_states),
        "rounds": dict(sorted(round_counts.items(), key=lambda kv: int(kv[0][1:]))),
        "strata": strata_counts,
        "defenders": dict(sorted(defender_counts.items())),
        "opponents": dict(sorted(opponent_counts.items())),
        "sources": hdr.get("sources", {}),
        "mean_starting_per_player": means_per_player,
        "defender_side_stats": {
            "mean_farms": round(float(np.mean(def_farms_vals)), 4),
            "mean_farms_20_plus": round(float(np.mean(def_f20_vals)), 4),
            "mean_jugg": round(float(np.mean(def_jugg_vals)), 4),
            "pct_ge_1_plantation": round(100.0 * def_has_1_plant / max(n_pairs, 1), 2),
            "pct_ge_2_plantations": round(100.0 * def_has_2_plant / max(n_pairs, 1), 2),
            "mean_cash": round(float(np.mean(def_cash_vals)), 2),
            "mean_net_worth": round(float(np.mean(def_nw_vals)), 2),
            "pct_active_sent_zebra": round(100.0 * def_has_zebra / max(n_pairs, 1), 2),
            "pct_active_sent_rainbow_or_ceramic": round(100.0 * def_has_rb / max(n_pairs, 1), 2),
            "pct_active_camo_regrow": round(100.0 * def_has_cr / max(n_pairs, 1), 2),
            "pct_active_bloon_boost": round(100.0 * def_has_bb / max(n_pairs, 1), 2),
            "pct_active_any_sent_rush_or_queued": round(100.0 * def_has_any_rush / max(n_pairs, 1), 2),
        },
        "per_defender_stats": per_defender_stats,
        "per_stratum_stats": per_stratum_stats,
        "by_opponent_stratum_snaps": {
            o.label: {s: int(by_opp_stratum[o.label][s]) for s in STRATA_ORDER}
            for o in ATTACKER_SPECS
        },
        "by_defender_stratum_snaps": {
            d.label: {s: int(by_def_stratum[d.label][s]) for s in STRATA_ORDER}
            for d in DEFENDER_SPECS
        },
        "max_abs_seat_skew": round(max_abs_skew, 8),
        "_snaps": snaps,
        "_metas": metas,
    }


def verify_live_env_and_scheduler(
    data_dir: str,
    map_path: str,
    archive_path: Path,
    snaps: Sequence[Any],
    metas: Sequence[Dict[str, Any]],
    sim_hash_val: str,
) -> Dict[str, Any]:
    """
    Verification Gate:
      1. Live P0<->P1 restore symmetry in `VecOffsideEnv` for sample `[base, twin]` pairs across all 5 defenders.
      2. Standalone `env.set_fork_archive(snaps, 1.0, include_bots=True)` + live 20-step rollout
         from restored R11-R15 snapshots + episode-end auto-fork reset check.
      3. `ForkStageScheduler` loading via `rl.train_v5` (both standalone and mixed with v14/v5 archives).
    """
    import btdb_env
    from rl.train_v5 import ForkStageScheduler, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM

    assert len(snaps) >= 2
    env = btdb_env.VecOffsideEnv(
        data_dir, 4, 6, 36000, 0, 1.0, False, [map_path], 0, True, False, 12345
    )

    pair_checks: Dict[str, Any] = {}
    for d in DEFENDER_SPECS:
        pair_k = next(
            (k for k in range(len(snaps) // 2) if metas[2 * k].get("defender") == d.label),
            None,
        )
        if pair_k is None:
            continue
        env.restore_env(0, snaps[2 * pair_k])
        env.restore_env(1, snaps[2 * pair_k + 1])
        s0 = env.get_env_summary(0)
        s1 = env.get_env_summary(1)
        assert int(s0["round"]) == int(s1["round"])
        assert s0["lives"][0] == s1["lives"][1] and s0["lives"][1] == s1["lives"][0]
        assert abs(float(s0["cash"][0]) - float(s1["cash"][1])) < 1e-3
        assert abs(float(s0["cash"][1]) - float(s1["cash"][0])) < 1e-3
        assert s0["num_towers"][0] == s1["num_towers"][1] and s0["num_towers"][1] == s1["num_towers"][0]
        pair_checks[d.label] = {
            "round": int(s0["round"]),
            "base_cash": [round(float(x), 1) for x in s0["cash"]],
            "twin_cash": [round(float(x), 1) for x in s1["cash"]],
            "base_lives": list(s0["lives"]),
            "twin_lives": list(s1["lives"]),
        }

    n_smoke_envs = 8
    fork_env = btdb_env.VecOffsideEnv(
        data_dir, n_smoke_envs, 6, 36000, 26, 0.0, False, [map_path], 0, True, False, 12345
    )
    fork_env.set_wait1_only_split(True, True)
    if hasattr(fork_env, "set_forbid_subbrf_farm_p2"):
        fork_env.set_forbid_subbrf_farm_p2(False)
    fork_env.set_fork_archive(list(snaps), 1.0, include_bots=True)
    assert int(fork_env.fork_archive_len) == len(snaps), (
        f"fork_archive_len mismatch: {fork_env.fork_archive_len} != {len(snaps)}"
    )

    obs = np.empty((n_smoke_envs, V5_OBS_DIM), dtype=np.uint16)
    tm = np.empty((n_smoke_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm = np.empty((n_smoke_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand = np.empty((n_smoke_envs, 3, 2), dtype=np.uint64)
    rew = np.empty((n_smoke_envs,), dtype=np.float32)
    done = np.empty((n_smoke_envs,), dtype=np.float32)
    rnd = np.ones((n_smoke_envs,), dtype=np.int32)
    win = np.empty((n_smoke_envs,), dtype=np.int32)
    aw = np.ones((n_smoke_envs,), dtype=np.uint8)
    dt = np.ones((n_smoke_envs,), dtype=np.uint8)
    mids = np.empty((n_smoke_envs,), dtype=np.int64)
    z_act = np.zeros((n_smoke_envs,), dtype=np.int64)

    fork_env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    stride = max(1, len(snaps) // n_smoke_envs)
    for i in range(n_smoke_envs):
        fork_env.restore_env(i, snaps[(i * stride) % len(snaps)])
    post_restore_rounds = [int(fork_env.snapshot_env_round(i)) for i in range(n_smoke_envs)]
    assert all(r in VALID_ARCHIVE_ROUNDS for r in post_restore_rounds), (
        f"Restored rounds unexpected: {post_restore_rounds}"
    )
    for step_i in range(20):
        fork_env.step_v5_into_bf16(
            z_act, z_act, z_act, None, None, None,
            obs, tm, pm, rew, done, rnd, win, aw, dt,
            place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids,
        )
        assert np.all(np.isfinite(rew)), f"Non-finite reward at smoke step {step_i}"
    post_20step_rounds = [int(fork_env.snapshot_env_round(i)) for i in range(n_smoke_envs)]
    assert all(r >= 11 for r in post_20step_rounds), f"Post-20step rounds unexpected: {post_20step_rounds}"

    # Verify episode-end auto-fork triggers cleanly into R11-R15
    short_fork_env = btdb_env.VecOffsideEnv(
        data_dir, 4, 6, 12, 26, 0.0, False, [map_path], 0, True, False, 12345
    )
    short_fork_env.set_fork_archive(list(snaps), 1.0, include_bots=True)
    obs4 = np.empty((4, V5_OBS_DIM), dtype=np.uint16)
    tm4 = np.empty((4, V5_NUM_TYPES), dtype=np.bool_)
    pm4 = np.empty((4, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand4 = np.empty((4, 3, 2), dtype=np.uint64)
    rew4 = np.empty((4,), dtype=np.float32)
    done4 = np.empty((4,), dtype=np.float32)
    rnd4 = np.ones((4,), dtype=np.int32)
    win4 = np.empty((4,), dtype=np.int32)
    aw4 = np.ones((4,), dtype=np.uint8)
    dt4 = np.ones((4,), dtype=np.uint8)
    mids4 = np.empty((4,), dtype=np.int64)
    z4 = np.zeros((4,), dtype=np.int64)
    short_fork_env.reset_v5_into_bf16(obs4, tm4, pm4, place_mode="oracle_ptr", cand_bits_p0=cand4, map_ids=mids4)
    for _ in range(5):
        short_fork_env.step_v5_into_bf16(
            z4, z4, z4, None, None, None,
            obs4, tm4, pm4, rew4, done4, rnd4, win4, aw4, dt4,
            place_mode="oracle_ptr", cand_bits_p0=cand4, map_ids=mids4,
        )
        if (done4 > 0.5).all():
            break
    reset_rounds = [int(short_fork_env.snapshot_env_round(i)) for i in range(4)]
    assert all(r in VALID_ARCHIVE_ROUNDS for r in reset_rounds), f"Fork episode-end rounds unexpected: {reset_rounds}"

    # Verify ForkStageScheduler loads cleanly with strict sim_hash check
    v14_p = Path("data/fork_archives/offside_v2026_14_r11_31_s13exp_train.btdbarch")
    v5_brf_p = Path("data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch")
    stage_archives: List[Dict[str, Any]] = [{"path": str(archive_path), "weight": 0.50}]
    if v14_p.exists():
        stage_archives.append({"path": str(v14_p), "weight": 0.25})
    if v5_brf_p.exists():
        stage_archives.append({"path": str(v5_brf_p), "weight": 0.25})

    def _loader_strict(p: str) -> List[Any]:
        return load_fork_archive(p, expected_sim_hash=sim_hash_val)[0]

    sched = ForkStageScheduler(
        [
            {
                "name": "v15_anticross14_scheduler_check",
                "start_upd": 0,
                "end_upd": 100,
                "prob_start": 0.60,
                "prob_end": 0.25,
                "archives": stage_archives,
            }
        ]
    )
    counts = sched.preload_archives(_loader_strict, rng_seed=1501)
    mixed_snaps = sched.get_stage_snaps(0)
    assert len(mixed_snaps) > 0
    short_fork_env.set_fork_archive(mixed_snaps, 1.0, include_bots=True)
    assert int(short_fork_env.fork_archive_len) == len(mixed_snaps)
    short_fork_env.reset_v5_into_bf16(obs4, tm4, pm4, place_mode="oracle_ptr", cand_bits_p0=cand4, map_ids=mids4)
    for _ in range(5):
        short_fork_env.step_v5_into_bf16(
            z4, z4, z4, None, None, None,
            obs4, tm4, pm4, rew4, done4, rnd4, win4, aw4, dt4,
            place_mode="oracle_ptr", cand_bits_p0=cand4, map_ids=mids4,
        )
        if (done4 > 0.5).all():
            break
    mixed_rounds = [int(short_fork_env.snapshot_env_round(i)) for i in range(4)]
    assert all(r >= 11 for r in mixed_rounds), f"Mixed scheduler fork rounds unexpected: {mixed_rounds}"

    return {
        "live_restore_twin_pass": True,
        "pair_checks": pair_checks,
        "smoke_20step_pass": True,
        "smoke_20step_post_restore_rounds": post_restore_rounds,
        "smoke_20step_post_20step_rounds": post_20step_rounds,
        "standalone_fork_reset_rounds": reset_rounds,
        "scheduler_archives": [a["path"].replace("\\", "/") for a in stage_archives],
        "scheduler_stage_snaps": int(counts[0]),
        "scheduler_reset_rounds": mixed_rounds,
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Harvest clean, consecutive [base, swapped_twin] R11.0-R15.8 Anti-Cross14 Offside "
            "fork archive (.btdbarch) from 5-way Stage-14 defenders vs exp_farm14_cross (65%), "
            "r16_s6_counter_b (20%, flat, wait1_only=False via split), and exp_farm14_self (15%)."
        )
    )
    p.add_argument("--num-snaps", type=int, default=2400, help="Total mirrored snapshots (even; default 2400 = 1200 pairs)")
    p.add_argument("--seed", type=int, default=202615, help="Master deterministic RNG seed")
    p.add_argument("--out", default=OUT_ARCHIVE_DEFAULT, help="Output .btdbarch path")
    p.add_argument("--out-summary", default=OUT_SUMMARY_DEFAULT, help="JSON summary output path")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--map-path", default=MAP_PATH_DEFAULT)
    p.add_argument("--n-envs", type=int, default=128, help="Parallel envs per matchup batch (default 128)")
    p.add_argument("--max-steps", type=int, default=9000, help="Max macro steps per matchup pass (default 9000)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=36000)
    p.add_argument("--over-mult", type=float, default=1.25, help="Oversampling factor before priority selection (default 1.25)")
    p.add_argument("--device", default="cuda", choices=["auto", "cpu", "cuda"], help="Inference device (default cuda)")
    p.add_argument(
        "--expected-sim-hash",
        default=EXPECTED_SIM_HASH_DEFAULT,
        help="Expected sim_hash assertion (empty string to disable)",
    )
    p.add_argument(
        "--smoke",
        "--dry-smoke",
        dest="smoke",
        action="store_true",
        help="Tiny 160-snap end-to-end verification in an auto-cleaned temp dir",
    )
    return p.parse_args(argv)


def _run_harvest(args: argparse.Namespace) -> int:
    import torch
    import btdb_env
    from rl.train_v5 import load_v5_model

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(args.seed))

    num_snaps = int(args.num_snaps)
    if num_snaps <= 0 or num_snaps % 2 != 0:
        raise ValueError(f"--num-snaps must be a positive even integer, got {num_snaps}")
    total_base_target = num_snaps // 2

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    obs_dim = int(btdb_env.V5_OBS_DIM)
    if args.expected_sim_hash and sim_hash_val != str(args.expected_sim_hash):
        raise RuntimeError(
            f"sim_hash mismatch: env={sim_hash_val} != expected={args.expected_sim_hash}"
        )

    matchup_quotas = allocate_matchup_strata_quotas(total_base_target)
    over_mult = float(args.over_mult)

    print(
        f"[HARVEST-V15-R11-16-ANTICROSS14] sim_hash={sim_hash_val} ({phys_ver}) | map={args.map_path}\n"
        f"  target: {num_snaps} mirrored snaps ({total_base_target} consecutive [base, twin] pairs)\n"
        f"  strata weights: {STRATA_WEIGHTS} | over_mult={over_mult:.2f} | min_lives={MIN_LIVES:.0f}\n"
        f"  rules: canonical decoupled_v1 wait1_only=True defenders; per-seat wait1_only split for legacy flat r16_s6_counter_b\n"
        f"  smoke={bool(args.smoke)} | seed={args.seed} | device={args.device} | n_envs={args.n_envs}",
        flush=True,
    )
    for d in DEFENDER_SPECS:
        row_str = " | ".join(
            f"{o.label}:"
            f"{matchup_quotas[(d.label, o.label)][STRATUM_R11]}/"
            f"{matchup_quotas[(d.label, o.label)][STRATUM_R12]}/"
            f"{matchup_quotas[(d.label, o.label)][STRATUM_R13]}/"
            f"{matchup_quotas[(d.label, o.label)][STRATUM_R14_15]}"
            for o in ATTACKER_SPECS
        )
        print(f"  quota[{d.label:25s}] (R11/R12/R13/R14-15 base pairs): {row_str}", flush=True)

    # Pre-load all 5 defender and 3 attacker models once on CUDA
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model_encoder_modes: Dict[str, str] = {}
    model_wait1_flags: Dict[str, bool] = {}
    cached_def_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    for d in DEFENDER_SPECS:
        m_d, ck_d = load_v5_model(
            str(d.ckpt_path),
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(d.allow_hash_mismatch),
        )
        m_d = m_d.to(device=device, dtype=amp_dtype).eval()
        enc_mode = str(getattr(m_d, "tower_encoder_mode", "flat"))
        assert enc_mode == d.expected_encoder, (
            f"Defender {d.label} expected encoder {d.expected_encoder}, got {enc_mode}"
        )
        cached_def_models[d.label] = (m_d, ck_d)
        model_encoder_modes[d.label] = enc_mode
        model_wait1_flags[d.label] = bool(d.wait1_only)
        print(
            f"  [LOAD-DEF] {d.label:25s} <- {d.ckpt_path} | tower_encoder_mode={enc_mode} | wait1_only={d.wait1_only}",
            flush=True,
        )

    cached_opp_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    for o in ATTACKER_SPECS:
        m_o, ck_o = load_v5_model(
            str(o.ckpt_path),
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(o.allow_hash_mismatch),
        )
        m_o = m_o.to(device=device, dtype=amp_dtype).eval()
        enc_mode = str(getattr(m_o, "tower_encoder_mode", "flat"))
        assert enc_mode == o.expected_encoder, (
            f"Attacker {o.label} expected encoder {o.expected_encoder}, got {enc_mode}"
        )
        cached_opp_models[o.label] = (m_o, ck_o)
        model_encoder_modes[o.label] = enc_mode
        model_wait1_flags[o.label] = bool(o.wait1_only)
        print(
            f"  [LOAD-ATK] {o.label:25s} <- {o.ckpt_path} | tower_encoder_mode={enc_mode} | wait1_only={o.wait1_only}",
            flush=True,
        )

    candidates: List[CandidateBaseRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[int, int, str]] = set()
    seed_cursor = int(args.seed) * 23 + 409

    for defender in DEFENDER_SPECS:
        for opp in ATTACKER_SPECS:
            s_targets = matchup_quotas[(defender.label, opp.label)]
            if sum(s_targets.values()) <= 0:
                continue

            local_caps = {
                s: (
                    0
                    if s_targets[s] <= 0
                    else max(
                        int(s_targets[s]) + (1 if args.smoke else 3),
                        int(math.ceil(s_targets[s] * over_mult)),
                    )
                )
                for s in STRATA_ORDER
            }

            max_cap = max(local_caps.values()) if local_caps else 1
            if local_caps[STRATUM_R14_15] > 0:
                cell_n_envs = int(args.n_envs)
            else:
                cell_n_envs = min(
                    int(args.n_envs),
                    max(32, int(math.ceil(max_cap * 1.8 / 8.0)) * 8),
                )

            _harvest_neural_def_vs_opponent(
                defender=defender,
                opp=opp,
                data_dir=args.data_dir,
                map_path=args.map_path,
                records=candidates,
                seen_inner=seen_inner,
                seen_rt_sha=seen_rt_sha,
                local_caps=local_caps,
                n_envs=cell_n_envs,
                max_steps=int(args.max_steps),
                frame_skip=int(args.frame_skip),
                max_ticks=int(args.max_ticks),
                seed=seed_cursor,
                rng=rng,
                device_str=str(args.device),
                max_per_ep_stratum=1,
                cached_def_model=cached_def_models[defender.label],
                cached_opp_model=cached_opp_models[opp.label],
                r14_15_stall_steps=600 if args.smoke else 2200,
                no_r14_abort_steps=900 if args.smoke else 2800,
                allow_r13_fallback_for_s4=False,
            )
            seed_cursor += 61

            # Automatic top-up passes (up to 2):
            # Pass 1 tries genuine R14-15 first; Pass 2 enables graceful R13.5+ fallback ONLY if S4 is still scarce!
            for topup_try in range(2):
                have_by_s = {
                    s: sum(
                        1
                        for r in candidates
                        if r.defender_label == defender.label and r.opp_label == opp.label and r.stratum == s
                    )
                    for s in STRATA_ORDER
                }
                deficits = {s: max(0, int(s_targets[s]) - have_by_s[s]) for s in STRATA_ORDER}
                if sum(deficits.values()) == 0:
                    break
                rem_caps = {
                    s: (0 if deficits[s] == 0 else deficits[s] + 2)
                    for s in STRATA_ORDER
                }
                use_r13_fb = (topup_try == 1) and (deficits[STRATUM_R14_15] > 0)
                print(
                    f"  [TOP-UP {topup_try + 1}] {defender.label} vs {opp.label} "
                    f"deficits={deficits} -> caps={rem_caps} (r13_5_fb={use_r13_fb})",
                    flush=True,
                )
                _harvest_neural_def_vs_opponent(
                    defender=defender,
                    opp=opp,
                    data_dir=args.data_dir,
                    map_path=args.map_path,
                    records=candidates,
                    seen_inner=seen_inner,
                    seen_rt_sha=seen_rt_sha,
                    local_caps=rem_caps,
                    n_envs=int(args.n_envs),
                    max_steps=min(int(args.max_steps), 4500),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=seed_cursor,
                    rng=rng,
                    device_str=str(args.device),
                    max_per_ep_stratum=1 + topup_try,
                    cached_def_model=cached_def_models[defender.label],
                    cached_opp_model=cached_opp_models[opp.label],
                    r14_15_stall_steps=500 if args.smoke else 1600,
                    no_r14_abort_steps=700 if args.smoke else 2000,
                    allow_r13_fallback_for_s4=use_r13_fb,
                )
                seed_cursor += 61

    selected_bases, s4_r13_fallbacks = select_matchup_stratified(
        candidates, matchup_quotas, rng
    )
    assert len(selected_bases) == total_base_target

    out_path = Path(args.out)
    write_consecutive_mirrored_archive(
        out_path, selected_bases, sim_hash_val, obs_dim, args.map_path, rng
    )

    audit = audit_archive(out_path, sim_hash_val)
    assert audit["num_records"] == num_snaps
    live_check = verify_live_env_and_scheduler(
        args.data_dir, args.map_path, out_path, audit["_snaps"], audit["_metas"], sim_hash_val
    )

    audit_clean = {k: v for k, v in audit.items() if not k.startswith("_")}
    summary = {
        "timestamp_utc": _utc_now(),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
        "model_encoder_modes": model_encoder_modes,
        "model_wait1_flags": model_wait1_flags,
        "s4_r13_5_fallbacks": s4_r13_fallbacks,
        "archive": audit_clean,
        "live_check": live_check,
    }

    if args.out_summary:
        out_s = Path(args.out_summary)
        out_s.parent.mkdir(parents=True, exist_ok=True)
        tmp_s = out_s.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(tmp_s, out_s)

    mp = audit["mean_starting_per_player"]
    ds = audit["defender_side_stats"]
    print("\n============= V15 R11.0-R15.8 ANTI-CROSS14 ARCHIVE AUDIT =============", flush=True)
    print(f"  path          : {audit['path']} ({audit['size_mb']:.3f} MB / {audit['size_bytes']} bytes)", flush=True)
    print(f"  sha256        : {audit['sha256']}", flush=True)
    print(f"  sim_hash      : {audit['sim_hash']} ({audit['sim_physics_version']})", flush=True)
    print(
        f"  records       : {audit['num_records']} ({audit['base_pairs']} consecutive [base, twin] pairs) | "
        f"unique_eps={audit['unique_source_episodes']} | dup_inner={audit['duplicate_inner_states']} | "
        f"min_lives={audit['min_lives_seen']:.0f} | max_seat_skew={audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    print(f"  rounds        : {audit['rounds']}", flush=True)
    print(f"  strata        : {audit['strata']}", flush=True)
    if s4_r13_fallbacks:
        print(f"  s4_r13_5_fb   : {s4_r13_fallbacks}", flush=True)
    print(f"  defenders     : {audit['defenders']}", flush=True)
    print(f"  opponents     : {audit['opponents']}", flush=True)
    print(f"  sources       : {audit['sources']}", flush=True)
    print(
        f"  mean/player   : farms={mp['farms']:.3f} | 2-0+={mp['farms_20_plus']:.3f} | "
        f"jugg={mp['jugg']:.3f} | cash=${mp['cash']:.1f} | NW=${mp['net_worth']:.1f} | "
        f"lives={mp['lives']:.1f} | eco={mp['eco']:.1f}",
        flush=True,
    )
    print(
        f"  defender side : farms={ds['mean_farms']:.3f} | 2-0+={ds['mean_farms_20_plus']:.3f} "
        f"(>=1: {ds['pct_ge_1_plantation']:.1f}%, >=2: {ds['pct_ge_2_plantations']:.1f}%) | "
        f"jugg={ds['mean_jugg']:.3f} | cash=${ds['mean_cash']:.1f} | NW=${ds['mean_net_worth']:.1f} | "
        f"anyRush={ds['pct_active_any_sent_rush_or_queued']:.1f}% | "
        f"Zebra={ds['pct_active_sent_zebra']:.1f}% | RB/Ceram={ds['pct_active_sent_rainbow_or_ceramic']:.1f}% | "
        f"CamoRegrow={ds['pct_active_camo_regrow']:.1f}% | BB={ds['pct_active_bloon_boost']:.1f}%",
        flush=True,
    )
    for d in DEFENDER_SPECS:
        pds = audit["per_defender_stats"][d.label]
        ds_s = audit["by_defender_stratum_snaps"][d.label]
        print(
            f"    def[{d.label:25s}]: snaps={pds['snaps']:4d} "
            f"(R11={ds_s[STRATUM_R11]}/R12={ds_s[STRATUM_R12]}/R13={ds_s[STRATUM_R13]}/R14-15={ds_s[STRATUM_R14_15]}) | "
            f"farms={pds['mean_farms']:.3f} | 2-0+={pds['mean_farms_20_plus']:.3f} | NW=${pds['mean_net_worth']:.1f} | "
            f"anyRush={pds['pct_active_any_rush']:.1f}% | RB={pds['pct_active_rb_ceram']:.1f}% | "
            f"CR={pds['pct_active_camo_regrow']:.1f}% | BB={pds['pct_active_bb']:.1f}%",
            flush=True,
        )
    for o in ATTACKER_SPECS:
        os_s = audit["by_opponent_stratum_snaps"][o.label]
        print(
            f"    atk[{o.label:25s}]: snaps={audit['opponents'].get(o.label, 0):4d} "
            f"(R11={os_s[STRATUM_R11]}/R12={os_s[STRATUM_R12]}/R13={os_s[STRATUM_R13]}/R14-15={os_s[STRATUM_R14_15]})",
            flush=True,
        )
    for s in STRATA_ORDER:
        pss = audit["per_stratum_stats"][s]
        print(
            f"    stratum[{s:30s}]: snaps={pss['snaps']:4d} | "
            f"el=[{pss['elapsed_min_s']:.2f}..{pss['elapsed_max_s']:.2f}]s (mean {pss['elapsed_mean_s']:.2f}s) | "
            f"farms={pss['mean_def_farms']:.3f} | Jugg={pss['pct_def_jugg']:.1f}% | TB>=1={pss['pct_def_tb_left_ge_1']:.1f}% | "
            f"anyRush={pss['pct_active_any_rush']:.1f}% | Zebra={pss['pct_active_zebra']:.1f}% | "
            f"RB={pss['pct_active_rb_ceram']:.1f}% | CR={pss['pct_active_camo_regrow']:.1f}% | BB={pss['pct_active_bb']:.1f}%",
            flush=True,
        )
    print(
        f"  live_check    : twin_restore=PASS ({len(live_check['pair_checks'])} defenders) | "
        f"smoke_20step=PASS (post_restore={live_check['smoke_20step_post_restore_rounds']}, "
        f"post_20step={live_check['smoke_20step_post_20step_rounds']}) | "
        f"standalone_reset_rounds={live_check['standalone_fork_reset_rounds']} | "
        f"scheduler_snaps={live_check.get('scheduler_stage_snaps', 'n/a')}",
        flush=True,
    )
    print(f"  wall_clock    : {summary['wall_clock_s']:.1f}s", flush=True)
    print("========================================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="v15_r11_16_anticross14_smoke_"))
        try:
            args.num_snaps = 160
            args.n_envs = min(int(args.n_envs), 64)
            args.max_steps = min(int(args.max_steps), 3000)
            args.over_mult = 1.20
            args.out = str(tmp_dir / "smoke_v15_anticross14.btdbarch")
            args.out_summary = ""
            rc = _run_harvest(args)
            print(f"[SMOKE-PASS] Cleaning up temporary directory: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return _run_harvest(args)


if __name__ == "__main__":
    raise SystemExit(main())
