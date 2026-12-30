"""
Offside-Farm Stage 14.0B — `R11.0-R31.5` `exp_farm13_cross` SMFC-Trap & `exp_farm13_self`
Macro-BFB Fork Archive Harvester (`scripts/harvest_offside_s13exp_forks_v14.py`).

Harvests a clean, exact mirror-balanced (`[base, swapped_twin]` consecutive pairs),
`sim_hash`-matched Offside (`data/maps/offside.toml`) `BTDBARCHv1` archive covering
Stage-13 defenders against Stage-13 cross/self exploiters & Stage-12 specialists across
`R11.0-R31.5` with smart attacker-to-stratum routing (zero stall steps for early rushers).

Output archive:
  - `data/fork_archives/offside_v2026_14_r11_31_s13exp_train.btdbarch`
    (default `--num-snaps 2400` = 1,200 base + 1,200 swapped twins)
  - `logs/offside_farm_s14/harvest_v14_summary.json`

All 8 checkpoints are native canonical `decoupled_v1`, `wait1_only=True`,
`forbid_subbrf_farm_p2=False`, strict `allow_hash_mismatch=False`:
  - `exp_farm13_cross`          (`checkpoints_offside_farm_s13/exp_farm13_cross/latest.pt`)
  - `exp_farm13_self`           (`checkpoints_offside_farm_s13/exp_farm13_self/latest.pt`)
  - `offside_s12_rush_defender` (`checkpoints_offside_farm_s12/offside_s12_rush_defender/ckpt_u450.pt`)
  - `offside_s12_jugg_defender` (`checkpoints_offside_farm_s12/offside_s12_jugg_defender/ckpt_u500.pt`)
  - `offside_s13_jugg_defender` (`checkpoints_offside_farm_s13/offside_s13_jugg_defender/ckpt_u450.pt`)
  - `farm_s13_wB`               (`checkpoints_offside_farm_s13/farm_s13_wB/ckpt_u700.pt`)
  - `farm_s13_flagship`         (`checkpoints_offside_farm_s13/farm_s13_flagship/ckpt_u750.pt`)
  - `farm_s13_moab_counter`     (`checkpoints_offside_farm_s13/farm_s13_moab_counter/ckpt_u750.pt`)

4-Stratum Round Allocation (`R11.0-R31.5`, exact 1,200 base pairs = 2,400 snaps, DFA-only, `lives >= 40`):
  1. `r11_12_zebra_bait`          (15% = 360 snaps = 180 pairs): R11-R12, elapsed in [0.5..12.0]s
     - Attackers: `exp_farm13_cross` 75% (135), `offside_s12_jugg_defender` 25% (45)
     - Defenders: `farm_s13_wB` 35%, `farm_s13_flagship` 30%, `farm_s13_moab_counter` 20%, `offside_s13_jugg_defender` 15%
     - Farmer cells require `def_farms >= 1`.
  2. `r13_14_smfc_trap_window`    (35% = 840 snaps = 420 pairs): R13-R14, elapsed in [0.2..13.0]s
     - Attackers: `exp_farm13_cross` 70% (294), `offside_s12_rush_defender` 30% (126)
     - Defenders: `farm_s13_wB` 35%, `farm_s13_flagship` 30%, `farm_s13_moab_counter` 20%, `offside_s13_jugg_defender` 15%
     - Filter: `def_jugg >= 1 OR def_farms >= 1 OR def_cash >= 2500`.
  3. `r15_16_lead_execution_hold` (20% = 480 snaps = 240 pairs): R15-R16, elapsed in [0.2..14.0]s
     - Attackers: `exp_farm13_cross` 80% (192), `offside_s12_jugg_defender` 20% (48)
     - Defenders: `farm_s13_wB` 40%, `exp_farm13_self` 30%, `offside_s13_jugg_defender` 30%
     - Graceful zero-stall rerouting if `offside_s13_jugg_defender vs exp_farm13_cross` rarely reaches R15 with `lives >= 40`.
  4. `r20_31_macro_bfb_endgame`   (30% = 720 snaps = 360 pairs): R20-R24 (10% = 120 pairs) + R26-R31 (20% = 240 pairs), elapsed in [0.2..15.0]s
     - Attackers: `exp_farm13_self` 80% (288 pairs: 48 in R20-R24 + 240 in R26-R31), `offside_s12_jugg_defender` 20% (72 pairs in R20-R24)
     - Defenders: `farm_s13_wB` 40%, `farm_s13_flagship` 35%, `farm_s13_moab_counter` 25%

Usage:
  .venv/Scripts/python.exe scripts/harvest_offside_s13exp_forks_v14.py --device cuda --n-envs 128
  .venv/Scripts/python.exe scripts/harvest_offside_s13exp_forks_v14.py --device cuda --n-envs 64 --smoke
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
# Constants, Model Specs & 4-Stratum / 5-Bucket Specification
# =============================================================================

DATA_DIR_DEFAULT = "data"
MAP_PATH_DEFAULT = "data/maps/offside.toml"
OUT_ARCHIVE_DEFAULT = "data/fork_archives/offside_v2026_14_r11_31_s13exp_train.btdbarch"
OUT_SUMMARY_DEFAULT = "logs/offside_farm_s14/harvest_v14_summary.json"
EXPECTED_SIM_HASH_DEFAULT = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"

ENV_SNAP_MAGIC = b"BTDBSNAP\x01"
SWAP_RNG_XOR = 0x9E3779B97F4A7C15
DFA_TOWER_KINDS = frozenset({"DartMonkey", "BananaFarm", "MonkeyAce"})
MOAB_CLASS_BLOON_KINDS = frozenset({"Moab", "Bfb", "Zomg"})
BFB_ZOMG_BLOON_KINDS = frozenset({"Bfb", "Zomg"})
ZOMG_BLOON_KINDS = frozenset({"Zomg"})
BFB_BLOON_KINDS = frozenset({"Bfb"})
MOAB_ONLY_BLOON_KINDS = frozenset({"Moab"})
LEAD_BLOON_KINDS = frozenset({"Lead"})
HIGH_RUSH_BLOON_KINDS = frozenset({"Rainbow", "Ceramic"})
ZEBRA_BLOON_KINDS = frozenset({"Zebra"})
RUSH_BLOON_KINDS = frozenset({"Moab", "Bfb", "Zomg", "Ceramic", "Rainbow", "Zebra", "Lead", "White", "Black"})

MIN_LIVES = 40.0
R11_12_MIN_ELAPSED_S = 0.5
R11_12_MAX_ELAPSED_S = 12.0
R13_14_MIN_ELAPSED_S = 0.2
R13_14_MAX_ELAPSED_S = 13.0
R15_16_MIN_ELAPSED_S = 0.2
R15_16_MAX_ELAPSED_S = 14.0
R20_31_MIN_ELAPSED_S = 0.2
R20_31_MAX_ELAPSED_S = 15.0

# Canonical 4 Strata
STRATUM_R11_12 = "r11_12_zebra_bait"
STRATUM_R13_14 = "r13_14_smfc_trap_window"
STRATUM_R15_16 = "r15_16_lead_execution_hold"
STRATUM_R20_31 = "r20_31_macro_bfb_endgame"

STRATA_ORDER: Tuple[str, ...] = (
    STRATUM_R11_12,
    STRATUM_R13_14,
    STRATUM_R15_16,
    STRATUM_R20_31,
)
STRATA_WEIGHTS: Dict[str, float] = {
    STRATUM_R11_12: 0.15,
    STRATUM_R13_14: 0.35,
    STRATUM_R15_16: 0.20,
    STRATUM_R20_31: 0.30,
}

# 5 Internal Harvesting / Allocation Buckets (splits Stratum 4 cleanly into R20-R24 & R26-R31)
BUCKET_R11_12 = "r11_12_zebra_bait"
BUCKET_R13_14 = "r13_14_smfc_trap_window"
BUCKET_R15_16 = "r15_16_lead_execution_hold"
BUCKET_R20_24 = "r20_24_macro_mid"
BUCKET_R26_31 = "r26_31_bfb_endgame"

BUCKETS_ORDER: Tuple[str, ...] = (
    BUCKET_R11_12,
    BUCKET_R13_14,
    BUCKET_R15_16,
    BUCKET_R20_24,
    BUCKET_R26_31,
)
BUCKET_TO_STRATUM: Dict[str, str] = {
    BUCKET_R11_12: STRATUM_R11_12,
    BUCKET_R13_14: STRATUM_R13_14,
    BUCKET_R15_16: STRATUM_R15_16,
    BUCKET_R20_24: STRATUM_R20_31,
    BUCKET_R26_31: STRATUM_R20_31,
}
BUCKET_WEIGHTS: Dict[str, float] = {
    BUCKET_R11_12: 0.15,  # 180 pairs = 360 snaps
    BUCKET_R13_14: 0.35,  # 420 pairs = 840 snaps
    BUCKET_R15_16: 0.20,  # 240 pairs = 480 snaps
    BUCKET_R20_24: 0.10,  # 120 pairs = 240 snaps
    BUCKET_R26_31: 0.20,  # 240 pairs = 480 snaps
}

VALID_ARCHIVE_ROUNDS = frozenset({11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31})


@dataclass(frozen=True)
class AgentSpec:
    label: str
    ckpt_path: str
    is_farmer: bool
    wait1_only: bool = True
    allow_hash_mismatch: bool = False


AGENT_SPECS: Tuple[AgentSpec, ...] = (
    AgentSpec(
        label="exp_farm13_cross",
        ckpt_path="checkpoints_offside_farm_s13/exp_farm13_cross/latest.pt",
        is_farmer=False,
    ),
    AgentSpec(
        label="exp_farm13_self",
        ckpt_path="checkpoints_offside_farm_s13/exp_farm13_self/latest.pt",
        is_farmer=True,
    ),
    AgentSpec(
        label="offside_s12_rush_defender",
        ckpt_path="checkpoints_offside_farm_s12/offside_s12_rush_defender/ckpt_u450.pt",
        is_farmer=False,
    ),
    AgentSpec(
        label="offside_s12_jugg_defender",
        ckpt_path="checkpoints_offside_farm_s12/offside_s12_jugg_defender/ckpt_u500.pt",
        is_farmer=False,
    ),
    AgentSpec(
        label="offside_s13_jugg_defender",
        ckpt_path="checkpoints_offside_farm_s13/offside_s13_jugg_defender/ckpt_u450.pt",
        is_farmer=False,
    ),
    AgentSpec(
        label="farm_s13_wB",
        ckpt_path="checkpoints_offside_farm_s13/farm_s13_wB/ckpt_u700.pt",
        is_farmer=True,
    ),
    AgentSpec(
        label="farm_s13_flagship",
        ckpt_path="checkpoints_offside_farm_s13/farm_s13_flagship/ckpt_u750.pt",
        is_farmer=True,
    ),
    AgentSpec(
        label="farm_s13_moab_counter",
        ckpt_path="checkpoints_offside_farm_s13/farm_s13_moab_counter/ckpt_u750.pt",
        is_farmer=True,
    ),
)
AGENT_BY_LABEL: Dict[str, AgentSpec] = {a.label: a for a in AGENT_SPECS}

# Ordered lists of defender & attacker labels used across the 5 buckets
DEFENDER_LABELS: Tuple[str, ...] = (
    "offside_s13_jugg_defender",  # Harvested FIRST so any scarce R15-16 reroutes seamlessly!
    "farm_s13_wB",
    "farm_s13_flagship",
    "farm_s13_moab_counter",
    "exp_farm13_self",
)
OPPONENT_LABELS: Tuple[str, ...] = (
    "exp_farm13_cross",
    "offside_s12_rush_defender",
    "offside_s12_jugg_defender",
    "exp_farm13_self",
)

# Per-bucket exact defender & attacker weights matching Reviewer #2 Spec:
#   - S1 (R11-12, 15%): atk cross 75% / s12_jugg 25%; def wB 35% / flagship 30% / moab_counter 20% / s13_jugg 15%
#   - S2 (R13-14, 35%): atk cross 70% / s12_rush 30%; def wB 35% / flagship 30% / moab_counter 20% / s13_jugg 15%
#   - S3 (R15-16, 20%): atk cross 80% / s12_jugg 20%; def wB 40% / exp_farm13_self 30% / s13_jugg 30%
#   - S4A (R20-24, 10%): atk exp_farm13_self 40% (48/120) / s12_jugg 60% (72/120); def wB 40% / flagship 35% / moab_counter 25%
#   - S4B (R26-31, 20%): atk exp_farm13_self 100% (240/240); def wB 40% / flagship 35% / moab_counter 25%
#   Note on S4 combined (30% = 360 pairs):
#     exp_farm13_self = 48 + 240 = 288 pairs (exact 80% of 360!)
#     offside_s12_jugg_defender = 72 + 0 = 72 pairs (exact 20% of 360, all in R20-R24!)
#     defenders = wB 144 (40%), flagship 126 (35%), moab_counter 90 (25%) — exact!
BUCKET_DEFENDER_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    BUCKET_R11_12: [
        ("farm_s13_wB", 0.35),
        ("farm_s13_flagship", 0.30),
        ("farm_s13_moab_counter", 0.20),
        ("offside_s13_jugg_defender", 0.15),
    ],
    BUCKET_R13_14: [
        ("farm_s13_wB", 0.35),
        ("farm_s13_flagship", 0.30),
        ("farm_s13_moab_counter", 0.20),
        ("offside_s13_jugg_defender", 0.15),
    ],
    BUCKET_R15_16: [
        ("farm_s13_wB", 0.40),
        ("exp_farm13_self", 0.30),
        ("offside_s13_jugg_defender", 0.30),
    ],
    BUCKET_R20_24: [
        ("farm_s13_wB", 0.40),
        ("farm_s13_flagship", 0.35),
        ("farm_s13_moab_counter", 0.25),
    ],
    BUCKET_R26_31: [
        ("farm_s13_wB", 0.40),
        ("farm_s13_flagship", 0.35),
        ("farm_s13_moab_counter", 0.25),
    ],
}

BUCKET_ATTACKER_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    BUCKET_R11_12: [
        ("exp_farm13_cross", 0.75),
        ("offside_s12_jugg_defender", 0.25),
    ],
    BUCKET_R13_14: [
        ("exp_farm13_cross", 0.70),
        ("offside_s12_rush_defender", 0.30),
    ],
    BUCKET_R15_16: [
        ("exp_farm13_cross", 0.80),
        ("offside_s12_jugg_defender", 0.20),
    ],
    BUCKET_R20_24: [
        ("exp_farm13_self", 0.40),
        ("offside_s12_jugg_defender", 0.60),
    ],
    BUCKET_R26_31: [
        ("exp_farm13_self", 1.00),
    ],
}


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _round_to_bucket_hint(r: int) -> Optional[str]:
    if r in (11, 12):
        return BUCKET_R11_12
    if r in (13, 14):
        return BUCKET_R13_14
    if r in (15, 16):
        return BUCKET_R15_16
    if 20 <= r <= 24:
        return BUCKET_R20_24
    if 26 <= r <= 31:
        return BUCKET_R26_31
    return None


# =============================================================================
# Snapshot Parsing, Exact P0<->P1 Swapping & State Classification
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
    n_farm_40 = 0
    n_jug = 0
    n_jug_42 = 0
    n_spult = 0
    n_trip = 0
    n_smfc = 0
    n_ace = 0
    n_ace_gz = 0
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
                n_farm_40 += 1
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
            if p2 >= 4:
                n_ace_gz += 1

    sent_moab = 0
    any_moab = 0
    sent_bfb = 0
    any_bfb = 0
    sent_zomg = 0
    any_zomg = 0
    sent_lead = 0
    any_lead = 0
    sent_high_rush = 0
    sent_zebra = 0
    sent_rush_all = 0
    sent_boosted_rush = 0
    sent_camo_regrow = 0
    sent_camo_or_regrow = 0

    for b in p.get("bloons", []):
        bk = str(b.get("kind", ""))
        orig_bk = str(b.get("original_kind", bk))
        is_sent = bool(b.get("is_sent", False))
        if bk in LEAD_BLOON_KINDS or orig_bk in LEAD_BLOON_KINDS:
            any_lead += 1
        if bk in MOAB_CLASS_BLOON_KINDS or orig_bk in MOAB_CLASS_BLOON_KINDS:
            any_moab += 1
        if bk in BFB_BLOON_KINDS or orig_bk in BFB_BLOON_KINDS:
            any_bfb += 1
        if bk in ZOMG_BLOON_KINDS or orig_bk in ZOMG_BLOON_KINDS:
            any_zomg += 1
        if is_sent:
            is_boosted = bool(b.get("boosted", False))
            is_camo = bool(b.get("camo", False))
            is_regrow = bool(b.get("regrow", False))
            if is_camo and is_regrow:
                sent_camo_regrow += 1
            if is_camo or is_regrow:
                sent_camo_or_regrow += 1
            if bk in ZOMG_BLOON_KINDS or orig_bk in ZOMG_BLOON_KINDS:
                sent_zomg += 1
                sent_moab += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in BFB_BLOON_KINDS or orig_bk in BFB_BLOON_KINDS:
                sent_bfb += 1
                sent_moab += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in MOAB_ONLY_BLOON_KINDS or orig_bk in MOAB_ONLY_BLOON_KINDS:
                sent_moab += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in LEAD_BLOON_KINDS or orig_bk in LEAD_BLOON_KINDS:
                sent_lead += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in HIGH_RUSH_BLOON_KINDS or orig_bk in HIGH_RUSH_BLOON_KINDS:
                sent_high_rush += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in ZEBRA_BLOON_KINDS or orig_bk in ZEBRA_BLOON_KINDS:
                sent_zebra += 1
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
    queued_lead = 0
    queued_moab = 0
    queued_bfb = 0
    queued_zomg = 0
    for s in inc_list:
        s_bloon = str(s.get("bloon", ""))
        if bool(s.get("camo", False)) and bool(s.get("regrow", False)):
            queued_camo_regrow += 1
        if s_bloon in LEAD_BLOON_KINDS:
            queued_lead += 1
        if s_bloon in MOAB_CLASS_BLOON_KINDS:
            queued_moab += 1
        if s_bloon in BFB_BLOON_KINDS:
            queued_bfb += 1
        if s_bloon in ZOMG_BLOON_KINDS:
            queued_zomg += 1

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
        "farms_40_plus": float(n_farm_40),
        "jugg": float(n_jug),
        "jugg_42": float(n_jug_42),
        "spult": float(n_spult),
        "trip": float(n_trip),
        "smfc": float(n_smfc),
        "ace": float(n_ace),
        "ace_gz": float(n_ace_gz),
        "sent_moab": float(sent_moab + queued_moab),
        "any_moab": float(any_moab + queued_moab),
        "sent_bfb": float(sent_bfb + queued_bfb),
        "any_bfb": float(any_bfb + queued_bfb),
        "sent_zomg": float(sent_zomg + queued_zomg),
        "any_zomg": float(any_zomg + queued_zomg),
        "sent_lead": float(sent_lead + queued_lead),
        "any_lead": float(any_lead + queued_lead),
        "sent_high_rush": float(sent_high_rush),
        "sent_zebra": float(sent_zebra),
        "sent_rush_all": float(sent_rush_all),
        "sent_boosted_rush": float(sent_boosted_rush),
        "sent_camo_regrow": float(sent_camo_regrow + queued_camo_regrow),
        "sent_camo_or_regrow": float(sent_camo_or_regrow + queued_camo_regrow),
        "incoming_sends": float(incoming_sends),
        "non_dfa": float(non_dfa),
    }


def classify_s13exp_state(
    state_dict: Dict[str, Any],
    *,
    defender_seat: int = 0,
    defender_is_farmer: bool = True,
    min_lives: float = MIN_LIVES,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Validates DFA-only, live-both (`lives >= min_lives`), and R11.0-R31.5 Stage-14 criteria.
    `defender_seat` is 0 (P0=Defender, P1=Attacker).
    Returns `(bucket_name_or_None, metrics)`.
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

    # Active play sanity guard
    if rnd in (11, 12):
        min_def_nw, min_atk_act = 1500.0, 1200.0
    elif rnd in (13, 14):
        min_def_nw, min_atk_act = 2200.0, 1800.0
    elif rnd in (15, 16):
        min_def_nw, min_atk_act = 2500.0, 2000.0
    else:
        min_def_nw, min_atk_act = 4000.0, 3500.0
    if def_m["net_worth"] < min_def_nw:
        return None, {}
    if (atk_m["net_worth"] + atk_m["total_sent_cost"]) < min_atk_act:
        return None, {}

    def_moab = def_m["sent_moab"]
    def_any_moab = def_m["any_moab"]
    def_bfb = def_m["sent_bfb"]
    def_any_bfb = def_m["any_bfb"]
    def_zomg = def_m["sent_zomg"]
    def_any_zomg = def_m["any_zomg"]
    def_lead = def_m["sent_lead"]
    def_any_lead = def_m["any_lead"]
    def_high_rush = def_m["sent_high_rush"]
    def_zebra = def_m["sent_zebra"]
    def_rush_all = def_m["sent_rush_all"]
    def_boosted_rush = def_m["sent_boosted_rush"]
    def_camo_regrow = def_m["sent_camo_regrow"]
    def_camo_or_regrow = def_m["sent_camo_or_regrow"]
    def_inc = def_m["incoming_sends"]
    atk_bb_active = 1.0 if (atk_m["bloon_boost_active_s"] > 0.0 or def_boosted_rush > 0.0) else 0.0

    has_active_rush = (
        (def_rush_all > 0.0)
        or (def_inc > 0.0)
        or (def_camo_or_regrow > 0.0)
        or (def_lead > 0.0)
        or (def_moab > 0.0)
    )
    has_active_attrition_pressure = (
        has_active_rush
        or (def_any_lead > 0.0)
        or (def_any_moab > 0.0)
    )

    metrics = {
        "round": float(rnd),
        "round_elapsed_s": el_s,
        "def_farms": def_m["farms"],
        "def_farms_20_plus": def_m["farms_20_plus"],
        "def_farms_30_plus": def_m["farms_30_plus"],
        "def_farms_40_plus": def_m["farms_40_plus"],
        "def_jugg": def_m["jugg"],
        "def_jugg_42": def_m["jugg_42"],
        "def_smfc": def_m["smfc"],
        "def_ace": def_m["ace"],
        "def_ace_gz": def_m["ace_gz"],
        "def_cash": def_m["cash"],
        "def_eco": def_m["eco"],
        "def_nw": def_m["net_worth"],
        "def_tb_left": def_m["tower_boosts_left"],
        "atk_cash": atk_m["cash"],
        "atk_eco": atk_m["eco"],
        "atk_nw": atk_m["net_worth"],
        "def_sent_moab": def_moab,
        "def_any_moab": def_any_moab,
        "def_sent_bfb": def_bfb,
        "def_any_bfb": def_any_bfb,
        "def_sent_zomg": def_zomg,
        "def_any_zomg": def_any_zomg,
        "def_sent_lead": def_lead,
        "def_any_lead": def_any_lead,
        "def_sent_high_rush": def_high_rush,
        "def_sent_zebra": def_zebra,
        "def_sent_rush_all": def_rush_all,
        "def_sent_boosted_rush": def_boosted_rush,
        "def_sent_camo_regrow": def_camo_regrow,
        "def_sent_camo_or_regrow": def_camo_or_regrow,
        "atk_bb_active": atk_bb_active,
        "def_incoming_sends": def_inc,
    }

    # Stratum 1: R11-R12 (`r11_12_zebra_bait`), elapsed in [0.5..12.0]s
    # Farmer cells require `def_farms >= 1`.
    if rnd in (11, 12) and R11_12_MIN_ELAPSED_S <= el_s <= R11_12_MAX_ELAPSED_S:
        if (not defender_is_farmer) or (def_m["farms"] >= 1.0):
            return BUCKET_R11_12, metrics
        return None, metrics

    # Stratum 2: R13-R14 (`r13_14_smfc_trap_window`), elapsed in [0.2..13.0]s
    # STRICT FILTER: Require `def_jugg >= 1 OR def_farms >= 1 OR def_cash >= 2500`
    if rnd in (13, 14) and R13_14_MIN_ELAPSED_S <= el_s <= R13_14_MAX_ELAPSED_S:
        if (def_m["jugg"] >= 1.0) or (def_m["farms"] >= 1.0) or (def_m["cash"] >= 2500.0):
            return BUCKET_R13_14, metrics
        return None, metrics

    # Stratum 3: R15-R16 (`r15_16_lead_execution_hold`), elapsed in [0.2..14.0]s
    if rnd in (15, 16) and R15_16_MIN_ELAPSED_S <= el_s <= R15_16_MAX_ELAPSED_S:
        if (
            (not defender_is_farmer)
            or (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["cash"] >= 2500.0)
            or has_active_attrition_pressure
        ):
            return BUCKET_R15_16, metrics
        return None, metrics

    # Stratum 4A: R20-R24 (`r20_24_macro_mid`), elapsed in [0.2..15.0]s
    if (20 <= rnd <= 24) and R20_31_MIN_ELAPSED_S <= el_s <= R20_31_MAX_ELAPSED_S:
        if (
            (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["ace"] >= 1.0)
            or (def_m["smfc"] >= 1.0)
            or (def_m["cash"] >= 3000.0)
            or has_active_attrition_pressure
        ):
            return BUCKET_R20_24, metrics
        return None, metrics

    # Stratum 4B: R26-R31 (`r26_31_bfb_endgame`), elapsed in [0.2..15.0]s
    if (26 <= rnd <= 31) and R20_31_MIN_ELAPSED_S <= el_s <= R20_31_MAX_ELAPSED_S:
        if (
            (def_m["farms"] >= 1.0)
            or (def_m["jugg"] >= 1.0)
            or (def_m["ace"] >= 1.0)
            or (def_m["smfc"] >= 1.0)
            or (def_m["cash"] >= 3000.0)
            or has_active_attrition_pressure
        ):
            return BUCKET_R26_31, metrics
        return None, metrics

    return None, metrics


@dataclass
class CandidateBaseRecord:
    source_episode_id: str
    defender_label: str
    defender_wait1_only: bool
    opp_label: str
    opp_wait1_only: bool
    bucket: str               # One of BUCKETS_ORDER (5 internal buckets)
    stratum: str              # One of STRATA_ORDER (4 canonical strata)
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
    def_farms_30_plus: float
    def_farms_40_plus: float
    def_jugg: float
    def_jugg_42: float
    def_smfc: float
    def_ace: float
    def_ace_gz: float
    def_cash: float
    def_eco: float
    def_sent_moab: float
    def_any_moab: float
    def_sent_bfb: float
    def_any_bfb: float
    def_sent_zomg: float
    def_any_zomg: float
    def_sent_lead: float
    def_any_lead: float
    def_sent_high_rush: float
    def_sent_zebra: float
    def_sent_rush_all: float
    def_sent_boosted_rush: float
    def_sent_camo_regrow: float
    def_sent_camo_or_regrow: float
    atk_bb_active: float
    def_incoming_sends: float


def _try_collect_candidate(
    env: Any,
    env_idx: int,
    ep_id: str,
    defender: AgentSpec,
    opp: AgentSpec,
    defender_seat: int,
    records: List[CandidateBaseRecord],
    seen_inner: Set[str],
    seen_rt_sha: Set[Tuple[int, int, str]],
    local_counts: Dict[str, int],
    local_caps: Dict[str, int],
    stats: Dict[str, int],
    *,
    min_round_elapsed_s: float = 0.0,
) -> Optional[Tuple[str, int]]:
    snap_r = int(env.snapshot_env_round(env_idx))
    bname_hint = _round_to_bucket_hint(snap_r)
    if bname_hint is None:
        return None
    if local_counts[bname_hint] >= local_caps[bname_hint]:
        return None

    snap = env.snapshot_env(env_idx)
    raw_blob = bytes(snap.to_bytes())
    _, _, _, _, _, raw_state_bytes = unpack_env_snapshot_blob(raw_blob)
    raw_dict = json.loads(raw_state_bytes)

    el_s = float(raw_dict.get("round_elapsed_s", 0.0))
    bname, metrics = classify_s13exp_state(
        raw_dict,
        defender_seat=defender_seat,
        defender_is_farmer=defender.is_farmer,
        min_lives=MIN_LIVES,
    )
    if bname is None:
        stats["filter_skips"] += 1
        return None
    if local_counts[bname] >= local_caps[bname]:
        return None

    # Allow slightly earlier capture when a live rush/lead/MOAB/BFB wave is already active on screen
    if el_s < float(min_round_elapsed_s):
        live_wave = (
            (
                bname == BUCKET_R26_31
                and el_s >= 0.4
                and (
                    metrics["def_sent_bfb"] > 0.0
                    or metrics["def_sent_zomg"] > 0.0
                    or metrics["def_any_bfb"] > 0.0
                    or metrics["def_sent_moab"] > 0.0
                )
                and el_s >= 0.55 * float(min_round_elapsed_s)
            )
            or (
                bname == BUCKET_R20_24
                and el_s >= 0.4
                and (
                    metrics["def_sent_bfb"] > 0.0
                    or metrics["def_sent_moab"] > 0.0
                    or metrics["def_any_moab"] > 0.0
                    or metrics["atk_bb_active"] > 0.0
                )
                and el_s >= 0.55 * float(min_round_elapsed_s)
            )
            or (
                bname == BUCKET_R15_16
                and el_s >= 0.4
                and (
                    metrics["def_sent_lead"] > 0.0
                    or metrics["def_sent_high_rush"] > 0.0
                    or metrics["def_sent_camo_regrow"] > 0.0
                    or metrics["atk_bb_active"] > 0.0
                )
                and el_s >= 0.60 * float(min_round_elapsed_s)
            )
            or (
                bname == BUCKET_R13_14
                and el_s >= 0.6
                and (
                    metrics["def_sent_high_rush"] > 0.0
                    or metrics["def_sent_camo_regrow"] > 0.0
                    or metrics["atk_bb_active"] > 0.0
                )
                and el_s >= 0.60 * float(min_round_elapsed_s)
            )
            or (
                bname == BUCKET_R11_12
                and el_s >= 1.2
                and (metrics["def_sent_zebra"] > 0.0 or metrics["atk_bb_active"] > 0.0)
                and el_s >= 0.70 * float(min_round_elapsed_s)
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
            bucket=bname,
            stratum=BUCKET_TO_STRATUM[bname],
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
            def_farms_30_plus=float(metrics["def_farms_30_plus"]),
            def_farms_40_plus=float(metrics["def_farms_40_plus"]),
            def_jugg=float(metrics["def_jugg"]),
            def_jugg_42=float(metrics["def_jugg_42"]),
            def_smfc=float(metrics["def_smfc"]),
            def_ace=float(metrics["def_ace"]),
            def_ace_gz=float(metrics["def_ace_gz"]),
            def_cash=float(metrics["def_cash"]),
            def_eco=float(metrics["def_eco"]),
            def_sent_moab=float(metrics["def_sent_moab"]),
            def_any_moab=float(metrics["def_any_moab"]),
            def_sent_bfb=float(metrics["def_sent_bfb"]),
            def_any_bfb=float(metrics["def_any_bfb"]),
            def_sent_zomg=float(metrics["def_sent_zomg"]),
            def_any_zomg=float(metrics["def_any_zomg"]),
            def_sent_lead=float(metrics["def_sent_lead"]),
            def_any_lead=float(metrics["def_any_lead"]),
            def_sent_high_rush=float(metrics["def_sent_high_rush"]),
            def_sent_zebra=float(metrics["def_sent_zebra"]),
            def_sent_rush_all=float(metrics["def_sent_rush_all"]),
            def_sent_boosted_rush=float(metrics["def_sent_boosted_rush"]),
            def_sent_camo_regrow=float(metrics["def_sent_camo_regrow"]),
            def_sent_camo_or_regrow=float(metrics["def_sent_camo_or_regrow"]),
            atk_bb_active=float(metrics["atk_bb_active"]),
            def_incoming_sends=float(metrics["def_incoming_sends"]),
        )
    )
    local_counts[bname] += 1
    if metrics["def_farms_20_plus"] >= 2.0:
        stats["f20_ge_2"] += 1
    if metrics["def_farms_40_plus"] >= 1.0:
        stats["brf_pos"] += 1
    if metrics["def_jugg"] >= 1.0:
        stats["jugg_pos"] += 1
    if metrics["def_smfc"] >= 1.0:
        stats["smfc_pos"] += 1
    if metrics["def_ace_gz"] >= 1.0:
        stats["gz_pos"] += 1
    if metrics["def_sent_zebra"] > 0.0:
        stats["sent_zebra_pos"] += 1
    if metrics["def_sent_lead"] > 0.0:
        stats["sent_lead_pos"] += 1
    if metrics["def_sent_moab"] > 0.0:
        stats["sent_moab_pos"] += 1
    if metrics["def_sent_bfb"] > 0.0:
        stats["sent_bfb_pos"] += 1
    if metrics["def_sent_zomg"] > 0.0:
        stats["sent_zomg_pos"] += 1
    if metrics["def_sent_high_rush"] > 0.0:
        stats["sent_rb_pos"] += 1
    if metrics["def_sent_camo_regrow"] > 0.0:
        stats["sent_cr_pos"] += 1
    if metrics["atk_bb_active"] > 0.0:
        stats["bb_active_pos"] += 1
    stats[f"r{r_exact}_caps"] += 1
    return bname, r_exact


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


def _sample_elapsed_targets(rng: np.random.Generator, n: int) -> Dict[str, np.ndarray]:
    """
    Randomized per-episode capture targets covering R11.0-R31.5 across all 5 buckets.
    """
    u11 = rng.random(size=n)
    el_11_12 = np.where(
        u11 < 0.65,
        rng.uniform(R11_12_MIN_ELAPSED_S, 8.0, size=n),
        rng.uniform(7.0, 11.5, size=n),
    )
    r_11_12 = np.where(rng.random(size=n) < 0.55, 11, 12).astype(np.int32)

    u13 = rng.random(size=n)
    el_13_14 = np.where(
        u13 < 0.65,
        rng.uniform(R13_14_MIN_ELAPSED_S, 8.5, size=n),
        rng.uniform(8.0, 12.6, size=n),
    )
    r_13_14 = np.where(rng.random(size=n) < 0.55, 13, 14).astype(np.int32)

    u15 = rng.random(size=n)
    el_15_16 = np.where(
        u15 < 0.65,
        rng.uniform(R15_16_MIN_ELAPSED_S, 9.0, size=n),
        rng.uniform(8.5, 13.5, size=n),
    )
    r_15_16 = np.where(rng.random(size=n) < 0.55, 15, 16).astype(np.int32)

    u20 = rng.random(size=n)
    el_20_24 = np.where(
        u20 < 0.65,
        rng.uniform(R20_31_MIN_ELAPSED_S, 9.5, size=n),
        rng.uniform(9.0, 14.5, size=n),
    )
    r_20_24 = rng.integers(20, 25, size=n, dtype=np.int32)

    u26 = rng.random(size=n)
    el_26_31 = np.where(
        u26 < 0.65,
        rng.uniform(R20_31_MIN_ELAPSED_S, 9.5, size=n),
        rng.uniform(9.0, 14.5, size=n),
    )
    r_26_31 = rng.integers(26, 32, size=n, dtype=np.int32)

    return {
        "el_11_12": el_11_12,
        "r_11_12": r_11_12,
        "el_13_14": el_13_14,
        "r_13_14": r_13_14,
        "el_15_16": el_15_16,
        "r_15_16": r_15_16,
        "el_20_24": el_20_24,
        "r_20_24": r_20_24,
        "el_26_31": el_26_31,
        "r_26_31": r_26_31,
    }


# =============================================================================
# Neural Defender (P0) vs Neural Attacker (P1) Harvester
# =============================================================================


def _harvest_neural_def_vs_opponent(
    *,
    defender: AgentSpec,
    opp: AgentSpec,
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
    max_per_ep_bucket: int = 1,
    cached_def_model: Optional[Tuple[Any, Dict[str, Any]]] = None,
    cached_opp_model: Optional[Tuple[Any, Dict[str, Any]]] = None,
    late_stall_steps: int = 3500,
    no_target_abort_steps: int = 6500,
) -> Dict[str, int]:
    """
    Rolls out V5 neural defender (P0, `wait1_only=True`, `forbid_subbrf_farm_p2=False`)
    against V5 neural attacker (P1, `wait1_only=True`, `forbid_subbrf_farm_p2=False`) via
    `p1_mode=0`. All models are native canonical `decoupled_v1` with strict sim_hash match.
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
        raise FileNotFoundError(f"Opponent checkpoint not found: {opp_ckpt_path}")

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

    # p1_mode=0 -> neural P1; explicit forbid_subbrf_farm_p2=False; wait1_only=True both seats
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
    ep_bucket_counts: List[Counter] = [Counter() for _ in range(n_envs)]
    env_phase = rng.integers(0, 12, size=n_envs)
    tgt = _sample_elapsed_targets(rng, n_envs)
    poll_stride = 2

    local_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    round_cap_counts: Counter = Counter()
    early_el_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    bucket_mid_el: Dict[str, float] = {
        BUCKET_R11_12: 5.5,
        BUCKET_R13_14: 6.0,
        BUCKET_R15_16: 6.5,
        BUCKET_R20_24: 7.0,
        BUCKET_R26_31: 7.0,
    }
    r11_subcap = int(math.ceil(0.55 * local_caps[BUCKET_R11_12])) if local_caps[BUCKET_R11_12] >= 2 else local_caps[BUCKET_R11_12]
    r13_subcap = int(math.ceil(0.55 * local_caps[BUCKET_R13_14])) if local_caps[BUCKET_R13_14] >= 2 else local_caps[BUCKET_R13_14]
    r15_subcap = int(math.ceil(0.55 * local_caps[BUCKET_R15_16])) if local_caps[BUCKET_R15_16] >= 2 else local_caps[BUCKET_R15_16]
    r20_24_each_subcap = int(math.ceil(0.22 * local_caps[BUCKET_R20_24])) if local_caps[BUCKET_R20_24] >= 5 else local_caps[BUCKET_R20_24]
    r26_31_each_subcap = int(math.ceil(0.18 * local_caps[BUCKET_R26_31])) if local_caps[BUCKET_R26_31] >= 6 else local_caps[BUCKET_R26_31]
    early_el_subcaps: Dict[str, int] = {
        b: (int(math.ceil(0.55 * local_caps[b])) if local_caps[b] >= 3 else local_caps[b])
        for b in BUCKETS_ORDER
    }

    stats: Dict[str, int] = defaultdict(int)
    last_progress_by_b: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    early_buckets_done_step: Optional[int] = None
    seen_round_step: Dict[str, Optional[int]] = {b: None for b in BUCKETS_ORDER}
    bucket_start_round: Dict[str, int] = {
        BUCKET_R11_12: 11,
        BUCKET_R13_14: 13,
        BUCKET_R15_16: 15,
        BUCKET_R20_24: 20,
        BUCKET_R26_31: 26,
    }
    max_round_seen = 1
    t0 = time.perf_counter()

    highest_active_bucket: Optional[str] = None
    for b in reversed(BUCKETS_ORDER):
        if local_caps[b] > 0:
            highest_active_bucket = b
            break

    def _done_caps() -> bool:
        return all(local_counts[b] >= local_caps[b] for b in BUCKETS_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            cur_max_r = int(rnd.max())
            if cur_max_r > max_round_seen:
                max_round_seen = cur_max_r
            for b, sr in bucket_start_round.items():
                if seen_round_step[b] is None and cur_max_r >= sr:
                    seen_round_step[b] = step

            # Anti-spin guard once all earlier buckets are satisfied and only highest_active_bucket remains
            if highest_active_bucket is not None:
                earlier_done = all(
                    local_counts[b] >= local_caps[b]
                    for b in BUCKETS_ORDER
                    if b != highest_active_bucket
                )
                if earlier_done:
                    if early_buckets_done_step is None:
                        early_buckets_done_step = step
                    seen_hi = seen_round_step[highest_active_bucket]
                    if seen_hi is not None:
                        stall_anchor = max(
                            last_progress_by_b[highest_active_bucket],
                            early_buckets_done_step,
                            seen_hi,
                        )
                        if late_stall_steps > 0 and (step - stall_anchor) >= late_stall_steps:
                            stats["stall_exit"] = 1
                            break
                    elif no_target_abort_steps > 0 and (step - early_buckets_done_step) >= no_target_abort_steps:
                        stats["never_reached_exit"] = 1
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
                nt = _sample_elapsed_targets(rng, int(d_idx.size))
                for k_i, i in enumerate(d_idx):
                    ep_seq[i] += 1
                    ep_bucket_counts[i].clear()
                    for tk in tgt:
                        tgt[tk][i] = nt[tk][k_i]

            # Fast batch reset once >= 80% of envs have passed the highest still-needed round
            need_r26_31 = local_counts[BUCKET_R26_31] < local_caps[BUCKET_R26_31]
            need_r20_24 = local_counts[BUCKET_R20_24] < local_caps[BUCKET_R20_24]
            need_r15_16 = local_counts[BUCKET_R15_16] < local_caps[BUCKET_R15_16]
            need_r13_14 = local_counts[BUCKET_R13_14] < local_caps[BUCKET_R13_14]
            reset_round_thresh = (
                32 if need_r26_31 else (
                    25 if need_r20_24 else (
                        17 if need_r15_16 else (
                            15 if need_r13_14 else 13
                        )
                    )
                )
            )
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
                    ep_bucket_counts[i].clear()
                tgt = _sample_elapsed_targets(rng, n_envs)
                continue

            valid_r_mask = (
                ((rnd >= 11) & (rnd <= 16))
                | ((rnd >= 20) & (rnd <= 24))
                | ((rnd >= 26) & (rnd <= 31))
            )
            cand_idx = np.flatnonzero((~d_mask) & valid_r_mask)
            if cand_idx.size == 0:
                continue

            # Dynamic target-round & elapsed-window relaxation if a bucket is making slow progress
            relax_by_b: Dict[str, bool] = {}
            for b, thresh in (
                (BUCKET_R11_12, 500),
                (BUCKET_R13_14, 500),
                (BUCKET_R15_16, 650),
                (BUCKET_R20_24, 650),
                (BUCKET_R26_31, 750),
            ):
                s_seen = seen_round_step[b]
                relax_by_b[b] = (s_seen is not None) and ((step - max(last_progress_by_b[b], s_seen)) >= thresh)

            for idx_np in cand_idx:
                i = int(idx_np)
                r = int(rnd[i])
                bname_hint = _round_to_bucket_hint(r)
                if bname_hint is None:
                    continue
                if local_counts[bname_hint] >= local_caps[bname_hint]:
                    continue
                if ep_bucket_counts[i][bname_hint] >= max_per_ep_bucket:
                    continue

                if not relax_by_b[bname_hint]:
                    if bname_hint == BUCKET_R11_12:
                        if r == 11 and (round_cap_counts[11] >= r11_subcap or int(tgt["r_11_12"][i]) == 12):
                            continue
                    elif bname_hint == BUCKET_R13_14:
                        if r == 13 and (round_cap_counts[13] >= r13_subcap or int(tgt["r_13_14"][i]) == 14):
                            continue
                    elif bname_hint == BUCKET_R15_16:
                        if r == 15 and (round_cap_counts[15] >= r15_subcap or int(tgt["r_15_16"][i]) == 16):
                            continue
                    elif bname_hint == BUCKET_R20_24:
                        if round_cap_counts[r] >= r20_24_each_subcap or r < int(tgt["r_20_24"][i]):
                            continue
                    elif bname_hint == BUCKET_R26_31:
                        if round_cap_counts[r] >= r26_31_each_subcap or r < int(tgt["r_26_31"][i]):
                            continue

                if poll_stride > 1 and ((step + int(env_phase[i])) % poll_stride != 0):
                    continue

                if bname_hint == BUCKET_R11_12:
                    min_el_req = float(tgt["el_11_12"][i])
                elif bname_hint == BUCKET_R13_14:
                    min_el_req = float(tgt["el_13_14"][i])
                elif bname_hint == BUCKET_R15_16:
                    min_el_req = float(tgt["el_15_16"][i])
                elif bname_hint == BUCKET_R20_24:
                    min_el_req = float(tgt["el_20_24"][i])
                else:
                    min_el_req = float(tgt["el_26_31"][i])

                if (not relax_by_b[bname_hint]) and early_el_counts[bname_hint] >= early_el_subcaps[bname_hint]:
                    min_el_req = max(min_el_req, bucket_mid_el[bname_hint])

                ep_id = f"{defender.label}_vs_{opp.label}:s{seed}:e{i}:ep{int(ep_seq[i])}"
                res = _try_collect_candidate(
                    env, i, ep_id, defender, opp, 0,
                    records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
                    min_round_elapsed_s=min_el_req,
                )
                if res is not None:
                    cap_b, cap_r = res
                    ep_bucket_counts[i][cap_b] += 1
                    round_cap_counts[cap_r] += 1
                    if records[-1].round_elapsed_s < bucket_mid_el[cap_b]:
                        early_el_counts[cap_b] += 1
                    last_progress_by_b[cap_b] = step

    el = time.perf_counter() - t0
    stall_tag = ""
    if stats.get("stall_exit"):
        stall_tag = " [STALL-EXIT]"
    elif stats.get("never_reached_exit"):
        stall_tag = " [NEVER-REACHED]"

    print(
        f"  [NN-DEF] {defender.label:25s} vs {opp.label:25s} | {el:5.1f}s (maxR={max_round_seen:2d}) | "
        f"R11-12={local_counts[BUCKET_R11_12]:3d}/{local_caps[BUCKET_R11_12]:3d} "
        f"R13-14={local_counts[BUCKET_R13_14]:3d}/{local_caps[BUCKET_R13_14]:3d} "
        f"R15-16={local_counts[BUCKET_R15_16]:3d}/{local_caps[BUCKET_R15_16]:3d} "
        f"R20-24={local_counts[BUCKET_R20_24]:3d}/{local_caps[BUCKET_R20_24]:3d} "
        f"R26-31={local_counts[BUCKET_R26_31]:3d}/{local_caps[BUCKET_R26_31]:3d} | "
        f"jugg={stats['jugg_pos']:3d} brf={stats['brf_pos']:3d} gz={stats['gz_pos']:3d} "
        f"lead={stats['sent_lead_pos']:3d} rb={stats['sent_rb_pos']:3d} bfb={stats['sent_bfb_pos']:3d} | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}{stall_tag}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Exact Per-Stratum 2D Quota Allocation, Priority Selection & Consecutive Writer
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


def allocate_matchup_bucket_quotas(
    total_base_target: int,
) -> Dict[Tuple[str, str], Dict[str, int]]:
    """
    Computes exact integer base-pair quotas for every `(defender_label, opp_label) -> {bucket: q}`
    matching Reviewer #2's 4-stratum (5-bucket) specification exactly:
      - Sum over all cells == `total_base_target` (1,200 pairs = 2,400 snaps)
      - Bucket sums: R11-12=180 (15%), R13-14=420 (35%), R15-16=240 (20%),
                     R20-24=120 (10%), R26-31=240 (20%) [Stratum 4 combined = 360 (30%)]
      - Exact attacker & defender splits inside every bucket
      - `offside_s12_rush_defender` has 0 quota in R15-R31; `exp_farm13_cross` has 0 quota in R20-R31;
        `offside_s12_jugg_defender` has 0 quota in R26-R31!
    """
    bucket_totals = allocate_exact_quotas(
        total_base_target, [(b, BUCKET_WEIGHTS[b]) for b in BUCKETS_ORDER]
    )

    result: Dict[Tuple[str, str], Dict[str, int]] = {
        (d, o): {b: 0 for b in BUCKETS_ORDER}
        for d in DEFENDER_LABELS
        for o in OPPONENT_LABELS
    }

    for b in BUCKETS_ORDER:
        btot = int(bucket_totals[b])
        if btot <= 0:
            continue
        def_w = BUCKET_DEFENDER_WEIGHTS[b]
        atk_w = BUCKET_ATTACKER_WEIGHTS[b]
        d_keys = [k for k, _ in def_w]
        a_keys = [k for k, _ in atk_w]
        d_totals = allocate_exact_quotas(btot, def_w)
        a_totals = allocate_exact_quotas(btot, atk_w)
        mat = allocate_exact_2d_table(d_totals, a_totals, d_keys, a_keys)
        for d in d_keys:
            for o in a_keys:
                result[(d, o)][b] = int(mat[(d, o)])

    # Strict invariants
    assert sum(
        result[(d, o)][b] for d in DEFENDER_LABELS for o in OPPONENT_LABELS for b in BUCKETS_ORDER
    ) == total_base_target
    for d in DEFENDER_LABELS:
        assert result[(d, "offside_s12_rush_defender")][BUCKET_R15_16] == 0
        assert result[(d, "offside_s12_rush_defender")][BUCKET_R20_24] == 0
        assert result[(d, "offside_s12_rush_defender")][BUCKET_R26_31] == 0
        assert result[(d, "exp_farm13_cross")][BUCKET_R20_24] == 0
        assert result[(d, "exp_farm13_cross")][BUCKET_R26_31] == 0
        assert result[(d, "offside_s12_jugg_defender")][BUCKET_R26_31] == 0
    return result


def _priority_order(
    items: List[CandidateBaseRecord],
    bucket: str,
    rng: np.random.Generator,
) -> List[CandidateBaseRecord]:
    if not items:
        return []
    perm = rng.permutation(len(items))
    shuf = [items[int(i)] for i in perm]

    if bucket == BUCKET_R11_12:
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

    if bucket == BUCKET_R13_14:
        # Core SMFC-Trap window: prioritize live rush/BB with Juggernaut + Farms/Cash
        t1, t2, t3, t4, t5 = [], [], [], [], []
        for x in shuf:
            live_rush = (
                (x.atk_bb_active > 0.0 and x.def_sent_high_rush > 0.0)
                or (x.def_sent_camo_regrow > 0.0 and x.def_sent_high_rush > 0.0)
                or (x.def_sent_high_rush > 0.0)
                or (x.def_sent_camo_regrow > 0.0)
                or (x.atk_bb_active > 0.0)
            )
            if live_rush and x.def_jugg >= 1.0:
                t1.append(x)
            elif live_rush:
                t2.append(x)
            elif x.def_jugg >= 1.0 and (x.def_farms >= 1.0 or x.def_cash >= 2500.0):
                t3.append(x)
            elif x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0 or x.def_farms_20_plus >= 1.0:
                t4.append(x)
            else:
                t5.append(x)
        return t1 + t2 + t3 + t4 + t5

    if bucket == BUCKET_R15_16:
        t1, t2, t3, t4, t5 = [], [], [], [], []
        for x in shuf:
            if x.def_sent_lead > 0.0 and (x.def_jugg >= 1.0 or x.def_sent_high_rush > 0.0 or x.atk_bb_active > 0.0):
                t1.append(x)
            elif x.def_sent_lead > 0.0 or (x.atk_bb_active > 0.0 and x.def_sent_high_rush > 0.0):
                t2.append(x)
            elif x.def_any_lead > 0.0 or x.def_sent_high_rush > 0.0 or x.def_sent_camo_regrow > 0.0:
                t3.append(x)
            elif x.def_jugg >= 1.0 or x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0:
                t4.append(x)
            else:
                t5.append(x)
        return t1 + t2 + t3 + t4 + t5

    if bucket == BUCKET_R20_24:
        t1, t2, t3, t4 = [], [], [], []
        for x in shuf:
            if x.def_sent_bfb > 0.0 or x.def_sent_moab > 0.0 or x.def_any_bfb > 0.0 or x.def_any_moab > 0.0:
                t1.append(x)
            elif x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0 or x.atk_bb_active > 0.0:
                t2.append(x)
            elif x.def_farms_40_plus >= 1.0 or x.def_farms_30_plus >= 1.0 or x.def_ace >= 1.0:
                t3.append(x)
            else:
                t4.append(x)
        return t1 + t2 + t3 + t4

    # BUCKET_R26_31: Macro BFB/ZOMG endgame (prioritize live BFB/ZOMG, MOABs, BRF/GZ/SMFC!)
    t1, t2, t3, t4, t5 = [], [], [], [], []
    for x in shuf:
        if x.def_sent_bfb > 0.0 or x.def_sent_zomg > 0.0 or x.def_any_bfb > 0.0 or x.def_any_zomg > 0.0:
            t1.append(x)
        elif x.def_sent_moab > 0.0 or x.def_any_moab > 0.0 or x.def_incoming_sends > 0.0 or x.atk_bb_active > 0.0:
            t2.append(x)
        elif x.def_farms_40_plus >= 1.0 or x.def_ace_gz >= 1.0 or x.def_smfc >= 1.0:
            t3.append(x)
        elif x.def_farms >= 2.0 or x.def_ace >= 1.0:
            t4.append(x)
        else:
            t5.append(x)
    return t1 + t2 + t3 + t4 + t5


def select_matchup_stratified(
    candidates: List[CandidateBaseRecord],
    matchup_bucket_quotas: Dict[Tuple[str, str], Dict[str, int]],
    rng: np.random.Generator,
) -> List[CandidateBaseRecord]:
    by_pair: Dict[Tuple[str, str], List[CandidateBaseRecord]] = defaultdict(list)
    for c in candidates:
        by_pair[(c.defender_label, c.opp_label)].append(c)

    chosen: List[CandidateBaseRecord] = []
    for d in DEFENDER_LABELS:
        for o in OPPONENT_LABELS:
            key = (d, o)
            b_quotas = matchup_bucket_quotas[key]
            q_pair = sum(int(b_quotas[b]) for b in BUCKETS_ORDER)
            if q_pair <= 0:
                continue
            pool = by_pair[key]
            by_b: Dict[str, List[CandidateBaseRecord]] = {b: [] for b in BUCKETS_ORDER}
            for rec in pool:
                by_b[rec.bucket].append(rec)

            pair_sel: List[CandidateBaseRecord] = []
            for b in BUCKETS_ORDER:
                qb = int(b_quotas[b])
                if qb <= 0:
                    continue
                ordered = _priority_order(by_b[b], b, rng)
                if len(ordered) < qb:
                    raise RuntimeError(
                        f"Cell ({d} vs {o}, {b}) yielded {len(ordered)} < quota {qb}!"
                    )
                pair_sel.extend(ordered[:qb])

            assert len(pair_sel) == q_pair
            chosen.extend(pair_sel)

    return chosen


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
    sub_strata_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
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
            sub_strata_counts[rec.bucket] += 1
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
                    "sub_stratum": str(rec.bucket),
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
        "archive_version": "v2026_14_r11_31_s13exp",
        "episode_split_before_mirror": True,
        "consecutive_base_twin_pairs": True,
        "sim_hash": str(sim_hash),
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "obs_dim": int(obs_dim),
        "map_paths": [str(map_path)],
        "dfa_only": True,
        "forbid_subbrf_farm_p2": False,
        "wait1_only": True,
        "unique_source_episodes": len(ep_ids),
        "base_pairs": len(ordered_bases),
        "swapped_twins": len(ordered_bases),
        "rounds": dict(sorted(round_counts.items(), key=lambda kv: int(kv[0][1:]))),
        "strata": strata_counts,
        "sub_strata": sub_strata_counts,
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
    sub_strata_counts: Dict[str, int] = {b: 0 for b in BUCKETS_ORDER}
    defender_counts: Counter = Counter()
    opponent_counts: Counter = Counter()
    round_counts: Counter = Counter()

    metric_keys = (
        "cash", "lives", "eco", "net_worth",
        "farms", "farms_20_plus", "farms_30_plus", "farms_40_plus",
        "jugg", "jugg_42", "spult", "trip", "smfc", "ace", "ace_gz",
        "sent_moab", "any_moab", "sent_bfb", "any_bfb", "sent_zomg", "any_zomg",
        "sent_lead", "any_lead",
        "sent_high_rush", "sent_zebra", "sent_rush_all", "sent_boosted_rush",
        "sent_camo_regrow", "sent_camo_or_regrow",
    )
    sums_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    sums_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}

    def_f20_vals: List[float] = []
    def_farms_vals: List[float] = []
    def_brf_vals: List[float] = []
    def_jugg_vals: List[float] = []
    def_jugg42_vals: List[float] = []
    def_smfc_vals: List[float] = []
    def_gz_vals: List[float] = []
    def_cash_vals: List[float] = []
    def_eco_vals: List[float] = []
    def_nw_vals: List[float] = []
    def_has_moab = 0
    def_has_any_moab = 0
    def_has_bfb = 0
    def_has_any_bfb = 0
    def_has_zomg = 0
    def_has_any_zomg = 0
    def_has_lead = 0
    def_has_any_lead = 0
    def_has_rb = 0
    def_has_zebra = 0
    def_has_cr = 0
    def_has_bb = 0
    def_has_any_rush = 0
    def_has_jugg = 0
    def_has_jugg42 = 0
    def_has_smfc = 0
    def_has_brf = 0
    def_has_gz = 0
    def_has_2_plant = 0
    def_has_1_plant = 0
    min_lives_seen = 1e9

    by_def_farms: Dict[str, List[float]] = defaultdict(list)
    by_def_jugg: Dict[str, List[float]] = defaultdict(list)
    by_def_brf: Dict[str, List[float]] = defaultdict(list)
    by_def_gz: Dict[str, List[float]] = defaultdict(list)
    by_def_nw: Dict[str, List[float]] = defaultdict(list)
    by_def_pairs: Counter = Counter()

    by_stratum_moab: Counter = Counter()
    by_stratum_any_moab: Counter = Counter()
    by_stratum_bfb: Counter = Counter()
    by_stratum_any_bfb: Counter = Counter()
    by_stratum_zomg: Counter = Counter()
    by_stratum_lead: Counter = Counter()
    by_stratum_any_lead: Counter = Counter()
    by_stratum_rb: Counter = Counter()
    by_stratum_zebra: Counter = Counter()
    by_stratum_cr: Counter = Counter()
    by_stratum_bb: Counter = Counter()
    by_stratum_jugg: Counter = Counter()
    by_stratum_jugg42: Counter = Counter()
    by_stratum_smfc: Counter = Counter()
    by_stratum_brf: Counter = Counter()
    by_stratum_gz: Counter = Counter()
    by_stratum_pairs: Counter = Counter()
    by_stratum_el: Dict[str, List[float]] = defaultdict(list)
    by_stratum_farms: Dict[str, List[float]] = defaultdict(list)
    by_stratum_eco: Dict[str, List[float]] = defaultdict(list)
    by_stratum_cash: Dict[str, List[float]] = defaultdict(list)
    by_opp_stratum: Dict[str, Counter] = defaultdict(Counter)
    by_def_stratum: Dict[str, Counter] = defaultdict(Counter)

    for idx, snap in enumerate(snaps):
        meta = metas[idx]
        ep_ids.add(str(meta["source_episode_id"]))
        sname = str(meta["stratum"])
        bname = str(meta["sub_stratum"])
        d_lbl = str(meta["defender"])
        o_lbl = str(meta["opponent"])
        strata_counts[sname] += 1
        sub_strata_counts[bname] += 1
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
        assert r in VALID_ARCHIVE_ROUNDS, f"Round {r} outside valid set {sorted(VALID_ARCHIVE_ROUNDS)} at index {idx}!"
        if r in (11, 12):
            assert R11_12_MIN_ELAPSED_S <= el_s <= R11_12_MAX_ELAPSED_S, f"R{r} elapsed {el_s} out of range!"
        elif r in (13, 14):
            assert R13_14_MIN_ELAPSED_S <= el_s <= R13_14_MAX_ELAPSED_S, f"R{r} elapsed {el_s} out of range!"
        elif r in (15, 16):
            assert R15_16_MIN_ELAPSED_S <= el_s <= R15_16_MAX_ELAPSED_S, f"R{r} elapsed {el_s} out of range!"
        else:
            assert R20_31_MIN_ELAPSED_S <= el_s <= R20_31_MAX_ELAPSED_S, f"R{r} elapsed {el_s} out of range!"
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

        # Verify Stratum 1 farmer-cell farm constraint & Stratum 2 SMFC-trap constraint on base records
        if not meta["swapped_twin"]:
            if sname == STRATUM_R11_12 and AGENT_BY_LABEL[d_lbl].is_farmer:
                assert m0["farms"] >= 1.0, f"Farmer cell {d_lbl} R11-12 snap {idx} has 0 farms!"
            if sname == STRATUM_R13_14:
                assert (m0["jugg"] >= 1.0) or (m0["farms"] >= 1.0) or (m0["cash"] >= 2500.0), (
                    f"Stratum 2 SMFC-trap filter violated at snap {idx}: "
                    f"jugg={m0['jugg']}, farms={m0['farms']}, cash={m0['cash']}"
                )

        for k in metric_keys:
            sums_p0[k] += m0[k]
            sums_p1[k] += m1[k]

        if not meta["swapped_twin"]:
            has_moab = m0["sent_moab"] > 0.0
            has_any_moab = m0["any_moab"] > 0.0
            has_bfb = m0["sent_bfb"] > 0.0
            has_any_bfb = m0["any_bfb"] > 0.0
            has_zomg = m0["sent_zomg"] > 0.0
            has_any_zomg = m0["any_zomg"] > 0.0
            has_lead = m0["sent_lead"] > 0.0
            has_any_lead = m0["any_lead"] > 0.0
            has_rb = m0["sent_high_rush"] > 0.0
            has_zebra = m0["sent_zebra"] > 0.0
            has_cr = m0["sent_camo_regrow"] > 0.0
            has_bb = (m0["sent_boosted_rush"] > 0.0) or (m1["bloon_boost_active_s"] > 0.0)
            has_any = (
                (m0["sent_rush_all"] > 0.0)
                or (m0["incoming_sends"] > 0.0)
                or (m0["sent_camo_or_regrow"] > 0.0)
                or has_lead
                or has_moab
            )
            def_f20_vals.append(m0["farms_20_plus"])
            def_farms_vals.append(m0["farms"])
            def_brf_vals.append(m0["farms_40_plus"])
            def_jugg_vals.append(m0["jugg"])
            def_jugg42_vals.append(m0["jugg_42"])
            def_smfc_vals.append(m0["smfc"])
            def_gz_vals.append(m0["ace_gz"])
            def_cash_vals.append(m0["cash"])
            def_eco_vals.append(m0["eco"])
            def_nw_vals.append(m0["net_worth"])
            if m0["farms_20_plus"] >= 1.0:
                def_has_1_plant += 1
            if m0["farms_20_plus"] >= 2.0:
                def_has_2_plant += 1
            if m0["jugg"] >= 1.0:
                def_has_jugg += 1
            if m0["jugg_42"] >= 1.0:
                def_has_jugg42 += 1
            if m0["smfc"] >= 1.0:
                def_has_smfc += 1
            if m0["farms_40_plus"] >= 1.0:
                def_has_brf += 1
            if m0["ace_gz"] >= 1.0:
                def_has_gz += 1
            if has_moab:
                def_has_moab += 1
            if has_any_moab:
                def_has_any_moab += 1
            if has_bfb:
                def_has_bfb += 1
            if has_any_bfb:
                def_has_any_bfb += 1
            if has_zomg:
                def_has_zomg += 1
            if has_any_zomg:
                def_has_any_zomg += 1
            if has_lead:
                def_has_lead += 1
            if has_any_lead:
                def_has_any_lead += 1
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

            by_def_farms[d_lbl].append(m0["farms"])
            by_def_jugg[d_lbl].append(m0["jugg"])
            by_def_brf[d_lbl].append(m0["farms_40_plus"])
            by_def_gz[d_lbl].append(m0["ace_gz"])
            by_def_nw[d_lbl].append(m0["net_worth"])
            by_def_pairs[d_lbl] += 1

            by_stratum_pairs[sname] += 1
            by_stratum_el[sname].append(el_s)
            by_stratum_farms[sname].append(m0["farms"])
            by_stratum_eco[sname].append(m0["eco"])
            by_stratum_cash[sname].append(m0["cash"])
            if has_moab:
                by_stratum_moab[sname] += 1
            if has_any_moab:
                by_stratum_any_moab[sname] += 1
            if has_bfb:
                by_stratum_bfb[sname] += 1
            if has_any_bfb:
                by_stratum_any_bfb[sname] += 1
            if has_zomg:
                by_stratum_zomg[sname] += 1
            if has_lead:
                by_stratum_lead[sname] += 1
            if has_any_lead:
                by_stratum_any_lead[sname] += 1
            if has_rb:
                by_stratum_rb[sname] += 1
            if has_zebra:
                by_stratum_zebra[sname] += 1
            if has_cr:
                by_stratum_cr[sname] += 1
            if has_bb:
                by_stratum_bb[sname] += 1
            if m0["jugg"] >= 1.0:
                by_stratum_jugg[sname] += 1
            if m0["jugg_42"] >= 1.0:
                by_stratum_jugg42[sname] += 1
            if m0["smfc"] >= 1.0:
                by_stratum_smfc[sname] += 1
            if m0["farms_40_plus"] >= 1.0:
                by_stratum_brf[sname] += 1
            if m0["ace_gz"] >= 1.0:
                by_stratum_gz[sname] += 1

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
    for dl in DEFENDER_LABELS:
        per_defender_stats[dl] = {
            "snaps": int(defender_counts[dl]),
            "base_pairs": int(by_def_pairs[dl]),
            "mean_farms": round(float(np.mean(by_def_farms[dl])) if by_def_farms[dl] else 0.0, 4),
            "mean_jugg": round(float(np.mean(by_def_jugg[dl])) if by_def_jugg[dl] else 0.0, 4),
            "mean_brf": round(float(np.mean(by_def_brf[dl])) if by_def_brf[dl] else 0.0, 4),
            "mean_gz": round(float(np.mean(by_def_gz[dl])) if by_def_gz[dl] else 0.0, 4),
            "mean_net_worth": round(float(np.mean(by_def_nw[dl])) if by_def_nw[dl] else 0.0, 2),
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
            "mean_def_farms": round(float(np.mean(by_stratum_farms[s])) if by_stratum_farms[s] else 0.0, 3),
            "mean_def_eco": round(float(np.mean(by_stratum_eco[s])) if by_stratum_eco[s] else 0.0, 1),
            "mean_def_cash": round(float(np.mean(by_stratum_cash[s])) if by_stratum_cash[s] else 0.0, 1),
            "pct_def_jugg": round(100.0 * by_stratum_jugg[s] / sp, 2),
            "pct_def_jugg_42": round(100.0 * by_stratum_jugg42[s] / sp, 2),
            "pct_def_smfc": round(100.0 * by_stratum_smfc[s] / sp, 2),
            "pct_def_brf": round(100.0 * by_stratum_brf[s] / sp, 2),
            "pct_def_gz": round(100.0 * by_stratum_gz[s] / sp, 2),
            "pct_active_zebra": round(100.0 * by_stratum_zebra[s] / sp, 2),
            "pct_active_sent_lead": round(100.0 * by_stratum_lead[s] / sp, 2),
            "pct_active_any_lead": round(100.0 * by_stratum_any_lead[s] / sp, 2),
            "pct_active_sent_moab": round(100.0 * by_stratum_moab[s] / sp, 2),
            "pct_active_any_moab": round(100.0 * by_stratum_any_moab[s] / sp, 2),
            "pct_active_sent_bfb": round(100.0 * by_stratum_bfb[s] / sp, 2),
            "pct_active_any_bfb": round(100.0 * by_stratum_any_bfb[s] / sp, 2),
            "pct_active_sent_zomg": round(100.0 * by_stratum_zomg[s] / sp, 2),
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
        "num_records": n,
        "base_pairs": n_pairs,
        "consecutive_base_twin_pairs_verified": True,
        "min_lives_seen": float(min_lives_seen),
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "duplicate_inner_states": int(duplicate_inner_states),
        "rounds": dict(sorted(round_counts.items(), key=lambda kv: int(kv[0][1:]))),
        "strata": strata_counts,
        "sub_strata": sub_strata_counts,
        "defenders": dict(sorted(defender_counts.items())),
        "opponents": dict(sorted(opponent_counts.items())),
        "sources": hdr.get("sources", {}),
        "mean_starting_per_player": means_per_player,
        "defender_side_stats": {
            "mean_farms": round(float(np.mean(def_farms_vals)), 4),
            "mean_farms_20_plus": round(float(np.mean(def_f20_vals)), 4),
            "mean_brf": round(float(np.mean(def_brf_vals)), 4),
            "mean_jugg": round(float(np.mean(def_jugg_vals)), 4),
            "mean_jugg_42": round(float(np.mean(def_jugg42_vals)), 4),
            "mean_smfc": round(float(np.mean(def_smfc_vals)), 4),
            "mean_gz": round(float(np.mean(def_gz_vals)), 4),
            "pct_ge_1_jugg": round(100.0 * def_has_jugg / max(n_pairs, 1), 2),
            "pct_ge_1_jugg_42": round(100.0 * def_has_jugg42 / max(n_pairs, 1), 2),
            "pct_ge_1_smfc": round(100.0 * def_has_smfc / max(n_pairs, 1), 2),
            "pct_ge_1_brf": round(100.0 * def_has_brf / max(n_pairs, 1), 2),
            "pct_ge_1_gz": round(100.0 * def_has_gz / max(n_pairs, 1), 2),
            "pct_ge_1_plantation": round(100.0 * def_has_1_plant / max(n_pairs, 1), 2),
            "pct_ge_2_plantations": round(100.0 * def_has_2_plant / max(n_pairs, 1), 2),
            "mean_cash": round(float(np.mean(def_cash_vals)), 2),
            "mean_eco": round(float(np.mean(def_eco_vals)), 2),
            "mean_net_worth": round(float(np.mean(def_nw_vals)), 2),
            "pct_active_sent_zebra": round(100.0 * def_has_zebra / max(n_pairs, 1), 2),
            "pct_active_sent_lead": round(100.0 * def_has_lead / max(n_pairs, 1), 2),
            "pct_active_any_lead": round(100.0 * def_has_any_lead / max(n_pairs, 1), 2),
            "pct_active_sent_moab": round(100.0 * def_has_moab / max(n_pairs, 1), 2),
            "pct_active_any_moab": round(100.0 * def_has_any_moab / max(n_pairs, 1), 2),
            "pct_active_sent_bfb": round(100.0 * def_has_bfb / max(n_pairs, 1), 2),
            "pct_active_any_bfb": round(100.0 * def_has_any_bfb / max(n_pairs, 1), 2),
            "pct_active_sent_zomg": round(100.0 * def_has_zomg / max(n_pairs, 1), 2),
            "pct_active_any_zomg": round(100.0 * def_has_any_zomg / max(n_pairs, 1), 2),
            "pct_active_sent_rainbow_or_ceramic": round(100.0 * def_has_rb / max(n_pairs, 1), 2),
            "pct_active_camo_regrow": round(100.0 * def_has_cr / max(n_pairs, 1), 2),
            "pct_active_bloon_boost": round(100.0 * def_has_bb / max(n_pairs, 1), 2),
            "pct_active_any_sent_rush_or_queued": round(100.0 * def_has_any_rush / max(n_pairs, 1), 2),
        },
        "per_defender_stats": per_defender_stats,
        "per_stratum_stats": per_stratum_stats,
        "by_opponent_stratum_snaps": {
            o: {s: int(by_opp_stratum[o][s]) for s in STRATA_ORDER}
            for o in OPPONENT_LABELS
        },
        "by_defender_stratum_snaps": {
            d: {s: int(by_def_stratum[d][s]) for s in STRATA_ORDER}
            for d in DEFENDER_LABELS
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
      1. Live P0<->P1 restore symmetry in `VecOffsideEnv` for sample `[base, twin]` pairs
         across ALL defenders present in the archive.
      2. Standalone `env.set_fork_archive(snaps, 1.0, include_bots=True)` + live 20-step rollout
         from restored R11-R31 snapshots + episode-end auto-fork reset check.
      3. 3-archive weighted/mixed `ForkStageScheduler` loading alongside
         `offside_v2026_4_r16_28_train.btdbarch` and `offside_v2026_5_r18_28_brf_gz_train.btdbarch`.
    """
    import btdb_env
    from rl.train_v5 import ForkStageScheduler, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM

    assert len(snaps) >= 2
    env = btdb_env.VecOffsideEnv(
        data_dir, 4, 6, 54000, 0, 1.0, False, [map_path], 0, True, False, 12345
    )

    # 1. Exact twin restore check across all defenders
    pair_checks: Dict[str, Any] = {}
    for d in DEFENDER_LABELS:
        pair_k = next(
            (k for k in range(len(snaps) // 2) if metas[2 * k].get("defender") == d),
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
        pair_checks[d] = {
            "round": int(s0["round"]),
            "base_cash": [round(float(x), 1) for x in s0["cash"]],
            "twin_cash": [round(float(x), 1) for x in s1["cash"]],
            "base_lives": list(s0["lives"]),
            "twin_lives": list(s1["lives"]),
        }

    # 2. Standalone set_fork_archive + live 20-step rollout on restored R11-R31 snapshots
    n_smoke_envs = 8
    fork_env = btdb_env.VecOffsideEnv(
        data_dir, n_smoke_envs, 6, 54000, 26, 0.0, False, [map_path], 0, True, False, 12345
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

    # Verify episode-end auto-fork triggers cleanly into valid R11-R31 archive rounds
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

    # 3. 3-archive weighted/mixed ForkStageScheduler check with v2026_4 & v2026_5
    v4_r16_p = Path("data/fork_archives/offside_v2026_4_r16_28_train.btdbarch")
    v5_brf_p = Path("data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch")
    sched_info: Dict[str, Any] = {}
    if v4_r16_p.exists() and v5_brf_p.exists():
        stage_archives: List[Dict[str, Any]] = [
            {"path": str(archive_path), "weight": 0.50},
            {"path": str(v4_r16_p), "weight": 0.25},
            {"path": str(v5_brf_p), "weight": 0.25},
        ]

        def _loader_3arch(p: str) -> List[Any]:
            p_res = Path(p).resolve()
            if p_res == v4_r16_p.resolve():
                return load_fork_archive(p, expected_sim_hash=None)[0]
            return load_fork_archive(p, expected_sim_hash=sim_hash_val)[0]

        sched = ForkStageScheduler(
            [
                {
                    "name": "v14_three_archive_mix_check",
                    "start_upd": 0,
                    "end_upd": 100,
                    "prob_start": 0.60,
                    "prob_end": 0.25,
                    "archives": stage_archives,
                }
            ]
        )
        counts = sched.preload_archives(_loader_3arch, rng_seed=1401)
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
        assert all(r >= 11 for r in mixed_rounds), f"Mixed 3-archive fork rounds unexpected: {mixed_rounds}"
        sched_info = {
            "scheduler_3arch_archives": [a["path"].replace("\\", "/") for a in stage_archives],
            "scheduler_3arch_stage_snaps": int(counts[0]),
            "scheduler_3arch_reset_rounds": mixed_rounds,
        }

    return {
        "live_restore_twin_pass": True,
        "pair_checks": pair_checks,
        "smoke_20step_pass": True,
        "smoke_20step_post_restore_rounds": post_restore_rounds,
        "smoke_20step_post_20step_rounds": post_20step_rounds,
        "standalone_fork_reset_rounds": reset_rounds,
        **sched_info,
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Harvest clean, consecutive [base, swapped_twin] R11.0-R31.5 SMFC-Trap & Macro-BFB "
            "Offside fork archive (.btdbarch) from Stage-13 defenders vs exp_farm13_cross, "
            "exp_farm13_self, offside_s12_rush_defender, and offside_s12_jugg_defender."
        )
    )
    p.add_argument("--num-snaps", type=int, default=2400, help="Total mirrored snapshots (even; default 2400 = 1200 pairs)")
    p.add_argument("--seed", type=int, default=202614, help="Master deterministic RNG seed")
    p.add_argument("--out", default=OUT_ARCHIVE_DEFAULT, help="Output .btdbarch path")
    p.add_argument("--out-summary", default=OUT_SUMMARY_DEFAULT, help="JSON summary output path")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--map-path", default=MAP_PATH_DEFAULT)
    p.add_argument("--n-envs", type=int, default=128, help="Parallel envs per matchup batch (default 128)")
    p.add_argument("--max-steps", type=int, default=28000, help="Max macro steps per matchup pass (default 28000)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=54000, help="Max sim ticks per episode (54000 = 900s -> R35+)")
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

    matchup_quotas = allocate_matchup_bucket_quotas(total_base_target)
    over_mult = float(args.over_mult)

    print(
        f"[HARVEST-V14-R11-31-S13EXP] sim_hash={sim_hash_val} ({phys_ver}) | map={args.map_path}\n"
        f"  target: {num_snaps} mirrored snaps ({total_base_target} consecutive [base, twin] pairs)\n"
        f"  strata weights: {STRATA_WEIGHTS} | buckets: {BUCKET_WEIGHTS} | over_mult={over_mult:.2f} | min_lives={MIN_LIVES:.0f}\n"
        f"  rules: all native decoupled_v1 | wait1_only=True | forbid_subbrf_farm_p2=False | allow_hash_mismatch=False\n"
        f"  smoke={bool(args.smoke)} | seed={args.seed} | device={args.device} | n_envs={args.n_envs} | max_ticks={args.max_ticks}",
        flush=True,
    )
    for d in DEFENDER_LABELS:
        row_parts = []
        for o in OPPONENT_LABELS:
            q = matchup_quotas[(d, o)]
            if sum(q.values()) > 0:
                row_parts.append(
                    f"{o}:{q[BUCKET_R11_12]}/{q[BUCKET_R13_14]}/{q[BUCKET_R15_16]}/{q[BUCKET_R20_24]}/{q[BUCKET_R26_31]}"
                )
        print(f"  quota[{d:25s}] (R11-12/R13-14/R15-16/R20-24/R26-31): {' | '.join(row_parts)}", flush=True)

    # Pre-load all 8 unique checkpoints once on CUDA
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model_encoder_modes: Dict[str, str] = {}
    model_wait1_flags: Dict[str, bool] = {}
    cached_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    for ag in AGENT_SPECS:
        m, ck = load_v5_model(
            str(ag.ckpt_path),
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=bool(ag.allow_hash_mismatch),
        )
        m = m.to(device=device, dtype=amp_dtype).eval()
        enc_mode = str(getattr(m, "tower_encoder_mode", "flat"))
        assert enc_mode == "decoupled_v1", f"Expected decoupled_v1 for {ag.label}, got {enc_mode}"
        cached_models[ag.label] = (m, ck)
        model_encoder_modes[ag.label] = enc_mode
        model_wait1_flags[ag.label] = bool(ag.wait1_only)
        print(
            f"  [LOAD] {ag.label:26s} <- {ag.ckpt_path} | tower_encoder_mode={enc_mode} | wait1_only={ag.wait1_only}",
            flush=True,
        )

    candidates: List[CandidateBaseRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[int, int, str]] = set()
    seed_cursor = int(args.seed) * 23 + 409
    reroute_log: Dict[str, Any] = {}

    # Order cells so `offside_s13_jugg_defender` runs FIRST (enabling zero-stall rerouting of scarce R15-16
    # into `farm_s13_wB` / `exp_farm13_self` BEFORE those cells run!), and `exp_farm13_cross` runs before
    # `offside_s12_jugg_defender`.
    for d_lbl in DEFENDER_LABELS:
        defender = AGENT_BY_LABEL[d_lbl]
        for o_lbl in OPPONENT_LABELS:
            opp = AGENT_BY_LABEL[o_lbl]
            b_targets = matchup_quotas[(d_lbl, o_lbl)]
            if sum(b_targets.values()) <= 0:
                continue

            local_caps = {
                b: (
                    0
                    if b_targets[b] <= 0
                    else max(
                        int(b_targets[b]) + (1 if args.smoke else 3),
                        int(math.ceil(b_targets[b] * over_mult)),
                    )
                )
                for b in BUCKETS_ORDER
            }

            needs_endgame = (local_caps[BUCKET_R20_24] > 0) or (local_caps[BUCKET_R26_31] > 0)
            needs_r15_16 = local_caps[BUCKET_R15_16] > 0
            max_cap = max(local_caps.values()) if local_caps else 1
            if needs_endgame or needs_r15_16:
                cell_n_envs = int(args.n_envs)
            else:
                cell_n_envs = min(
                    int(args.n_envs),
                    max(32, int(math.ceil(max_cap * 1.8 / 8.0)) * 8),
                )

            # Fast stall/abort guards specifically tuned to eliminate stall on `offside_s13_jugg_defender vs exp_farm13_cross` R15-16
            if d_lbl == "offside_s13_jugg_defender" and o_lbl == "exp_farm13_cross":
                cell_late_stall = 500 if args.smoke else 1200
                cell_no_target_abort = 800 if args.smoke else 1500
            elif needs_endgame:
                cell_late_stall = 1800 if args.smoke else 4500
                cell_no_target_abort = 4500 if args.smoke else 9500
            else:
                cell_late_stall = 1200 if args.smoke else 3000
                cell_no_target_abort = 2500 if args.smoke else 5500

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
                max_per_ep_bucket=1,
                cached_def_model=cached_models[d_lbl],
                cached_opp_model=cached_models[o_lbl],
                late_stall_steps=cell_late_stall,
                no_target_abort_steps=cell_no_target_abort,
            )
            seed_cursor += 61

            # Check deficits; if `offside_s13_jugg_defender` cannot reach R15-16 cleanly, reroute
            # its R15-16 deficit immediately into `farm_s13_wB` (4/7) and `exp_farm13_self` (3/7)
            # instead of stalling!
            if d_lbl == "offside_s13_jugg_defender" and b_targets[BUCKET_R15_16] > 0:
                have_r15_16 = sum(
                    1
                    for r in candidates
                    if r.defender_label == d_lbl and r.opp_label == o_lbl and r.bucket == BUCKET_R15_16
                )
                if have_r15_16 < int(b_targets[BUCKET_R15_16]):
                    deficit = int(b_targets[BUCKET_R15_16]) - have_r15_16
                    add_wB = int(round(deficit * (40.0 / 70.0)))
                    add_self = deficit - add_wB
                    b_targets[BUCKET_R15_16] = have_r15_16
                    matchup_quotas[("farm_s13_wB", o_lbl)][BUCKET_R15_16] += add_wB
                    matchup_quotas[("exp_farm13_self", o_lbl)][BUCKET_R15_16] += add_self
                    reroute_log[f"{d_lbl}_vs_{o_lbl}__r15_16"] = {
                        "original_target": have_r15_16 + deficit,
                        "achieved": have_r15_16,
                        "rerouted_deficit": deficit,
                        "added_to_farm_s13_wB": add_wB,
                        "added_to_exp_farm13_self": add_self,
                    }
                    print(
                        f"  [ZERO-STALL-REROUTE] {d_lbl} vs {o_lbl} R15-16: {have_r15_16}/{have_r15_16 + deficit}; "
                        f"rerouted {deficit} base pairs -> farm_s13_wB (+{add_wB}) & exp_farm13_self (+{add_self})",
                        flush=True,
                    )

            # Automatic top-up passes (up to 2) for any remaining deficit in this cell
            for topup_try in range(2):
                have_by_b = {
                    b: sum(
                        1
                        for r in candidates
                        if r.defender_label == d_lbl and r.opp_label == o_lbl and r.bucket == b
                    )
                    for b in BUCKETS_ORDER
                }
                deficits = {b: max(0, int(b_targets[b]) - have_by_b[b]) for b in BUCKETS_ORDER}
                if sum(deficits.values()) == 0:
                    break
                rem_caps = {
                    b: (0 if deficits[b] == 0 else deficits[b] + 2)
                    for b in BUCKETS_ORDER
                }
                print(
                    f"  [TOP-UP {topup_try + 1}] {d_lbl} vs {o_lbl} deficits={deficits} -> caps={rem_caps}",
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
                    max_steps=min(int(args.max_steps), 16000),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=seed_cursor,
                    rng=rng,
                    device_str=str(args.device),
                    max_per_ep_bucket=1 + topup_try,
                    cached_def_model=cached_models[d_lbl],
                    cached_opp_model=cached_models[o_lbl],
                    late_stall_steps=1200 if args.smoke else 3500,
                    no_target_abort_steps=3000 if args.smoke else 7500,
                )
                seed_cursor += 61

            # Secondary graceful reroute if `farm_s13_wB vs exp_farm13_cross` still has any R15-16 shortfall
            if d_lbl == "farm_s13_wB" and o_lbl == "exp_farm13_cross" and b_targets[BUCKET_R15_16] > 0:
                have_r15_16 = sum(
                    1
                    for r in candidates
                    if r.defender_label == d_lbl and r.opp_label == o_lbl and r.bucket == BUCKET_R15_16
                )
                if have_r15_16 < int(b_targets[BUCKET_R15_16]):
                    deficit = int(b_targets[BUCKET_R15_16]) - have_r15_16
                    b_targets[BUCKET_R15_16] = have_r15_16
                    matchup_quotas[("exp_farm13_self", o_lbl)][BUCKET_R15_16] += deficit
                    reroute_log[f"{d_lbl}_vs_{o_lbl}__r15_16"] = {
                        "original_target": have_r15_16 + deficit,
                        "achieved": have_r15_16,
                        "rerouted_deficit": deficit,
                        "added_to_exp_farm13_self": deficit,
                    }
                    print(
                        f"  [ZERO-STALL-REROUTE] {d_lbl} vs {o_lbl} R15-16: {have_r15_16}/{have_r15_16 + deficit}; "
                        f"rerouted {deficit} base pairs -> exp_farm13_self",
                        flush=True,
                    )

    selected_bases = select_matchup_stratified(candidates, matchup_quotas, rng)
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
        "reroutes": reroute_log,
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
    print("\n============= V14 R11.0-R31.5 S13-EXP SMFC-TRAP & MACRO-BFB ARCHIVE AUDIT =============", flush=True)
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
    print(f"  sub_strata    : {audit['sub_strata']}", flush=True)
    if reroute_log:
        print(f"  reroutes      : {reroute_log}", flush=True)
    print(f"  defenders     : {audit['defenders']}", flush=True)
    print(f"  opponents     : {audit['opponents']}", flush=True)
    print(f"  sources       : {audit['sources']}", flush=True)
    print(
        f"  mean/player   : farms={mp['farms']:.3f} (2-0+={mp['farms_20_plus']:.3f}, BRF={mp['farms_40_plus']:.3f}) | "
        f"jugg={mp['jugg']:.3f} (4-2={mp['jugg_42']:.3f}) | smfc={mp['smfc']:.3f} | gz={mp['ace_gz']:.3f} | "
        f"cash=${mp['cash']:.1f} | NW=${mp['net_worth']:.1f} | lives={mp['lives']:.1f} | eco={mp['eco']:.1f}",
        flush=True,
    )
    print(
        f"  defender side : farms={ds['mean_farms']:.3f} (BRF>=1: {ds['pct_ge_1_brf']:.1f}%) | "
        f"jugg={ds['mean_jugg']:.3f} (>=1: {ds['pct_ge_1_jugg']:.1f}%, 4-2: {ds['pct_ge_1_jugg_42']:.1f}%) | "
        f"smfc>=1={ds['pct_ge_1_smfc']:.1f}% | gz>=1={ds['pct_ge_1_gz']:.1f}% | "
        f"cash=${ds['mean_cash']:.1f} | eco={ds['mean_eco']:.1f} | NW=${ds['mean_net_worth']:.1f} | "
        f"Zebra={ds['pct_active_sent_zebra']:.1f}% | Lead(s/a)={ds['pct_active_sent_lead']:.1f}%/{ds['pct_active_any_lead']:.1f}% | "
        f"MOAB(s/a)={ds['pct_active_sent_moab']:.1f}%/{ds['pct_active_any_moab']:.1f}% | "
        f"BFB(s/a)={ds['pct_active_sent_bfb']:.1f}%/{ds['pct_active_any_bfb']:.1f}% | "
        f"ZOMG(s/a)={ds['pct_active_sent_zomg']:.1f}%/{ds['pct_active_any_zomg']:.1f}% | "
        f"RB/Ceram={ds['pct_active_sent_rainbow_or_ceramic']:.1f}% | CR={ds['pct_active_camo_regrow']:.1f}% | "
        f"BB={ds['pct_active_bloon_boost']:.1f}%",
        flush=True,
    )
    for d in DEFENDER_LABELS:
        pds = audit["per_defender_stats"][d]
        ds_s = audit["by_defender_stratum_snaps"][d]
        print(
            f"    def[{d:25s}]: snaps={pds['snaps']:4d} "
            f"(R11-12={ds_s[STRATUM_R11_12]}/R13-14={ds_s[STRATUM_R13_14]}/R15-16={ds_s[STRATUM_R15_16]}/R20-31={ds_s[STRATUM_R20_31]}) | "
            f"farms={pds['mean_farms']:.3f} jugg={pds['mean_jugg']:.3f} brf={pds['mean_brf']:.3f} gz={pds['mean_gz']:.3f} | "
            f"NW=${pds['mean_net_worth']:.1f}",
            flush=True,
        )
    for o in OPPONENT_LABELS:
        os_s = audit["by_opponent_stratum_snaps"][o]
        print(
            f"    opp[{o:25s}]: snaps={audit['opponents'].get(o, 0):4d} "
            f"(R11-12={os_s[STRATUM_R11_12]}/R13-14={os_s[STRATUM_R13_14]}/R15-16={os_s[STRATUM_R15_16]}/R20-31={os_s[STRATUM_R20_31]})",
            flush=True,
        )
    for s in STRATA_ORDER:
        pss = audit["per_stratum_stats"][s]
        print(
            f"    stratum[{s:26s}]: snaps={pss['snaps']:4d} | "
            f"el=[{pss['elapsed_min_s']:.2f}..{pss['elapsed_max_s']:.2f}]s (mean {pss['elapsed_mean_s']:.2f}s) | "
            f"farms={pss['mean_def_farms']:.2f} cash=${pss['mean_def_cash']:.0f} eco={pss['mean_def_eco']:.0f} | "
            f"Jugg={pss['pct_def_jugg']:.1f}% SMFC={pss['pct_def_smfc']:.1f}% BRF={pss['pct_def_brf']:.1f}% GZ={pss['pct_def_gz']:.1f}% | "
            f"Zbr={pss['pct_active_zebra']:.1f}% Lead={pss['pct_active_sent_lead']:.1f}% "
            f"RB={pss['pct_active_rb_ceram']:.1f}% CR={pss['pct_active_camo_regrow']:.1f}% "
            f"MOAB={pss['pct_active_sent_moab']:.1f}% BFB={pss['pct_active_sent_bfb']:.1f}% "
            f"ZOMG={pss['pct_active_sent_zomg']:.1f}% BB={pss['pct_active_bb']:.1f}%",
            flush=True,
        )
    print(
        f"  live_check    : twin_restore=PASS ({len(live_check['pair_checks'])} defenders) | "
        f"smoke_20step=PASS (post_restore={live_check['smoke_20step_post_restore_rounds']}, "
        f"post_20step={live_check['smoke_20step_post_20step_rounds']}) | "
        f"standalone_reset_rounds={live_check['standalone_fork_reset_rounds']} | "
        f"3arch_scheduler_snaps={live_check.get('scheduler_3arch_stage_snaps', 'n/a')}",
        flush=True,
    )
    print(f"  wall_clock    : {summary['wall_clock_s']:.1f}s", flush=True)
    print("=======================================================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="v14_r11_31_s13exp_smoke_"))
        try:
            args.num_snaps = 160
            args.n_envs = min(int(args.n_envs), 64)
            args.max_steps = min(int(args.max_steps), 12000)
            args.over_mult = 1.20
            args.out = str(tmp_dir / "smoke_v14_s13exp.btdbarch")
            args.out_summary = ""
            rc = _run_harvest(args)
            print(f"[SMOKE-PASS] Cleaning up temporary directory: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return _run_harvest(args)


if __name__ == "__main__":
    raise SystemExit(main())
