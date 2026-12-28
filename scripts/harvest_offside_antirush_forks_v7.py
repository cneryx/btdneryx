"""
Offside-Farm Stage 7.0B — Expanded `R12.5-R14.6` Anti-Rush Fork Archive Harvester
(`scripts/harvest_offside_antirush_forks_v7.py`).

Harvests a clean, exact mirror-balanced (`[base, swapped_twin]` consecutive pairs),
`sim_hash`-matched Offside (`data/maps/offside.toml`) `BTDBARCHv1` archive covering BOTH:
  - Wave-1 Bloon-Boosted rushes (`exp_farm5_cross`, `r16_s6_counter_b`)
  - Wave-2 Bloon-Boosted bait-and-pause rushes (`exp_farm6_cross`, `exp_farm6a_cross`)

Output archive:
  - `data/fork_archives/offside_v2026_7_r12_14_antirush_train.btdbarch`
    (default `--num-snaps 2400` = 1,200 base + 1,200 swapped twins)

Defender mix (50/50 split across episodes / snapshots):
  1. `farm_s6_wB` (`checkpoints_offside_farm_s6/farm_s6_wB/ckpt_u750.pt`, `wait1_only=True`, 50%)
     Real neural farmer that survives `exp_farm5_cross` ~80% and reaches `R14.5` vs
     `exp_farm6_cross` with 1-2 Plantations + Jugg + Trips.
     Rollout: P0 = `farm_s6_wB` (`wait1_only=True`), P1 = Attacker (`opp.wait1_only`),
     via `p1_mode=0` and `env.set_wait1_only_split(True, opp.wait1_only)`.
  2. `DfaRef` (native Rust `DfaReferenceBot`, `mode=26`, 50%)
     2x 2-0 Plantations, $11.6k+ NW.
     Rollout: P0 = Attacker (`opp.wait1_only`), P1 = `DfaReferenceBot` (`mode=26`),
     via `p1_mode=26` and `env.set_wait1_only_split(opp.wait1_only, False)`.

Attacker mix (2,400 total snaps = 1,200 consecutive `[base, swapped_twin]` pairs):
  1. `checkpoints_offside_farm_s6/exp_farm6_cross/latest.pt`  (`wait1_only=True`,  40% = 960 snaps)
  2. `checkpoints_offside_farm_s5/exp_farm5_cross/latest.pt`  (`wait1_only=True`,  25% = 600 snaps)
  3. `checkpoints_offside_farm_s6/exp_farm6a_cross/latest.pt` (`wait1_only=True`,  15% = 360 snaps)
  4. `checkpoints_r17_gen8/wave_b_league/r16_s6_counter_b.pt` (`wait1_only=False`, 20% = 480 snaps)

Stratified `R12.5-R14.6` Anti-Rush Buckets (All Offside, 100% DFA-only, both players `lives >= 40`):
  - Stratum A (`r12_5_pre_rush`, 25% = 600 snaps):
      `round == 12` and `8.0 <= round_elapsed_s <= 16.0`, defender `>= 1` `2-0+` Plantation.
  - Stratum B (`r13_wave1_defense`, 40% = 960 snaps):
      `round == 13` and `0.1 <= round_elapsed_s <= 16.0`, Wave-1 defense / counter-rush window.
  - Stratum C (`r14_wave2_followup`, 35% = 840 snaps):
      `round == 14` and `0.1 <= round_elapsed_s <= 12.0`, Wave-2 Bloon-Boosted follow-up
      (capturing `exp_farm6_cross`'s `R14+1.3s..9.0s` BB Rainbow wave while both players have `lives >= 40`).

Strict Hygiene & Mirror Balance:
  - Stores consecutive `[base, swapped_twin]` pairs (`base`: P0=Defender, P1=Attacker;
    `swapped_twin`: P0=Attacker, P1=Defender), guaranteeing exact `0.000000` P0/P1 starting seat
    skew across every metric (including every even-length prefix).
  - Deduplicates strictly by BOTH canonical inner state SHA-256 and `(round, tick, snap_sha256)`.
  - Verifies exact `sim_hash`, reloads via `load_fork_archive(..., expected_sim_hash=...)`, checks
    live P0<->P1 restore symmetry in `VecOffsideEnv`, and verifies standalone `set_fork_archive(...)`
    AND 3-archive weighted/mixed `ForkStageScheduler` loading with
    `offside_v2026_4_r16_28_train.btdbarch` and `offside_v2026_5_r18_28_brf_gz_train.btdbarch`.

Usage:
  CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=4 .venv/Scripts/python.exe scripts/harvest_offside_antirush_forks_v7.py
  CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=4 .venv/Scripts/python.exe scripts/harvest_offside_antirush_forks_v7.py --smoke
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
# Constants & Defender / Opponent / Stratification Specification
# =============================================================================

DATA_DIR_DEFAULT = "data"
MAP_PATH_DEFAULT = "data/maps/offside.toml"
OUT_ARCHIVE_DEFAULT = "data/fork_archives/offside_v2026_7_r12_14_antirush_train.btdbarch"
EXPECTED_SIM_HASH_DEFAULT = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"

ENV_SNAP_MAGIC = b"BTDBSNAP\x01"
SWAP_RNG_XOR = 0x9E3779B97F4A7C15
DFA_TOWER_KINDS = frozenset({"DartMonkey", "BananaFarm", "MonkeyAce"})
HIGH_RUSH_BLOON_KINDS = frozenset({"Rainbow", "Ceramic"})
RUSH_BLOON_KINDS = frozenset({"Rainbow", "Ceramic", "Zebra", "Lead", "White", "Black"})

MIN_LIVES = 40.0
R12_MIN_ELAPSED_S = 8.0
R12_MAX_ELAPSED_S = 16.0
R13_MIN_ELAPSED_S = 0.1
R13_MAX_ELAPSED_S = 16.0
R14_MIN_ELAPSED_S = 0.1
R14_MAX_ELAPSED_S = 12.0

STRATUM_A = "r12_5_pre_rush"
STRATUM_B = "r13_wave1_defense"
STRATUM_C = "r14_wave2_followup"
STRATA_ORDER: Tuple[str, ...] = (STRATUM_A, STRATUM_B, STRATUM_C)
STRATA_WEIGHTS: Dict[str, float] = {
    STRATUM_A: 0.25,
    STRATUM_B: 0.40,
    STRATUM_C: 0.35,
}


@dataclass(frozen=True)
class DefenderSpec:
    label: str
    kind: str  # "neural" or "bot"
    ckpt_path: Optional[str]
    bot_mode: Optional[int]
    wait1_only: bool
    weight: float


@dataclass(frozen=True)
class OpponentSpec:
    label: str
    ckpt_path: str
    wait1_only: bool
    weight: float


DEFENDER_SPECS: Tuple[DefenderSpec, ...] = (
    DefenderSpec(
        label="farm_s6_wB",
        kind="neural",
        ckpt_path="checkpoints_offside_farm_s6/farm_s6_wB/ckpt_u750.pt",
        bot_mode=None,
        wait1_only=True,
        weight=0.50,
    ),
    DefenderSpec(
        label="DfaRef",
        kind="bot",
        ckpt_path=None,
        bot_mode=26,
        wait1_only=False,
        weight=0.50,
    ),
)

OPPONENT_SPECS: Tuple[OpponentSpec, ...] = (
    OpponentSpec(
        label="exp_farm6_cross",
        ckpt_path="checkpoints_offside_farm_s6/exp_farm6_cross/latest.pt",
        wait1_only=True,
        weight=0.40,
    ),
    OpponentSpec(
        label="exp_farm5_cross",
        ckpt_path="checkpoints_offside_farm_s5/exp_farm5_cross/latest.pt",
        wait1_only=True,
        weight=0.25,
    ),
    OpponentSpec(
        label="exp_farm6a_cross",
        ckpt_path="checkpoints_offside_farm_s6/exp_farm6a_cross/latest.pt",
        wait1_only=True,
        weight=0.15,
    ),
    OpponentSpec(
        label="r16_s6_counter_b",
        ckpt_path="checkpoints_r17_gen8/wave_b_league/r16_s6_counter_b.pt",
        wait1_only=False,
        weight=0.20,
    ),
)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


# =============================================================================
# Snapshot Parsing, Exact P0<->P1 Swapping & Anti-Rush Classification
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
    inv = 0.0
    n_farms = 0
    n_farm_20 = 0
    n_farm_30 = 0
    n_jug = 0
    n_spult = 0
    n_trip = 0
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
            elif p1 >= 3:
                n_spult += 1
            if p2 >= 3:
                n_trip += 1
        elif kind == "MonkeyAce":
            n_ace += 1

    sent_high_rush = 0
    sent_rush_all = 0
    sent_boosted_rush = 0
    for b in p.get("bloons", []):
        if bool(b.get("is_sent", False)):
            bk = str(b.get("kind", ""))
            is_boosted = bool(b.get("boosted", False))
            if bk in HIGH_RUSH_BLOON_KINDS:
                sent_high_rush += 1
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1
            elif bk in RUSH_BLOON_KINDS:
                sent_rush_all += 1
                if is_boosted:
                    sent_boosted_rush += 1

    incoming_sends = len(p.get("incoming_sends", []))

    return {
        "cash": cash,
        "lives": lives,
        "eco": eco,
        "net_worth": cash + inv,
        "total_sent_cost": total_sent_cost,
        "bloon_boost_active_s": bloon_boost_active_s,
        "farms": float(n_farms),
        "farms_20_plus": float(n_farm_20),
        "farms_30_plus": float(n_farm_30),
        "jugg": float(n_jug),
        "spult": float(n_spult),
        "trip": float(n_trip),
        "ace": float(n_ace),
        "sent_high_rush": float(sent_high_rush),
        "sent_rush_all": float(sent_rush_all),
        "sent_boosted_rush": float(sent_boosted_rush),
        "incoming_sends": float(incoming_sends),
        "non_dfa": float(non_dfa),
    }


def classify_antirush_state(
    state_dict: Dict[str, Any],
    *,
    defender_seat: int,
) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Validates DFA-only, live-both (`lives >= 40`), and R12.5-R14.6 anti-rush criteria.
    `defender_seat` is the player index of the defender in `state_dict`
    (0 for `farm_s6_wB` neural vs neural; 1 for `DfaReferenceBot` mode=26).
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

    if m0["lives"] < MIN_LIVES or m1["lives"] < MIN_LIVES:
        return None, {}

    def_m = m1 if defender_seat == 1 else m0
    atk_m = m0 if defender_seat == 1 else m1

    # Ensure both sides actively played up to R12+ (allow all-out rusher who sold towers to send!)
    if def_m["net_worth"] < 2500.0:
        return None, {}
    if (atk_m["net_worth"] + atk_m["total_sent_cost"]) < 2000.0:
        return None, {}

    rnd = int(state_dict.get("round", 0))
    el_s = float(state_dict.get("round_elapsed_s", 0.0))

    def_f20 = def_m["farms_20_plus"]
    def_high_rush = def_m["sent_high_rush"]
    def_rush_all = def_m["sent_rush_all"]
    def_boosted_rush = def_m["sent_boosted_rush"]
    def_inc = def_m["incoming_sends"]
    atk_bb_active = 1.0 if (atk_m["bloon_boost_active_s"] > 0.0 or def_boosted_rush > 0.0) else 0.0
    has_active_rush = (def_rush_all > 0.0) or (def_inc > 0.0)

    metrics = {
        "round": float(rnd),
        "round_elapsed_s": el_s,
        "def_farms_20_plus": def_f20,
        "def_farms_30_plus": def_m["farms_30_plus"],
        "def_cash": def_m["cash"],
        "def_nw": def_m["net_worth"],
        "atk_cash": atk_m["cash"],
        "atk_nw": atk_m["net_worth"],
        "def_sent_high_rush": def_high_rush,
        "def_sent_rush_all": def_rush_all,
        "def_sent_boosted_rush": def_boosted_rush,
        "atk_bb_active": atk_bb_active,
        "def_incoming_sends": def_inc,
    }

    # Stratum A (R12, elapsed in [8.0..16.0]s): pre-rush setup while defender has >= 1 2-0+ Plantation
    if rnd == 12 and R12_MIN_ELAPSED_S <= el_s <= R12_MAX_ELAPSED_S:
        if def_f20 >= 1.0:
            return STRATUM_A, metrics
        return None, metrics

    # Stratum B (R13, elapsed in [0.1..16.0]s): Wave-1 defense / counter-rush window
    if rnd == 13 and R13_MIN_ELAPSED_S <= el_s <= R13_MAX_ELAPSED_S:
        if def_f20 >= 1.0 or has_active_rush:
            return STRATUM_B, metrics
        return None, metrics

    # Stratum C (R14, elapsed in [0.1..12.0]s): Wave-2 Bloon-Boosted follow-up
    if rnd == 14 and R14_MIN_ELAPSED_S <= el_s <= R14_MAX_ELAPSED_S:
        if has_active_rush or def_f20 >= 1.0:
            return STRATUM_C, metrics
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
    base_blob: bytes          # P0 = Defender (farm_s6_wB or DfaRef), P1 = Attacker
    twin_blob: bytes          # P0 = Attacker, P1 = Defender
    base_snap_sha256: str
    twin_snap_sha256: str
    h_base_inner: str
    h_twin_inner: str
    def_farms_20_plus: float
    def_sent_high_rush: float
    def_sent_rush_all: float
    def_sent_boosted_rush: float
    atk_bb_active: float
    def_incoming_sends: float


def _try_collect_candidate(
    env: Any,
    env_idx: int,
    ep_id: str,
    defender: DefenderSpec,
    opp: OpponentSpec,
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
    if snap_r not in (12, 13, 14):
        return None

    sname_hint = STRATUM_A if snap_r == 12 else (STRATUM_B if snap_r == 13 else STRATUM_C)
    if local_counts[sname_hint] >= local_caps[sname_hint]:
        return None

    snap = env.snapshot_env(env_idx)
    raw_blob = bytes(snap.to_bytes())
    _, _, _, _, _, raw_state_bytes = unpack_env_snapshot_blob(raw_blob)
    raw_dict = json.loads(raw_state_bytes)

    el_s = float(raw_dict.get("round_elapsed_s", 0.0))
    sname, metrics = classify_antirush_state(raw_dict, defender_seat=defender_seat)
    if sname is None:
        stats["filter_skips"] += 1
        return None
    if local_counts[sname] >= local_caps[sname]:
        return None

    # Allow early capture on R14 when a live Wave-2 BB/Rainbow wave is already on screen so
    # fast-lethal Wave-2 rushes are not missed if the drawn elapsed target was slightly later.
    if el_s < float(min_round_elapsed_s):
        live_wave2 = (
            sname == STRATUM_C
            and el_s >= 1.2
            and (metrics["def_sent_high_rush"] > 0.0 or metrics["atk_bb_active"] > 0.0)
            and el_s >= 0.70 * float(min_round_elapsed_s)
        )
        if not live_wave2:
            return None

    r_exact = int(raw_dict["round"])
    tick = int(raw_dict["tick"])

    # Standardize `base` = (P0=Defender, P1=Attacker) and `twin` = (P0=Attacker, P1=Defender)!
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
            def_farms_20_plus=float(metrics["def_farms_20_plus"]),
            def_sent_high_rush=float(metrics["def_sent_high_rush"]),
            def_sent_rush_all=float(metrics["def_sent_rush_all"]),
            def_sent_boosted_rush=float(metrics["def_sent_boosted_rush"]),
            atk_bb_active=float(metrics["atk_bb_active"]),
            def_incoming_sends=float(metrics["def_incoming_sends"]),
        )
    )
    local_counts[sname] += 1
    if metrics["def_farms_20_plus"] >= 2.0:
        stats["f20_ge_2"] += 1
    if metrics["def_sent_high_rush"] > 0.0:
        stats["sent_rb_pos"] += 1
    if metrics["atk_bb_active"] > 0.0:
        stats["bb_active_pos"] += 1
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
    rng: np.random.Generator, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Randomized per-episode round_elapsed_s capture targets covering:
      - R12: [8.0..14.8]s
      - R13: [0.1..14.2]s
      - R14: mixture spanning [0.1..10.5]s with dense focus on [1.2..8.8]s Wave-2 BB Rainbow window
    """
    r12 = rng.uniform(R12_MIN_ELAPSED_S, 14.8, size=n)
    r13 = rng.uniform(R13_MIN_ELAPSED_S, 14.2, size=n)
    u = rng.random(size=n)
    r14 = np.where(
        u < 0.20,
        rng.uniform(R14_MIN_ELAPSED_S, 1.8, size=n),
        np.where(
            u < 0.80,
            rng.uniform(1.3, 8.8, size=n),
            rng.uniform(7.0, 10.8, size=n),
        ),
    )
    return r12, r13, r14


# =============================================================================
# Harvester 1: Neural Attacker (P0) vs Native Rust DfaReferenceBot (mode=26, P1)
# =============================================================================


def _harvest_opponent_vs_dfaref(
    *,
    defender: DefenderSpec,
    opp: OpponentSpec,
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
    device_str: str = "cpu",
    max_per_ep_stratum: int = 1,
) -> Dict[str, int]:
    """
    Rolls out V5 `oracle_ptr` attacker (P0) against native Rust `DfaReferenceBot`
    (`mode=26`, P1) with exact per-opponent `wait1_only` via `set_wait1_only_split(opp_w1, False)`.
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

    ckpt_path = Path(opp.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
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
    disable_reserve = bool(ckpt.get("disable_reserve", True))
    sim2real = bool(ckpt.get("sim2real", True))
    ckpt_w1 = ckpt.get("wait1_only", None)
    if ckpt_w1 is not None and bool(ckpt_w1) != bool(opp.wait1_only):
        print(
            f"  [WARN] {opp.label}: ckpt wait1_only={ckpt_w1} != spec wait1_only={opp.wait1_only}; "
            f"enforcing spec wait1_only={opp.wait1_only}",
            file=sys.stderr,
            flush=True,
        )

    bot_mode = int(defender.bot_mode if defender.bot_mode is not None else 26)
    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, bot_mode, 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    # P0 = attacker (opp.wait1_only), P1 = DfaReferenceBot (False)
    env.set_wait1_only_split(bool(opp.wait1_only), False)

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
        z_gpu = _build_z_tensor(model, ckpt, n_envs, device, amp_dtype)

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
    env_phase = rng.integers(0, 12, size=n_envs)
    env_r12_min_el, env_r13_min_el, env_r14_min_el = _sample_elapsed_targets(rng, n_envs)
    poll_stride = 3 if opp.wait1_only else 1

    local_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stats: Dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[s] >= local_caps[s] for s in STRATA_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
                break

            o0_p = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_a = apply_sim2real_obs_mask(o0_p, s2r_mask) if s2r_mask is not None else o0_p

            tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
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
                r12_n, r13_n, r14_n = _sample_elapsed_targets(rng, int(d_idx.size))
                for k_i, i in enumerate(d_idx):
                    ep_seq[i] += 1
                    ep_stratum_counts[i].clear()
                    env_r12_min_el[i] = float(r12_n[k_i])
                    env_r13_min_el[i] = float(r13_n[k_i])
                    env_r14_min_el[i] = float(r14_n[k_i])

            # Fast batch reset once >= 85% of envs have passed R14
            if step > 0 and (step % 20 == 0) and float((rnd >= 15).mean()) >= 0.85:
                env.reset_v5_into_bf16(
                    obs0, tm0, pm0,
                    place_mode=place_mode,
                    cand_bits_p0=cand0,
                    coarse_bits_p0=cb0,
                    map_ids=mids,
                )
                aw0.fill(1)
                h0.zero_()
                ep_seq += 1
                for i in range(n_envs):
                    ep_stratum_counts[i].clear()
                env_r12_min_el, env_r13_min_el, env_r14_min_el = _sample_elapsed_targets(rng, n_envs)
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 12) & (rnd <= 14))
            if cand_idx.size == 0:
                continue

            for idx_np in cand_idx:
                i = int(idx_np)
                r = int(rnd[i])
                sname_hint = STRATUM_A if r == 12 else (STRATUM_B if r == 13 else STRATUM_C)
                if local_counts[sname_hint] >= local_caps[sname_hint]:
                    continue
                if ep_stratum_counts[i][sname_hint] >= max_per_ep_stratum:
                    continue
                if poll_stride > 1 and ((step + int(env_phase[i])) % poll_stride != 0):
                    continue

                min_el_req = (
                    float(env_r12_min_el[i]) if r == 12
                    else (float(env_r13_min_el[i]) if r == 13 else float(env_r14_min_el[i]))
                )
                ep_id = f"{defender.label}_vs_{opp.label}:s{seed}:e{i}:ep{int(ep_seq[i])}"
                res = _try_collect_candidate(
                    env, i, ep_id, defender, opp, 1,
                    records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
                    min_round_elapsed_s=min_el_req,
                )
                if res is not None:
                    cap_s, _ = res
                    ep_stratum_counts[i][cap_s] += 1

    el = time.perf_counter() - t0
    print(
        f"  [BOT-DEF] {defender.label:10s} vs {opp.label:17s} (w1_split=({opp.wait1_only},False)) | {el:5.1f}s | "
        f"R12={local_counts[STRATUM_A]:3d}/{local_caps[STRATUM_A]:3d} "
        f"R13={local_counts[STRATUM_B]:3d}/{local_caps[STRATUM_B]:3d} "
        f"R14={local_counts[STRATUM_C]:3d}/{local_caps[STRATUM_C]:3d} | "
        f"2x2-0={stats['f20_ge_2']:3d} rb>0={stats['sent_rb_pos']:3d} bb>0={stats['bb_active_pos']:3d} | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Harvester 2: Neural Defender (farm_s6_wB, P0) vs Neural Attacker (P1)
# =============================================================================


def _harvest_neural_def_vs_opponent(
    *,
    defender: DefenderSpec,
    opp: OpponentSpec,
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
    device_str: str = "cpu",
    max_per_ep_stratum: int = 1,
    cached_def_model: Optional[Tuple[Any, Dict[str, Any]]] = None,
) -> Dict[str, int]:
    """
    Rolls out V5 neural defender (`farm_s6_wB/ckpt_u750.pt`, P0, `wait1_only=True`) against
    V5 neural attacker (`opp`, P1, `opp.wait1_only`) via `p1_mode=0` and
    `env.set_wait1_only_split(True, bool(opp.wait1_only))`.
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

    assert defender.ckpt_path is not None
    def_ckpt_path = Path(defender.ckpt_path)
    opp_ckpt_path = Path(opp.ckpt_path)
    if not def_ckpt_path.exists():
        raise FileNotFoundError(f"Defender checkpoint not found: {def_ckpt_path}")
    if not opp_ckpt_path.exists():
        raise FileNotFoundError(f"Opponent checkpoint not found: {opp_ckpt_path}")

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sim_h = str(btdb_env.sim_hash(data_dir, [map_path]))
    if cached_def_model is not None:
        m0, ck0 = cached_def_model
    else:
        m0, ck0 = load_v5_model(
            str(def_ckpt_path),
            device,
            expected_sim_hash=sim_h,
            allow_hash_mismatch=True,
        )
        m0 = m0.to(device=device, dtype=amp_dtype).eval()

    m1, ck1 = load_v5_model(
        str(opp_ckpt_path),
        device,
        expected_sim_hash=sim_h,
        allow_hash_mismatch=True,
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

    # p1_mode=0 -> neural P1
    env = btdb_env.VecOffsideEnv(
        data_dir, n_envs, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, int(seed)
    )
    if disable_reserve:
        env.set_disable_reserve(True)
    # Exact per-seat wait1_only: P0 = farm_s6_wB (True), P1 = attacker (opp.wait1_only)
    env.set_wait1_only_split(bool(defender.wait1_only), bool(opp.wait1_only))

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
    env_r12_min_el, env_r13_min_el, env_r14_min_el = _sample_elapsed_targets(rng, n_envs)
    poll_stride = 3

    local_counts: Dict[str, int] = {s: 0 for s in STRATA_ORDER}
    stats: Dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()

    def _done_caps() -> bool:
        return all(local_counts[s] >= local_caps[s] for s in STRATA_ORDER)

    with torch.no_grad():
        for step in range(int(max_steps)):
            if _done_caps():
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
                r12_n, r13_n, r14_n = _sample_elapsed_targets(rng, int(d_idx.size))
                for k_i, i in enumerate(d_idx):
                    ep_seq[i] += 1
                    ep_stratum_counts[i].clear()
                    env_r12_min_el[i] = float(r12_n[k_i])
                    env_r13_min_el[i] = float(r13_n[k_i])
                    env_r14_min_el[i] = float(r14_n[k_i])

            # Fast batch reset once >= 85% of envs have passed R14
            if step > 0 and (step % 20 == 0) and float((rnd >= 15).mean()) >= 0.85:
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
                env_r12_min_el, env_r13_min_el, env_r14_min_el = _sample_elapsed_targets(rng, n_envs)
                continue

            cand_idx = np.flatnonzero((~d_mask) & (rnd >= 12) & (rnd <= 14))
            if cand_idx.size == 0:
                continue

            for idx_np in cand_idx:
                i = int(idx_np)
                r = int(rnd[i])
                sname_hint = STRATUM_A if r == 12 else (STRATUM_B if r == 13 else STRATUM_C)
                if local_counts[sname_hint] >= local_caps[sname_hint]:
                    continue
                if ep_stratum_counts[i][sname_hint] >= max_per_ep_stratum:
                    continue
                if poll_stride > 1 and ((step + int(env_phase[i])) % poll_stride != 0):
                    continue

                min_el_req = (
                    float(env_r12_min_el[i]) if r == 12
                    else (float(env_r13_min_el[i]) if r == 13 else float(env_r14_min_el[i]))
                )
                ep_id = f"{defender.label}_vs_{opp.label}:s{seed}:e{i}:ep{int(ep_seq[i])}"
                res = _try_collect_candidate(
                    env, i, ep_id, defender, opp, 0,
                    records, seen_inner, seen_rt_sha, local_counts, local_caps, stats,
                    min_round_elapsed_s=min_el_req,
                )
                if res is not None:
                    cap_s, _ = res
                    ep_stratum_counts[i][cap_s] += 1

    el = time.perf_counter() - t0
    print(
        f"  [NN-DEF ] {defender.label:10s} vs {opp.label:17s} (w1_split=({defender.wait1_only},{opp.wait1_only})) | {el:5.1f}s | "
        f"R12={local_counts[STRATUM_A]:3d}/{local_caps[STRATUM_A]:3d} "
        f"R13={local_counts[STRATUM_B]:3d}/{local_caps[STRATUM_B]:3d} "
        f"R14={local_counts[STRATUM_C]:3d}/{local_caps[STRATUM_C]:3d} | "
        f"2x2-0={stats['f20_ge_2']:3d} rb>0={stats['sent_rb_pos']:3d} bb>0={stats['bb_active_pos']:3d} | "
        f"filt={stats['filter_skips']} dup={stats['dup_skips']}",
        flush=True,
    )
    return local_counts


# =============================================================================
# Exact 3D Quota Allocation, Priority Selection & Consecutive [base, twin] Writer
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


def allocate_matchup_strata_quotas(
    total_base_target: int,
) -> Dict[Tuple[str, str], Dict[str, int]]:
    """
    Computes exact integer base-pair quotas for every `(defender_label, opp_label) -> {stratum: q}`
    so that:
      - Sum over all cells == `total_base_target`
      - Sum per opponent matches `OPPONENT_SPECS` weights exactly
      - Sum per defender matches `DEFENDER_SPECS` 50/50 split exactly
      - Sum per stratum matches `STRATA_WEIGHTS` (25% / 40% / 35%) exactly
      - Sum per `(opp, stratum)` matches `STRATA_WEIGHTS` exactly
    For `total_base_target = 1200` (2,400 mirrored snaps):
      - Opponents: exp_farm6_cross=480, exp_farm5_cross=300, exp_farm6a_cross=180, r16_s6_counter_b=240
      - Defenders: farm_s6_wB=600, DfaRef=600
      - Strata:    R12=300, R13=480, R14=420 (exact 150/240/210 per defender!)
    """
    assert len(DEFENDER_SPECS) == 2
    d0 = DEFENDER_SPECS[0].label
    d1 = DEFENDER_SPECS[1].label

    opp_quotas = allocate_exact_quotas(
        total_base_target, [(o.label, o.weight) for o in OPPONENT_SPECS]
    )

    result: Dict[Tuple[str, str], Dict[str, int]] = {
        (d.label, o.label): {s: 0 for s in STRATA_ORDER}
        for d in DEFENDER_SPECS
        for o in OPPONENT_SPECS
    }

    # Track running defender totals and per-stratum defender totals to balance odd remainders cleanly
    def_tot: Dict[str, int] = {d0: 0, d1: 0}
    def_stratum_tot: Dict[str, Dict[str, int]] = {
        d0: {s: 0 for s in STRATA_ORDER},
        d1: {s: 0 for s in STRATA_ORDER},
    }

    for opp in OPPONENT_SPECS:
        q_opp = int(opp_quotas[opp.label])
        # Split q_opp across the 2 defenders
        q_d0_target = q_opp // 2
        q_d1_target = q_opp // 2
        if q_opp % 2 == 1:
            if def_tot[d0] <= def_tot[d1]:
                q_d0_target += 1
            else:
                q_d1_target += 1

        opp_strata = allocate_exact_quotas(
            q_opp, [(s, STRATA_WEIGHTS[s]) for s in STRATA_ORDER]
        )

        # Split each stratum's opp quota between d0 and d1 while matching (q_d0_target, q_d1_target)
        d0_rem = q_d0_target
        d1_rem = q_d1_target
        odd_strata: List[str] = []
        for s in STRATA_ORDER:
            qs = int(opp_strata[s])
            half = qs // 2
            result[(d0, opp.label)][s] = half
            result[(d1, opp.label)][s] = half
            d0_rem -= half
            d1_rem -= half
            if qs % 2 == 1:
                odd_strata.append(s)

        for s in odd_strata:
            if d0_rem > 0 and (d1_rem == 0 or def_stratum_tot[d0][s] <= def_stratum_tot[d1][s]):
                result[(d0, opp.label)][s] += 1
                d0_rem -= 1
            else:
                result[(d1, opp.label)][s] += 1
                d1_rem -= 1

        assert d0_rem == 0 and d1_rem == 0, f"Quota balance error for {opp.label}: {d0_rem}, {d1_rem}"
        for s in STRATA_ORDER:
            def_stratum_tot[d0][s] += result[(d0, opp.label)][s]
            def_stratum_tot[d1][s] += result[(d1, opp.label)][s]
        def_tot[d0] += q_d0_target
        def_tot[d1] += q_d1_target

    return result


def _priority_order(
    items: List[CandidateBaseRecord], stratum: str, rng: np.random.Generator
) -> List[CandidateBaseRecord]:
    if not items:
        return []
    perm = rng.permutation(len(items))
    shuf = [items[int(i)] for i in perm]

    if stratum == STRATUM_A:
        # Prefer 2+ Plantations right before R13.0 rush!
        t1 = [x for x in shuf if x.def_farms_20_plus >= 2.0]
        t2 = [x for x in shuf if x.def_farms_20_plus < 2.0]
        return t1 + t2

    if stratum == STRATUM_B:
        # Tier 1: defender has >=1 Plantation AND active BB or Rainbow/Ceramic or strong rush
        # Tier 2: defender has >=2 Plantations (early Wave-1 / pre-sell)
        # Tier 3: defender has >=1 Plantation AND any sent rush / incoming send
        # Tier 4: remaining valid R13 states
        t1, t2, t3, t4 = [], [], [], []
        for x in shuf:
            if x.def_farms_20_plus >= 1.0 and (
                x.def_sent_high_rush > 0.0 or x.atk_bb_active > 0.0 or x.def_sent_rush_all >= 4.0
            ):
                t1.append(x)
            elif x.def_farms_20_plus >= 2.0:
                t2.append(x)
            elif x.def_farms_20_plus >= 1.0 and (x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0):
                t3.append(x)
            else:
                t4.append(x)
        return t1 + t2 + t3 + t4

    # STRATUM_C (R14.0-R14.6): prioritize Wave-2 Bloon-Boosted Rainbow/Ceramic waves + surviving Plantations
    t1, t2, t3, t4, t5 = [], [], [], [], []
    for x in shuf:
        if x.atk_bb_active > 0.0 and x.def_sent_high_rush > 0.0 and x.def_farms_20_plus >= 1.0:
            t1.append(x)
        elif x.def_sent_high_rush > 0.0 and x.def_farms_20_plus >= 1.0:
            t2.append(x)
        elif x.atk_bb_active > 0.0 or x.def_sent_high_rush > 0.0:
            t3.append(x)
        elif x.def_farms_20_plus >= 1.0 and (x.def_sent_rush_all > 0.0 or x.def_incoming_sends > 0.0):
            t4.append(x)
        else:
            t5.append(x)
    return t1 + t2 + t3 + t4 + t5


def select_matchup_stratified(
    candidates: List[CandidateBaseRecord],
    matchup_strata_quotas: Dict[Tuple[str, str], Dict[str, int]],
    rng: np.random.Generator,
) -> List[CandidateBaseRecord]:
    by_pair: Dict[Tuple[str, str], List[CandidateBaseRecord]] = defaultdict(list)
    for c in candidates:
        by_pair[(c.defender_label, c.opp_label)].append(c)

    chosen: List[CandidateBaseRecord] = []
    chosen_ids: Set[str] = set()

    for defender in DEFENDER_SPECS:
        for opp in OPPONENT_SPECS:
            key = (defender.label, opp.label)
            s_quotas = matchup_strata_quotas[key]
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
                ordered = _priority_order(by_s[s], s, rng)
                if len(ordered) < qs:
                    raise RuntimeError(
                        f"Cell ({defender.label} vs {opp.label}, {s}) yielded {len(ordered)} < exact quota {qs}!"
                    )
                for rec in ordered[:qs]:
                    pair_sel.append(rec)
                    chosen_ids.add(rec.h_base_inner)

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
    exact `0.000000` P0/P1 seat balance!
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
        "archive_version": "v2026_7_r12_14_antirush",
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
        "rounds": dict(sorted(round_counts.items())),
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
# Full Audit, Live Restore Symmetry & 3-Archive ForkStageScheduler Verification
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
        "jugg", "spult", "trip", "ace", "sent_high_rush", "sent_rush_all", "sent_boosted_rush",
    )
    sums_p0: Dict[str, float] = {k: 0.0 for k in metric_keys}
    sums_p1: Dict[str, float] = {k: 0.0 for k in metric_keys}

    # Defender-side stats (evaluated on base record's P0, which is always the defender!)
    def_f20_vals: List[float] = []
    def_cash_vals: List[float] = []
    def_nw_vals: List[float] = []
    def_has_rb = 0
    def_has_bb = 0
    def_has_any_rush = 0
    def_has_2_plant = 0
    def_has_1_plant = 0

    by_def_f20: Dict[str, List[float]] = defaultdict(list)
    by_def_nw: Dict[str, List[float]] = defaultdict(list)
    by_def_rb: Counter = Counter()
    by_def_bb: Counter = Counter()
    by_def_pairs: Counter = Counter()

    by_stratum_rb: Counter = Counter()
    by_stratum_bb: Counter = Counter()
    by_stratum_pairs: Counter = Counter()
    by_stratum_el: Dict[str, List[float]] = defaultdict(list)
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
        assert r in (12, 13, 14), f"Round {r} outside [12, 14] at index {idx}!"
        if r == 12:
            assert R12_MIN_ELAPSED_S <= el_s <= R12_MAX_ELAPSED_S, f"R12 elapsed {el_s} out of range!"
        elif r == 13:
            assert R13_MIN_ELAPSED_S <= el_s <= R13_MAX_ELAPSED_S, f"R13 elapsed {el_s} out of range!"
        elif r == 14:
            assert R14_MIN_ELAPSED_S <= el_s <= R14_MAX_ELAPSED_S, f"R14 elapsed {el_s} out of range!"
        round_counts[f"R{r}"] += 1

        h_inner = hashlib.sha256(canonical_state_bytes(st)).hexdigest()
        rt_key = (r, tick, hashlib.sha256(blob).hexdigest())
        inner_hashes.add(h_inner)
        rt_sha_keys.add(rt_key)

        m0 = _player_metrics(st["players"][0])
        m1 = _player_metrics(st["players"][1])
        assert m0["non_dfa"] == 0 and m1["non_dfa"] == 0, f"Non-DFA tower at index {idx}!"
        assert m0["lives"] >= MIN_LIVES and m1["lives"] >= MIN_LIVES, (
            f"Lives below {MIN_LIVES} at index {idx}: {m0['lives']}, {m1['lives']}"
        )

        for k in metric_keys:
            sums_p0[k] += m0[k]
            sums_p1[k] += m1[k]

        if not meta["swapped_twin"]:
            has_rb = m0["sent_high_rush"] > 0.0
            has_bb = (m0["sent_boosted_rush"] > 0.0) or (m1["bloon_boost_active_s"] > 0.0)
            has_any = (m0["sent_rush_all"] > 0.0) or (m0["incoming_sends"] > 0.0)
            def_f20_vals.append(m0["farms_20_plus"])
            def_cash_vals.append(m0["cash"])
            def_nw_vals.append(m0["net_worth"])
            if m0["farms_20_plus"] >= 1.0:
                def_has_1_plant += 1
            if m0["farms_20_plus"] >= 2.0:
                def_has_2_plant += 1
            if has_rb:
                def_has_rb += 1
            if has_bb:
                def_has_bb += 1
            if has_any:
                def_has_any_rush += 1

            by_def_f20[d_lbl].append(m0["farms_20_plus"])
            by_def_nw[d_lbl].append(m0["net_worth"])
            by_def_pairs[d_lbl] += 1
            if has_rb:
                by_def_rb[d_lbl] += 1
            if has_bb:
                by_def_bb[d_lbl] += 1

            by_stratum_pairs[sname] += 1
            by_stratum_el[sname].append(el_s)
            if has_rb:
                by_stratum_rb[sname] += 1
            if has_bb:
                by_stratum_bb[sname] += 1

    assert len(inner_hashes) == n, f"Inner hash dedup failed: {len(inner_hashes)} != {n}"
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
            "mean_farms_20_plus": round(float(np.mean(by_def_f20[dl])) if by_def_f20[dl] else 0.0, 4),
            "mean_net_worth": round(float(np.mean(by_def_nw[dl])) if by_def_nw[dl] else 0.0, 2),
            "pct_active_rb_ceram": round(100.0 * by_def_rb[dl] / dp, 2),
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
            "pct_active_rb_ceram": round(100.0 * by_stratum_rb[s] / sp, 2),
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
        "unique_source_episodes": len(ep_ids),
        "unique_inner_states": len(inner_hashes),
        "rounds": dict(sorted(round_counts.items())),
        "strata": strata_counts,
        "defenders": dict(sorted(defender_counts.items())),
        "opponents": dict(sorted(opponent_counts.items())),
        "sources": hdr.get("sources", {}),
        "mean_starting_per_player": means_per_player,
        "defender_side_stats": {
            "mean_farms_20_plus": round(float(np.mean(def_f20_vals)), 4),
            "pct_ge_1_plantation": round(100.0 * def_has_1_plant / max(n_pairs, 1), 2),
            "pct_ge_2_plantations": round(100.0 * def_has_2_plant / max(n_pairs, 1), 2),
            "mean_cash": round(float(np.mean(def_cash_vals)), 2),
            "mean_net_worth": round(float(np.mean(def_nw_vals)), 2),
            "pct_active_sent_rainbow_or_ceramic": round(100.0 * def_has_rb / max(n_pairs, 1), 2),
            "pct_active_bloon_boost": round(100.0 * def_has_bb / max(n_pairs, 1), 2),
            "pct_active_any_sent_rush_or_queued": round(100.0 * def_has_any_rush / max(n_pairs, 1), 2),
        },
        "per_defender_stats": per_defender_stats,
        "per_stratum_stats": per_stratum_stats,
        "by_opponent_stratum_snaps": {
            o.label: {s: int(by_opp_stratum[o.label][s]) for s in STRATA_ORDER}
            for o in OPPONENT_SPECS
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
    Verifies:
      1. Live P0<->P1 restore symmetry in `VecOffsideEnv` for sample `[base, twin]` pairs
         from BOTH `farm_s6_wB` AND `DfaRef`.
      2. Standalone `env.set_fork_archive(snaps, 1.0, include_bots=True)` + live episode-end
         auto-fork resets landing in R12-R14.
      3. 3-archive weighted/mixed `ForkStageScheduler` loading alongside BOTH:
         - `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch`
         - `data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch`
         plus live `set_fork_archive(...)` and episode-end auto-fork resets.
    """
    import btdb_env
    from rl.train_v5 import ForkStageScheduler, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM

    assert len(snaps) >= 2
    env = btdb_env.VecOffsideEnv(
        data_dir, 4, 6, 36000, 0, 1.0, False, [map_path], 0, True, False, 12345
    )

    # 1. Exact twin restore check for both defenders (if present)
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

    # 2. Standalone set_fork_archive + live episode-end fork trigger check
    fork_env = btdb_env.VecOffsideEnv(
        data_dir, 4, 6, 12, 26, 0.0, False, [map_path], 0, True, False, 12345
    )
    fork_env.set_fork_archive(list(snaps), 1.0, include_bots=True)
    assert int(fork_env.fork_archive_len) == len(snaps), (
        f"fork_archive_len mismatch: {fork_env.fork_archive_len} != {len(snaps)}"
    )
    obs = np.empty((4, V5_OBS_DIM), dtype=np.uint16)
    tm = np.empty((4, V5_NUM_TYPES), dtype=np.bool_)
    pm = np.empty((4, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand = np.empty((4, 3, 2), dtype=np.uint64)
    rew = np.empty((4,), dtype=np.float32)
    done = np.empty((4,), dtype=np.float32)
    rnd = np.ones((4,), dtype=np.int32)
    win = np.empty((4,), dtype=np.int32)
    aw = np.ones((4,), dtype=np.uint8)
    dt = np.ones((4,), dtype=np.uint8)
    mids = np.empty((4,), dtype=np.int64)
    z4 = np.zeros((4,), dtype=np.int64)
    fork_env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    for _ in range(5):
        fork_env.step_v5_into_bf16(
            z4, z4, z4, None, None, None,
            obs, tm, pm, rew, done, rnd, win, aw, dt,
            place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids,
        )
        if (done > 0.5).all():
            break
    reset_rounds = [int(fork_env.snapshot_env_round(i)) for i in range(4)]
    assert all(r in (12, 13, 14) for r in reset_rounds), f"Fork episode-end rounds unexpected: {reset_rounds}"

    # 3. 3-archive weighted/mixed ForkStageScheduler check with v2026_4 + v2026_5 BRF/GZ
    v4_r16_p = Path("data/fork_archives/offside_v2026_4_r16_28_train.btdbarch")
    v5_brf_p = Path("data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch")
    assert v4_r16_p.exists(), f"Missing companion archive: {v4_r16_p}"
    assert v5_brf_p.exists(), f"Missing companion archive: {v5_brf_p}"

    stage_archives: List[Dict[str, Any]] = [
        {"path": str(archive_path), "weight": 0.40},
        {"path": str(v4_r16_p), "weight": 0.30},
        {"path": str(v5_brf_p), "weight": 0.30},
    ]

    def _loader_3arch(p: str) -> List[Any]:
        p_res = Path(p).resolve()
        # Strict sim_hash check on current-gen archives; allow cross-version hash on v2026_4
        if p_res == v4_r16_p.resolve():
            return load_fork_archive(p, expected_sim_hash=None)[0]
        return load_fork_archive(p, expected_sim_hash=sim_hash_val)[0]

    sched = ForkStageScheduler(
        [
            {
                "name": "v7_three_archive_mix_check",
                "start_upd": 0,
                "end_upd": 100,
                "prob_start": 0.60,
                "prob_end": 0.25,
                "archives": stage_archives,
            }
        ]
    )
    counts = sched.preload_archives(_loader_3arch, rng_seed=919)
    mixed_snaps = sched.get_stage_snaps(0)
    assert len(mixed_snaps) > 0
    fork_env.set_fork_archive(mixed_snaps, 1.0, include_bots=True)
    assert int(fork_env.fork_archive_len) == len(mixed_snaps)
    fork_env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids)
    for _ in range(5):
        fork_env.step_v5_into_bf16(
            z4, z4, z4, None, None, None,
            obs, tm, pm, rew, done, rnd, win, aw, dt,
            place_mode="oracle_ptr", cand_bits_p0=cand, map_ids=mids,
        )
        if (done > 0.5).all():
            break
    mixed_rounds = [int(fork_env.snapshot_env_round(i)) for i in range(4)]
    assert all(r >= 12 for r in mixed_rounds), f"Mixed 3-archive fork rounds unexpected: {mixed_rounds}"

    return {
        "live_restore_twin_pass": True,
        "pair_checks": pair_checks,
        "standalone_fork_reset_rounds": reset_rounds,
        "scheduler_3arch_archives": [a["path"].replace("\\", "/") for a in stage_archives],
        "scheduler_3arch_stage_snaps": int(counts[0]),
        "scheduler_3arch_reset_rounds": mixed_rounds,
    }


# =============================================================================
# CLI & Main Pipeline
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Harvest clean, consecutive [base, swapped_twin] R12.5-R14.6 Anti-Rush Offside "
            "fork archive (.btdbarch) from 50% farm_s6_wB + 50% DfaReferenceBot (mode=26) vs "
            "4 real Wave-1 + Wave-2 BB Rainbow rushers."
        )
    )
    p.add_argument("--num-snaps", type=int, default=2400, help="Total mirrored snapshots (even; default 2400 = 1200 pairs)")
    p.add_argument("--seed", type=int, default=202607, help="Master deterministic RNG seed")
    p.add_argument("--out", default=OUT_ARCHIVE_DEFAULT, help="Output .btdbarch path")
    p.add_argument("--out-summary", default="", help="Optional JSON summary output path (default: none)")
    p.add_argument("--data-dir", default=DATA_DIR_DEFAULT)
    p.add_argument("--map-path", default=MAP_PATH_DEFAULT)
    p.add_argument("--n-envs", type=int, default=32, help="Parallel envs per matchup batch (default 32)")
    p.add_argument("--max-steps", type=int, default=9000, help="Max macro steps per matchup pass (default 9000)")
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=36000)
    p.add_argument("--over-mult", type=float, default=1.75, help="Oversampling factor before priority selection (default 1.75)")
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"], help="Inference device (default cpu)")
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
        help="Tiny 80-snap end-to-end verification in an auto-cleaned temp dir",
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
        f"[HARVEST-V7-R12-14-ANTIRUSH] sim_hash={sim_hash_val} ({phys_ver}) | map={args.map_path}\n"
        f"  target: {num_snaps} mirrored snaps ({total_base_target} consecutive [base, twin] pairs)\n"
        f"  strata weights: {STRATA_WEIGHTS} | over_mult={over_mult:.2f}\n"
        f"  smoke={bool(args.smoke)} | seed={args.seed} | device={args.device}",
        flush=True,
    )
    for d in DEFENDER_SPECS:
        row_str = " | ".join(
            f"{o.label}:{matchup_quotas[(d.label, o.label)][STRATUM_A]}/{matchup_quotas[(d.label, o.label)][STRATUM_B]}/{matchup_quotas[(d.label, o.label)][STRATUM_C]}"
            for o in OPPONENT_SPECS
        )
        print(f"  quota[{d.label:10s}] (R12/R13/R14 base pairs): {row_str}", flush=True)

    # Pre-load neural defender model once for reuse across all 4 attacker matchups
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cached_def_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    for d in DEFENDER_SPECS:
        if d.kind == "neural" and d.ckpt_path is not None:
            m_d, ck_d = load_v5_model(
                str(d.ckpt_path),
                device,
                expected_sim_hash=sim_hash_val,
                allow_hash_mismatch=True,
            )
            m_d = m_d.to(device=device, dtype=amp_dtype).eval()
            cached_def_models[d.label] = (m_d, ck_d)

    candidates: List[CandidateBaseRecord] = []
    seen_inner: Set[str] = set()
    seen_rt_sha: Set[Tuple[int, int, str]] = set()
    seed_cursor = int(args.seed) * 19 + 307

    for defender in DEFENDER_SPECS:
        for opp in OPPONENT_SPECS:
            s_targets = matchup_quotas[(defender.label, opp.label)]
            if sum(s_targets.values()) <= 0:
                continue

            local_caps = {
                s: (
                    0
                    if s_targets[s] <= 0
                    else max(
                        int(s_targets[s]) + (1 if args.smoke else 4),
                        int(math.ceil(s_targets[s] * over_mult)),
                    )
                )
                for s in STRATA_ORDER
            }

            if defender.kind == "neural":
                _harvest_neural_def_vs_opponent(
                    defender=defender,
                    opp=opp,
                    data_dir=args.data_dir,
                    map_path=args.map_path,
                    records=candidates,
                    seen_inner=seen_inner,
                    seen_rt_sha=seen_rt_sha,
                    local_caps=local_caps,
                    n_envs=int(args.n_envs),
                    max_steps=int(args.max_steps),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=seed_cursor,
                    rng=rng,
                    device_str=str(args.device),
                    max_per_ep_stratum=1,
                    cached_def_model=cached_def_models.get(defender.label),
                )
            else:
                _harvest_opponent_vs_dfaref(
                    defender=defender,
                    opp=opp,
                    data_dir=args.data_dir,
                    map_path=args.map_path,
                    records=candidates,
                    seen_inner=seen_inner,
                    seen_rt_sha=seen_rt_sha,
                    local_caps=local_caps,
                    n_envs=int(args.n_envs),
                    max_steps=int(args.max_steps),
                    frame_skip=int(args.frame_skip),
                    max_ticks=int(args.max_ticks),
                    seed=seed_cursor,
                    rng=rng,
                    device_str=str(args.device),
                    max_per_ep_stratum=1,
                )
            seed_cursor += 59

            # Automatic top-up passes (up to 3) if any stratum in this cell fell below exact quota
            for topup_try in range(3):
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
                    s: (0 if deficits[s] == 0 else max(deficits[s] + 2, int(math.ceil(deficits[s] * 1.35))))
                    for s in STRATA_ORDER
                }
                print(
                    f"  [TOP-UP {topup_try + 1}] {defender.label} vs {opp.label} deficits={deficits} -> caps={rem_caps}",
                    flush=True,
                )
                if defender.kind == "neural":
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
                        max_steps=int(args.max_steps),
                        frame_skip=int(args.frame_skip),
                        max_ticks=int(args.max_ticks),
                        seed=seed_cursor,
                        rng=rng,
                        device_str=str(args.device),
                        max_per_ep_stratum=1 + topup_try,
                        cached_def_model=cached_def_models.get(defender.label),
                    )
                else:
                    _harvest_opponent_vs_dfaref(
                        defender=defender,
                        opp=opp,
                        data_dir=args.data_dir,
                        map_path=args.map_path,
                        records=candidates,
                        seen_inner=seen_inner,
                        seen_rt_sha=seen_rt_sha,
                        local_caps=rem_caps,
                        n_envs=int(args.n_envs),
                        max_steps=int(args.max_steps),
                        frame_skip=int(args.frame_skip),
                        max_ticks=int(args.max_ticks),
                        seed=seed_cursor,
                        rng=rng,
                        device_str=str(args.device),
                        max_per_ep_stratum=1 + topup_try,
                    )
                seed_cursor += 59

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
        "elapsed_s": round(time.perf_counter() - t0, 2),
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
    print("\n============= V7 R12.5-R14.6 ANTI-RUSH ARCHIVE AUDIT =============", flush=True)
    print(f"  path          : {audit['path']} ({audit['size_mb']:.3f} MB / {audit['size_bytes']} bytes)", flush=True)
    print(f"  sha256        : {audit['sha256']}", flush=True)
    print(f"  sim_hash      : {audit['sim_hash']} ({audit['sim_physics_version']})", flush=True)
    print(
        f"  records       : {audit['num_records']} ({audit['base_pairs']} consecutive [base, twin] pairs) | "
        f"unique_eps={audit['unique_source_episodes']} | max_seat_skew={audit['max_abs_seat_skew']:.6f}",
        flush=True,
    )
    print(f"  rounds        : {audit['rounds']}", flush=True)
    print(f"  strata        : {audit['strata']}", flush=True)
    print(f"  defenders     : {audit['defenders']}", flush=True)
    print(f"  opponents     : {audit['opponents']}", flush=True)
    print(f"  sources       : {audit['sources']}", flush=True)
    print(
        f"  mean/player   : 2-0+={mp['farms_20_plus']:.3f} | farms={mp['farms']:.3f} | "
        f"cash=${mp['cash']:.1f} | NW=${mp['net_worth']:.1f} | lives={mp['lives']:.1f} | eco={mp['eco']:.1f}",
        flush=True,
    )
    print(
        f"  defender side : 2-0+={ds['mean_farms_20_plus']:.3f} "
        f"(>=1: {ds['pct_ge_1_plantation']:.1f}%, >=2: {ds['pct_ge_2_plantations']:.1f}%) | "
        f"cash=${ds['mean_cash']:.1f} | NW=${ds['mean_net_worth']:.1f} | "
        f"active RB/Ceram={ds['pct_active_sent_rainbow_or_ceramic']:.1f}% | "
        f"active BB={ds['pct_active_bloon_boost']:.1f}% | "
        f"any sent rush/queued={ds['pct_active_any_sent_rush_or_queued']:.1f}%",
        flush=True,
    )
    for d in DEFENDER_SPECS:
        pds = audit["per_defender_stats"][d.label]
        ds_s = audit["by_defender_stratum_snaps"][d.label]
        print(
            f"    def[{d.label:10s}]: snaps={pds['snaps']:4d} "
            f"(R12={ds_s[STRATUM_A]}/R13={ds_s[STRATUM_B]}/R14={ds_s[STRATUM_C]}) | "
            f"2-0+={pds['mean_farms_20_plus']:.3f} | NW=${pds['mean_net_worth']:.1f} | "
            f"active RB/Ceram={pds['pct_active_rb_ceram']:.1f}% | active BB={pds['pct_active_bb']:.1f}%",
            flush=True,
        )
    for o in OPPONENT_SPECS:
        os_s = audit["by_opponent_stratum_snaps"][o.label]
        print(
            f"    opp[{o.label:16s}]: snaps={audit['opponents'].get(o.label, 0):4d} "
            f"(R12={os_s[STRATUM_A]}/R13={os_s[STRATUM_B]}/R14={os_s[STRATUM_C]})",
            flush=True,
        )
    for s in STRATA_ORDER:
        pss = audit["per_stratum_stats"][s]
        print(
            f"    stratum[{s:18s}]: snaps={pss['snaps']:4d} | "
            f"el=[{pss['elapsed_min_s']:.2f}..{pss['elapsed_max_s']:.2f}]s (mean {pss['elapsed_mean_s']:.2f}s) | "
            f"active RB/Ceram={pss['pct_active_rb_ceram']:.1f}% | active BB={pss['pct_active_bb']:.1f}%",
            flush=True,
        )
    print(
        f"  live_check    : twin_restore=PASS ({live_check['pair_checks']}) | "
        f"standalone_reset_rounds={live_check['standalone_fork_reset_rounds']} | "
        f"3arch_scheduler_snaps={live_check['scheduler_3arch_stage_snaps']} "
        f"(rounds={live_check['scheduler_3arch_reset_rounds']})",
        flush=True,
    )
    print(f"  elapsed       : {summary['elapsed_s']:.1f}s", flush=True)
    print("==================================================================\n", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        tmp_dir = Path(tempfile.mkdtemp(prefix="v7_r12_14_antirush_smoke_"))
        try:
            args.num_snaps = 80  # 40 pairs = 16 / 10 / 6 / 8 across 4 opponents, 20 per defender
            args.n_envs = min(int(args.n_envs), 8)
            args.max_steps = min(int(args.max_steps), 3000)
            args.over_mult = 1.25
            args.out = str(tmp_dir / "smoke_v7_antirush.btdbarch")
            args.out_summary = ""
            rc = _run_harvest(args)
            print(f"[SMOKE-PASS] Cleaning up temporary directory: {tmp_dir}", flush=True)
            return rc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return _run_harvest(args)


if __name__ == "__main__":
    raise SystemExit(main())
