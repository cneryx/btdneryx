"""
Reusable Matchup Forensics CLI (`scripts/forensics_matchup.py`).

Runs N-game forensic diagnostics in one command for either:
  1. V5-vs-V5 H2H (`--ckpt-a <pt> --ckpt-b <pt> --map-path <toml> --games 20 --mirrored`)
     Supports both 1102-dim and 1103-dim (`has_ep_locked_feature=True`) checkpoints as well as
     same-arch (`oracle_ptr`/`resunet_micro`) and mixed-arch matchups.
  2. V5-vs-Rust-bot (`--ckpt-a <pt> --bot-mode <26|21|5|...> --map-path <toml> --games 20`)
     Supports numeric bot modes or registry names (e.g., `26`/`DfaReferenceBot`, `21`/`Grandmaster`, `5`/`ProFarm`).

Outputs per-game and aggregated JSON (`--out-json`) plus a concise Markdown summary (`--out-md`):
  - Winner, W-D-L, (W+0.5D)/N with Wilson 95% CI, death round histogram, exact terminal tick/time
  - Killing exit threat via exact tick-by-tick (frame_skip=1) final-step replay before auto-reset
    (AI vs Sent, layer, camo, lead, regrow, moab_hp)
  - Winner's last-15s actions (top sends: GroupedRainbows, GroupedZebras, SpacedLeads, CamoLeads,
    RegrowRainbows, Moab, Bfb, Zomg; plus Sell, BloonBoost, TowerBoost)
  - Loser's defense & resource state at death (Jugg 4-x, Trip x-3, SMFC, Ace, ODS, GZ,
    Farms 0-0/1-0/2-0+/3-0+, cash, eco, TB_left, TB_active, TB_cd_remaining, spikes_left, ZERO_LEAD_POP)

Usage examples:
  python scripts/forensics_matchup.py --ckpt-a a.pt --ckpt-b b.pt --map-path data/maps/offside.toml --games 20 --mirrored --device cpu --out-json out.json --out-md out.md
  python scripts/forensics_matchup.py --ckpt-a a.pt --bot-mode 26 --map-path data/maps/offside.toml --games 20 --device cpu --out-json out.json --out-md out.md
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.train_v5 import (
    MAP_H_PX,
    MAP_W_PX,
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    SPATIAL_H,
    SPATIAL_W,
    SPATIAL_WORDS,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_v5_model,
    make_strategy_z_tensor,
    unpack_u64_bits_1200,
)

# Exact tower footprint radii matching data/towers.toml (Dart, Farm, Ace)
_TOWER_FOOTPRINT_RADII = (8.0, 28.0, 18.0)

VALID_STRATEGY_Z = ("uncond", "rush", "farm", "macro", "zero")

BOT_MODE_BY_NAME: Dict[str, Tuple[str, int]] = {
    "macro": ("Macro", 1),
    "agro": ("Agro", 2),
    "profarm": ("ProFarm", 5),
    "nfi": ("NFI", 6),
    "tfw": ("TFW", 7),
    "bfw": ("BFW", 8),
    "nfm": ("NFM", 9),
    "cbm": ("CBM", 11),
    "hfi": ("HFI", 12),
    "bfs": ("BFS", 13),
    "niv": ("NIV", 14),
    "hiv": ("HIV", 15),
    "farmallout": ("FarmAllOut", 17),
    "fao": ("FarmAllOut", 17),
    "greedybot": ("GreedyBot", 19),
    "greedy": ("GreedyBot", 19),
    "grandmaster": ("Grandmaster", 21),
    "gm": ("Grandmaster", 21),
    "dfaref": ("DfaReferenceBot", 26),
    "dfa_ref": ("DfaReferenceBot", 26),
    "dfareferencebot": ("DfaReferenceBot", 26),
}
BOT_NAME_BY_MODE: Dict[int, str] = {mode: name for name, mode in BOT_MODE_BY_NAME.values()}

# 24 canonical send names in exact data/sends.toml order (= send_cooldowns[0..23], V5 action indices 28..51)
SEND_NAMES_24: List[str] = [
    str(nm)[4:] if str(nm).startswith("Send") else str(nm)
    for nm in V5_ACTION_NAMES[28:52]
]

# Highlight buckets for winner's last-15s action breakdown
HIGHLIGHT_SENDS: List[str] = [
    "GroupedRainbows",
    "GroupedZebras",
    "SpacedLeads",
    "CamoLeads",
    "RegrowRainbows",
    "CamoRegrowRainbows",
    "FastCooldownCeramic",
    "Moab",
    "FastCooldownMoab",
    "Bfb",
    "FastCooldownBfb",
    "Zomg",
    "FastCooldownZomg",
]
HIGHLIGHT_NON_SENDS: List[str] = ["Sell", "BloonBoost", "TowerBoost"]

MOAB_KINDS = {"Moab", "Bfb", "Zomg"}

BLOON_RBE: Dict[str, int] = {
    "Red": 1,
    "Blue": 2,
    "Green": 3,
    "Yellow": 4,
    "Pink": 5,
    "Black": 11,
    "White": 11,
    "Lead": 23,
    "Zebra": 23,
    "Rainbow": 47,
    "Ceramic": 104,
    "Moab": 616,
    "Bfb": 3164,
    "Zomg": 16656,
}


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wilson_ci(successes: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = z * z
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def parse_ckpt_z_spec(raw: str) -> Tuple[Path, str]:
    """Parses optional `:z` suffix (e.g. `latest.pt:farm`) without breaking Windows drive colons."""
    s = raw.strip()
    z_role = ""
    if ":" in s:
        head, tail = s.rsplit(":", 1)
        if tail.strip().lower() in VALID_STRATEGY_Z and head:
            s = head
            z_role = tail.strip().lower()
    return Path(s), z_role


def parse_bot_mode(raw: str) -> Tuple[int, str]:
    s = raw.strip()
    try:
        mode_i = int(s)
        if mode_i <= 0:
            raise ValueError(f"--bot-mode must be > 0, got {mode_i}")
        return mode_i, BOT_NAME_BY_MODE.get(mode_i, f"BotMode{mode_i}")
    except ValueError:
        key = s.lower()
        if key in BOT_MODE_BY_NAME:
            name, mode_i = BOT_MODE_BY_NAME[key]
            return mode_i, name
        valid = ", ".join(f"{name}={m}" for m, name in sorted(BOT_NAME_BY_MODE.items()))
        raise ValueError(f"Unknown --bot-mode '{raw}'. Pass an integer mode or name ({valid}).")


def parse_map_path_lengths(toml_path: Path) -> Tuple[List[float], List[float]]:
    """
    Computes exact Euclidean polyline lengths for every AI lane and Sent lane in `toml_path`.
    Supports both single-lane (`ai_path`/`sent_path`) and multi-lane (`ai_paths`/`sent_paths`) maps.
    """
    def _poly_len(pts: Sequence[Sequence[float]]) -> float:
        return sum(
            math.hypot(float(pts[i + 1][0]) - float(pts[i][0]), float(pts[i + 1][1]) - float(pts[i][1]))
            for i in range(len(pts) - 1)
        )

    try:
        import tomllib
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        ai_paths = data.get("ai_paths") or ([data["ai_path"]] if "ai_path" in data else [])
        sent_paths = data.get("sent_paths") or ([data["sent_path"]] if "sent_path" in data else [])
        ai_lens = [_poly_len(p) for p in ai_paths if len(p) >= 2]
        sent_lens = [_poly_len(p) for p in sent_paths if len(p) >= 2]
        if ai_lens and sent_lens:
            return ai_lens, sent_lens
    except Exception:
        pass

    text = toml_path.read_text(encoding="utf-8")

    def _regex_poly(key: str) -> float:
        m = re.search(rf"^{key}\s*=\s*\[(.*?)\n\]", text, re.MULTILINE | re.DOTALL)
        if m is None:
            return 2400.0
        pts = re.findall(r"\[\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*\]", m.group(1))
        coords = [(float(x), float(y)) for x, y in pts]
        return _poly_len(coords) if len(coords) >= 2 else 2400.0

    return [_regex_poly("ai_path")], [_regex_poly("sent_path")]


def parse_snapshot_json(raw_bytes: bytes) -> Dict[str, Any]:
    """Decodes MatchStateSnapshot JSON directly from `EnvSnapshot::encode_bytes()`."""
    if raw_bytes[:9] != b"BTDBSNAP\x01":
        raise ValueError(f"Unexpected snapshot magic: {raw_bytes[:9]!r}")
    slug_len = struct.unpack_from("<I", raw_bytes, 9 + 4 + 4 + 4 + 8)[0]
    json_off = 9 + 4 + 4 + 4 + 8 + 4 + slug_len
    return json.loads(raw_bytes[json_off:].decode("utf-8"))


def _tower_pops_lead(t: Dict[str, Any]) -> bool:
    """Exact Python mirror of Rust `Tower::pops_lead()` in `crates/btdb-sim/src/tower.rs`."""
    if bool(t.get("village_mib", False)):
        return True
    kind = str(t.get("kind", ""))
    p1 = int(t.get("path1", 0))
    p2 = int(t.get("path2", 0))
    if kind == "DartMonkey":
        return p1 >= 4
    if kind in ("BananaFarm", "MonkeyVillage", "Cobra"):
        return False
    if kind == "MonkeyAce":
        return p1 >= 4
    if kind == "NinjaMonkey":
        return p2 >= 3
    if kind == "WizardMonkey":
        return p1 >= 2 or p2 >= 1
    if kind == "TackShooter":
        return p1 >= 4
    if kind == "MonkeyBuccaneer":
        return p2 >= 3
    if kind == "MonkeySub":
        return p1 >= 4 or p2 >= 3
    if kind in ("BombTower", "MortarTower"):
        return True
    if kind == "IceTower":
        return p1 >= 2
    if kind == "HeliPilot":
        return p1 >= 3
    if kind == "BoomerangThrower":
        return p2 >= 2 or p1 >= 4
    if kind == "SuperMonkey":
        return p1 >= 2 or p2 >= 3
    if kind == "SpikeFactory":
        return p1 >= 2
    return False


def _tower_detects_camo(t: Dict[str, Any]) -> bool:
    """Exact Python mirror of Rust `Tower::detects_camo()` in `crates/btdb-sim/src/tower.rs`."""
    if bool(t.get("village_camo", False)):
        return True
    kind = str(t.get("kind", ""))
    p1 = int(t.get("path1", 0))
    p2 = int(t.get("path2", 0))
    if kind == "DartMonkey":
        return p1 >= 2
    if kind == "MonkeyAce":
        return p2 >= 2
    if kind == "NinjaMonkey":
        return True
    if kind in ("WizardMonkey", "MonkeyBuccaneer", "MonkeyVillage", "HeliPilot"):
        return p2 >= 2
    if kind == "MonkeySub":
        return p1 >= 3
    if kind == "MortarTower":
        return p2 >= 3
    return False


def extract_defense_state(p: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts complete defense & resource state of a player from a pre-death MatchStateSnapshot."""
    jugg = 0
    spult = 0
    trip = 0
    smfc = 0
    smfc_active = False
    dart_total = 0
    ace_total = 0
    ods = 0
    gz = 0
    spectre = 0
    farms_00 = 0
    farms_10 = 0
    farms_20_plus = 0
    farms_30_plus = 0
    farms_total = 0
    farms_by_tier: Dict[str, int] = collections.Counter()
    darts_by_tier: Dict[str, int] = collections.Counter()
    aces_by_tier: Dict[str, int] = collections.Counter()
    lead_poppers = 0
    camo_detectors = 0
    sellable_board = 0.0

    for t in p.get("towers", []):
        kind = str(t.get("kind", ""))
        p1 = int(t.get("path1", 0))
        p2 = int(t.get("path2", 0))
        tier = f"{p1}-{p2}"
        inv = float(t.get("total_invested", 0.0))
        sellable_board += math.floor(inv * 0.80) + float(t.get("bank_balance", 0.0))
        if _tower_pops_lead(t):
            lead_poppers += 1
        if _tower_detects_camo(t):
            camo_detectors += 1

        if kind == "DartMonkey":
            dart_total += 1
            darts_by_tier[tier] += 1
            if p1 >= 4:
                jugg += 1
            elif p1 == 3:
                spult += 1
            if p2 == 3:
                trip += 1
            elif p2 >= 4:
                smfc += 1
            if float(t.get("smfc_remaining_s", 0.0)) > 0.0:
                smfc_active = True
        elif kind == "MonkeyAce":
            ace_total += 1
            aces_by_tier[tier] += 1
            if p2 == 3:
                ods += 1
            elif p2 >= 4:
                gz += 1
            if p1 >= 4:
                spectre += 1
        elif kind == "BananaFarm":
            farms_total += 1
            farms_by_tier[tier] += 1
            if p1 == 0 and p2 == 0:
                farms_00 += 1
            elif p1 == 1:
                farms_10 += 1
            if p1 >= 2:
                farms_20_plus += 1
            if p1 >= 3:
                farms_30_plus += 1

    tb_active_s = float(p.get("tower_boost_active_s", 0.0))
    tb_cd_s = float(p.get("tower_boost_cooldown_s", 0.0))

    return {
        "Jugg": jugg,
        "Spult": spult,
        "Trip": trip,
        "SMFC": smfc,
        "SMFC_active": smfc_active,
        "Dart_total": dart_total,
        "Ace": ace_total,
        "ODS": ods,
        "GZ": gz,
        "Spectre": spectre,
        "Farms": {
            "total": farms_total,
            "0-0": farms_00,
            "1-0": farms_10,
            "2-0+": farms_20_plus,
            "3-0+": farms_30_plus,
            "by_tier": dict(sorted(farms_by_tier.items())),
        },
        "darts_by_tier": dict(sorted(darts_by_tier.items())),
        "aces_by_tier": dict(sorted(aces_by_tier.items())),
        "cash": round(float(p.get("cash", 0.0)), 1),
        "eco": round(float(p.get("eco", 0.0)), 1),
        "sellable_board": round(sellable_board, 1),
        "lives_pre_death": int(p.get("lives", 0)),
        "TB_left": int(p.get("tower_boosts_left", 0)),
        "TB_active": tb_active_s > 0.0,
        "TB_active_s": round(tb_active_s, 2),
        "TB_cd_remaining": round(tb_cd_s, 2),
        "BB_left": int(p.get("bloon_boosts_left", 0)),
        "spikes_left": int(p.get("spikes_left", 0)),
        "spike_piles_pierce": sum(int(s.get("pierce_left", 0)) for s in p.get("spike_piles", [])),
        "lead_poppers": lead_poppers,
        "camo_detectors": camo_detectors,
        "ZERO_LEAD_POP": lead_poppers == 0,
        "ZERO_CAMO_DETECT": camo_detectors == 0,
    }


def extract_killing_exit_threat(
    p: Dict[str, Any],
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Extracts the killing exit threat from the pre-death tick (tick k-1) snapshot.
    Ranks bloons by remaining distance to exit (`path_len - dist`), picking the primary
    leaker plus up to `top_k` near-exit threats.
    """
    rows: List[Dict[str, Any]] = []
    for b in p.get("bloons", []):
        is_sent = bool(b.get("is_sent", False))
        lane_idx = int(b.get("lane_idx", 0))
        lens = sent_lens if is_sent else ai_lens
        plen = float(lens[lane_idx]) if lane_idx < len(lens) else float(lens[0])
        dist = float(b.get("dist", 0.0))
        rem_px = plen - dist
        frac = dist / max(plen, 1.0)
        kind = str(b.get("kind", "Unknown"))
        orig_kind = str(b.get("original_kind", kind))
        hp = int(b.get("hp", 1))
        rows.append({
            "id": int(b.get("id", 0)),
            "source": "Sent" if is_sent else "AI",
            "layer": kind,
            "original_layer": orig_kind,
            "camo": bool(b.get("camo", False)),
            "lead": kind == "Lead",
            "original_lead": orig_kind == "Lead",
            "regrow": bool(b.get("regrow", False)),
            "boosted": bool(b.get("boosted", False)),
            "hp": hp,
            "moab_hp": hp if kind in MOAB_KINDS else None,
            "spawn_round": int(b.get("spawn_round", 0)),
            "rem_px": round(rem_px, 2),
            "frac": round(frac, 4),
            "rbe_est": BLOON_RBE.get(kind, hp),
        })
    rows.sort(key=lambda x: (x["rem_px"], -x["rbe_est"]))
    near_exit = rows[:top_k]
    fatal_candidates = [r for r in near_exit if r["rem_px"] <= 45.0]
    if not fatal_candidates and near_exit:
        fatal_candidates = [near_exit[0]]
    primary = fatal_candidates[0] if fatal_candidates else {
        "source": "None",
        "layer": "None",
        "original_layer": "None",
        "camo": False,
        "lead": False,
        "original_lead": False,
        "regrow": False,
        "boosted": False,
        "hp": 0,
        "moab_hp": None,
        "spawn_round": 0,
        "rem_px": 0.0,
        "frac": 0.0,
        "rbe_est": 0,
    }
    return {
        "primary": primary,
        "fatal_cluster_count": len(fatal_candidates),
        "fatal_cluster_sources": dict(collections.Counter(r["source"] for r in fatal_candidates)),
        "fatal_cluster_layers": dict(collections.Counter(r["layer"] for r in fatal_candidates)),
        "near_exit_top5": near_exit,
    }


def _diff_bot_actions_between_snaps(
    prev_st: Dict[str, Any],
    cur_st: Dict[str, Any],
    player_idx: int = 1,
) -> List[str]:
    """
    Infers exact Rust bot actions (sends, sells, BloonBoost, TowerBoost, spikes) between two
    consecutive macro frames (~0.3s apart) by diffing `MatchStateSnapshot` fields.
    Minimum send cooldown in `data/sends.toml` is 0.65s (> 0.30s), so a cooldown jump
    uniquely identifies every triggered send on a 1-macro-frame step.
    """
    p_prev = prev_st["players"][player_idx]
    p_cur = cur_st["players"][player_idx]
    acts: List[str] = []

    prev_cds = p_prev.get("send_cooldowns", [])
    cur_cds = p_cur.get("send_cooldowns", [])
    for k in range(min(len(prev_cds), len(cur_cds), len(SEND_NAMES_24))):
        if float(cur_cds[k]) > float(prev_cds[k]) + 1e-3:
            acts.append(f"Send{SEND_NAMES_24[k]}")

    tb_drop = int(p_prev.get("tower_boosts_left", 0)) - int(p_cur.get("tower_boosts_left", 0))
    for _ in range(max(0, tb_drop)):
        acts.append("TowerBoost")

    bb_drop = int(p_prev.get("bloon_boosts_left", 0)) - int(p_cur.get("bloon_boosts_left", 0))
    for _ in range(max(0, bb_drop)):
        acts.append("BloonBoost")

    sp_drop = int(p_prev.get("spikes_left", 0)) - int(p_cur.get("spikes_left", 0))
    for _ in range(max(0, sp_drop)):
        acts.append("PlaceSpikes")

    prev_tids = {int(t["id"]) for t in p_prev.get("towers", [])}
    cur_tids = {int(t["id"]) for t in p_cur.get("towers", [])}
    n_sold = len(prev_tids - cur_tids)
    for _ in range(n_sold):
        acts.append("Sell")

    return acts


def summarize_last_window_actions(
    events: Sequence[Tuple[float, int, str]],
    death_time_s: float,
    window_s: float = 15.0,
) -> Dict[str, Any]:
    """Summarizes winner's actions in `[death_time_s - window_s, death_time_s]`."""
    t_min = death_time_s - float(window_s) - 1e-6
    all_counts: Dict[str, int] = collections.Counter()
    send_counts: Dict[str, int] = collections.Counter()
    for t_s, _tk, name in events:
        if t_s >= t_min:
            all_counts[name] += 1
            if name.startswith("Send"):
                send_counts[name[4:]] += 1

    highlights: Dict[str, int] = {}
    for s_name in HIGHLIGHT_SENDS:
        cnt = int(send_counts.get(s_name, 0))
        if cnt > 0:
            highlights[s_name] = cnt
    for a_name in HIGHLIGHT_NON_SENDS:
        cnt = int(all_counts.get(a_name, 0))
        if cnt > 0:
            highlights[a_name] = cnt

    # Rolled-up canonical groups (including FastCooldown* / CamoRegrow* for quick scanning)
    canonical_sends = {
        "GroupedRainbows": int(send_counts.get("GroupedRainbows", 0)),
        "GroupedZebras": int(send_counts.get("GroupedZebras", 0)),
        "SpacedLeads": int(send_counts.get("SpacedLeads", 0)),
        "CamoLeads": int(send_counts.get("CamoLeads", 0)),
        "RegrowRainbows": int(send_counts.get("RegrowRainbows", 0)) + int(send_counts.get("CamoRegrowRainbows", 0)),
        "Moab": int(send_counts.get("Moab", 0)) + int(send_counts.get("FastCooldownMoab", 0)),
        "Bfb": int(send_counts.get("Bfb", 0)) + int(send_counts.get("FastCooldownBfb", 0)),
        "Zomg": int(send_counts.get("Zomg", 0)) + int(send_counts.get("FastCooldownZomg", 0)),
    }
    canonical_actions = {
        "Sell": int(all_counts.get("Sell", 0)),
        "BloonBoost": int(all_counts.get("BloonBoost", 0)),
        "TowerBoost": int(all_counts.get("TowerBoost", 0)),
    }
    top_sends = sorted(send_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]

    return {
        "window_s": round(float(window_s), 2),
        "total_non_wait_actions": int(sum(all_counts.values())),
        "total_sends": int(sum(send_counts.values())),
        "canonical_sends": canonical_sends,
        "canonical_actions": canonical_actions,
        "highlights": highlights,
        "top_sends": [[k, int(v)] for k, v in top_sends],
        "all_counts": dict(sorted(all_counts.items())),
    }


def _compute_live_oracle_bits_from_obs(
    obs_gpu: torch.Tensor,
    map_ids_gpu: torch.Tensor,
    cand_feats_gpu: torch.Tensor,
    cand_xy_gpu: torch.Tensor,
    coarse_bits_i64: torch.Tensor,
    bit_masks_64: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes live `(B, 3, 2)` int64 oracle candidate bitmasks for mixed `oracle_ptr`/`resunet_micro` H2H."""
    B = obs_gpu.shape[0]
    dev = obs_gpu.device
    c_valid = cand_feats_gpu[map_ids_gpu, :, :, 0] > 0.5
    c_xy = cand_xy_gpu[map_ids_gpu].float()

    towers = obs_gpu[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
    present = towers[..., 0] > 0.5
    t_kinds = towers[..., 1:4]
    radii = torch.tensor(_TOWER_FOOTPRINT_RADII, dtype=torch.float32, device=dev)
    t_rad = (t_kinds * radii.view(1, 1, 3)).sum(dim=-1)
    t_xy = torch.stack((towers[..., 4] * MAP_W_PX, towers[..., 5] * MAP_H_PX), dim=-1)

    diff = c_xy.unsqueeze(3) - t_xy.view(B, 1, 1, NUM_TOWER_SLOTS, 2)
    dist2 = (diff * diff).sum(dim=-1)
    min_d = radii.view(1, 3, 1, 1) + t_rad.view(B, 1, 1, NUM_TOWER_SLOTS)
    overlap = present.view(B, 1, 1, NUM_TOWER_SLOTS) & (dist2 < min_d * min_d)
    free_overlap = ~overlap.any(dim=-1)

    cx = (c_xy[..., 0] / 16.0).floor().clamp(0, SPATIAL_W - 1).long()
    cy = (c_xy[..., 1] / 16.0).floor().clamp(0, SPATIAL_H - 1).long()
    c_cell = cy * SPATIAL_W + cx
    coarse_bool = unpack_u64_bits_1200(coarse_bits_i64, bit_masks_64)
    cell_legal = coarse_bool.gather(2, c_cell)

    live_mask = c_valid & free_overlap & cell_legal
    lm2 = live_mask.view(B, 3, 2, 64)
    packed = (lm2.to(torch.int64) * bit_masks_64.view(1, 1, 1, 64)).sum(dim=-1)
    has_any = live_mask.any(dim=-1)
    return packed, has_any


def _oracle_actions_to_resunet_coords(
    at_np: np.ndarray,
    arg1_np: np.ndarray,
    arg2_np: np.ndarray,
    mids_np: np.ndarray,
    cand_xy_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    a1_out = arg1_np.copy()
    a2_out = arg2_np.copy()
    pl = np.flatnonzero((at_np >= 3) & (at_np <= 5))
    if pl.size > 0:
        slots = at_np[pl] - 3
        mids = mids_np[pl]
        cidx = np.clip(arg1_np[pl], 0, cand_xy_np.shape[2] - 1)
        xy = cand_xy_np[mids, slots, cidx]
        cx = np.clip(np.floor(xy[:, 0] / 16.0).astype(np.int64), 0, 29)
        cy = np.clip(np.floor(xy[:, 1] / 16.0).astype(np.int64), 0, 39)
        mx = np.clip(np.floor((xy[:, 0] - cx * 16.0) / 4.0).astype(np.int64), 0, 3)
        my = np.clip(np.floor((xy[:, 1] - cy * 16.0) / 4.0).astype(np.int64), 0, 3)
        a1_out[pl] = cy * 30 + cx
        a2_out[pl] = my * 4 + mx
    return a1_out, a2_out


def _load_ckpt_with_meta(
    raw_spec: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    expected_sim_hash: str,
    allow_hash_mismatch: bool,
) -> Tuple[Any, Dict[str, Any]]:
    path, z_role = parse_ckpt_z_spec(raw_spec)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model, ckpt = load_v5_model(
        str(path),
        device,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    exp_obs = int(btdb_env.V5_OBS_DIM)
    has_ep_lk = bool(getattr(model, "has_ep_locked_feature", False))
    allowed_obs = {exp_obs, exp_obs + 1} if has_ep_lk else {exp_obs}
    if int(model.obs_dim) not in allowed_obs:
        raise RuntimeError(
            f"Checkpoint {path} has obs_dim={model.obs_dim}, expected {exp_obs}"
            + (f" or {exp_obs + 1} (has_ep_locked_feature=True)" if has_ep_lk else "")
        )
    model = model.to(device=device, dtype=amp_dtype).eval()
    if device.type == "cuda":
        model.gru.flatten_parameters()
        model.critic_gru.flatten_parameters()

    eff_z = z_role
    if not eff_z:
        ck_z = str(ckpt.get("strategy_z", "")).strip().lower()
        if ck_z == "mix":
            eff_z = "uncond"
        elif ck_z in VALID_STRATEGY_Z:
            eff_z = ck_z

    base_label = (
        f"{path.parent.name}/{path.stem}"
        if (path.stem in ("latest", "spatial_latest", "best") or path.stem.startswith("ckpt_"))
        else path.stem
    )
    meta = {
        "path": str(path),
        "label": f"{base_label}:{z_role}" if z_role else base_label,
        "strategy_z": eff_z,
        "forbid_farm": bool(ckpt.get("forbid_farm", False)),
        "disable_reserve": bool(ckpt.get("disable_reserve", False)),
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "has_ep_locked_feature": has_ep_lk,
        "obs_dim": int(model.obs_dim),
        "map_summary_dim": int(getattr(model, "map_summary_dim", 0)),
        "num_types": int(model.num_types),
        "spatial_arch": str(model.spatial_arch),
        "update": int(ckpt.get("update", -1)),
        "tag": str(ckpt.get("tag") or ckpt.get("run_name") or model.spatial_arch),
        "ckpt_sim_hash": str(ckpt.get("sim_hash", "")),
    }
    return model, meta


class ExactDeathReplayer:
    """
    Two-stage exact death replayer for V5 Semi-MDP episodes:
      1. Macro-frame replay (`frame_skip=6`, `wait1_only=True`) over the final sleeping step
         (1..12 macro frames) to isolate the exact macro frame containing death (and infer exact
         per-0.3s Rust bot actions when `bot_mode > 0`).
      2. Tick-by-tick replay (`frame_skip=1`) over the final 6 ticks to capture the exact tick `k-1`
         pre-death `MatchStateSnapshot` right before auto-reset and the exact terminal tick `k`.
    """

    def __init__(
        self,
        data_dir: str,
        map_path: str,
        frame_skip: int,
        max_ticks: int,
        bot_mode: int,
        place_mode: str,
    ) -> None:
        self.frame_skip = int(frame_skip)
        self.bot_mode = int(bot_mode)
        self.place_mode = str(place_mode)

        self.macro_env = btdb_env.VecOffsideEnv(
            data_dir, 1, self.frame_skip, max_ticks, self.bot_mode, 0.0, False, [map_path], 0, True, False, 1
        )
        self.macro_env.set_wait1_only(True)

        # Keep separate 1-env tick replayers (NEVER call set_mode() after restore_env_bytes(),
        # because VecOffsideEnv::set_mode() resets slots in-place!).
        self.tick_bot_env = (
            btdb_env.VecOffsideEnv(
                data_dir, 1, 1, max_ticks, self.bot_mode, 0.0, False, [map_path], 0, True, False, 1
            )
            if self.bot_mode > 0
            else None
        )
        if self.tick_bot_env is not None:
            self.tick_bot_env.set_wait1_only(True)
        self.tick_noop_env = btdb_env.VecOffsideEnv(
            data_dir, 1, 1, max_ticks, 0, 0.0, False, [map_path], 0, True, False, 1
        )
        self.tick_noop_env.set_wait1_only(True)

        self._obs0 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
        self._tm0 = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
        self._pm0 = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
        self._obs1 = np.empty((1, V5_OBS_DIM), dtype=np.uint16)
        self._tm1 = np.empty((1, V5_NUM_TYPES), dtype=np.bool_)
        self._pm1 = np.empty((1, V5_NUM_PTR_TYPES), dtype=np.uint32)
        self._cand0 = np.empty((1, 3, 2), dtype=np.uint64) if self.place_mode == "oracle_ptr" else None
        self._cand1 = np.empty((1, 3, 2), dtype=np.uint64) if self.place_mode == "oracle_ptr" else None
        self._cb0 = np.empty((1, 3, SPATIAL_WORDS), dtype=np.uint64) if self.place_mode == "resunet_micro" else None
        self._cb1 = np.empty((1, 3, SPATIAL_WORDS), dtype=np.uint64) if self.place_mode == "resunet_micro" else None
        self._rew = np.empty((1,), dtype=np.float32)
        self._done = np.empty((1,), dtype=np.float32)
        self._rnd = np.empty((1,), dtype=np.int32)
        self._win = np.empty((1,), dtype=np.int32)
        self._aw0 = np.ones((1,), dtype=np.uint8)
        self._dt0 = np.ones((1,), dtype=np.uint8)
        self._aw1 = np.ones((1,), dtype=np.uint8)
        self._dt1 = np.ones((1,), dtype=np.uint8)
        self._mids = np.empty((1,), dtype=np.int64)

    def _step_one(
        self,
        env: btdb_env.VecOffsideEnv,
        a0: Tuple[int, int, int],
        a1: Optional[Tuple[int, int, int]],
        is_bot_env: bool,
    ) -> Tuple[bool, int, int]:
        at0 = np.array([a0[0]], dtype=np.int64)
        a10 = np.array([a0[1]], dtype=np.int64)
        a20 = np.array([a0[2]], dtype=np.int64)
        if is_bot_env:
            env.step_v5_into_bf16(
                at0, a10, a20,
                None, None, None,
                self._obs0, self._tm0, self._pm0,
                self._rew, self._done, self._rnd, self._win, self._aw0, self._dt0,
                place_mode=self.place_mode,
                cand_bits_p0=self._cand0,
                coarse_bits_p0=self._cb0,
                map_ids=self._mids,
            )
        else:
            assert a1 is not None
            at1 = np.array([a1[0]], dtype=np.int64)
            a11 = np.array([a1[1]], dtype=np.int64)
            a21 = np.array([a1[2]], dtype=np.int64)
            env.step_v5_into_bf16(
                at0, a10, a20,
                at1, a11, a21,
                self._obs0, self._tm0, self._pm0,
                self._rew, self._done, self._rnd, self._win, self._aw0, self._dt0,
                place_mode=self.place_mode,
                cand_bits_p0=self._cand0,
                coarse_bits_p0=self._cb0,
                obs_p1=self._obs1,
                type_mask_p1=self._tm1,
                ptr_mask_p1=self._pm1,
                cand_bits_p1=self._cand1,
                coarse_bits_p1=self._cb1,
                awake_p1=self._aw1,
                dt_p1=self._dt1,
                map_ids=self._mids,
            )
        return bool(self._done[0] > 0.5), int(self._rnd[0]), int(self._win[0])

    @staticmethod
    def _to_wait1_action(act: Tuple[int, int, int], awake: bool) -> Tuple[int, int, int]:
        if not awake or act[0] in (0, 1, 2):
            return (0, 0, 0)
        return act

    def replay_final_step(
        self,
        snap_before: bytes,
        a0: Tuple[int, int, int],
        aw0: bool,
        a1: Optional[Tuple[int, int, int]],
        aw1: bool,
        expected_win: int,
        expected_round: int,
    ) -> Tuple[Dict[str, Any], int, float, int, List[Tuple[float, int, str]]]:
        """
        Replays the final step from `snap_before` down to exact tick `k-1`.
        Returns `(pre_death_state_dict, terminal_tick, terminal_time_s, terminal_round, extra_bot_events)`.
        """
        extra_bot_events: List[Tuple[float, int, str]] = []
        self.macro_env.restore_env_bytes(0, snap_before)

        act0_m0 = self._to_wait1_action(a0, aw0)
        act1_m0 = self._to_wait1_action(a1, aw1) if a1 is not None else None
        noop = (0, 0, 0)

        macro_snap = snap_before
        prev_macro_st = parse_snapshot_json(snap_before)
        hit_macro_m = 0
        macro_done = False

        # Step up to 16 macro frames (covers Wait12 = 12 macro frames + margin)
        for m in range(16):
            macro_snap = bytes(self.macro_env.snapshot_env_bytes(0))
            prev_macro_st = parse_snapshot_json(macro_snap)
            done_m, _rnd_m, _win_m = self._step_one(
                self.macro_env,
                act0_m0 if m == 0 else noop,
                (act1_m0 if m == 0 else noop) if self.bot_mode == 0 else None,
                is_bot_env=(self.bot_mode > 0),
            )
            hit_macro_m = m
            if done_m:
                macro_done = True
                break
            if self.bot_mode > 0:
                cur_st = parse_snapshot_json(bytes(self.macro_env.snapshot_env_bytes(0)))
                t_now = float(cur_st["time_s"])
                tk_now = int(cur_st["tick"])
                for b_act in _diff_bot_actions_between_snaps(prev_macro_st, cur_st, player_idx=1):
                    extra_bot_events.append((t_now, tk_now, b_act))

        # Now replay the fatal macro frame tick-by-tick (`frame_skip=1`)
        last_pre_snap = macro_snap
        st_pre = parse_snapshot_json(last_pre_snap)
        term_tick = int(st_pre["tick"]) + 1
        term_time_s = round(float(st_pre["time_s"]) + 0.05, 3)
        term_round = expected_round

        if macro_done:
            if self.bot_mode > 0:
                assert self.tick_bot_env is not None
                # Subtick 0: bot decides once (matches step_v5_one_macro_frame_rl)
                self.tick_bot_env.restore_env_bytes(0, macro_snap)
                last_pre_snap = macro_snap
                st_pre = parse_snapshot_json(last_pre_snap)
                done_s, rnd_s, _win_s = self._step_one(
                    self.tick_bot_env,
                    act0_m0 if hit_macro_m == 0 else noop,
                    None,
                    is_bot_env=True,
                )
                if done_s:
                    term_tick = int(st_pre["tick"]) + 1
                    term_time_s = round(float(st_pre["time_s"]) + 0.05, 3)
                    term_round = int(rnd_s)
                else:
                    post_sub0_snap = bytes(self.tick_bot_env.snapshot_env_bytes(0))
                    cur_sub_st = parse_snapshot_json(post_sub0_snap)
                    for b_act in _diff_bot_actions_between_snaps(st_pre, cur_sub_st, player_idx=1):
                        extra_bot_events.append((float(cur_sub_st["time_s"]), int(cur_sub_st["tick"]), b_act))
                    # Subticks 1..frame_skip-1: pure physics with no further bot decisions
                    self.tick_noop_env.restore_env_bytes(0, post_sub0_snap)
                    for _sub in range(1, self.frame_skip):
                        last_pre_snap = bytes(self.tick_noop_env.snapshot_env_bytes(0))
                        st_pre = parse_snapshot_json(last_pre_snap)
                        done_s, rnd_s, _win_s = self._step_one(self.tick_noop_env, noop, noop, is_bot_env=False)
                        if done_s:
                            term_tick = int(st_pre["tick"]) + 1
                            term_time_s = round(float(st_pre["time_s"]) + 0.05, 3)
                            term_round = int(rnd_s)
                            break
            else:
                self.tick_noop_env.restore_env_bytes(0, macro_snap)
                for sub in range(self.frame_skip):
                    last_pre_snap = bytes(self.tick_noop_env.snapshot_env_bytes(0))
                    st_pre = parse_snapshot_json(last_pre_snap)
                    done_s, rnd_s, _win_s = self._step_one(
                        self.tick_noop_env,
                        act0_m0 if (hit_macro_m == 0 and sub == 0) else noop,
                        act1_m0 if (hit_macro_m == 0 and sub == 0) else noop,
                        is_bot_env=False,
                    )
                    if done_s:
                        term_tick = int(st_pre["tick"]) + 1
                        term_time_s = round(float(st_pre["time_s"]) + 0.05, 3)
                        term_round = int(rnd_s)
                        break

        return st_pre, term_tick, term_time_s, term_round, extra_bot_events

    def extract_bot_window_events(
        self,
        window_snaps: Sequence[Tuple[bytes, Tuple[int, int, int], int]],
        death_time_s: float,
        window_s: float,
    ) -> List[Tuple[float, int, str]]:
        """
        Replays the buffered steps covering `[death_time_s - window_s, death_time_s]` one macro frame
        at a time so Rust bot actions during `Wait4`/`Wait12` sleeps are captured with 100% fidelity.
        """
        if self.bot_mode <= 0 or not window_snaps:
            return []
        t_cut = death_time_s - window_s - 0.5
        events: List[Tuple[float, int, str]] = []
        noop = (0, 0, 0)
        for snap_b, p0_act, dt_frames in window_snaps:
            st0 = parse_snapshot_json(snap_b)
            t0 = float(st0["time_s"])
            if t0 + float(dt_frames) * (self.frame_skip * 0.05) < t_cut:
                continue
            self.macro_env.restore_env_bytes(0, snap_b)
            act0_m0 = self._to_wait1_action(p0_act, True)
            prev_st = st0
            for m in range(max(1, int(dt_frames))):
                done_m, _r, _w = self._step_one(self.macro_env, act0_m0 if m == 0 else noop, None, is_bot_env=True)
                if done_m:
                    break
                cur_st = parse_snapshot_json(bytes(self.macro_env.snapshot_env_bytes(0)))
                t_now = float(cur_st["time_s"])
                tk_now = int(cur_st["tick"])
                for b_act in _diff_bot_actions_between_snaps(prev_st, cur_st, player_idx=1):
                    events.append((t_now, tk_now, b_act))
                prev_st = cur_st
        return events


def _build_game_record(
    game_idx: int,
    seed: int,
    seat_a: int,
    name_a: str,
    name_b: str,
    winner_p0_code: int,
    pre_death_st: Dict[str, Any],
    term_tick: int,
    term_time_s: float,
    term_round: int,
    p0_events: Sequence[Tuple[float, int, str]],
    p1_events: Sequence[Tuple[float, int, str]],
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
    window_s: float,
) -> Dict[str, Any]:
    """Builds a unified per-game forensic record from exact pre-death state and action logs."""
    p0_name = name_a if seat_a == 0 else name_b
    p1_name = name_b if seat_a == 0 else name_a

    if winner_p0_code > 0:
        winner_seat = 0
        loser_seat = 1
        winner_name = p0_name
        loser_name = p1_name
        outcome_a = "W" if seat_a == 0 else "L"
    elif winner_p0_code < 0:
        winner_seat = 1
        loser_seat = 0
        winner_name = p1_name
        loser_name = p0_name
        outcome_a = "L" if seat_a == 0 else "W"
    else:
        winner_seat = -1
        loser_seat = -1
        winner_name = "DRAW"
        loser_name = "DRAW"
        outcome_a = "D"

    p0_def = extract_defense_state(pre_death_st["players"][0])
    p1_def = extract_defense_state(pre_death_st["players"][1])
    p0_thr = extract_killing_exit_threat(pre_death_st["players"][0], ai_lens, sent_lens)
    p1_thr = extract_killing_exit_threat(pre_death_st["players"][1], ai_lens, sent_lens)

    if winner_seat == 0:
        killing_threat = p1_thr
        loser_defense = p1_def
        winner_defense = p0_def
        winner_last_15s = summarize_last_window_actions(p0_events, term_time_s, window_s)
    elif winner_seat == 1:
        killing_threat = p0_thr
        loser_defense = p0_def
        winner_defense = p1_def
        winner_last_15s = summarize_last_window_actions(p1_events, term_time_s, window_s)
    else:
        # Draw: include both seats' exit threats and defenses cleanly
        killing_threat = {
            "primary": p0_thr["primary"],
            "p0_exit_threat": p0_thr,
            "p1_exit_threat": p1_thr,
        }
        loser_defense = p0_def
        winner_defense = p1_def
        winner_last_15s = summarize_last_window_actions(
            list(p0_events) + list(p1_events), term_time_s, window_s
        )

    return {
        "game_idx": int(game_idx),
        "seed": int(seed),
        "seat_a": int(seat_a),
        "p0": p0_name,
        "p1": p1_name,
        "outcome_a": outcome_a,
        "winner": winner_name,
        "loser": loser_name,
        "winner_seat": int(winner_seat),
        "death_round": int(term_round),
        "terminal_tick": int(term_tick),
        "terminal_time_s": round(float(term_time_s), 3),
        "killing_exit_threat": killing_threat,
        "winner_last_15s": winner_last_15s,
        "loser_defense": loser_defense,
        "winner_defense": winner_defense,
    }


@torch.no_grad()
def run_v5_vs_bot_forensics(
    model_a: Any,
    meta_a: Dict[str, Any],
    bot_mode: int,
    bot_name: str,
    data_dir: str,
    map_path: str,
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    window_s: float,
) -> List[Dict[str, Any]]:
    place_mode = model_a.spatial_arch
    eff_batch = max(1, min(int(batch_size), int(n_games)))
    z_gpu = (
        make_strategy_z_tensor(meta_a["strategy_z"], eff_batch, int(getattr(model_a, "z_dim", 0)), device, amp_dtype)
        if meta_a["strategy_z"]
        else None
    )
    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, bot_mode, 0.0, False, [map_path], 0, True, False, env_seed
    )
    if meta_a["disable_reserve"]:
        env.set_disable_reserve(True)
    if meta_a["wait1_only"]:
        env.set_wait1_only(True)

    replayer = ExactDeathReplayer(data_dir, map_path, frame_skip, max_ticks, bot_mode, place_mode)
    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    if place_mode == "oracle_ptr":
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
        oracle_keys = model_a.encode_oracle_static_keys(cand_feats_g)
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
        static_grid = None
    else:
        oracle_keys = cand_xy_g = map_summaries_g = None
        sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        static_grid = model_a.build_static_map_grid(sp_tab)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    games_out: List[Dict[str, Any]] = []
    remaining = int(n_games)
    batch_idx = 0

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        h = model_a.init_hidden(eff_batch, device, dtype=amp_dtype)
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True

        p0_events: List[List[Tuple[float, int, str]]] = [[] for _ in range(eff_batch)]
        # Keep rolling buffer of (snap_bytes, p0_act, dt_frames) for last ~20s so bot actions are exact
        step_rings: List[collections.deque] = [collections.deque(maxlen=70) for _ in range(eff_batch)]
        prev_snaps: List[Optional[bytes]] = [None] * eff_batch
        prev_times = np.zeros(eff_batch, dtype=np.float64)
        prev_ticks = np.zeros(eff_batch, dtype=np.int64)

        for _ in range(max_steps):
            if finished.all():
                break

            # Capture pre-step snapshot & time for active envs
            for i in range(take):
                if finished[i]:
                    continue
                s = env.get_env_summary(i)
                prev_times[i] = float(s["time_s"])
                prev_ticks[i] = int(s["tick"])
                prev_snaps[i] = bytes(env.snapshot_env_bytes(i))

            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs_act_g = apply_sim2real_obs_mask(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            if meta_a["forbid_farm"]:
                tm_g[:, 4] = False
                tm_g[:, 21] = False
            if meta_a["disable_reserve"]:
                tm_g[:, 18:24] = False
            if meta_a["wait1_only"]:
                tm_g[:, 1:3] = False
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_src = cand_np if place_mode == "oracle_ptr" else cb_np
            pb_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            out = act_v5_batch(
                model=model_a,
                env=env,
                player_idx=0,
                env_indices_np=None,
                obs_actor_gpu=obs_act_g,
                obs_priv_gpu=None,
                tmask_gpu=tm_g,
                pmask_gpu=pm_g,
                place_bits_gpu=pb_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw_g,
                h=h,
                hc=None,
                bit_masks_64=bit_masks_64,
                bit_masks_24=bit_masks_24,
                bit_masks_16=bit_masks_16,
                oracle_static_keys=oracle_keys,
                oracle_cand_xy=cand_xy_g,
                static_map_grid=static_grid,
                z_gpu=z_gpu,
                greedy=greedy,
                compute_logp=False,
                amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h = out["h"]
            at_np = out["at_np"]
            a1_np = out["arg1_np"]
            a2_np = out["arg2_np"]

            for i in range(take):
                if finished[i]:
                    continue
                if aw_bool[i] and int(at_np[i]) >= 3:
                    p0_events[i].append((float(prev_times[i]), int(prev_ticks[i]), str(V5_ACTION_NAMES[int(at_np[i])])))

            env.step_v5_into_bf16(
                at_np, a1_np, a2_np,
                None, None, None,
                obs_np, tm_np, pm_np,
                rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            for i in range(take):
                if finished[i]:
                    continue
                act_tup = (int(at_np[i]), int(a1_np[i]), int(a2_np[i]))
                if done_mask[i]:
                    assert prev_snaps[i] is not None
                    st_pre, term_tk, term_t, term_r, extra_bot = replayer.replay_final_step(
                        prev_snaps[i], act_tup, bool(aw_bool[i]), None, False, int(win_np[i]), int(rnd_np[i])
                    )
                    # Extract exact Rust bot last-15s actions (replay rolling snaps if bot won or draw)
                    if int(win_np[i]) <= 0:
                        bot_events = replayer.extract_bot_window_events(step_rings[i], term_t, window_s) + extra_bot
                    else:
                        bot_events = []
                    g_rec = _build_game_record(
                        game_idx=len(games_out),
                        seed=int(seed) + batch_idx * eff_batch + i,
                        seat_a=0,
                        name_a=meta_a["label"],
                        name_b=bot_name,
                        winner_p0_code=int(win_np[i]),
                        pre_death_st=st_pre,
                        term_tick=term_tk,
                        term_time_s=term_t,
                        term_round=term_r,
                        p0_events=p0_events[i],
                        p1_events=bot_events,
                        ai_lens=ai_lens,
                        sent_lens=sent_lens,
                        window_s=window_s,
                    )
                    games_out.append(g_rec)
                    finished[i] = True
                else:
                    if prev_snaps[i] is not None:
                        step_rings[i].append((prev_snaps[i], act_tup, int(dt_np[i])))

            if done_mask.any():
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        remaining -= take
        batch_idx += 1

    return games_out


@torch.no_grad()
def run_v5_h2h_half_forensics(
    model_p0: Any,
    meta_p0: Dict[str, Any],
    model_p1: Any,
    meta_p1: Dict[str, Any],
    seat_a: int,
    name_a: str,
    name_b: str,
    data_dir: str,
    map_path: str,
    ai_lens: Sequence[float],
    sent_lens: Sequence[float],
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    window_s: float,
    game_idx_offset: int,
) -> List[Dict[str, Any]]:
    if n_games <= 0:
        return []

    arch0 = model_p0.spatial_arch
    arch1 = model_p1.spatial_arch
    mixed_arch = arch0 != arch1
    env_place_mode = "resunet_micro" if mixed_arch else arch0

    eff_batch = max(1, min(int(batch_size), int(n_games)))
    z0_gpu = (
        make_strategy_z_tensor(meta_p0["strategy_z"], eff_batch, int(getattr(model_p0, "z_dim", 0)), device, amp_dtype)
        if meta_p0["strategy_z"]
        else None
    )
    z1_gpu = (
        make_strategy_z_tensor(meta_p1["strategy_z"], eff_batch, int(getattr(model_p1, "z_dim", 0)), device, amp_dtype)
        if meta_p1["strategy_z"]
        else None
    )
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [map_path], 0, True, False, int(seed) & 0xFFFFFFFFFFFFFFFF
    )
    if meta_p0["disable_reserve"] and meta_p1["disable_reserve"]:
        env.set_disable_reserve(True)
    if meta_p0["wait1_only"] and meta_p1["wait1_only"]:
        env.set_wait1_only(True)

    replayer = ExactDeathReplayer(data_dir, map_path, frame_skip, max_ticks, 0, env_place_mode)
    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)

    need_oracle = (arch0 == "oracle_ptr") or (arch1 == "oracle_ptr")
    need_resunet = (arch0 == "resunet_micro") or (arch1 == "resunet_micro")

    cand_feats_g = cand_xy_g = cand_xy_np = map_summaries_g = None
    if need_oracle:
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cand_xy_np = cxy_np
        cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
        cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
        map_summaries_g = build_cand_map_summary(cand_feats_g).to(device=device, dtype=amp_dtype)
    sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype) if need_resunet else None

    ok0 = model_p0.encode_oracle_static_keys(cand_feats_g) if arch0 == "oracle_ptr" else None
    ok1 = model_p1.encode_oracle_static_keys(cand_feats_g) if arch1 == "oracle_ptr" else None
    sg0 = model_p0.build_static_map_grid(sp_tab) if arch0 == "resunet_micro" else None
    sg1 = model_p1.build_static_map_grid(sp_tab) if arch1 == "resunet_micro" else None

    obs0_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    obs1_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm1_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm1_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if env_place_mode == "oracle_ptr" else None
    cand1_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if env_place_mode == "oracle_ptr" else None
    cb0_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if env_place_mode == "resunet_micro" else None
    cb1_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if env_place_mode == "resunet_micro" else None

    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_np = np.ones((eff_batch,), dtype=np.uint8)
    dt0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_np = np.ones((eff_batch,), dtype=np.uint8)
    dt1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.empty((eff_batch,), dtype=np.int64)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    games_out: List[Dict[str, Any]] = []
    remaining = int(n_games)
    batch_idx = 0

    while remaining > 0:
        take = min(eff_batch, remaining)
        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np,
            place_mode=env_place_mode,
            cand_bits_p0=cand0_np,
            coarse_bits_p0=cb0_np,
            obs_p1=obs1_np,
            type_mask_p1=tm1_np,
            ptr_mask_p1=pm1_np,
            cand_bits_p1=cand1_np,
            coarse_bits_p1=cb1_np,
            map_ids=mids_np,
        )
        aw0_np.fill(1)
        aw1_np.fill(1)
        h0 = model_p0.init_hidden(eff_batch, device, dtype=amp_dtype)
        h1 = model_p1.init_hidden(eff_batch, device, dtype=amp_dtype)
        finished = np.zeros(eff_batch, dtype=bool)
        if take < eff_batch:
            finished[take:] = True

        p0_events: List[List[Tuple[float, int, str]]] = [[] for _ in range(eff_batch)]
        p1_events: List[List[Tuple[float, int, str]]] = [[] for _ in range(eff_batch)]
        prev_snaps: List[Optional[bytes]] = [None] * eff_batch
        prev_times = np.zeros(eff_batch, dtype=np.float64)
        prev_ticks = np.zeros(eff_batch, dtype=np.int64)

        for _ in range(max_steps):
            if finished.all():
                break

            for i in range(take):
                if finished[i]:
                    continue
                s = env.get_env_summary(i)
                prev_times[i] = float(s["time_s"])
                prev_ticks[i] = int(s["tick"])
                prev_snaps[i] = bytes(env.snapshot_env_bytes(i))

            o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o0_act = apply_sim2real_obs_mask(o0_priv, sim2real_mask)
            o1_act = apply_sim2real_obs_mask(o1_priv, sim2real_mask)

            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
            if meta_p0["forbid_farm"]:
                tm0_g[:, 4] = False
                tm0_g[:, 21] = False
            if meta_p1["forbid_farm"]:
                tm1_g[:, 4] = False
                tm1_g[:, 21] = False
            if meta_p0["disable_reserve"]:
                tm0_g[:, 18:24] = False
            if meta_p1["disable_reserve"]:
                tm1_g[:, 18:24] = False
            if meta_p0["wait1_only"]:
                tm0_g[:, 1:3] = False
            if meta_p1["wait1_only"]:
                tm1_g[:, 1:3] = False

            pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw0_bool = aw0_np > 0
            aw1_bool = aw1_np > 0
            aw0_g = torch.from_numpy(aw0_bool).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1_bool).to(device, non_blocking=True)

            if env_place_mode == "oracle_ptr":
                pb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
                pb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
            else:
                cb0_g = torch.from_numpy(cb0_np.view(np.int64)).to(device, non_blocking=True)
                cb1_g = torch.from_numpy(cb1_np.view(np.int64)).to(device, non_blocking=True)
                if arch0 == "oracle_ptr":
                    pb0_g, has0 = _compute_live_oracle_bits_from_obs(o0_priv, mi_g, cand_feats_g, cand_xy_g, cb0_g, bit_masks_64)
                    tm0_g[:, 3:6] = tm0_g[:, 3:6] & has0
                else:
                    pb0_g = cb0_g
                if arch1 == "oracle_ptr":
                    pb1_g, has1 = _compute_live_oracle_bits_from_obs(o1_priv, mi_g, cand_feats_g, cand_xy_g, cb1_g, bit_masks_64)
                    tm1_g[:, 3:6] = tm1_g[:, 3:6] & has1
                else:
                    pb1_g = cb1_g

            out0 = act_v5_batch(
                model=model_p0, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=o0_act, obs_priv_gpu=None,
                tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw0_g, h=h0, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=ok0, oracle_cand_xy=cand_xy_g, static_map_grid=sg0,
                z_gpu=z0_gpu, greedy=greedy, compute_logp=False, amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            out1 = act_v5_batch(
                model=model_p1, env=env, player_idx=1, env_indices_np=None,
                obs_actor_gpu=o1_act, obs_priv_gpu=None,
                tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw1_g, h=h1, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=ok1, oracle_cand_xy=cand_xy_g, static_map_grid=sg1,
                z_gpu=z1_gpu, greedy=greedy, compute_logp=False, amp_dtype=amp_dtype,
                map_summaries=map_summaries_g,
            )
            h0 = out0["h"]
            h1 = out1["h"]

            at0, a10, a20 = out0["at_np"], out0["arg1_np"], out0["arg2_np"]
            at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]
            if mixed_arch:
                if arch0 == "oracle_ptr":
                    a10, a20 = _oracle_actions_to_resunet_coords(at0, a10, a20, mids_np, cand_xy_np)
                if arch1 == "oracle_ptr":
                    a11, a21 = _oracle_actions_to_resunet_coords(at1, a11, a21, mids_np, cand_xy_np)

            for i in range(take):
                if finished[i]:
                    continue
                if aw0_bool[i] and int(at0[i]) >= 3:
                    p0_events[i].append((float(prev_times[i]), int(prev_ticks[i]), str(V5_ACTION_NAMES[int(at0[i])])))
                if aw1_bool[i] and int(at1[i]) >= 3:
                    p1_events[i].append((float(prev_times[i]), int(prev_ticks[i]), str(V5_ACTION_NAMES[int(at1[i])])))

            env.step_v5_into_bf16(
                at0, a10, a20,
                at1, a11, a21,
                obs0_np, tm0_np, pm0_np,
                rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                place_mode=env_place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                awake_p1=aw1_np,
                dt_p1=dt1_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            if done_mask.any():
                for i in np.flatnonzero(done_mask & (~finished)):
                    assert prev_snaps[i] is not None
                    st_pre, term_tk, term_t, term_r, _ = replayer.replay_final_step(
                        prev_snaps[i],
                        (int(at0[i]), int(a10[i]), int(a20[i])),
                        bool(aw0_bool[i]),
                        (int(at1[i]), int(a11[i]), int(a21[i])),
                        bool(aw1_bool[i]),
                        int(win_np[i]),
                        int(rnd_np[i]),
                    )
                    g_rec = _build_game_record(
                        game_idx=game_idx_offset + len(games_out),
                        seed=int(seed) + batch_idx * eff_batch + i,
                        seat_a=seat_a,
                        name_a=name_a,
                        name_b=name_b,
                        winner_p0_code=int(win_np[i]),
                        pre_death_st=st_pre,
                        term_tick=term_tk,
                        term_time_s=term_t,
                        term_round=term_r,
                        p0_events=p0_events[i],
                        p1_events=p1_events[i],
                        ai_lens=ai_lens,
                        sent_lens=sent_lens,
                        window_s=window_s,
                    )
                    games_out.append(g_rec)
                    finished[i] = True
                d_gpu = torch.from_numpy(done_mask).to(device)
                h0[:, d_gpu, :] = 0.0
                h1[:, d_gpu, :] = 0.0

        remaining -= take
        batch_idx += 1

    return games_out


def aggregate_forensics(
    games: Sequence[Dict[str, Any]],
    name_a: str,
    name_b: str,
) -> Dict[str, Any]:
    n = len(games)
    wins_a = sum(1 for g in games if g["outcome_a"] == "W")
    draws = sum(1 for g in games if g["outcome_a"] == "D")
    losses_a = sum(1 for g in games if g["outcome_a"] == "L")
    score_a, ci_lo, ci_hi = wilson_ci(wins_a + 0.5 * draws, n)

    if wins_a > losses_a:
        overall_winner = name_a
    elif losses_a > wins_a:
        overall_winner = name_b
    else:
        overall_winner = "TIED"

    # Seat breakdown for mirrored H2H
    p0_games = [g for g in games if g["seat_a"] == 0]
    p1_games = [g for g in games if g["seat_a"] == 1]

    def _seat_stat(gl: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not gl:
            return {"n": 0, "wdl": "0-0-0", "score_pct": 0.0}
        w = sum(1 for g in gl if g["outcome_a"] == "W")
        d = sum(1 for g in gl if g["outcome_a"] == "D")
        l = sum(1 for g in gl if g["outcome_a"] == "L")
        return {
            "n": len(gl),
            "wdl": f"{w}-{d}-{l}",
            "score_pct": round(100.0 * (w + 0.5 * d) / len(gl), 2),
        }

    def _round_hist(gl: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        c = collections.Counter(int(g["death_round"]) for g in gl)
        return {str(k): int(v) for k, v in sorted(c.items())}

    def _summarize_subset(gl: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(gl)
        if m == 0:
            return {"n": 0}
        rounds = [int(g["death_round"]) for g in gl]
        times = [float(g["terminal_time_s"]) for g in gl]
        ticks = [int(g["terminal_tick"]) for g in gl]

        threat_src = collections.Counter()
        threat_sig = collections.Counter()
        threat_camo = 0
        threat_lead = 0
        threat_regrow = 0
        moab_hps: List[int] = []

        send_totals: Dict[str, int] = collections.Counter()
        send_games: Dict[str, int] = collections.Counter()
        act_totals: Dict[str, int] = collections.Counter()
        act_games: Dict[str, int] = collections.Counter()

        def_sums: Dict[str, float] = collections.Counter()
        zero_lead_pop_cnt = 0
        zero_camo_cnt = 0
        tb_active_cnt = 0
        tb_unspent_cnt = 0

        for g in gl:
            pr = g["killing_exit_threat"]["primary"]
            src = str(pr.get("source", "None"))
            lay = str(pr.get("layer", "None"))
            tags = []
            if pr.get("camo"):
                tags.append("Camo")
                threat_camo += 1
            if pr.get("regrow"):
                tags.append("Regrow")
                threat_regrow += 1
            if pr.get("lead"):
                threat_lead += 1
            if pr.get("boosted"):
                tags.append("Boosted")
            if pr.get("moab_hp") is not None:
                moab_hps.append(int(pr["moab_hp"]))
            sig = f"{src}:{' '.join(tags + [lay])}"
            threat_src[src] += 1
            threat_sig[sig] += 1

            w15 = g["winner_last_15s"]
            for k, v in w15["canonical_sends"].items():
                send_totals[k] += int(v)
                if int(v) > 0:
                    send_games[k] += 1
            for k, v in w15["canonical_actions"].items():
                act_totals[k] += int(v)
                if int(v) > 0:
                    act_games[k] += 1

            ld = g["loser_defense"]
            for fld in ("Jugg", "Spult", "Trip", "SMFC", "Ace", "ODS", "GZ", "cash", "eco", "TB_left", "TB_cd_remaining", "spikes_left"):
                def_sums[fld] += float(ld.get(fld, 0.0))
            fm = ld["Farms"]
            def_sums["Farms_total"] += float(fm["total"])
            def_sums["Farms_0-0"] += float(fm["0-0"])
            def_sums["Farms_1-0"] += float(fm["1-0"])
            def_sums["Farms_2-0+"] += float(fm["2-0+"])
            def_sums["Farms_3-0+"] += float(fm["3-0+"])
            if ld.get("ZERO_LEAD_POP"):
                zero_lead_pop_cnt += 1
            if ld.get("ZERO_CAMO_DETECT"):
                zero_camo_cnt += 1
            if ld.get("TB_active"):
                tb_active_cnt += 1
            if int(ld.get("TB_left", 0)) > 0:
                tb_unspent_cnt += 1

        return {
            "n": m,
            "avg_death_round": round(float(np.mean(rounds)), 2),
            "median_death_round": round(float(np.median(rounds)), 1),
            "death_round_hist": _round_hist(gl),
            "avg_terminal_time_s": round(float(np.mean(times)), 2),
            "min_med_max_tick": [int(min(ticks)), int(round(float(np.median(ticks)))), int(max(ticks))],
            "killing_threat_sources": dict(threat_src.most_common()),
            "killing_threat_signatures": dict(threat_sig.most_common(12)),
            "killing_threat_flags": {
                "camo_pct": round(100.0 * threat_camo / m, 1),
                "lead_pct": round(100.0 * threat_lead / m, 1),
                "regrow_pct": round(100.0 * threat_regrow / m, 1),
                "moab_kills": len(moab_hps),
                "avg_moab_hp": round(float(np.mean(moab_hps)), 1) if moab_hps else None,
            },
            "winner_last_15s_avg": {
                "sends": {k: round(send_totals[k] / m, 2) for k in send_totals},
                "sends_present_pct": {k: round(100.0 * send_games[k] / m, 1) for k in send_totals},
                "actions": {k: round(act_totals[k] / m, 2) for k in act_totals},
                "actions_present_pct": {k: round(100.0 * act_games[k] / m, 1) for k in act_totals},
            },
            "loser_defense_avg": {
                "Jugg": round(def_sums["Jugg"] / m, 2),
                "Spult": round(def_sums["Spult"] / m, 2),
                "Trip": round(def_sums["Trip"] / m, 2),
                "SMFC": round(def_sums["SMFC"] / m, 2),
                "Ace": round(def_sums["Ace"] / m, 2),
                "ODS": round(def_sums["ODS"] / m, 2),
                "GZ": round(def_sums["GZ"] / m, 2),
                "Farms_total": round(def_sums["Farms_total"] / m, 2),
                "Farms_0-0": round(def_sums["Farms_0-0"] / m, 2),
                "Farms_1-0": round(def_sums["Farms_1-0"] / m, 2),
                "Farms_2-0+": round(def_sums["Farms_2-0+"] / m, 2),
                "Farms_3-0+": round(def_sums["Farms_3-0+"] / m, 2),
                "cash": round(def_sums["cash"] / m, 1),
                "eco": round(def_sums["eco"] / m, 1),
                "TB_left": round(def_sums["TB_left"] / m, 2),
                "TB_active_pct": round(100.0 * tb_active_cnt / m, 1),
                "TB_unspent_pct": round(100.0 * tb_unspent_cnt / m, 1),
                "TB_cd_remaining": round(def_sums["TB_cd_remaining"] / m, 2),
                "spikes_left": round(def_sums["spikes_left"] / m, 2),
                "ZERO_LEAD_POP_cnt": int(zero_lead_pop_cnt),
                "ZERO_LEAD_POP_pct": round(100.0 * zero_lead_pop_cnt / m, 1),
                "ZERO_CAMO_DETECT_pct": round(100.0 * zero_camo_cnt / m, 1),
            },
        }

    a_wins_list = [g for g in games if g["outcome_a"] == "W"]
    b_wins_list = [g for g in games if g["outcome_a"] == "L"]
    draws_list = [g for g in games if g["outcome_a"] == "D"]

    return {
        "name_a": name_a,
        "name_b": name_b,
        "winner": overall_winner,
        "n_games": n,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "wdl_a": f"{wins_a}-{draws}-{losses_a}",
        "score_a": round(score_a, 4),
        "score_a_pct": round(100.0 * score_a, 2),
        "ci95_lo_pct": round(100.0 * ci_lo, 2),
        "ci95_hi_pct": round(100.0 * ci_hi, 2),
        "seat_splits": {
            "a_as_p0": _seat_stat(p0_games),
            "a_as_p1": _seat_stat(p1_games),
        },
        "all_games": _summarize_subset(games),
        "on_a_wins": _summarize_subset(a_wins_list),
        "on_b_wins": _summarize_subset(b_wins_list),
        "on_draws": _summarize_subset(draws_list),
    }


def render_markdown_summary(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    name_a = agg["name_a"]
    name_b = agg["name_b"]

    lines: List[str] = [
        f"# Matchup Forensics: `{name_a}` vs `{name_b}`",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Elapsed:** `{report['elapsed_s']:.2f}s` | **Device:** `{cfg['device']}`",
        f"- **Map:** `{cfg['map_path']}` | **Sim Hash:** `{report['sim_hash'][:16]}...` | **Mirrored:** `{cfg['mirrored']}` | **Greedy:** `{cfg['greedy']}` | **Sim2Real:** `{cfg['sim2real']}`",
        f"- **A:** `{report['side_a']['path']}` (`{report['side_a']['spatial_arch']}`, `obs={report['side_a']['obs_dim']}`, `ep_locked={report['side_a']['has_ep_locked_feature']}`, `upd={report['side_a']['update']}`)",
    ]
    if report["side_b"]["kind"] == "v5_ckpt":
        sb = report["side_b"]
        lines.append(
            f"- **B:** `{sb['path']}` (`{sb['spatial_arch']}`, `obs={sb['obs_dim']}`, `ep_locked={sb['has_ep_locked_feature']}`, `upd={sb['update']}`)"
        )
    else:
        lines.append(f"- **B:** Rust Bot `{report['side_b']['label']}` (`mode={report['side_b']['bot_mode']}`)")

    lines.extend([
        "",
        "## Headline Result",
        "",
        f"- **Winner:** **{agg['winner']}**",
        f"- **`{name_a}` W-D-L:** `{agg['wdl_a']}` (`N={agg['n_games']}`) | **`(W+0.5D)/N`:** **`{agg['score_a_pct']:.1f}%`** [95% Wilson CI: `{agg['ci95_lo_pct']:.1f}%`–`{agg['ci95_hi_pct']:.1f}%`]",
    ])
    if agg["seat_splits"]["a_as_p1"]["n"] > 0:
        s0 = agg["seat_splits"]["a_as_p0"]
        s1 = agg["seat_splits"]["a_as_p1"]
        lines.append(
            f"- **Seat Split:** A=P0 `{s0['wdl']}` (`{s0['score_pct']:.1f}%`) | A=P1 `{s1['wdl']}` (`{s1['score_pct']:.1f}%`)"
        )
    all_s = agg["all_games"]
    if all_s.get("n", 0) > 0:
        lines.append(
            f"- **Death Round:** avg `R{all_s['avg_death_round']:.2f}` (med `R{all_s['median_death_round']:.1f}`) | **Histogram:** `{all_s['death_round_hist']}` | **Tick (min/med/max):** `{all_s['min_med_max_tick']}` (avg `{all_s['avg_terminal_time_s']:.1f}s`)"
        )

    def _add_subset_section(title: str, sub: Dict[str, Any]) -> None:
        if sub.get("n", 0) == 0:
            return
        lines.extend(["", f"## {title} (`n={sub['n']}`)", ""])
        lines.append(
            f"- **Death Rounds:** avg `R{sub['avg_death_round']:.2f}` (med `R{sub['median_death_round']:.1f}`) `{sub['death_round_hist']}` | avg time `{sub['avg_terminal_time_s']:.1f}s`"
        )
        tf = sub["killing_threat_flags"]
        moab_str = f", MOAB-class kills={tf['moab_kills']} (avg hp={tf['avg_moab_hp']})" if tf["moab_kills"] > 0 else ""
        lines.append(
            f"- **Killing Exit Threat:** Sources `{sub['killing_threat_sources']}` | Flags: Camo `{tf['camo_pct']}%`, Lead `{tf['lead_pct']}%`, Regrow `{tf['regrow_pct']}%`{moab_str}"
        )
        lines.append(f"- **Top Killing Signatures:** `{sub['killing_threat_signatures']}`")
        w15 = sub["winner_last_15s_avg"]
        nz_sends = {k: f"{v}/g ({w15['sends_present_pct'][k]}%)" for k, v in w15["sends"].items() if v > 0}
        nz_acts = {k: f"{v}/g ({w15['actions_present_pct'][k]}%)" for k, v in w15["actions"].items() if v > 0}
        lines.append(f"- **Winner Last-15s Sends:** `{nz_sends}`")
        lines.append(f"- **Winner Last-15s Actions:** `{nz_acts}`")
        ld = sub["loser_defense_avg"]
        lines.append(
            f"- **Loser Defense at Death (avg):** `Jugg={ld['Jugg']}` (Spult `{ld['Spult']}`), `Trip={ld['Trip']}`, `SMFC={ld['SMFC']}`, "
            f"`Ace={ld['Ace']}` (`ODS={ld['ODS']}`, `GZ={ld['GZ']}`), "
            f"`Farms={ld['Farms_total']}` (`0-0={ld['Farms_0-0']}`, `1-0={ld['Farms_1-0']}`, `2-0+={ld['Farms_2-0+']}`, `3-0+={ld['Farms_3-0+']}`)"
        )
        lines.append(
            f"- **Loser Resources & Flags at Death:** `cash=${ld['cash']:.0f}`, `eco={ld['eco']:.0f}`, "
            f"`TB_left={ld['TB_left']}` (unspent `{ld['TB_unspent_pct']}%`, active `{ld['TB_active_pct']}%`, cd `{ld['TB_cd_remaining']:.1f}s`), "
            f"`spikes={ld['spikes_left']}`, **`ZERO_LEAD_POP={ld['ZERO_LEAD_POP_cnt']}/{sub['n']} ({ld['ZERO_LEAD_POP_pct']}%)`**, `ZERO_CAMO={ld['ZERO_CAMO_DETECT_pct']}%`"
        )

    _add_subset_section(f"When `{name_a}` Wins (`{name_b}` Dies)", agg["on_a_wins"])
    _add_subset_section(f"When `{name_b}` Wins (`{name_a}` Dies)", agg["on_b_wins"])
    _add_subset_section("Draws", agg["on_draws"])

    # Compact per-game forensic table
    lines.extend([
        "",
        "## Per-Game Forensic Dump",
        "",
        "| # | SeatA | Winner | R | Tick (`t`) | Killing Exit Threat | Winner Last-15s Key Actions | Loser Defense & State at Death |",
        "| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |",
    ])
    for g in report["games"]:
        pr = g["killing_exit_threat"]["primary"]
        fl = []
        if pr.get("camo"):
            fl.append("C")
        if pr.get("regrow"):
            fl.append("R")
        if pr.get("lead"):
            fl.append("L")
        if pr.get("boosted"):
            fl.append("BB")
        fl_str = f"[{','.join(fl)}]" if fl else ""
        hp_str = f" hp={pr['moab_hp']}" if pr.get("moab_hp") is not None else ""
        thr_str = f"{pr['source']}:{pr['layer']}{fl_str}{hp_str}"

        w_hi = g["winner_last_15s"]["highlights"]
        w_str = ", ".join(f"{k}:{v}" for k, v in list(w_hi.items())[:6]) if w_hi else "-"

        ld = g["loser_defense"]
        fm = ld["Farms"]
        zlp = " **ZERO_LEAD_POP**" if ld["ZERO_LEAD_POP"] else ""
        tb_s = f"TB={ld['TB_left']}" + ("(ON)" if ld["TB_active"] else (f"(cd {ld['TB_cd_remaining']:.0f}s)" if ld["TB_cd_remaining"] > 0 else ""))
        def_str = (
            f"J={ld['Jugg']} T={ld['Trip']} SMFC={ld['SMFC']} Ace={ld['Ace']}(O{ld['ODS']}/G{ld['GZ']}) "
            f"F={fm['total']}({fm['0-0']}/{fm['1-0']}/{fm['2-0+']}/{fm['3-0+']}) "
            f"${ld['cash']:.0f} e{ld['eco']:.0f} {tb_s} sp={ld['spikes_left']}{zlp}"
        )
        lines.append(
            f"| {g['game_idx']} | P{g['seat_a']} | `{g['winner']}` | R{g['death_round']} | {g['terminal_tick']} (`{g['terminal_time_s']:.1f}s`) | {thr_str} | {w_str} | {def_str} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Reusable V5-vs-V5 and V5-vs-Rust-bot Matchup Forensics CLI"
    )
    p.add_argument("--ckpt-a", required=True, help="Path to V5 checkpoint A (supports optional :z suffix)")
    opp_grp = p.add_mutually_exclusive_group(required=True)
    opp_grp.add_argument("--ckpt-b", default="", help="Path to V5 checkpoint B for H2H forensics")
    opp_grp.add_argument(
        "--bot-mode",
        default="",
        help="Rust bot mode int or name (e.g. 26 / DfaReferenceBot, 21 / Grandmaster, 5 / ProFarm)",
    )
    p.add_argument("--map-path", default="data/maps/offside.toml", help="Map TOML path")
    p.add_argument("--data-dir", default="data", help="Game data directory")
    p.add_argument("--games", type=int, default=20, help="Total number of games (default: 20)")
    p.add_argument("--mirrored", action="store_true", help="Mirror P0/P1 seats evenly in V5-vs-V5 mode")
    p.add_argument("--batch-size", type=int, default=0, help="Batch size (0 = auto min(games, 20))")
    p.add_argument("--frame-skip", type=int, default=6, help="Sim ticks per macro step (default: 6)")
    p.add_argument("--max-ticks", type=int, default=20000, help="Max sim ticks per game (default: 20000)")
    p.add_argument("--seed", type=int, default=91001, help="Base RNG seed")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Inference device (default: cpu)")
    p.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of stochastic T=1.0")
    p.add_argument("--no-sim2real", action="store_true", help="Disable sim2real observation masking (enabled by default)")
    p.add_argument("--strict-hash", action="store_true", help="Fail if checkpoint sim_hash differs from single-map env")
    p.add_argument("--window-s", type=float, default=15.0, help="Trailing action window in seconds (default: 15.0)")
    p.add_argument("--out-json", default="", help="Optional output path for full JSON dump")
    p.add_argument("--out-md", default="", help="Optional output path for Markdown summary")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available.")
    device = torch.device(args.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_sim2real = not bool(args.no_sim2real)
    allow_hash_mismatch = not bool(args.strict_hash)

    map_path_obj = Path(args.map_path)
    if not map_path_obj.is_file():
        raise FileNotFoundError(f"Map TOML not found: {map_path_obj}")
    ai_lens, sent_lens = parse_map_path_lengths(map_path_obj)
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    sim2real_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if use_sim2real else None

    model_a, meta_a = _load_ckpt_with_meta(
        args.ckpt_a, device, amp_dtype, sim_hash_val, allow_hash_mismatch=allow_hash_mismatch
    )

    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else min(int(args.games), 20)

    if args.ckpt_b:
        model_b, meta_b = _load_ckpt_with_meta(
            args.ckpt_b, device, amp_dtype, sim_hash_val, allow_hash_mismatch=allow_hash_mismatch
        )
        if meta_a["label"] == meta_b["label"]:
            pa, pb = Path(meta_a["path"]), Path(meta_b["path"])
            meta_a["label"] = f"{pa.parent.name}/{pa.stem}"
            meta_b["label"] = f"{pb.parent.name}/{pb.stem}"
            if meta_a["label"] == meta_b["label"]:
                meta_a["label"] += "_A"
                meta_b["label"] += "_B"

        side_b_meta = {"kind": "v5_ckpt", **meta_b}
        if args.mirrored:
            n_ab = int(args.games) // 2
            n_ba = int(args.games) - n_ab
            seed_ab = (int(args.seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF
            seed_ba = (int(args.seed) * 1000003 + 31) & 0xFFFFFFFFFFFFFFFF
            games_ab = run_v5_h2h_half_forensics(
                model_a, meta_a, model_b, meta_b, 0, meta_a["label"], meta_b["label"],
                args.data_dir, args.map_path, ai_lens, sent_lens, n_ab, min(batch_size, max(n_ab, 1)),
                args.frame_skip, args.max_ticks, args.greedy, sim2real_mask, device, amp_dtype,
                seed_ab, args.window_s, game_idx_offset=0,
            )
            games_ba = run_v5_h2h_half_forensics(
                model_b, meta_b, model_a, meta_a, 1, meta_a["label"], meta_b["label"],
                args.data_dir, args.map_path, ai_lens, sent_lens, n_ba, min(batch_size, max(n_ba, 1)),
                args.frame_skip, args.max_ticks, args.greedy, sim2real_mask, device, amp_dtype,
                seed_ba, args.window_s, game_idx_offset=len(games_ab),
            )
            games = games_ab + games_ba
        else:
            seed_ab = (int(args.seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF
            games = run_v5_h2h_half_forensics(
                model_a, meta_a, model_b, meta_b, 0, meta_a["label"], meta_b["label"],
                args.data_dir, args.map_path, ai_lens, sent_lens, int(args.games), batch_size,
                args.frame_skip, args.max_ticks, args.greedy, sim2real_mask, device, amp_dtype,
                seed_ab, args.window_s, game_idx_offset=0,
            )
        name_b = meta_b["label"]
    else:
        bot_mode, bot_name = parse_bot_mode(args.bot_mode)
        side_b_meta = {"kind": "rust_bot", "label": bot_name, "bot_mode": bot_mode}
        games = run_v5_vs_bot_forensics(
            model_a, meta_a, bot_mode, bot_name, args.data_dir, args.map_path,
            ai_lens, sent_lens, int(args.games), batch_size, args.frame_skip, args.max_ticks,
            args.greedy, sim2real_mask, device, amp_dtype, int(args.seed), args.window_s,
        )
        name_b = bot_name

    agg = aggregate_forensics(games, meta_a["label"], name_b)
    elapsed_s = round(time.perf_counter() - t0, 2)
    report: Dict[str, Any] = {
        "schema": "btdb_forensics_matchup_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": elapsed_s,
        "sim_hash": sim_hash_val,
        "sim_physics_version": str(btdb_env.SIM_PHYSICS_VERSION),
        "config": {
            "map_path": str(args.map_path),
            "data_dir": str(args.data_dir),
            "games": int(args.games),
            "mirrored": bool(args.mirrored),
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "seed": int(args.seed),
            "device": str(args.device),
            "greedy": bool(args.greedy),
            "sim2real": bool(use_sim2real),
            "window_s": float(args.window_s),
        },
        "side_a": {"kind": "v5_ckpt", **meta_a},
        "side_b": side_b_meta,
        "aggregate": agg,
        "games": games,
    }

    md = render_markdown_summary(report)
    print(md, flush=True)

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
