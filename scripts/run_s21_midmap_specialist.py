"""
S21 Mid-Map Specialist Training & Certification Orchestrator
(`scripts/run_s21_midmap_specialist.py` — Track C + Track I Blueprint).

Trains a dedicated Mid-Map Specialist (`checkpoints_s21_midmap/main_s21_midmap.pt`,
`500u`, `mode=35`, `N=256`, `T=256`, `max_ticks=32000`, `H=144` Search v8, seed `225001`)
warm-started from `checkpoints_phase2_v6/main_s18_search_v6.pt` (overridable via
`--init-ckpt`, e.g. to `s20` if `s20` beats `s18` on `TRAIN_R14` + `OOD24 < 21.8`) to:
  - Crush `rt_default_s1_main` (`64.85% -> <= 42.0%` attacker WR on Other-19),
  - Hold fresh `500u` `mode=0` (`512/512`, ZERO bots!) `rt_midmap_s1_main` to `<= 55.0%`
    on BOTH `short_mid` & `mid_long` routes (and overall `Other-19`),
  - Push `TRAIN_R14 >= 99.2%` & `OOD25 >= 99.0%` (with `main_c8` `92%` on `indoor_pools`,
    plus testing whether optional synthetic disjoint-2-AI-lane maps in `data/maps_synthetic/`
    natively lift `indoor_pools` too!).

Zero-Leakage Mid-Map Training Pool (strictly ZERO `OOD25` overlap, verified via
`rl.map_partitions.assert_zero_leakage`):
  - All 19 non-Offside / non-Long-4 training maps (`Other-19`) with `2x` slots on the 13
    feast/weak-geometry maps (`32` slots)
  - Plus 6 high-transfer `POOL_RESERVE` geometric proxies (`shipyard`, `pinball_wizard`,
    `hot_tub`, `yellow_brick_road`, `moon_landing`, `patch`; `+6 = 38` slots across 25 maps)
  - Plus optional 2 synthetic disjoint-2-AI-lane maps (`data/maps_synthetic/synth_split_horiz.toml`,
    `data/maps_synthetic/synth_split_vert.toml`) when present (`+2 = 40` slots across 27 maps).

Unified Mid-Map Sparring Pool (`checkpoints_s21_midmap/pool_midmap_18/` hardlinks):
  - Hard Mid-Map Exploiters (`48%`): `rt_default_s1_main` (`0.22` top prior!),
    `audit_s1_main_s19` (`0.10`), `audit_s1_main_s18` (`0.06`), `audit_s1_main_s17` (`0.05`),
    `audit_s1_main_s16` (`0.05`), plus optional `audit_s1_main_s20` if present
  - Champions (`38%`): `main_s19_search_v7` (`0.10`), `main_s18_search_v6` (`0.08`),
    `main_s17_search_v5` (`0.08`), `main_s16_search_v4` (`0.07`), `arm_b_search_v1` (`0.05`),
    plus optional `main_s20_search_v8` if present
  - Short-Map Rush Guards (`14%`): `redteam_off100_s3_rush_s19` (`0.05`),
    `redteam_off100_s3_rush_s18` (`0.05`), `audit_s3_rush_s16` (`0.04`)
  - Unified PFSP (`--pfsp-offside-slots 0 --pfsp-long4-slots 0`, `single_cap=0.25`,
    `min_explore=20`, `min_floor=0.015`, `k_sim=8`, `mode=35`, `max_ticks=32000`).

Resumable Pipeline (`.done_*.json` step markers):
  - Step 0: Disk check, zero-leakage map pool build, `pool_midmap_18/` hardlinks, strict
            `pfsp_init_weights_s21_midmap.json` validation (`--dry-run` verifies & exits 0)
  - Step 1: Pure-RL Search v8 (`H=144`) training -> `checkpoints_s21_midmap/main_s21_midmap.pt`
  - Step 2: Direct Mirrored H2H vs `rt_default_s1_main` (`200g` Other-19 -> `<= 42%`),
            `audit_s1_main_s19` (`200g`), `audit_s1_main_s18` (`120g`), and `s16/s17/s18/s19`
            (plus optional `s20`) on `Other-19`, `short_mid`, & `mid_long` routes
  - Step 3: Full `TRAIN_R14` (`50g/map`) & `OOD25` (`50g/map`, spotlighting `indoor_pools`,
            `wizard_s_keep`, `ink_blot`, `the_rift`, `leaky_pipes`, `yin_yang`, `hydro_dam`)
  - Step 4: Fresh `500u` `mode=0` (`512/512`, ZERO bots!) `rt_midmap_s1_main` attacking
            `main_s21_midmap.pt` across all 19 `default` maps (`u100..u500`, `200g` mirrored
            -> target `<= 55.0%`), plus `best.pt` breakdown on `short_mid` & `mid_long` routes
  - Step 5: Disk cleanup (keep `main_s21_midmap.pt` + `rt_midmap_s1_main/best.pt`),
            `logs/s21_midmap_specialist/summary.json`, and `docs/s21_midmap_specialist_report.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import (
    HOME_MAP,
    OOD25,
    POOL_RESERVE_SET,
    assert_zero_leakage,
    resolve_map_paths,
    slug_from_map_path,
)
from rl.train_v5 import load_and_validate_pfsp_init_weights
from scripts.run_multimap_league import LONG_ENDURANCE_MAPS, summarize_multimap_eval
from scripts.run_phase2_search_ab import count_nan_lines
from scripts.run_phase2_search_v5 import (
    _c_free_gb,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    run_h2h_worker,
)

PY_EXE = sys.executable

# =============================================================================
# Canonical Defaults, Map Pools & Sparring Pool Specs
# =============================================================================

DEFAULT_INIT_CKPT_REL = "checkpoints_phase2_v6/main_s18_search_v6.pt"
DEFAULT_CKPT_ROOT_REL = "checkpoints_s21_midmap"
DEFAULT_LOG_ROOT_REL = "logs/s21_midmap_specialist"
DEFAULT_REPORT_REL = "docs/s21_midmap_specialist_report.md"
DEFAULT_UPDATES = 500
DEFAULT_SEED = 225001
DEFAULT_REDTEAM_UPDATES = 500

# Certification targets
TARGET_RT_DEFAULT_MAX_WR = 42.0
TARGET_FRESH_RT_MAX_WR = 55.0
TARGET_TRAIN_R14_MIN_WR = 99.2
TARGET_OOD25_COMPOSITE_MIN_WR = 99.0
MAIN_C8_INDOOR_POOLS_WR = 92.0

# 19 non-Offside / non-Long-4 training maps (Other-19)
OTHER_19_MAPS: Tuple[str, ...] = (
    "a_game",
    "area_52",
    "battle_sands",
    "bloonarius",
    "circuit_board",
    "concrete_alley",
    "dreadbloon",
    "farmyard",
    "ghostly_coast",
    "glacier_melt",
    "in_ruins",
    "industrial_zone",
    "inlets",
    "lily_pads",
    "riverside",
    "roadblock",
    "shapes",
    "sprinkler",
    "water_hazard",
)

# 13 feast / weak-geometry Other-19 maps given 2x training slots
FEAST_WEAK_DOUBLE_MAPS: Tuple[str, ...] = (
    "glacier_melt",
    "water_hazard",
    "circuit_board",
    "dreadbloon",
    "lily_pads",
    "inlets",
    "area_52",
    "ghostly_coast",
    "riverside",
    "shapes",
    "roadblock",
    "concrete_alley",
    "in_ruins",
)

# 6 high-transfer POOL_RESERVE geometric proxies (1x slot each, strictly outside OOD25)
RESERVE_PROXY_6_MAPS: Tuple[str, ...] = (
    "shipyard",
    "pinball_wizard",
    "hot_tub",
    "yellow_brick_road",
    "moon_landing",
    "patch",
)

# Optional synthetic disjoint-2-AI-lane maps (obs[798] = 0.50 opening exposure, zero OOD25 overlap)
SYNTH_DUAL_LANE_MAP_RELS: Tuple[str, ...] = (
    "data/maps_synthetic/synth_split_horiz.toml",
    "data/maps_synthetic/synth_split_vert.toml",
)

# Clean RBS split of Other-19 into short_mid (target_rbs < 17.5) and mid_long (target_rbs >= 17.5)
SHORT_MID_OTHER19_MAPS: Tuple[str, ...] = (
    "a_game",
    "battle_sands",
    "ghostly_coast",
    "glacier_melt",
    "industrial_zone",
    "sprinkler",
)
MID_LONG_OTHER19_MAPS: Tuple[str, ...] = (
    "area_52",
    "bloonarius",
    "circuit_board",
    "concrete_alley",
    "dreadbloon",
    "farmyard",
    "in_ruins",
    "inlets",
    "lily_pads",
    "riverside",
    "roadblock",
    "shapes",
    "water_hazard",
)

# OOD25 spotlight maps explicitly tracked in Step 3 report
OOD25_SPOTLIGHT_MAPS: Tuple[str, ...] = (
    "indoor_pools",
    "wizard_s_keep",
    "ink_blot",
    "the_rift",
    "leaky_pipes",
    "yin_yang",
    "hydro_dam",
)

# OOD24 maps with target_rbs < 21.8 (excludes indoor_pools & Long-RBS >= 21.8)
OOD24_LT_21_8_MAPS: Tuple[str, ...] = (
    "off_piste",
    "zen_garden",
    "mountain_pass",
    "leaky_pipes",
    "space_station",
    "the_rift",
    "ice_flow",
    "wizard_s_keep",
    "mayan_temple",
    "celtic_knot",
    "snowy_castle",
    "wattle_resorts",
    "temple",
    "hydro_dam",
    "shipwreck",
    "yin_yang",
    "bottomless_pit",
    "dungeon",
)

# Reference champion checkpoints for Step 2 H2H
CHAMPION_CKPTS_REL: Dict[str, str] = {
    "s16": "checkpoints_phase2_v4/main_s16_search_v4.pt",
    "s17": "checkpoints_phase2_v5/main_s17_search_v5.pt",
    "s18": "checkpoints_phase2_v6/main_s18_search_v6.pt",
    "s19": "checkpoints_phase2_v7/main_s19_search_v7.pt",
}
OPTIONAL_S20_CKPT_REL = "checkpoints_phase2_v8/main_s20_search_v8.pt"
OPTIONAL_S20_AUDIT_REL = "checkpoints_phase2_v8/audit_s1_main/best.pt"

# Core 13 Mid-Map Sparring Pool specifications (category, name, rel_path, base_weight)
# Category totals: Exploiters = 0.48, Champions = 0.38, Rush Guards = 0.14 (sum = 1.00)
CORE_EXPLOITER_SPECS: Tuple[Tuple[str, str, float], ...] = (
    ("rt_default_s1_main", "checkpoints_portfolio_v1/rt_default_s1_main/best.pt", 0.22),
    ("audit_s1_main_s19", "checkpoints_portfolio_v1/pool_47/audit_s1_main_s19.pt", 0.10),
    ("audit_s1_main_s18", "checkpoints_portfolio_v1/pool_47/audit_s1_main_s18.pt", 0.06),
    ("audit_s1_main_s17", "checkpoints_portfolio_v1/pool_47/audit_s1_main_s17.pt", 0.05),
    ("audit_s1_main_s16", "checkpoints_portfolio_v1/pool_47/audit_s1_main_s16.pt", 0.05),
)
CORE_CHAMPION_SPECS: Tuple[Tuple[str, str, float], ...] = (
    ("main_s19_search_v7", "checkpoints_phase2_v7/main_s19_search_v7.pt", 0.10),
    ("main_s18_search_v6", "checkpoints_phase2_v6/main_s18_search_v6.pt", 0.08),
    ("main_s17_search_v5", "checkpoints_phase2_v5/main_s17_search_v5.pt", 0.08),
    ("main_s16_search_v4", "checkpoints_phase2_v4/main_s16_search_v4.pt", 0.07),
    ("arm_b_search_v1", "checkpoints_portfolio_v1/pool_47/arm_b_search_v1.pt", 0.05),
)
CORE_RUSH_GUARD_SPECS: Tuple[Tuple[str, str, float], ...] = (
    ("redteam_off100_s3_rush_s19", "checkpoints_portfolio_v1/pool_47/redteam_off100_s3_rush_s19.pt", 0.05),
    ("redteam_off100_s3_rush_s18", "checkpoints_portfolio_v1/pool_47/redteam_off100_s3_rush_s18.pt", 0.05),
    ("audit_s3_rush_s16", "checkpoints_portfolio_v1/pool_47/audit_s3_rush_s16.pt", 0.04),
)

PFSP_SINGLE_CAP = 0.25
PFSP_MIN_EXPLORE = 20
PFSP_MIN_FLOOR = 0.015
PFSP_K_SIM = 8

_SEARCH_ROUND_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+"
    r"\(sp_roots=(?P<sp>\d+),\s*pfsp_roots=(?P<pfsp>\d+)"
    r"(?:\s*\[off=(?P<pfsp_off>\d+),\s*l4=(?P<pfsp_l4>\d+),\s*mm=(?P<pfsp_mm>\d+)\])?,\s*"
    r"unique_maps=(?P<umaps>\d+)\)\s+"
    r"K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"n_ptr_targets=(?P<n_ptr>\d+)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"PtrKL\s+(?P<pkl_b>[-+0-9.eE]+)->(?P<pkl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)
_PFSP_ROTATE_RE = re.compile(
    r"\[V5-PFSP\]\s+Rotate@U(?P<upd>\d+):\s+slot(?P<slot>\d+)(?:\[(?P<reg>[A-Z0-9_]+)\])?\s+"
    r"(?P<old>[^\s]+)->(?P<new>[^\s]+)\s+\("
)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][S21MidMap] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cand = REPO_ROOT / p
    if cand.exists():
        return cand
    if p.exists():
        return p.resolve()
    return cand


def _done_marker(log_root: Path, step_name: str) -> Path:
    return log_root / f".done_{step_name}.json"


def _mark_done(log_root: Path, step_name: str, payload: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_marker(log_root, step_name), {"completed_utc": _utc_now(), **payload})


def _synth_dual_lane_available() -> bool:
    return all((REPO_ROOT / rel).is_file() for rel in SYNTH_DUAL_LANE_MAP_RELS)


# =============================================================================
# Pool Builders & Validators
# =============================================================================

def build_midmap_train_pool(
    *,
    maps_dir: str = "data/maps",
    include_synth_dual_lane: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build and strictly verify the Zero-Leakage Mid-Map training pool."""
    # Static structural invariants
    if len(OTHER_19_MAPS) != 19 or len(set(OTHER_19_MAPS)) != 19:
        raise RuntimeError(f"Expected 19 unique Other-19 maps, got {len(OTHER_19_MAPS)}")
    if not set(FEAST_WEAK_DOUBLE_MAPS).issubset(set(OTHER_19_MAPS)):
        raise RuntimeError("FEAST_WEAK_DOUBLE_MAPS must be a subset of OTHER_19_MAPS")
    if set(SHORT_MID_OTHER19_MAPS) | set(MID_LONG_OTHER19_MAPS) != set(OTHER_19_MAPS):
        raise RuntimeError("SHORT_MID_OTHER19_MAPS U MID_LONG_OTHER19_MAPS must equal OTHER_19_MAPS")
    if set(SHORT_MID_OTHER19_MAPS) & set(MID_LONG_OTHER19_MAPS):
        raise RuntimeError("SHORT_MID_OTHER19_MAPS and MID_LONG_OTHER19_MAPS must be disjoint")
    if len(RESERVE_PROXY_6_MAPS) != 6 or len(set(RESERVE_PROXY_6_MAPS)) != 6:
        raise RuntimeError(f"Expected 6 unique RESERVE_PROXY_6_MAPS, got {len(RESERVE_PROXY_6_MAPS)}")
    non_reserve = [m for m in RESERVE_PROXY_6_MAPS if m not in POOL_RESERVE_SET]
    if non_reserve:
        raise ValueError(f"Reserve proxy map(s) outside POOL_RESERVE_SET: {non_reserve}")
    if set(RESERVE_PROXY_6_MAPS) & set(OTHER_19_MAPS):
        raise ValueError("Overlap detected between RESERVE_PROXY_6_MAPS and OTHER_19_MAPS")

    feast_set = set(FEAST_WEAK_DOUBLE_MAPS)
    base_slugs: List[str] = []
    for slug in OTHER_19_MAPS:
        base_slugs.append(slug)
        if slug in feast_set:
            base_slugs.append(slug)
    for slug in RESERVE_PROXY_6_MAPS:
        base_slugs.append(slug)

    slot_paths: List[str] = resolve_map_paths(base_slugs, maps_dir=maps_dir)

    synth_present = _synth_dual_lane_available()
    if include_synth_dual_lane is None:
        use_synth = synth_present
    else:
        use_synth = bool(include_synth_dual_lane)

    included_synth_paths: List[str] = []
    if use_synth:
        missing_synth = [rel for rel in SYNTH_DUAL_LANE_MAP_RELS if not (REPO_ROOT / rel).is_file()]
        if missing_synth:
            raise FileNotFoundError(
                f"--include-synth-dual-lane requested, but synthetic map(s) missing: {missing_synth}"
            )
        for rel in SYNTH_DUAL_LANE_MAP_RELS:
            slot_paths.append(rel)
            included_synth_paths.append(rel)

    # Enforce strict ZERO OOD25 leakage across ALL map paths (base + reserve + synthetic)
    leak_audit = assert_zero_leakage(slot_paths, allow_held_out=False)
    if not leak_audit["ok"] or len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    # Enforce strict Mid-Map isolation (ZERO offside, ZERO Long-4 endurance maps)
    all_slugs = [slug_from_map_path(p) for p in slot_paths]
    if HOME_MAP in all_slugs:
        raise ValueError(f"Mid-map specialist pool must NOT contain {HOME_MAP!r}")
    l4_overlap = sorted(set(all_slugs) & set(LONG_ENDURANCE_MAPS))
    if l4_overlap:
        raise ValueError(f"Mid-map specialist pool must NOT contain Long-4 map(s): {l4_overlap}")

    unique_paths = list(dict.fromkeys(slot_paths))
    return {
        "slot_paths": slot_paths,
        "unique_paths": unique_paths,
        "total_slots": len(slot_paths),
        "unique_maps": len(unique_paths),
        "other19_slots": sum(2 if m in feast_set else 1 for m in OTHER_19_MAPS),
        "reserve6_slots": len(RESERVE_PROXY_6_MAPS),
        "synth_dual_lane_available": synth_present,
        "synth_dual_lane_included": bool(included_synth_paths),
        "synth_dual_lane_paths": included_synth_paths,
        "leak_audit": leak_audit,
    }


def assemble_midmap_sparring_pool(
    *,
    pool_dir: Path,
    pfsp_init_path: Path,
) -> Dict[str, Any]:
    """Hardlink the Mid-Map sparring pool into `pool_midmap_18/` and write + validate PFSP JSON."""
    pool_entries: Dict[str, Path] = {}
    exp_weights: Dict[str, float] = {}
    champ_weights: Dict[str, float] = {}
    rush_weights: Dict[str, float] = {}

    # 1. Core Hard Mid-Map Exploiters (48% total; rt_default_s1_main = 0.22 top prior!)
    for name, rel, w in CORE_EXPLOITER_SPECS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing core exploiter checkpoint ({name}): {src}")
        pool_entries[name] = src
        exp_weights[name] = float(w)

    # Optional audit_s1_main_s20: carved inside the 0.26 non-rt_default exploiter budget so
    # rt_default_s1_main stays strictly at 0.22 top prior and Exploiters stay 48.0%!
    optional_included: List[str] = []
    opt_s20_audit = REPO_ROOT / OPTIONAL_S20_AUDIT_REL
    if opt_s20_audit.is_file():
        pool_entries["audit_s1_main_s20"] = opt_s20_audit
        optional_included.append("audit_s1_main_s20")
        non_rt_raw = {k: v for k, v in exp_weights.items() if k != "rt_default_s1_main"}
        non_rt_raw["audit_s1_main_s20"] = 0.08
        non_rt_sum = sum(non_rt_raw.values())
        non_rt_budget = 0.48 - 0.22  # 0.26
        exp_weights = {"rt_default_s1_main": 0.22}
        for k, v in non_rt_raw.items():
            exp_weights[k] = round(non_rt_budget * (v / non_rt_sum), 8)

    # 2. Core Champions (38% total)
    for name, rel, w in CORE_CHAMPION_SPECS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing core champion checkpoint ({name}): {src}")
        pool_entries[name] = src
        champ_weights[name] = float(w)

    # Optional main_s20_search_v8: carved inside the 38.0% champion budget!
    opt_s20_main = REPO_ROOT / OPTIONAL_S20_CKPT_REL
    if opt_s20_main.is_file():
        pool_entries["main_s20_search_v8"] = opt_s20_main
        optional_included.append("main_s20_search_v8")
        champ_raw = dict(champ_weights)
        champ_raw["main_s20_search_v8"] = 0.08
        champ_sum = sum(champ_raw.values())
        champ_weights = {k: round(0.38 * (v / champ_sum), 8) for k, v in champ_raw.items()}

    # 3. Core Short-Map Rush Guards (14% total)
    for name, rel, w in CORE_RUSH_GUARD_SPECS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing core rush-guard checkpoint ({name}): {src}")
        pool_entries[name] = src
        rush_weights[name] = float(w)

    # Combine & renormalize cleanly to exact 1.00000000
    raw_weights: Dict[str, float] = {**exp_weights, **champ_weights, **rush_weights}
    pool_names = sorted(pool_entries.keys())
    if set(raw_weights.keys()) != set(pool_names):
        raise RuntimeError("Mismatch between pool_entries and raw_weights keys.")

    tot = sum(raw_weights.values())
    weights: Dict[str, float] = {nm: round(float(raw_weights[nm]) / tot, 8) for nm in pool_names}
    drift = round(1.0 - sum(weights.values()), 8)
    if abs(drift) > 0.0:
        # Absorb tiny 1e-8 rounding drift onto the 2nd-largest weight so rt_default_s1_main stays exact 0.22
        adj_key = max(
            (nm for nm in pool_names if nm != "rt_default_s1_main"),
            key=lambda k: (weights[k], k),
        )
        weights[adj_key] = round(weights[adj_key] + drift, 8)

    if abs(sum(weights.values()) - 1.0) > 1e-7:
        raise RuntimeError(f"Normalized PFSP weights do not sum to 1.0: {sum(weights.values())}")
    if weights["rt_default_s1_main"] < max(weights.values()) - 1e-9:
        raise RuntimeError("rt_default_s1_main must remain #1 top PFSP prior.")
    if max(weights.values()) > PFSP_SINGLE_CAP + 1e-9:
        raise RuntimeError(f"Max prior {max(weights.values())} exceeds single_cap={PFSP_SINGLE_CAP}")

    # Sync hardlinks into checkpoints_s21_midmap/pool_midmap_18/
    pool_dir.mkdir(parents=True, exist_ok=True)
    wanted_files = {f"{nm}.pt" for nm in pool_names}
    for old in pool_dir.glob("*.pt"):
        if old.name not in wanted_files:
            old.unlink()
    for nm in pool_names:
        _link_or_copy(pool_entries[nm], pool_dir / f"{nm}.pt")

    actual_pts = sorted(p.stem for p in pool_dir.glob("*.pt"))
    if actual_pts != pool_names:
        raise RuntimeError(f"Pool dir mismatch: expected {pool_names}, found {actual_pts}")

    cat_sums_pct = {
        "hard_midmap_exploiters_pct": round(100.0 * sum(weights[k] for k in exp_weights), 2),
        "champions_pct": round(100.0 * sum(weights[k] for k in champ_weights), 2),
        "short_map_rush_guards_pct": round(100.0 * sum(weights[k] for k in rush_weights), 2),
    }

    pfsp_payload: Dict[str, Any] = {
        "schema": "v5_pfsp_init_weights_v2_unified",
        "created_utc": _utc_now(),
        "description": (
            "Unified Mid-Map Specialist PFSP priors (48% hard mid-map exploiters w/ "
            "rt_default_s1_main=0.22 #1 prior, 38% champions, 14% short-map rush guards; "
            "single_cap=0.25, min_explore=20, min_floor=0.015, k_sim=8)."
        ),
        "regime_scoped": False,
        "single_cap_mm": PFSP_SINGLE_CAP,
        "pool_count": len(pool_names),
        "pool_names": pool_names,
        "weights": weights,
        "meta": {
            "category_shares_pct": cat_sums_pct,
            "optional_s20_included": optional_included,
            "top_prior": "rt_default_s1_main",
            "top_prior_weight": weights["rt_default_s1_main"],
        },
    }

    # Strict validation via rl.train_v5.load_and_validate_pfsp_init_weights!
    validated = load_and_validate_pfsp_init_weights(
        pfsp_payload,
        league_names=pool_names,
        default_single_cap=PFSP_SINGLE_CAP,
        default_regime_scoped=False,
        allow_unknown_keys=False,
        pfsp_mode="nash_adapt",
    )
    _write_json_atomic(pfsp_init_path, pfsp_payload)

    return {
        "pool_dir": str(pool_dir),
        "pool_count": len(pool_names),
        "pool_names": pool_names,
        "optional_s20_included": optional_included,
        "weights": weights,
        "category_shares_pct": cat_sums_pct,
        "pfsp_init_path": str(pfsp_init_path),
        "pfsp_validated_single_cap_mm": float(validated["single_cap_mm"]),
    }


# =============================================================================
# Training & Red-Team Command Builders
# =============================================================================

def build_train_s21_midmap_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_dir: Path,
    pfsp_init_path: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_UPDATES,
    seed: int = DEFAULT_SEED,
    data_dir: str = "data",
) -> List[str]:
    """Exact Step 1 Training CLI (mode=35, N=256, T=256, max_ticks=32000, 500u, H=144 Search v8)."""
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--map-summary-dim", "48",
        # Pure RL invariants (NO --forbid-subbrf-farm-p2, NO surgical resets, NO fork archives!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        # Rollout & PPO schedule
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", str(int(updates)),
        "--save-every", "100",
        "--max-ticks", "32000",
        "--seed", str(int(seed)),
        "--lr", "4.0e-5",
        "--lr-end", "1.2e-5",
        "--critic-lr", "1.8e-4",
        "--critic-warmup-updates", "8",
        "--ent-coef", "0.0012",
        "--ent-coef-end", "0.00028",
        "--sub-ent-mult", "0.06",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        # Unified PFSP (0 offside slots, 0 long4 slots, single_cap=0.25, min_explore=20, min_floor=0.015, k_sim=8)
        "--league-dir", str(pool_dir),
        "--league-frac", "0.8462",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", str(PFSP_K_SIM),
        "--pfsp-offside-slots", "0",
        "--pfsp-long4-slots", "0",
        "--pfsp-switch-every", "1",
        "--pfsp-nash-min-explore", str(PFSP_MIN_EXPLORE),
        "--pfsp-nash-min-floor", str(PFSP_MIN_FLOOR),
        "--pfsp-nash-single-cap", str(PFSP_SINGLE_CAP),
        "--pfsp-continuous-severity",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        # Search v8 (H=144, 8 SP + 16 unified PFSP roots, max_per_map=3, Head-2 PtrKL)
        "--search-every", "12",
        "--search-roots", "8",
        "--search-pfsp-roots", "16",
        "--search-pfsp-offside-roots", "0",
        "--search-pfsp-long4-roots", "0",
        "--search-max-per-map", "3",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "144",
        "--search-c-scale", "0.6",
        "--search-ptr-c-scale", "1.0",
        "--search-ptr-kl-weight", "1.2",
        "--search-distill-actor-lr", "1.2e-4",
        "--search-distill-critic-lr", "1.8e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "s21_midmap_specialist",
        "--log-file", str(log_file),
    ]


def build_redteam_midmap_cmd(
    *,
    map_paths: Sequence[str],
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_REDTEAM_UPDATES,
    seed: int = DEFAULT_SEED + 1000,
    max_ticks: int = 28000,
    data_dir: str = "data",
) -> List[str]:
    """Fresh 500u mode=0 (512/512, ZERO bots!) `rt_midmap_s1_main` across Other-19."""
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(map_paths),
        "--save-dir", str(save_dir),
        "--run-name", "s21_rt_midmap_s1_main",
        "--init-ckpt", str(init_ckpt),
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--pfsp-mode", "uniform",
        "--pfsp-k-sim", "1",
        "--num-envs", "512",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--lr", "2.0e-4",
        "--lr-end", "4.0e-5",
        "--critic-lr", "5.0e-4",
        "--ent-coef", "0.004",
        "--ent-coef-end", "0.0005",
        "--sub-ent-mult", "0.10",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.996",
        "--kl-anchor-coef", "0.0",
        "--shaping", "0.0",
        "--max-ticks", str(int(max_ticks)),
        "--map-summary-dim", "48",
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        "--critic-warmup-updates", "0",
        "--no-zero-critic-farm-p2-init",
        "--search-every", "0",
        "--updates", str(int(updates)),
        "--save-every", "100",
        "--exploiter-early-stop-wr", "0.0",
        "--seed", str(int(seed)),
        "--log-file", str(log_file),
    ]


# =============================================================================
# Telemetry, Chunked H2H & Reporting Helpers
# =============================================================================

def parse_s21_search_telemetry(
    train_log: Path,
    *,
    metrics_jsonl: Optional[Path] = None,
    updates: int = DEFAULT_UPDATES,
) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": -1}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    nan_lines = count_nan_lines(train_log)

    rounds: List[Dict[str, Any]] = []
    pfsp_rotations = 0
    pfsp_unique_opps: set[str] = set()
    for line in text.splitlines():
        mr = _PFSP_ROTATE_RE.search(line)
        if mr:
            pfsp_rotations += 1
            pfsp_unique_opps.add(mr.group("new"))
        m = _SEARCH_ROUND_RE.search(line)
        if m:
            rounds.append({
                "upd": int(m.group("upd")),
                "B": int(m.group("B")),
                "sp_roots": int(m.group("sp")),
                "pfsp_roots": int(m.group("pfsp")),
                "unique_maps": int(m.group("umaps")),
                "K": int(m.group("K")),
                "R": int(m.group("R")),
                "H": int(m.group("H")),
                "q_spread_mean": float(m.group("q_mean")),
                "q_spread_max": float(m.group("q_max")),
                "n_ptr_targets": int(m.group("n_ptr")),
                "kl_before": float(m.group("kl_b")),
                "kl_after": float(m.group("kl_a")),
                "ptr_kl_before": float(m.group("pkl_b")),
                "ptr_kl_after": float(m.group("pkl_a")),
                "vf_before": float(m.group("vf_b")),
                "vf_after": float(m.group("vf_a")),
                "elapsed_s": float(m.group("el")),
            })

    n = len(rounds)
    out: Dict[str, Any] = {
        "count": n,
        "nan_lines": nan_lines,
        "pfsp_rotations": pfsp_rotations,
        "pfsp_unique_opps_rotated": sorted(pfsp_unique_opps),
        "pfsp_unique_opp_count": len(pfsp_unique_opps),
        "rounds": rounds,
    }
    if n > 0:
        mean_q = sum(r["q_spread_mean"] for r in rounds) / n
        max_q = max(r["q_spread_max"] for r in rounds)
        mean_kl_b = sum(r["kl_before"] for r in rounds) / n
        mean_kl_a = sum(r["kl_after"] for r in rounds) / n
        mean_pkl_b = sum(r["ptr_kl_before"] for r in rounds) / n
        mean_pkl_a = sum(r["ptr_kl_after"] for r in rounds) / n
        mean_vf_b = sum(r["vf_before"] for r in rounds) / n
        mean_vf_a = sum(r["vf_after"] for r in rounds) / n
        tot_s = sum(r["elapsed_s"] for r in rounds)
        out.update({
            "first_upd": rounds[0]["upd"],
            "last_upd": rounds[-1]["upd"],
            "mean_sp_roots": round(sum(r["sp_roots"] for r in rounds) / n, 2),
            "mean_pfsp_roots": round(sum(r["pfsp_roots"] for r in rounds) / n, 2),
            "mean_unique_maps": round(sum(r["unique_maps"] for r in rounds) / n, 2),
            "q_spread_mean_avg": round(mean_q, 5),
            "q_spread_max_overall": round(max_q, 5),
            "n_ptr_targets_total": sum(r["n_ptr_targets"] for r in rounds),
            "n_ptr_targets_mean": round(sum(r["n_ptr_targets"] for r in rounds) / n, 2),
            "kl_before_avg": round(mean_kl_b, 5),
            "kl_after_avg": round(mean_kl_a, 5),
            "kl_reduction_pct": round(100.0 * (mean_kl_b - mean_kl_a) / max(mean_kl_b, 1e-9), 2),
            "kl_improved_rounds": f"{sum(1 for r in rounds if r['kl_after'] < r['kl_before'])}/{n}",
            "ptr_kl_before_avg": round(mean_pkl_b, 5),
            "ptr_kl_after_avg": round(mean_pkl_a, 5),
            "ptr_kl_reduction_pct": round(100.0 * (mean_pkl_b - mean_pkl_a) / max(mean_pkl_b, 1e-9), 2),
            "ptr_kl_improved_rounds": f"{sum(1 for r in rounds if r['ptr_kl_after'] < r['ptr_kl_before'])}/{n}",
            "vf_before_avg": round(mean_vf_b, 5),
            "vf_after_avg": round(mean_vf_a, 5),
            "total_search_rollout_s": round(tot_s, 2),
            "mean_search_rollout_s": round(tot_s / n, 2),
        })

    tail_summary: Dict[str, Any] = {}
    if metrics_jsonl is not None and metrics_jsonl.is_file():
        recs = []
        for ln in metrics_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                recs.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
        tail_lo = max(1, int(updates) - 200)
        sub = [r for r in recs if tail_lo <= int(r.get("update", r.get("upd", 0))) <= int(updates)]
        if sub:
            def _agg(k: str) -> Dict[str, float]:
                vals = [float(r.get(k, 0.0) or 0.0) for r in sub]
                return {"mean": round(sum(vals) / len(vals), 3), "max": round(max(vals), 3), "last": round(vals[-1], 3)}
            tail_summary = {
                "n_logged_updates": len(sub),
                "upd_range": [
                    int(sub[0].get("update", sub[0].get("upd", 0))),
                    int(sub[-1].get("update", sub[-1].get("upd", 0))),
                ],
                "wr_pct": _agg("wr_pct"),
                "avg_round": _agg("avg_round"),
                "farm_places": _agg("farm_places_upd"),
                "brf_42": _agg("upg_f_brf_42"),
                "wasted_01_11": _agg("upg_f_wasted_01_11"),
            }
    out["tail_metrics"] = tail_summary
    return out


def run_h2h_chunked(
    pairs: Sequence[Dict[str, Any]],
    *,
    work_dir: Path,
    tag: str,
    chunk_size: int = 16,
    data_dir: str = "data",
    log_file: Optional[Path] = None,
) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = {}
    pairs_list = list(pairs)
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size) if pairs_list else 0
    for c_i in range(n_chunks):
        chunk_p = pairs_list[c_i * chunk_size : (c_i + 1) * chunk_size]
        if not chunk_p:
            continue
        job_p = work_dir / f"h2h_{tag}_c{c_i}.json"
        out_p = work_dir / f"h2h_{tag}_c{c_i}_out.json"
        _write_json_atomic(
            job_p,
            {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk_p, "fork_h2h_pairs": []},
        )
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
            log_path=log_file,
            label=f"h2h:{tag}:c{c_i}",
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        merged.update(data.get("results") or {})
    return merged


def _iterate_milestones(updates: int, step: int = 100) -> Tuple[int, ...]:
    ms = list(range(step, int(updates) + 1, step))
    if not ms or ms[-1] != int(updates):
        ms.append(int(updates))
    return tuple(ms)


def evaluate_s21_midmap_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["step2_direct_h2h"]
    mm = summary["step3_multimap_eval"]
    rt = summary["step4_fresh_redteam"]
    st = summary["step1_training"]["search_telemetry"]

    rt_def_wr = float(h2h["rt_default_s1_main_vs_s21_other19"]["wr_pct"])
    aud_s19_wr = float(h2h["audit_s1_main_s19_vs_s21_other19"]["wr_pct"])
    fresh_other19_wr = float(rt["best_wr_pct"])
    fresh_short_mid_wr = float(rt["route_breakdown"]["short_mid"]["wr_pct"])
    fresh_mid_long_wr = float(rt["route_breakdown"]["mid_long"]["wr_pct"])
    train_r14_wr = float(mm["train_r14_mean_wr"])
    ood25_native_wr = float(mm["ood25_mean_wr"])
    ood25_with_c8_wr = float(mm["ood25_with_main_c8_indoor_pools_wr"])

    g_rt_default = rt_def_wr <= TARGET_RT_DEFAULT_MAX_WR
    g_fresh_other19 = fresh_other19_wr <= TARGET_FRESH_RT_MAX_WR
    g_fresh_routes = (
        fresh_short_mid_wr <= TARGET_FRESH_RT_MAX_WR
        and fresh_mid_long_wr <= TARGET_FRESH_RT_MAX_WR
    )
    g_train_r14 = train_r14_wr >= TARGET_TRAIN_R14_MIN_WR
    g_ood25 = ood25_with_c8_wr >= TARGET_OOD25_COMPOSITE_MIN_WR
    g_search_clean = (
        int(st.get("nan_lines", 1)) == 0
        and int(st.get("count", 0)) > 0
        and float(st.get("kl_after_avg", 99.0)) < float(st.get("kl_before_avg", 0.0))
    )

    return {
        "crush_rt_default_s1_main": {
            "passed": g_rt_default,
            "attacker_wr_pct": rt_def_wr,
            "target_max_pct": TARGET_RT_DEFAULT_MAX_WR,
            "baseline_portfolio_v1_pct": 64.85,
        },
        "audit_s1_main_s19_other19": {
            "attacker_wr_pct": aud_s19_wr,
        },
        "fresh_500u_mode0_redteam": {
            "passed": bool(g_fresh_other19 and g_fresh_routes),
            "other19_best_wr_pct": fresh_other19_wr,
            "short_mid_wr_pct": fresh_short_mid_wr,
            "mid_long_wr_pct": fresh_mid_long_wr,
            "target_max_pct": TARGET_FRESH_RT_MAX_WR,
        },
        "core_benchmarks": {
            "passed": bool(g_train_r14 and g_ood25),
            "train_r14_wr_pct": train_r14_wr,
            "train_r14_target_min_pct": TARGET_TRAIN_R14_MIN_WR,
            "ood25_native_wr_pct": ood25_native_wr,
            "ood25_with_main_c8_wr_pct": ood25_with_c8_wr,
            "ood25_target_min_pct": TARGET_OOD25_COMPOSITE_MIN_WR,
            "indoor_pools_native_wr_pct": float(mm["spotlight_ood25"]["indoor_pools"]),
            "ood24_lt_21_8_wr_pct": float(mm["ood24_lt_21_8_mean_wr"]),
        },
        "search_and_stability": {
            "passed": g_search_clean,
            "nan_lines": int(st.get("nan_lines", -1)),
            "search_rounds": int(st.get("count", 0)),
        },
        "all_targets_passed": bool(
            g_rt_default and g_fresh_other19 and g_fresh_routes and g_train_r14 and g_ood25 and g_search_clean
        ),
    }


def render_s21_midmap_report(summary: Mapping[str, Any]) -> str:
    s0 = summary["step0_setup"]
    s1 = summary["step1_training"]
    st = s1["search_telemetry"]
    h2h = summary["step2_direct_h2h"]
    mm = summary["step3_multimap_eval"]
    rt = summary["step4_fresh_redteam"]
    sc = summary["scorecard"]
    dh = summary["disk_hygiene"]

    lines: List[str] = [
        "# S21 Mid-Map Specialist Certification Report (`main_s21_midmap.pt`)",
        "",
        f"> Generated `{summary['timestamp_utc']}` | Init: `{summary['init_ckpt']}` | "
        f"Updates: `{summary['updates']}u` (`mode=35`, `max_ticks=32000`, `H=144`, seed `{summary['seed']}`) | "
        f"Synth Dual-Lane Maps: `{s0['map_pool']['synth_dual_lane_included']}` | "
        f"Total Wall: `{summary['total_wall_s']:.1f}s`",
        "",
        "## 1. Executive Scorecard",
        "",
        "| Gate / Target | Result | Target | Status |",
        "|---|---:|---:|:---:|",
        f"| Crush `rt_default_s1_main` (`200g` Other-19 attacker WR) | **{sc['crush_rt_default_s1_main']['attacker_wr_pct']:.2f}%** (vs `64.85%` Portfolio v1) | `<= {TARGET_RT_DEFAULT_MAX_WR:.1f}%` | **{'PASS' if sc['crush_rt_default_s1_main']['passed'] else 'FAIL'}** |",
        f"| Fresh `{rt['updates']}u` `mode=0` `rt_midmap_s1_main` (`Other-19` best) | **{rt['best_wr_pct']:.2f}%** (`{rt['best_iterate']}`, `{rt['best_wdl']}`) | `<= {TARGET_FRESH_RT_MAX_WR:.1f}%` | **{'PASS' if rt['best_wr_pct'] <= TARGET_FRESH_RT_MAX_WR else 'FAIL'}** |",
        f"| Fresh `rt_midmap_s1_main` (`short_mid` / `mid_long` routes) | **{rt['route_breakdown']['short_mid']['wr_pct']:.2f}%** / **{rt['route_breakdown']['mid_long']['wr_pct']:.2f}%** | `<= {TARGET_FRESH_RT_MAX_WR:.1f}%` both | **{'PASS' if sc['fresh_500u_mode0_redteam']['passed'] else 'FAIL'}** |",
        f"| `TRAIN_R14` (`50g/map`) | **{mm['train_r14_mean_wr']:.2f}%** (worst `{mm['train_r14_worst_map']}` `{mm['train_r14_worst_wr']:.1f}%`) | `>= {TARGET_TRAIN_R14_MIN_WR:.1f}%` | **{'PASS' if mm['train_r14_mean_wr'] >= TARGET_TRAIN_R14_MIN_WR else 'FAIL'}** |",
        f"| `OOD25` (`50g/map`, w/ `main_c8` `92%` on `indoor_pools`) | **{mm['ood25_with_main_c8_indoor_pools_wr']:.2f}%** (native `{mm['ood25_mean_wr']:.2f}%`, `OOD24<21.8` `{mm['ood24_lt_21_8_mean_wr']:.2f}%`) | `>= {TARGET_OOD25_COMPOSITE_MIN_WR:.1f}%` | **{'PASS' if mm['ood25_with_main_c8_indoor_pools_wr'] >= TARGET_OOD25_COMPOSITE_MIN_WR else 'FAIL'}** |",
        f"| Search v8 & Stability (`NaN == 0`, KL drop) | `rounds={st.get('count', 0)}`, `KL {st.get('kl_before_avg', 0):.4f}->{st.get('kl_after_avg', 0):.4f}`, `NaNs={st.get('nan_lines', -1)}` | `NaN == 0` | **{'PASS' if sc['search_and_stability']['passed'] else 'FAIL'}** |",
        "",
        "## 2. Step 0 — Zero-Leakage Mid-Map Pool & Unified PFSP Priors",
        "",
        f"- **Training Map Pool:** `{s0['map_pool']['total_slots']}` slots across `{s0['map_pool']['unique_maps']}` unique maps "
        f"(`Other-19`=`{s0['map_pool']['other19_slots']}` slots w/ `2x` on 13 feast/weak maps + `POOL_RESERVE-6`=`{s0['map_pool']['reserve6_slots']}` "
        f"+ synthetic dual-AI-lane=`{len(s0['map_pool']['synth_dual_lane_paths'])}`), **`0` OOD25 leakage**.",
        f"- **Sparring Pool (`pool_midmap_18/`):** `{s0['sparring_pool']['pool_count']}` opponents "
        f"(Exploiters `{s0['sparring_pool']['category_shares_pct']['hard_midmap_exploiters_pct']:.1f}%`, "
        f"Champions `{s0['sparring_pool']['category_shares_pct']['champions_pct']:.1f}%`, "
        f"Rush Guards `{s0['sparring_pool']['category_shares_pct']['short_map_rush_guards_pct']:.1f}%`; "
        f"optional `s20` included: `{s0['sparring_pool']['optional_s20_included']}`).",
        "",
        "## 3. Step 2 — Direct Mirrored H2H (`Other-19`, `short_mid`, `mid_long`)",
        "",
        "| Matchup (A vs B) | Route / Maps | Games | W-D-L | A WR | Paired 95% CI | Seat Skew | Avg R |",
        "|---|---|---:|---|---:|---|---:|---:|",
    ]
    for k, rec in h2h.items():
        ci = rec.get("paired_ci95_pct", [0.0, 0.0])
        lines.append(
            f"| `{k}` | `{rec.get('route_label', '-')}` | {rec['games']} | `{rec['wdl']}` | "
            f"**{rec['wr_pct']:.2f}%** | `[{ci[0]:.2f}, {ci[1]:.2f}]%` | `{rec['seat_skew_pp']:+.2f} pp` | {rec['avg_round']:.1f} |"
        )

    lines.extend([
        "",
        "## 4. Step 3 — `TRAIN_R14` & `OOD25` Spotlight Breakdown",
        "",
        f"- **`TRAIN_R14`:** `{mm['train_r14_mean_wr']:.2f}%` (worst `{mm['train_r14_worst_map']}` = `{mm['train_r14_worst_wr']:.1f}%`)",
        f"- **`OOD25` Native:** `{mm['ood25_mean_wr']:.2f}%` (`OOD9` = `{mm['ood9_mean_wr']:.2f}%`, `OOD24` excl. `indoor_pools` = `{mm['ood24_excl_indoor_pools_mean_wr']:.2f}%`, `OOD24 < 21.8` = `{mm['ood24_lt_21_8_mean_wr']:.2f}%`)",
        f"- **`OOD25` w/ `main_c8` (`92.0%`) on `indoor_pools`:** **`{mm['ood25_with_main_c8_indoor_pools_wr']:.2f}%`**",
        "",
        "| Spotlight OOD25 Map | Native `s21_midmap` WR |",
        "|---|---:|",
    ])
    for m_slug in OOD25_SPOTLIGHT_MAPS:
        lines.append(f"| `{m_slug}` | **{float(mm['spotlight_ood25'].get(m_slug, 0.0)):.1f}%** |")

    lines.extend([
        "",
        f"## 5. Step 4 — Fresh `{rt['updates']}u` `mode=0` Red-Team (`rt_midmap_s1_main`)",
        "",
        "| Iterate / Route | Games | W-D-L | Attacker WR | Paired 95% CI | Wilson 95% CI | Seat Skew | Avg R |",
        "|---|---:|---|---:|---|---|---:|---:|",
    ])
    for it_lbl, rec in rt["iterates"].items():
        pci = rec["paired_ci95_pct"]
        wci = rec["wilson_ci95_pct"]
        lines.append(
            f"| `Other-19` (`{it_lbl}`) | {rec['games']} | `{rec['wdl']}` | **{rec['wr_pct']:.2f}%** | "
            f"`[{pci[0]:.2f}, {pci[1]:.2f}]%` | `[{wci[0]:.2f}, {wci[1]:.2f}]%` | `{rec['seat_skew_pp']:+.2f} pp` | {rec['avg_round']:.1f} |"
        )
    for r_lbl in ("short_mid", "mid_long"):
        rec = rt["route_breakdown"][r_lbl]
        pci = rec["paired_ci95_pct"]
        wci = rec["wilson_ci95_pct"]
        lines.append(
            f"| **`best.pt` on `{r_lbl}`** | {rec['games']} | `{rec['wdl']}` | **{rec['wr_pct']:.2f}%** | "
            f"`[{pci[0]:.2f}, {pci[1]:.2f}]%` | `[{wci[0]:.2f}, {wci[1]:.2f}]%` | `{rec['seat_skew_pp']:+.2f} pp` | {rec['avg_round']:.1f} |"
        )

    lines.extend([
        "",
        "## 6. Step 5 — Disk Hygiene",
        "",
        f"- Kept release checkpoint: `{summary['release_ckpt']}` + best red-team attacker `{rt['best_ckpt']}`",
        f"- Pruned `{dh['pruned_files']}` intermediate files (`{dh['pruned_gb']:.2f} GB`); "
        f"C: free `{dh['c_drive_free_gb_start']:.2f} GB -> {dh['c_drive_free_gb_end']:.2f} GB`.",
        "",
    ])
    return "\n".join(lines)


# =============================================================================
# Step 0 Setup & Main Pipeline
# =============================================================================

def setup_step0(
    *,
    ckpt_root: Path,
    log_root: Path,
    campaign_log: Path,
    include_synth_dual_lane: Optional[bool],
    data_dir: str = "data",
) -> Dict[str, Any]:
    free_gb = _c_free_gb()
    map_pool = build_midmap_train_pool(
        maps_dir=str(Path(data_dir) / "maps"),
        include_synth_dual_lane=include_synth_dual_lane,
    )
    pool_dir = ckpt_root / "pool_midmap_18"
    pfsp_init_path = log_root / "pfsp_init_weights_s21_midmap.json"
    sparring_pool = assemble_midmap_sparring_pool(
        pool_dir=pool_dir,
        pfsp_init_path=pfsp_init_path,
    )
    _log(
        f"Step 0 ready | C: free={free_gb:.2f} GB | map_slots={map_pool['total_slots']} "
        f"unique_maps={map_pool['unique_maps']} (synth_dual_lane={map_pool['synth_dual_lane_included']}) "
        f"ood25_leak={len(map_pool['leak_audit']['offending_slugs'])} | "
        f"pool_midmap_18={sparring_pool['pool_count']} (optional_s20={sparring_pool['optional_s20_included']}) | "
        f"PFSP validated STRICT (nash_adapt, cap={PFSP_SINGLE_CAP}): "
        f"rt_default_s1_main={sparring_pool['weights']['rt_default_s1_main']:.4f} (#1), "
        f"shares={sparring_pool['category_shares_pct']}",
        campaign_log,
    )
    return {
        "c_free_gb_start": free_gb,
        "map_pool": map_pool,
        "sparring_pool": sparring_pool,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="S21 Mid-Map Specialist Training & Certification Orchestrator."
    )
    ap.add_argument("--dry-run", action="store_true", help="Build pool, validate zero-leakage & PFSP JSON, print train_v5 CLI, and exit 0.")
    ap.add_argument("--init-ckpt", type=str, default=DEFAULT_INIT_CKPT_REL, help="Warm-start checkpoint (default: main_s18_search_v6.pt; overridable to s20).")
    ap.add_argument(
        "--include-synth-dual-lane",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Append 1 slot each of synth_split_horiz.toml & synth_split_vert.toml (defaults to True iff both exist).",
    )
    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--redteam-updates", type=int, default=DEFAULT_REDTEAM_UPDATES)
    ap.add_argument("--ckpt-root", type=str, default=DEFAULT_CKPT_ROOT_REL)
    ap.add_argument("--log-root", type=str, default=DEFAULT_LOG_ROOT_REL)
    ap.add_argument("--report-path", type=str, default=DEFAULT_REPORT_REL)
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--skip-prune", action="store_true")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))

    t_campaign_start = time.perf_counter()
    ckpt_root = _resolve_repo_path(args.ckpt_root)
    log_root = _resolve_repo_path(args.log_root)
    report_path = _resolve_repo_path(args.report_path)
    init_ckpt = _resolve_repo_path(args.init_ckpt)
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"--init-ckpt not found: {init_ckpt}")

    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    # =========================================================================
    # STEP 0 — Zero-Leakage Mid-Map Pool, Sparring Hardlinks & PFSP Validation
    # =========================================================================
    step0 = setup_step0(
        ckpt_root=ckpt_root,
        log_root=log_root,
        campaign_log=campaign_log,
        include_synth_dual_lane=args.include_synth_dual_lane,
        data_dir=args.data_dir,
    )
    map_pool = step0["map_pool"]
    sparring_pool = step0["sparring_pool"]
    slot_paths: List[str] = map_pool["slot_paths"]
    pool_dir = Path(sparring_pool["pool_dir"])
    pfsp_init_path = Path(sparring_pool["pfsp_init_path"])

    train_dir = ckpt_root / "main_s21_midmap_run"
    train_log = log_root / "train_main_s21_midmap.log"
    main_release = ckpt_root / "main_s21_midmap.pt"

    train_cmd = build_train_s21_midmap_cmd(
        slot_paths=slot_paths,
        init_ckpt=init_ckpt,
        pool_dir=pool_dir,
        pfsp_init_path=pfsp_init_path,
        save_dir=train_dir,
        log_file=train_log,
        updates=int(args.updates),
        seed=int(args.seed),
        data_dir=args.data_dir,
    )

    if args.dry_run:
        # Strict pre-flight invariant checks (CPU-only, zero GPU!)
        assert map_pool["leak_audit"]["ok"] is True
        assert len(map_pool["leak_audit"]["offending_slugs"]) == 0
        assert map_pool["other19_slots"] == 32
        assert map_pool["reserve6_slots"] == 6
        assert abs(sum(sparring_pool["weights"].values()) - 1.0) < 1e-6
        assert abs(sparring_pool["weights"]["rt_default_s1_main"] - 0.22) < 1e-6
        assert abs(sparring_pool["category_shares_pct"]["hard_midmap_exploiters_pct"] - 48.0) < 1e-2
        assert abs(sparring_pool["category_shares_pct"]["champions_pct"] - 38.0) < 1e-2
        assert abs(sparring_pool["category_shares_pct"]["short_map_rush_guards_pct"] - 14.0) < 1e-2
        assert "--forbid-subbrf-farm-p2" not in train_cmd
        assert "--reset-ace-p2-crater-lift" not in train_cmd
        assert "--reset-critic-farm-inc-res-only" not in train_cmd
        assert "--reset-critic-farm-residuals-init" not in train_cmd
        assert "--fork-stages-json" not in train_cmd
        assert "--fork-archive" not in train_cmd
        assert "--pfsp-regime-scoped" not in train_cmd
        assert "--pfsp-init-weights-json" in train_cmd
        assert "--search-probe-ptr" in train_cmd
        assert "--force-macro-probe" in train_cmd
        # Re-read PFSP JSON from disk and validate strictly with load_and_validate_pfsp_init_weights
        reloaded_pfsp = json.loads(pfsp_init_path.read_text(encoding="utf-8"))
        load_and_validate_pfsp_init_weights(
            reloaded_pfsp,
            league_names=sparring_pool["pool_names"],
            default_single_cap=PFSP_SINGLE_CAP,
            default_regime_scoped=False,
            allow_unknown_keys=False,
            pfsp_mode="nash_adapt",
        )
        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": step0["c_free_gb_start"],
            "init_ckpt": str(init_ckpt),
            "updates": int(args.updates),
            "seed": int(args.seed),
            "redteam_updates": int(args.redteam_updates),
            "map_pool": {
                "total_slots": map_pool["total_slots"],
                "unique_maps": map_pool["unique_maps"],
                "other19_slots": map_pool["other19_slots"],
                "reserve6_slots": map_pool["reserve6_slots"],
                "synth_dual_lane_available": map_pool["synth_dual_lane_available"],
                "synth_dual_lane_included": map_pool["synth_dual_lane_included"],
                "synth_dual_lane_paths": map_pool["synth_dual_lane_paths"],
                "ood25_leakage": len(map_pool["leak_audit"]["offending_slugs"]),
            },
            "sparring_pool": {
                "pool_dir": sparring_pool["pool_dir"],
                "pool_count": sparring_pool["pool_count"],
                "optional_s20_included": sparring_pool["optional_s20_included"],
                "category_shares_pct": sparring_pool["category_shares_pct"],
                "pfsp_init_path": sparring_pool["pfsp_init_path"],
                "weights_sorted": sorted(sparring_pool["weights"].items(), key=lambda kv: kv[1], reverse=True),
            },
            "train_v5_cli": train_cmd,
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {
        "c_free_gb": step0["c_free_gb_start"],
        "total_slots": map_pool["total_slots"],
        "unique_maps": map_pool["unique_maps"],
        "pool_count": sparring_pool["pool_count"],
        "synth_dual_lane_included": map_pool["synth_dual_lane_included"],
    })

    # =========================================================================
    # STEP 1 — Train checkpoints_s21_midmap/main_s21_midmap.pt (500u Search v8)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    if not _done_marker(log_root, "step1_train").is_file() or not main_release.is_file():
        _log(
            f"=== STEP 1: Training main_s21_midmap ({args.updates}u, mode=35, N=256, T=256, "
            f"max_ticks=32000, H=144 Search v8, Unified PFSP pool_midmap_18) ===",
            campaign_log,
        )
        t_wall = _run_cmd(train_cmd, label="train:main_s21_midmap")
        src_final = train_dir / f"ckpt_u{int(args.updates)}.pt"
        if not src_final.is_file():
            src_final = train_dir / "latest.pt"
        if not src_final.is_file():
            raise FileNotFoundError(f"Expected final checkpoint missing in {train_dir}")
        shutil.copy2(src_final, main_release)
        train_meta = {
            "updates": int(args.updates),
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": str(init_ckpt),
            "source_ckpt": str(src_final),
            "release_ckpt": str(main_release),
            "log_file": str(train_log),
            "metrics_jsonl": str(train_dir / "train_metrics.jsonl"),
        }
        _write_json_atomic(train_meta_path, train_meta)
        _mark_done(log_root, "step1_train", {"wall_s": t_wall, "release_ckpt": str(main_release)})

    search_telem = parse_s21_search_telemetry(
        train_log,
        metrics_jsonl=(train_dir / "train_metrics.jsonl"),
        updates=int(args.updates),
    )
    train_meta["search_telemetry"] = search_telem
    train_meta["nan_lines"] = search_telem["nan_lines"]
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Step 1 complete: wall={train_meta.get('wall_s')}s | "
        f"search_rounds={search_telem['count']} | "
        f"Q_spread={search_telem.get('q_spread_mean_avg')} (max {search_telem.get('q_spread_max_overall')}) | "
        f"KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} | "
        f"PtrKL={search_telem.get('ptr_kl_before_avg')}->{search_telem.get('ptr_kl_after_avg')} | "
        f"PFSP_rot={search_telem['pfsp_rotations']} (uniq={search_telem['pfsp_unique_opp_count']}) | "
        f"NaNs={search_telem['nan_lines']}",
        campaign_log,
    )
    if search_telem["nan_lines"] != 0:
        raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) detected in {train_log}!")

    # =========================================================================
    # STEP 2 — Direct Mirrored H2H (rt_default_s1_main, audit_s1_main_s19, s16..s19)
    # =========================================================================
    maps_dir_str = str(Path(args.data_dir) / "maps")
    other19_paths = resolve_map_paths(OTHER_19_MAPS, maps_dir=maps_dir_str)
    short_mid_paths = resolve_map_paths(SHORT_MID_OTHER19_MAPS, maps_dir=maps_dir_str)
    mid_long_paths = resolve_map_paths(MID_LONG_OTHER19_MAPS, maps_dir=maps_dir_str)

    direct_h2h_path = log_root / "step2_direct_h2h.json"
    if _done_marker(log_root, "step2_direct_h2h").is_file() and direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log(
            "=== STEP 2: Direct Mirrored H2H vs rt_default_s1_main (200g Other-19), "
            "audit_s1_main_s19 (200g), and s16/s17/s18/s19 on short_mid & mid_long ===",
            campaign_log,
        )
        rt_default_ckpt = REPO_ROOT / "checkpoints_portfolio_v1/rt_default_s1_main/best.pt"
        aud_s19_ckpt = REPO_ROOT / "checkpoints_portfolio_v1/pool_47/audit_s1_main_s19.pt"
        aud_s18_ckpt = REPO_ROOT / "checkpoints_portfolio_v1/pool_47/audit_s1_main_s18.pt"

        route_tags: Dict[str, str] = {}
        pairs: List[Dict[str, Any]] = [
            # Exploiters attacking s21_midmap (A = attacker, B = s21_midmap; LOWER A WR is better!)
            {"label": "rt_default_s1_main_vs_s21_other19", "ckpt_a": str(rt_default_ckpt), "ckpt_b": str(main_release), "map_paths": other19_paths, "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": int(args.seed) + 101},
            {"label": "rt_default_s1_main_vs_s21_short_mid", "ckpt_a": str(rt_default_ckpt), "ckpt_b": str(main_release), "map_paths": short_mid_paths, "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": int(args.seed) + 102},
            {"label": "rt_default_s1_main_vs_s21_mid_long", "ckpt_a": str(rt_default_ckpt), "ckpt_b": str(main_release), "map_paths": mid_long_paths, "n_games": 160, "batch_size": 80, "max_ticks": 28000, "seed": int(args.seed) + 103},
            {"label": "audit_s1_main_s19_vs_s21_other19", "ckpt_a": str(aud_s19_ckpt), "ckpt_b": str(main_release), "map_paths": other19_paths, "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": int(args.seed) + 104},
            {"label": "audit_s1_main_s18_vs_s21_other19", "ckpt_a": str(aud_s18_ckpt), "ckpt_b": str(main_release), "map_paths": other19_paths, "n_games": 120, "batch_size": 120, "max_ticks": 28000, "seed": int(args.seed) + 105},
        ]
        route_tags.update({
            "rt_default_s1_main_vs_s21_other19": "other19",
            "rt_default_s1_main_vs_s21_short_mid": "short_mid",
            "rt_default_s1_main_vs_s21_mid_long": "mid_long",
            "audit_s1_main_s19_vs_s21_other19": "other19",
            "audit_s1_main_s18_vs_s21_other19": "other19",
        })
        opt_s20_audit = REPO_ROOT / OPTIONAL_S20_AUDIT_REL
        if opt_s20_audit.is_file():
            pairs.append({
                "label": "audit_s1_main_s20_vs_s21_other19",
                "ckpt_a": str(opt_s20_audit),
                "ckpt_b": str(main_release),
                "map_paths": other19_paths,
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": int(args.seed) + 106,
            })
            route_tags["audit_s1_main_s20_vs_s21_other19"] = "other19"

        # s21_midmap vs champions (A = s21_midmap, B = champion; HIGHER A WR is better!)
        champ_targets: List[Tuple[str, Path]] = [
            (tag, REPO_ROOT / rel) for tag, rel in CHAMPION_CKPTS_REL.items()
        ]
        opt_s20_main = REPO_ROOT / OPTIONAL_S20_CKPT_REL
        if opt_s20_main.is_file():
            champ_targets.append(("s20", opt_s20_main))

        for c_i, (c_tag, c_path) in enumerate(champ_targets):
            if not c_path.is_file():
                raise FileNotFoundError(f"Missing champion checkpoint ({c_tag}): {c_path}")
            for r_i, (r_lbl, r_maps, ng, bs) in enumerate((
                ("other19", other19_paths, 200, 100),
                ("short_mid", short_mid_paths, 120, 120),
                ("mid_long", mid_long_paths, 160, 80),
            )):
                lbl = f"s21_vs_{c_tag}_{r_lbl}"
                pairs.append({
                    "label": lbl,
                    "ckpt_a": str(main_release),
                    "ckpt_b": str(c_path),
                    "map_paths": r_maps,
                    "n_games": ng,
                    "batch_size": bs,
                    "max_ticks": 28000,
                    "seed": int(args.seed) + 200 + c_i * 10 + r_i,
                })
                route_tags[lbl] = r_lbl

        direct_h2h = run_h2h_chunked(
            pairs,
            work_dir=log_root / "h2h",
            tag="step2_direct",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        for lbl, rec in direct_h2h.items():
            rec["route_label"] = route_tags.get(lbl, "other19")
        _write_json_atomic(direct_h2h_path, direct_h2h)
        _mark_done(log_root, "step2_direct_h2h", {"keys": list(direct_h2h.keys())})

    _log(
        f"Step 2 Direct H2H: rt_default_s1_main={direct_h2h['rt_default_s1_main_vs_s21_other19']['wr_pct']:.2f}% "
        f"(short_mid={direct_h2h['rt_default_s1_main_vs_s21_short_mid']['wr_pct']:.2f}%, "
        f"mid_long={direct_h2h['rt_default_s1_main_vs_s21_mid_long']['wr_pct']:.2f}%) | "
        f"audit_s1_s19={direct_h2h['audit_s1_main_s19_vs_s21_other19']['wr_pct']:.2f}% | "
        + " | ".join(
            f"vs {c} [O19={direct_h2h[f's21_vs_{c}_other19']['wr_pct']:.1f}% "
            f"SM={direct_h2h[f's21_vs_{c}_short_mid']['wr_pct']:.1f}% "
            f"ML={direct_h2h[f's21_vs_{c}_mid_long']['wr_pct']:.1f}%]"
            for c in ("s16", "s17", "s18", "s19")
        ),
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Full TRAIN_R14 (50g/map) & OOD25 (50g/map) + Spotlight Report
    # =========================================================================
    mm_json_path = log_root / "eval_multimap_s21_midmap.json"
    if not _done_marker(log_root, "step3_multimap").is_file() or not mm_json_path.is_file():
        _log("=== STEP 3: TRAIN_R14 + OOD25 (--ood-games 50, --max-ticks 28000) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                "--ckpts", f"main_s21_midmap={main_release}",
                "--suites", "train_r14,ood25",
                "--ood-games", "50",
                "--batch-size", "128",
                "--max-ticks", "28000",
                "--data-dir", args.data_dir,
                "--seed", str(int(args.seed) + 301),
                "--out-json", str(mm_json_path),
                "--out-md", str(log_root / "eval_multimap_s21_midmap.md"),
            ],
            log_path=log_root / "eval_multimap_s21_midmap.log",
            label="multimap:main_s21_midmap",
        )
        _mark_done(log_root, "step3_multimap", {"out_json": str(mm_json_path)})

    mm_raw = json.loads(mm_json_path.read_text(encoding="utf-8"))
    mm_summary = summarize_multimap_eval(mm_raw)
    ood_per_map = ((((mm_raw.get("subjects") or [{}])[0]).get("suites") or {}).get("ood25") or {}).get("per_map") or {}
    ood_wr_by_map: Dict[str, float] = {
        m_slug: round(float(((ood_per_map.get(m_slug) or {}).get("combined") or {}).get("wr_pct", 0.0)), 2)
        for m_slug in OOD25
    }
    spotlight_ood = {m_slug: ood_wr_by_map.get(m_slug, 0.0) for m_slug in OOD25_SPOTLIGHT_MAPS}
    ood24_vals = [ood_wr_by_map[m] for m in OOD25 if m != "indoor_pools"]
    ood24_excl_ip_mean = round(sum(ood24_vals) / max(len(ood24_vals), 1), 2)
    ood25_with_c8_mean = round((sum(ood24_vals) + MAIN_C8_INDOOR_POOLS_WR) / float(len(OOD25)), 2)
    ood24_lt_21_8_vals = [ood_wr_by_map[m] for m in OOD24_LT_21_8_MAPS if m in ood_wr_by_map]
    ood24_lt_21_8_mean = round(sum(ood24_lt_21_8_vals) / max(len(ood24_lt_21_8_vals), 1), 2)

    mm_summary.update({
        "spotlight_ood25": spotlight_ood,
        "ood25_per_map_wr": ood_wr_by_map,
        "ood24_excl_indoor_pools_mean_wr": ood24_excl_ip_mean,
        "ood25_with_main_c8_indoor_pools_wr": ood25_with_c8_mean,
        "ood24_lt_21_8_mean_wr": ood24_lt_21_8_mean,
    })
    _log(
        f"Step 3 MultiMap: TRAIN_R14={mm_summary['train_r14_mean_wr']:.2f}% "
        f"(worst {mm_summary['train_r14_worst_map']} {mm_summary['train_r14_worst_wr']:.1f}%) | "
        f"OOD25 native={mm_summary['ood25_mean_wr']:.2f}% | "
        f"OOD25 w/ main_c8(92%)={ood25_with_c8_mean:.2f}% | OOD24<21.8={ood24_lt_21_8_mean:.2f}% | "
        + ", ".join(f"{m}={spotlight_ood[m]:.1f}%" for m in OOD25_SPOTLIGHT_MAPS),
        campaign_log,
    )

    # =========================================================================
    # STEP 4 — Fresh 500u mode=0 (512/512, ZERO Bots!) `rt_midmap_s1_main`
    # =========================================================================
    target_dir = ckpt_root / "target_main_s21_midmap"
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("*.pt"):
        if old.name != "main_s21_midmap.pt":
            old.unlink()
    _link_or_copy(main_release, target_dir / "main_s21_midmap.pt")

    rt_eval_path = log_root / "step4_rt_midmap_s1_main.json"
    rt_dir = ckpt_root / "rt_midmap_s1_main"
    rt_log = log_root / "train_rt_midmap_s1_main.log"
    rt_best_pt = rt_dir / "best.pt"
    rt_updates = int(args.redteam_updates)
    rt_milestones = _iterate_milestones(rt_updates, step=100)

    if _done_marker(log_root, "step4_redteam").is_file() and rt_eval_path.is_file():
        rt_summary = json.loads(rt_eval_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 4: Fresh {rt_updates}u mode=0 (512/512, ZERO bots!) rt_midmap_s1_main "
            f"across 19 default maps ({', '.join(f'u{u}' for u in rt_milestones)}) ===",
            campaign_log,
        )
        rt_wall_s = 0.0
        final_it_pt = rt_dir / f"ckpt_u{rt_updates}.pt"
        if not rt_best_pt.is_file() and not final_it_pt.is_file():
            rt_cmd = build_redteam_midmap_cmd(
                map_paths=other19_paths,
                init_ckpt=main_release,
                target_dir=target_dir,
                save_dir=rt_dir,
                log_file=rt_log,
                updates=rt_updates,
                seed=int(args.seed) + 1000,
                max_ticks=28000,
                data_dir=args.data_dir,
            )
            rt_wall_s = _run_cmd(rt_cmd, label=f"redteam:rt_midmap_s1_main:{rt_updates}u")
            _log(f"[rt_midmap_s1_main] Training finished in {rt_wall_s:.1f}s", campaign_log)

        iter_paths: Dict[str, Path] = {}
        iter_pairs: List[Dict[str, Any]] = []
        for idx, u in enumerate(rt_milestones):
            p_u = rt_dir / f"ckpt_u{u}.pt"
            if not p_u.is_file() and u == rt_updates and (rt_dir / "latest.pt").is_file():
                p_u = rt_dir / "latest.pt"
            if not p_u.is_file():
                raise FileNotFoundError(f"Missing rt_midmap_s1_main iterate checkpoint: {p_u}")
            it_lbl = f"u{u}"
            iter_paths[it_lbl] = p_u
            iter_pairs.append({
                "label": f"rt_midmap:{it_lbl}",
                "ckpt_a": str(p_u),
                "ckpt_b": str(main_release),
                "map_paths": other19_paths,
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": int(args.seed) + 2000 + idx,
            })

        rt_h2h = run_h2h_chunked(
            iter_pairs,
            work_dir=log_root / "h2h",
            tag="step4_rt_other19",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        iter_map = {f"u{u}": rt_h2h[f"rt_midmap:u{u}"] for u in rt_milestones}
        best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
        shutil.copy2(iter_paths[best_it], rt_best_pt)

        # Evaluate best.pt separately on short_mid (120g) and mid_long (160g) routes!
        route_pairs = [
            {
                "label": "short_mid",
                "ckpt_a": str(rt_best_pt),
                "ckpt_b": str(main_release),
                "map_paths": short_mid_paths,
                "n_games": 120,
                "batch_size": 120,
                "max_ticks": 28000,
                "seed": int(args.seed) + 2501,
            },
            {
                "label": "mid_long",
                "ckpt_a": str(rt_best_pt),
                "ckpt_b": str(main_release),
                "map_paths": mid_long_paths,
                "n_games": 160,
                "batch_size": 80,
                "max_ticks": 28000,
                "seed": int(args.seed) + 2502,
            },
        ]
        route_h2h = run_h2h_chunked(
            route_pairs,
            work_dir=log_root / "h2h",
            tag="step4_rt_routes",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )

        rt_summary = {
            "name": "rt_midmap_s1_main",
            "mode": 0,
            "updates": rt_updates,
            "seed": int(args.seed) + 1000,
            "max_ticks": 28000,
            "train_wall_s": rt_wall_s,
            "train_curve": _parse_train_curve(rt_log),
            "iterates": iter_map,
            "best_iterate": best_it,
            "best_ckpt": str(rt_best_pt),
            "best_wr_pct": float(iter_map[best_it]["wr_pct"]),
            "best_wdl": str(iter_map[best_it]["wdl"]),
            "best_paired_ci95_pct": iter_map[best_it]["paired_ci95_pct"],
            "best_wilson_ci95_pct": iter_map[best_it]["wilson_ci95_pct"],
            "best_seat_skew_pp": float(iter_map[best_it]["seat_skew_pp"]),
            "best_avg_round": float(iter_map[best_it]["avg_round"]),
            "route_breakdown": route_h2h,
        }
        _write_json_atomic(rt_eval_path, rt_summary)
        _mark_done(log_root, "step4_redteam", {
            "best_iterate": best_it,
            "best_wr_pct": rt_summary["best_wr_pct"],
            "short_mid_wr_pct": route_h2h["short_mid"]["wr_pct"],
            "mid_long_wr_pct": route_h2h["mid_long"]["wr_pct"],
        })

    _log(
        f"Step 4 Fresh Red-Team: Other-19 best={rt_summary['best_wr_pct']:.2f}% ({rt_summary['best_iterate']}, {rt_summary['best_wdl']}) | "
        f"short_mid={rt_summary['route_breakdown']['short_mid']['wr_pct']:.2f}% | "
        f"mid_long={rt_summary['route_breakdown']['mid_long']['wr_pct']:.2f}% (target <= {TARGET_FRESH_RT_MAX_WR:.1f}%)",
        campaign_log,
    )

    # =========================================================================
    # STEP 5 — Disk Cleanup, summary.json & docs/s21_midmap_specialist_report.md
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_dir.is_dir():
            for f in target_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_dir, ignore_errors=True)
        if train_dir.is_dir() and main_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        if rt_dir.is_dir() and rt_best_pt.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in rt_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)

    summary: Dict[str, Any] = {
        "schema": "v5_s21_midmap_specialist_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "seed": int(args.seed),
        "updates": int(args.updates),
        "redteam_updates": rt_updates,
        "init_ckpt": str(init_ckpt),
        "release_ckpt": str(main_release),
        "step0_setup": step0,
        "step1_training": train_meta,
        "step2_direct_h2h": direct_h2h,
        "step3_multimap_eval": mm_summary,
        "step4_fresh_redteam": rt_summary,
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb_start": step0["c_free_gb_start"],
            "c_drive_free_gb_end": c_free_end,
        },
    }
    summary["scorecard"] = evaluate_s21_midmap_scorecard(summary)

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_s21_midmap_report(summary), encoding="utf-8")
    _mark_done(log_root, "step5_finalize", {
        "summary_json": str(summary_path),
        "report_md": str(report_path),
        "all_targets_passed": summary["scorecard"]["all_targets_passed"],
    })

    sc = summary["scorecard"]
    _log(
        f"=== S21 MID-MAP SPECIALIST CERTIFICATION COMPLETE === "
        f"wall={total_wall_s:.1f}s | rt_default={sc['crush_rt_default_s1_main']['attacker_wr_pct']:.2f}% | "
        f"fresh_rt(O19/SM/ML)={sc['fresh_500u_mode0_redteam']['other19_best_wr_pct']:.2f}%/"
        f"{sc['fresh_500u_mode0_redteam']['short_mid_wr_pct']:.2f}%/"
        f"{sc['fresh_500u_mode0_redteam']['mid_long_wr_pct']:.2f}% | "
        f"TRAIN_R14={sc['core_benchmarks']['train_r14_wr_pct']:.2f}% | "
        f"OOD25(w/c8)={sc['core_benchmarks']['ood25_with_main_c8_wr_pct']:.2f}% "
        f"(native={sc['core_benchmarks']['ood25_native_wr_pct']:.2f}%, IP={sc['core_benchmarks']['indoor_pools_native_wr_pct']:.1f}%) | "
        f"ALL_PASS={sc['all_targets_passed']} | pruned={pruned_files} ({summary['disk_hygiene']['pruned_gb']:.2f} GB) "
        f"C: free={c_free_end:.2f} GB -> {summary_path} & {report_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
