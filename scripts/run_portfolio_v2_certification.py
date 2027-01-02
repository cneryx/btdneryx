"""
Portfolio v2 Master Certification & Conditional Promotion Orchestrator
(`scripts/run_portfolio_v2_certification.py` — Track N).

One-command resumable pipeline that auto-discovers all completed Wave-2 specialists
(`s21_long4`, `s21_offside`, `s21_midmap`) alongside existing champions (`s16..s20` +
`main_c8`), builds the clean 5-route principled geometric Portfolio v2 router (ZERO OOD
map-name overfitting!), runs full Dual-Layer certification (`500u` `mode=0` red-team,
core benchmarks, Direct H2H vs Portfolio v1 & every single champion, CPU-only 66-map
`verify_btdb_live_release.py`), and conditionally promotes `DEFAULT_V5_RELEASE_ROUTER`
in `btdb_live/run_live.py` ONLY upon strict dominance + `--allow-promote`.

Clean 5-Route Principled Geometric Architecture (66/66 maps, ZERO OOD overfitting):
  1. `offside`         (`slug == "offside"`, 1 map):
       Multi-constraint minimax LP (`solve_route_minimax_lp`) over `{s16, s18, s19, s20,
       [s21_offside]}` against the expanded frozen Offside pool (`pool_55+` including ALL
       `s20`, `portfolio_v1`, and `s21` red-team/audit checkpoints), constrained to
       `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 99.0%`, `M4_worst >= 82.0%`,
       `worst_rusher <= 40.0%` (with clean ordered fallback audit if pre-Wave-2).
  2. `dual_ai_short`   (`num_ai_lanes >= 2 AND ai_sep_min >= 50.0px`, 1 map = `indoor_pools`):
       `main_c8` (`92.0%` verified 100g WR, `+6.0pp` over `main_c11`), OR `s21_midmap`
       if `s21_midmap` natively beats `main_c8` (`> 92.0%`) on `indoor_pools`.
  3. `long_endurance`  (`sent_rbs >= 21.8 AND ai_rbs >= 19.0`, 12 maps):
       `battle_park, battle_river, bloon_circles, bloonarius, concrete_alley, in_ruins,
       marsh, mondrian, race_track, roadblock, treasure_hunt, vortex`.
       Minimax LP over `{s19, [s21_long4], [s20]}` against ALL frozen Long-4 endurance
       breakers (`long4_endurance`, `RT_s17..s21`) with Gate-4 endurance capability guards.
  4. `mid_long`        (`sent_rbs >= 17.5` excluding `long_endurance`, 22 maps) &
  5. `short_mid`       (`sent_rbs < 17.5` excluding `offside`/`dual_ai_short`, 30 maps):
       Minimax LP over `{s16, s17, s18, s19, s20, [s21_midmap]}` against top-20 MM24
       threats + `rt_default_s1_main` + `[rt_midmap_s1_main]`, enforcing
       `TRAIN_R14 >= 99.0%` & `OOD25 >= 98.5%` (target `>= 99.0%`).

Resumable Steps (`.done_*.json` markers under `logs/portfolio_v2/`):
  - Step 0: Dynamic candidate & pool discovery + 66-map geometric partitioning audit.
  - Step 1: Fill ONLY missing payoff matrix cells across all active routes, solve optimal
            5-route Portfolio v2 minimax LPs, export `logs/portfolio_v2/deploy_router_portfolio_v2.json`
            via `build_geometric_router_spec`, & verify CPU RAM deduplication.
  - Step 2: Attack EVERY route whose deployed weights changed vs already-certified `500u`
            `mode=0` specialist audits with fresh `500u` `mode=0` (`512/512`, ZERO bots!)
            exploiters (`rt_v2_off_s3_rush`, `rt_v2_off_s2_cross`, `rt_v2_off_s1_main`,
            `rt_v2_long4_endurance @ 48k`, `rt_v2_default_s1_main`), reusing exact
            apples-to-apples `500u` `mode=0` specialist certs when weights match.
  - Step 3: Core benchmarks (`TRAIN_R14`, `OOD25`, `Offside Full` expectation + direct
            mixed-rollout verify), Direct H2H (`Portfolio v2` vs `Portfolio v1` AND vs
            every single champion), widened `evaluate_dual_layer_verdict` +
            `compare_portfolios_from_summaries`.
  - Step 4: CPU-only `scripts/verify_btdb_live_release.py` (`5/5 PASS`, `66/66`, `52/52`,
            `max_live_obs_diff == 0.0`, `lategame_max_live_obs_diff == 0.0`,
            `mask_mismatches == 0`) + RAM RSS deduplication check.
  - Step 5: Strict Dominance Promotion Gate (`PROMOTE_V2` ONLY if ALL 5 Dual-Layer Gates
            PASS AND Portfolio v2 strictly dominates Portfolio v1 on worst-case `mode=0`
            exploitability + `OOD25` + `TRAIN_R14` + direct H2H): updates
            `DEFAULT_V5_RELEASE_ROUTER` in `btdb_live/run_live.py` if `--allow-promote`
            and runs ALL 10+ CPU `btdb_live` test suites (auto-reverting on any failure).
  - Step 6: Disk cleanup (keep `best.pt` only), `logs/portfolio_v2/summary.json`, and
            `docs/portfolio_v2_certification_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np

try:
    import tomllib as _toml_loader  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as _toml_loader  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import OOD25, TRAIN_R14_SET, resolve_map_paths
from scripts.build_portfolio_v2 import (
    _effective_support,
    _shannon_entropy,
    _solve_lp,
    build_geometric_router_spec,
    classify_attackers_by_role,
    compare_portfolios_from_summaries,
    load_all_map_geometries,
    matrix_dict_to_array,
    solve_route_minimax_lp,
)
from scripts.eval_verdict_utils import evaluate_dual_layer_verdict
from scripts.run_multimap_league import LONG_ENDURANCE_MAPS, validate_training_pool
from scripts.run_phase2_search_v3_graduation import _pack_verify
from scripts.run_phase2_search_v5 import (
    LONG4_ARCHIVE_REL,
    LONG4_SLUGS,
    OFFSIDE_MAP_REL,
    _c_free_gb,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    build_redteam_cmd,
    run_h2h_worker,
)
from scripts.run_portfolio_v1_certification import (
    CROSS_INIT_REL,
    M4_WORST_CKPT_REL,
    RUSH_INIT_REL,
    _get_process_rss_mb,
    combine_weighted_h2h,
    compute_exact_nash_raw_weights,
    run_mix_bot_verify_worker,
)

PY_EXE = sys.executable

# =============================================================================
# Canonical Candidate Registry, Pools & Constants
# =============================================================================

ALWAYS_CHAMPIONS: Dict[str, Dict[str, Any]] = {
    "s16": {
        "ckpt_rel": "checkpoints_phase2_v4/main_s16_search_v4.pt",
        "canonical_name": "main_s16_search_v4",
        "summary_rel": "logs/phase2_search_v4/summary.json",
        "multimap_rel": "logs/phase2_search_v4/eval_multimap_search_v4.json",
        "offside_full_rel": "logs/phase2_search_v4/eval_offside_full_search_v4.json",
        "pool_key": "pool24_h2h",
        "role": "generalist_champion",
    },
    "s17": {
        "ckpt_rel": "checkpoints_phase2_v5/main_s17_search_v5.pt",
        "canonical_name": "main_s17_search_v5",
        "summary_rel": "logs/phase2_search_v5/summary.json",
        "multimap_rel": "logs/phase2_search_v5/eval_multimap_search_v5.json",
        "offside_full_rel": "logs/phase2_search_v5/eval_offside_full_search_v5.json",
        "pool_key": "pool29_h2h",
        "role": "generalist_champion",
    },
    "s18": {
        "ckpt_rel": "checkpoints_phase2_v6/main_s18_search_v6.pt",
        "canonical_name": "main_s18_search_v6",
        "summary_rel": "logs/phase2_search_v6/summary.json",
        "multimap_rel": "logs/phase2_search_v6/eval_multimap_search_v6.json",
        "offside_full_rel": "logs/phase2_search_v6/eval_offside_full_search_v6.json",
        "pool_key": "pool35_h2h",
        "role": "generalist_champion",
    },
    "s19": {
        "ckpt_rel": "checkpoints_phase2_v7/main_s19_search_v7.pt",
        "canonical_name": "main_s19_search_v7",
        "summary_rel": "logs/phase2_search_v7/summary.json",
        "multimap_rel": "logs/phase2_search_v7/eval_multimap_search_v7.json",
        "offside_full_rel": "logs/phase2_search_v7/eval_offside_full_search_v7.json",
        "pool_key": "pool41_h2h",
        "role": "generalist_champion",
    },
    "s20": {
        "ckpt_rel": "checkpoints_phase2_v8/main_s20_search_v8.pt",
        "canonical_name": "main_s20_search_v8",
        "summary_rel": "logs/phase2_search_v8/summary.json",
        "multimap_rel": "logs/phase2_search_v8/eval_multimap_search_v8.json",
        "offside_full_rel": "logs/phase2_search_v8/eval_offside_full_search_v8.json",
        "pool_key": "pool47_h2h",
        "role": "generalist_champion",
    },
    "main_c8": {
        "ckpt_rel": "checkpoints_multimap_league/main_c8.pt",
        "canonical_name": "main_c8",
        "summary_rel": "",
        "multimap_rel": "",
        "offside_full_rel": "",
        "pool_key": "",
        "role": "dual_ai_short_rescue",
        "verified_indoor_pools_wr": 92.0,  # Track C 100g-verified (+6.0pp over main_c11=86.0%)
    },
}

OPTIONAL_WAVE2_SPECIALISTS: Dict[str, Dict[str, Any]] = {
    "s21_long4": {
        "ckpt_rel": "checkpoints_s21_long4/main_s21_long4.pt",
        "canonical_name": "main_s21_long4",
        "summary_rel": "logs/s21_long4_specialist/summary.json",
        "multimap_rel": "logs/s21_long4_specialist/eval_multimap_s21_long4.json",
        "offside_full_rel": "",
        "role": "long_endurance_specialist",
        "redteam_ckpts": (
            ("main_s21_long4_snap", "checkpoints_s21_long4/main_s21_long4.pt"),
            ("redteam_long4_endurance_s21", "checkpoints_s21_long4/redteam_long4_endurance/best.pt"),
        ),
    },
    "s21_offside": {
        "ckpt_rel": "checkpoints_s21_offside/main_s21_offside.pt",
        "canonical_name": "main_s21_offside",
        "summary_rel": "logs/s21_offside_specialist/summary.json",
        "multimap_rel": "",
        "offside_full_rel": "logs/s21_offside_specialist/eval_offside_full_main_s21_offside.json",
        "role": "offside_specialist",
        "redteam_ckpts": (
            ("main_s21_offside_snap", "checkpoints_s21_offside/main_s21_offside.pt"),
            ("rt_s21_off_s1_main", "checkpoints_s21_offside/rt_s21_s1_main/best.pt"),
            ("rt_s21_off_s2_cross", "checkpoints_s21_offside/rt_s21_s2_cross/best.pt"),
            ("rt_s21_off_s3_rush", "checkpoints_s21_offside/rt_s21_s3_rush/best.pt"),
        ),
    },
    "s21_midmap": {
        "ckpt_rel": "checkpoints_s21_midmap/main_s21_midmap.pt",
        "canonical_name": "main_s21_midmap",
        "summary_rel": "logs/s21_midmap_specialist/summary.json",
        "multimap_rel": "logs/s21_midmap_specialist/eval_multimap_s21_midmap.json",
        "offside_full_rel": "",
        "role": "midmap_specialist",
        "redteam_ckpts": (
            ("main_s21_midmap_snap", "checkpoints_s21_midmap/main_s21_midmap.pt"),
            ("rt_midmap_s1_main_s21", "checkpoints_s21_midmap/rt_midmap_s1_main/best.pt"),
        ),
    },
}

OPTIONAL_WAVE3_SPECIALISTS: Dict[str, Dict[str, Any]] = {
    "s22_long4": {
        "ckpt_rel": "checkpoints_s22_long4/main_s22_long4.pt",
        "canonical_name": "main_s22_long4",
        "summary_rel": "logs/s22_long4_polish/summary.json",
        "summary_rel_fallbacks": (
            "logs/s22_long4_specialist/summary.json",
            "logs/s22_long4_fortress/summary.json",
            "logs/s22_long4/summary.json",
        ),
        "multimap_rel": "logs/s22_long4_polish/eval_multimap_s22_long4.json",
        "multimap_rel_fallbacks": (
            "logs/s22_long4_specialist/eval_multimap_s22_long4.json",
            "logs/s22_long4_fortress/eval_multimap_s22_long4.json",
            "logs/s22_long4/eval_multimap_s22_long4.json",
        ),
        "offside_full_rel": "",
        "role": "long_endurance_specialist",
        "redteam_ckpts": (
            ("main_s22_long4_snap", "checkpoints_s22_long4/main_s22_long4.pt"),
            ("redteam_long4_endurance_s22", "checkpoints_s22_long4/redteam_long4_endurance/best.pt"),
        ),
    },
    "s22_long4_gz": {
        "ckpt_rel": "checkpoints_s22_long4_gz/main_s22_long4.pt",
        "canonical_name": "main_s22_long4_gz",
        "summary_rel": "logs/s22_long4_gz/summary.json",
        "multimap_rel": "logs/s22_long4_gz/eval_multimap_s22_long4.json",
        "offside_full_rel": "",
        "role": "long_endurance_specialist",
        "optional_variant": True,
        "redteam_ckpts": (
            ("main_s22_long4_gz", "checkpoints_s22_long4_gz/main_s22_long4.pt"),
            ("redteam_long4_endurance_s22_gz", "checkpoints_s22_long4_gz/redteam_long4_endurance/best.pt"),
        ),
    },
    "s22_offside": {
        "ckpt_rel": "checkpoints_s22_offside/main_s22_offside.pt",
        "canonical_name": "main_s22_offside",
        "summary_rel": "logs/s22_offside_fortress/summary.json",
        "summary_rel_fallbacks": (
            "logs/s22_offside_specialist/summary.json",
            "logs/s22_offside/summary.json",
        ),
        "multimap_rel": "",
        "offside_full_rel": "logs/s22_offside_fortress/eval_offside_full_main_s22_offside.json",
        "role": "offside_specialist",
        "redteam_ckpts": (
            ("main_s22_offside_snap", "checkpoints_s22_offside/main_s22_offside.pt"),
            ("rt_s22_off_s1_main", "checkpoints_s22_offside/rt_s22_s1_main/best.pt"),
            ("rt_s22_off_s2_cross", "checkpoints_s22_offside/rt_s22_s2_cross/best.pt"),
            ("rt_s22_off_s3_rush", "checkpoints_s22_offside/rt_s22_s3_rush/best.pt"),
        ),
    },
}

# Base pool_47 + s20 & portfolio_v1 red-team/audit additions -> pool_58 (+ s21 = pool_66, + rt_v2 = pool_71+!)
BASE_POOL_47_CANDIDATE_DIRS: Tuple[str, ...] = (
    "checkpoints_portfolio_v1/pool_47",
    "checkpoints_phase2_v8/pool_47",
)

S20_AND_PV1_POOL_ADDITIONS: Tuple[Tuple[str, str], ...] = (
    ("main_s20_search_v8_snap", "checkpoints_phase2_v8/main_s20_search_v8.pt"),
    ("audit_s1_main_s20", "checkpoints_phase2_v8/audit_s1_main/best.pt"),
    ("audit_s2_cross_s20", "checkpoints_phase2_v8/audit_s2_cross/best.pt"),
    ("audit_s3_rush_s20", "checkpoints_phase2_v8/audit_s3_rush/best.pt"),
    ("redteam_off100_s1_main_s20", "checkpoints_phase2_v8/redteam_off100_s1_main/best.pt"),
    ("redteam_off100_s3_rush_s20", "checkpoints_phase2_v8/redteam_off100_s3_rush/best.pt"),
    ("redteam_long4_endurance_s20", "checkpoints_phase2_v8/redteam_long4_endurance/best.pt"),
    ("rt_pv1_off_s3_rush", "checkpoints_portfolio_v1/rt_off_s3_rush/best.pt"),
    ("rt_pv1_off_s2_cross", "checkpoints_portfolio_v1/rt_off_s2_cross/best.pt"),
    ("rt_pv1_off_s1_main", "checkpoints_portfolio_v1/rt_off_s1_main/best.pt"),
    ("rt_pv1_default_s1_main", "checkpoints_portfolio_v1/rt_default_s1_main/best.pt"),
)

# Portfolio v2 fresh mode=0 red-team exploiters (auto-added into Wave-3/Portfolio v3 expanded pool!)
PV2_POOL_ADDITIONS: Tuple[Tuple[str, str], ...] = (
    ("rt_v2_off_s3_rush", "checkpoints_portfolio_v2/rt_v2_off_s3_rush/best.pt"),
    ("rt_v2_off_s2_cross", "checkpoints_portfolio_v2/rt_v2_off_s2_cross/best.pt"),
    ("rt_v2_off_s1_main", "checkpoints_portfolio_v2/rt_v2_off_s1_main/best.pt"),
    ("rt_v2_long4_endurance", "checkpoints_portfolio_v2/rt_v2_long4_endurance/best.pt"),
    ("rt_v2_default_s1_main", "checkpoints_portfolio_v2/rt_v2_default_s1_main/best.pt"),
)

# Frozen Long-4 endurance breakers (auto-includes s20, s21, rt_v2, & s22 when present)
LONG4_BREAKER_SPECS: Tuple[Tuple[str, str], ...] = (
    ("long4_endurance", "checkpoints_portfolio_v1/pool_47/long4_endurance.pt"),
    ("redteam_long4_endurance_s17", "checkpoints_portfolio_v1/pool_47/redteam_long4_endurance_s17.pt"),
    ("redteam_long4_endurance_s18", "checkpoints_portfolio_v1/pool_47/redteam_long4_endurance_s18.pt"),
    ("redteam_long4_endurance_s19", "checkpoints_portfolio_v1/pool_47/redteam_long4_endurance_s19.pt"),
    ("redteam_long4_endurance_s20", "checkpoints_phase2_v8/redteam_long4_endurance/best.pt"),
    ("redteam_long4_endurance_s21", "checkpoints_s21_long4/redteam_long4_endurance/best.pt"),
    ("rt_v2_long4_endurance", "checkpoints_portfolio_v2/rt_v2_long4_endurance/best.pt"),
    ("redteam_long4_endurance_s22", "checkpoints_s22_long4/redteam_long4_endurance/best.pt"),
    ("redteam_long4_endurance_s22_gz", "checkpoints_s22_long4_gz/redteam_long4_endurance/best.pt"),
)

# Top-20 MM24 threats + rt_default_s1_main + optional rt_midmap_s1_main_s21 + rt_v2_default_s1_main
TOP_20_MM24_BASE_THREATS: Tuple[str, ...] = (
    "rt_pv1_default_s1_main",
    "audit_s1_main_s20",
    "audit_s1_main_s19",
    "audit_s1_main_s18",
    "audit_s1_main_s17",
    "audit_s1_main_s16",
    "audit_s1_main_s15",
    "audit_s1_main_s14",
    "main_s20_search_v8_snap",
    "main_s19_search_v7_snap",
    "main_s18_search_v6_snap",
    "main_s17_search_v5_snap",
    "main_s16_search_v4_snap",
    "main_s15_search_v3_snap",
    "redteam_long4_endurance_s20",
    "redteam_long4_endurance_s19",
    "redteam_long4_endurance_s18",
    "redteam_long4_endurance_s17",
    "long4_endurance",
    "arm_b_search_v1",
)

HIGH_THREAT_OFFSIDE_200G_PREFIXES: Tuple[str, ...] = (
    "redteam_off100_",
    "rt_pv1_off_",
    "rt_s21_off_",
    "rt_v2_off_",
    "rt_s22_off_",
    "off100_s3_rush",
    "audit_s3_rush_",
    "audit_s2_cross_",
    "audit_s1_main_s20",
    "audit_s1_main_s19",
    "audit_s1_main_s18",
    "audit_s1_main_s17",
    "main_s22_",
    "main_s21_",
    "main_s20_",
    "main_s19_",
    "main_s18_",
    "main_s17_",
    "main_s16_",
)

# Canonical Portfolio v1 & v2 baseline artifacts
PORTFOLIO_V1_SUMMARY_REL = "logs/portfolio_v1/summary.json"
PORTFOLIO_V1_ROUTER_REL = "logs/portfolio_v1/deploy_router_portfolio_v1.json"
PORTFOLIO_V2_SUMMARY_REL = "logs/portfolio_v2/summary.json"
PORTFOLIO_V2_ROUTER_NAME = "deploy_router_portfolio_v2.json"
DEFAULT_PORTFOLIO_TAG = "portfolio_v2"
RUN_LIVE_REL = "btdb_live/run_live.py"

MAIN_C8_INDOOR_POOLS_WR: float = 92.0
MAIN_C11_INDOOR_POOLS_WR: float = 86.0

# 5-Route Geometric Partitioning Thresholds (66/66 maps, ZERO OOD overfitting)
DUAL_AI_SEP_MIN_PX: float = 50.0
LONG_ENDURANCE_SENT_RBS_MIN: float = 21.8
LONG_ENDURANCE_AI_RBS_MIN: float = 19.0
MID_LONG_SENT_RBS_MIN: float = 17.5

EXPECTED_5ROUTE_COUNTS: Dict[str, int] = {
    "offside": 1,
    "dual_ai_short": 1,
    "long_endurance": 12,
    "mid_long": 22,
    "short_mid": 30,
}

EXPECTED_LONG_ENDURANCE_12: Tuple[str, ...] = (
    "battle_park",
    "battle_river",
    "bloon_circles",
    "bloonarius",
    "concrete_alley",
    "in_ruins",
    "marsh",
    "mondrian",
    "race_track",
    "roadblock",
    "treasure_hunt",
    "vortex",
)

# All 10+ CPU btdb_live test suites executed on promotion verification
BTDB_LIVE_CPU_TEST_SUITES: Tuple[str, ...] = (
    "tests/test_btdb_live_readiness.py",
    "tests/test_btdb_live_r17_parity.py",
    "tests/test_btdb_live_human_match_fixes.py",
    "tests/test_btdb_live_council_step1.py",
    "tests/test_btdb_live_step4_polish.py",
    "tests/test_btdb_live_track_e_parity.py",
    "tests/test_btdb_live_match_logger.py",
    "tests/test_btdb_live_v5.py",
    "tests/test_r15_live_map_router.py",
    "tests/test_r14_eval_and_live_map_summary.py",
    "tests/test_bloon_tracker.py",
)

DEFAULT_REDTEAM_UPDATES: int = 500
SEED_PORTFOLIO_V2: int = 232000
RT_V2_SEEDS: Dict[str, int] = {
    "rt_v2_off_s3_rush": 232001,
    "rt_v2_off_s2_cross": 232002,
    "rt_v2_off_s1_main": 232003,
    "rt_v2_long4_endurance": 232004,
    "rt_v2_default_s1_main": 232005,
}


# =============================================================================
# Logging & Resumability Helpers
# =============================================================================

def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][PortfolioV2] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _done_marker(log_root: Path, name: str) -> Path:
    return log_root / f".done_{name}.json"


def _mark_done(log_root: Path, name: str, meta: Optional[Dict[str, Any]] = None) -> None:
    _write_json_atomic(_done_marker(log_root, name), {"done_utc": _utc_now(), **(meta or {})})


def _weights_match(w1: Mapping[str, float], w2: Mapping[str, float], tol: float = 1e-3) -> bool:
    a1 = {str(k): float(v) for k, v in w1.items() if float(v) > 1e-6}
    a2 = {str(k): float(v) for k, v in w2.items() if float(v) > 1e-6}
    if set(a1.keys()) != set(a2.keys()):
        return False
    return all(abs(a1[k] - a2[k]) <= tol for k in a1)


def _is_high_threat_offside(name: str) -> bool:
    return any(name.startswith(pref) for pref in HIGH_THREAT_OFFSIDE_200G_PREFIXES)


def _resolve_portfolio_tag_config(
    portfolio_tag: str,
    *,
    ckpt_root_arg: str = "",
    log_root_arg: str = "",
    report_md_arg: str = "",
) -> Dict[str, Any]:
    """
    Resolve clean isolated output paths, red-team prefixes, display names, and RNG seeds
    from `--portfolio-tag` (default `portfolio_v2`, overridable to `portfolio_v3`).
    """
    tag = str(portfolio_tag or DEFAULT_PORTFOLIO_TAG).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]*", tag):
        raise ValueError(f"Invalid --portfolio-tag {portfolio_tag!r}; expected alphanumeric/_/-.")

    m_ver = re.search(r"v(\d+)$", tag.lower())
    if m_ver:
        ver_num = int(m_ver.group(1))
        short_tag = f"v{ver_num}"
        display_name = f"Portfolio v{ver_num}"
        base_seed = SEED_PORTFOLIO_V2 + max(0, ver_num - 2) * 1000
    else:
        short_tag = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_") or "v2"
        display_name = tag.replace("_", " ").title()
        base_seed = SEED_PORTFOLIO_V2 + (sum(ord(ch) for ch in tag) % 50 + 5) * 1000

    ckpt_root_rel = ckpt_root_arg.strip() if ckpt_root_arg.strip() else f"checkpoints_{tag}"
    log_root_rel = log_root_arg.strip() if log_root_arg.strip() else f"logs/{tag}"
    report_md_rel = report_md_arg.strip() if report_md_arg.strip() else f"docs/{tag}_certification_report.md"
    router_name = f"deploy_router_{tag}.json"
    verify_json_name = f"verify_66map_{tag}.json"
    verify_log_name = f"verify_66map_{tag}.log"

    rt_names = {
        "off_s3_rush": f"rt_{short_tag}_off_s3_rush",
        "off_s2_cross": f"rt_{short_tag}_off_s2_cross",
        "off_s1_main": f"rt_{short_tag}_off_s1_main",
        "long4_endurance": f"rt_{short_tag}_long4_endurance",
        "default_s1_main": f"rt_{short_tag}_default_s1_main",
    }
    rt_seeds = {
        rt_names["off_s3_rush"]: base_seed + 1,
        rt_names["off_s2_cross"]: base_seed + 2,
        rt_names["off_s1_main"]: base_seed + 3,
        rt_names["long4_endurance"]: base_seed + 4,
        rt_names["default_s1_main"]: base_seed + 5,
    }
    return {
        "portfolio_tag": tag,
        "short_tag": short_tag,
        "display_name": display_name,
        "ckpt_root_rel": ckpt_root_rel,
        "log_root_rel": log_root_rel,
        "report_md_rel": report_md_rel,
        "router_name": router_name,
        "verify_json_name": verify_json_name,
        "verify_log_name": verify_log_name,
        "base_seed": base_seed,
        "rt_names": rt_names,
        "rt_seeds": rt_seeds,
    }


def _redteam_iterates(updates: int) -> Tuple[int, ...]:
    step = 100
    iters = list(range(step, int(updates) + 1, step))
    if not iters or iters[-1] != int(updates):
        iters.append(int(updates))
    return tuple(iters)


# =============================================================================
# 1. Dynamic Candidate & Expanded Frozen Pool Discovery
# =============================================================================

@dataclass(frozen=True)
class DiscoveredCandidate:
    short_name: str
    canonical_name: str
    ckpt_path: str
    summary_path: str
    multimap_path: str
    offside_full_path: str
    role: str
    is_wave2: bool
    has_summary: bool


def _first_existing_file(repo_root: Path, rel_paths: Sequence[str]) -> str:
    for rel in rel_paths:
        if not rel:
            continue
        p = (repo_root / rel).resolve()
        if p.is_file():
            return str(p)
    return ""


def discover_candidates(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """
    Auto-discover ALL always-present champions (`s16..s20` + `main_c8`), any
    completed Wave-2 specialists (`s21_long4`, `s21_offside`, `s21_midmap`), and
    any completed Wave-3 specialists (`s22_long4`, `s22_offside`) on disk.
    """
    candidates: Dict[str, DiscoveredCandidate] = {}
    missing_required: List[str] = []

    for nm, spec in ALWAYS_CHAMPIONS.items():
        ckpt_p = (repo_root / spec["ckpt_rel"]).resolve()
        if not ckpt_p.is_file():
            missing_required.append(f"{nm}:{spec['ckpt_rel']}")
            continue
        sum_s = _first_existing_file(repo_root, [spec["summary_rel"]])
        mm_s = _first_existing_file(repo_root, [spec["multimap_rel"]])
        of_s = _first_existing_file(repo_root, [spec["offside_full_rel"]])
        candidates[nm] = DiscoveredCandidate(
            short_name=nm,
            canonical_name=spec["canonical_name"],
            ckpt_path=str(ckpt_p),
            summary_path=sum_s,
            multimap_path=mm_s,
            offside_full_path=of_s,
            role=spec["role"],
            is_wave2=False,
            has_summary=bool(sum_s),
        )

    if missing_required:
        raise FileNotFoundError(f"Missing required baseline champion checkpoints: {missing_required}")

    wave2_present: List[str] = []
    wave2_pending: List[str] = []
    for nm, spec in OPTIONAL_WAVE2_SPECIALISTS.items():
        ckpt_p = (repo_root / spec["ckpt_rel"]).resolve()
        if not ckpt_p.is_file():
            wave2_pending.append(nm)
            continue
        wave2_present.append(nm)
        sum_s = _first_existing_file(repo_root, [spec["summary_rel"]])
        mm_s = _first_existing_file(repo_root, [spec["multimap_rel"]])
        of_s = _first_existing_file(repo_root, [spec["offside_full_rel"]])
        candidates[nm] = DiscoveredCandidate(
            short_name=nm,
            canonical_name=spec["canonical_name"],
            ckpt_path=str(ckpt_p),
            summary_path=sum_s,
            multimap_path=mm_s,
            offside_full_path=of_s,
            role=spec["role"],
            is_wave2=True,
            has_summary=bool(sum_s),
        )

    wave3_present: List[str] = []
    wave3_pending: List[str] = []
    for nm, spec in OPTIONAL_WAVE3_SPECIALISTS.items():
        ckpt_p = (repo_root / spec["ckpt_rel"]).resolve()
        if not ckpt_p.is_file():
            if not spec.get("optional_variant"):
                wave3_pending.append(nm)
            continue
        wave3_present.append(nm)
        sum_s = _first_existing_file(repo_root, [spec["summary_rel"], *spec.get("summary_rel_fallbacks", ())])
        mm_s = _first_existing_file(repo_root, [spec["multimap_rel"], *spec.get("multimap_rel_fallbacks", ())])
        of_s = _first_existing_file(repo_root, [spec["offside_full_rel"]])
        candidates[nm] = DiscoveredCandidate(
            short_name=nm,
            canonical_name=spec["canonical_name"],
            ckpt_path=str(ckpt_p),
            summary_path=sum_s,
            multimap_path=mm_s,
            offside_full_path=of_s,
            role=spec["role"],
            is_wave2=True,
            has_summary=bool(sum_s),
        )

    # Route defender candidate pools (auto-include s22_offside, s22_long4, & s22_long4_gz when present!)
    offside_defs = [d for d in ("s16", "s18", "s19", "s20", "s21_offside", "s22_offside") if d in candidates]
    long_defs = [d for d in ("s19", "s21_long4", "s22_long4", "s22_long4_gz", "s20") if d in candidates]
    mid_short_defs = [d for d in ("s16", "s17", "s18", "s19", "s20", "s21_midmap") if d in candidates]
    single_h2h_opps = [
        d for d in ("s16", "s17", "s18", "s19", "s20", "s21_long4", "s21_offside", "s21_midmap", "s22_long4", "s22_long4_gz", "s22_offside")
        if d in candidates
    ]

    return {
        "candidates": candidates,
        "candidate_names": list(candidates.keys()),
        "wave2_present": wave2_present,
        "wave2_pending": wave2_pending,
        "wave3_present": wave3_present,
        "wave3_pending": wave3_pending,
        "route_defenders": {
            "offside": offside_defs,
            "dual_ai_short": [d for d in ("main_c8", "s21_midmap") if d in candidates],
            "long_endurance": long_defs,
            "mid_long": mid_short_defs,
            "short_mid": mid_short_defs,
        },
        "single_h2h_opponents": single_h2h_opps,
    }


def discover_expanded_opponent_pool(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """
    Auto-discover the full expanded frozen opponent pool (`pool_71+`):
      - Base `pool_47` (47 opponents from `checkpoints_portfolio_v1/pool_47` or `checkpoints_phase2_v8/pool_47`)
      - All `s20` audit/redteam/snap checkpoints (+7)
      - All Portfolio v1 `mode=0` redteam checkpoints (+4)
      - All completed `s21_*` specialist snap & redteam checkpoints (+0..8)
      - All Portfolio v2 `mode=0` redteam exploiters (`rt_v2_*` from `checkpoints_portfolio_v2/`) (+0..5)
      - All completed `s22_*` specialist snap & redteam checkpoints (+0..6)
    """
    base_dir: Optional[Path] = None
    for rel in BASE_POOL_47_CANDIDATE_DIRS:
        cand = (repo_root / rel).resolve()
        if cand.is_dir() and len(list(cand.glob("*.pt"))) >= 47:
            base_dir = cand
            break
    if base_dir is None:
        raise FileNotFoundError(f"Could not find base pool_47 directory in {BASE_POOL_47_CANDIDATE_DIRS}")

    entries: Dict[str, Path] = {p.stem: p.resolve() for p in sorted(base_dir.glob("*.pt"))}
    added_s20_pv1: List[str] = []
    for nm, rel in S20_AND_PV1_POOL_ADDITIONS:
        p = (repo_root / rel).resolve()
        if p.is_file():
            entries[nm] = p
            added_s20_pv1.append(nm)

    added_s21: List[str] = []
    for _sp_nm, spec in OPTIONAL_WAVE2_SPECIALISTS.items():
        for opp_nm, rel in spec.get("redteam_ckpts", ()):
            p = (repo_root / rel).resolve()
            if p.is_file():
                entries[opp_nm] = p
                added_s21.append(opp_nm)

    added_pv2: List[str] = []
    for nm, rel in PV2_POOL_ADDITIONS:
        p = (repo_root / rel).resolve()
        if p.is_file():
            entries[nm] = p
            added_pv2.append(nm)

    added_s22: List[str] = []
    for _sp_nm, spec in OPTIONAL_WAVE3_SPECIALISTS.items():
        for opp_nm, rel in spec.get("redteam_ckpts", ()):
            p = (repo_root / rel).resolve()
            if p.is_file():
                entries[opp_nm] = p
                added_s22.append(opp_nm)

    long4_breakers: Dict[str, Path] = {}
    for nm, rel in LONG4_BREAKER_SPECS:
        p = (repo_root / rel).resolve()
        if p.is_file():
            long4_breakers[nm] = p
        elif nm in entries:
            long4_breakers[nm] = entries[nm]

    mm24_threats: List[str] = [nm for nm in TOP_20_MM24_BASE_THREATS if nm in entries]
    for extra_front in ("rt_v2_default_s1_main", "rt_midmap_s1_main_s21"):
        if extra_front in entries and extra_front not in mm24_threats:
            mm24_threats.insert(0, extra_front)
    for extra_tail in ("rt_v2_long4_endurance", "main_s21_midmap_snap"):
        if extra_tail in entries and extra_tail not in mm24_threats:
            mm24_threats.append(extra_tail)

    return {
        "base_pool_dir": str(base_dir),
        "pool_entries": entries,
        "pool_names": sorted(entries.keys()),
        "pool_count": len(entries),
        "added_s20_pv1": added_s20_pv1,
        "added_s21": added_s21,
        "added_pv2": added_pv2,
        "added_s22": added_s22,
        "long4_breakers": long4_breakers,
        "long4_breaker_names": sorted(long4_breakers.keys()),
        "mm24_threat_names": mm24_threats,
    }


# =============================================================================
# 2. Clean 5-Route Principled Geometric 66-Map Partitioner (ZERO OOD Overfitting)
# =============================================================================

@dataclass(frozen=True)
class MapFiveRouteInfo:
    slug: str
    route_group: str      # "offside" | "dual_ai_short" | "long_endurance" | "mid_long" | "short_mid"
    sent_rbs: float
    ai_rbs: float
    num_ai_lanes: int
    num_sent_lanes: int
    ai_sep_min: float
    same_paths: bool
    split_tag: str


def _avg_polyline_len(paths: Sequence[Sequence[Sequence[float]]]) -> float:
    lens: List[float] = []
    for pts in paths:
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            diffs = np.diff(arr[:, :2], axis=0)
            lens.append(float(np.sqrt((diffs * diffs).sum(axis=1)).sum()))
        else:
            lens.append(0.0)
    return float(np.mean(lens)) if lens else 0.0


def partition_66_maps_five_routes(
    maps_dir: Path = REPO_ROOT / "data" / "maps",
) -> Dict[str, Any]:
    """
    Principled 5-route geometric classification of ALL 66 maps purely from
    `data/maps/*.toml` (matching Rust `BattleMap::effective_red_speed()` -> `sent_rbs`,
    `ai_rbs`, `num_ai_lanes`, `ai_sep_min`; ZERO OOD map-name overfitting!):

      1. `offside`:        `slug == "offside"`                                (1 map)
      2. `dual_ai_short`:  `num_ai_lanes >= 2 AND ai_sep_min >= 50.0px`       (1 map: `indoor_pools`)
      3. `long_endurance`: `sent_rbs >= 21.8 AND ai_rbs >= 19.0`              (12 maps)
      4. `mid_long`:       `sent_rbs >= 17.5` (and not `long_endurance`)      (22 maps)
      5. `short_mid`:      `sent_rbs < 17.5` (excluding `offside`/`dual_ai`)  (30 maps)
    """
    geoms = load_all_map_geometries(maps_dir=maps_dir)
    if len(geoms) != 66:
        raise RuntimeError(f"Expected 66 maps in {maps_dir}, found {len(geoms)}")

    by_route: Dict[str, List[str]] = {
        "offside": [],
        "dual_ai_short": [],
        "long_endurance": [],
        "mid_long": [],
        "short_mid": [],
    }
    per_map: Dict[str, MapFiveRouteInfo] = {}

    for slug, g in sorted(geoms.items()):
        toml_path = Path(maps_dir) / f"{slug}.toml"
        raw = _toml_loader.loads(toml_path.read_text(encoding="utf-8"))
        ai_ps = raw.get("ai_paths") or ([raw["ai_path"]] if "ai_path" in raw else [])
        sent_ps = raw.get("sent_paths") or ([raw["sent_path"]] if "sent_path" in raw else [])
        ai_px = _avg_polyline_len(ai_ps)
        sent_px = _avg_polyline_len(sent_ps)
        ai_rbs = float(raw.get("target_rbs", g.rbs_s))
        eff_speed = ai_px / max(ai_rbs, 1e-6)
        sent_rbs = sent_px / max(eff_speed, 1e-6)

        if slug == "offside":
            grp = "offside"
        elif g.num_ai_lanes >= 2 and g.ai_sep_min >= DUAL_AI_SEP_MIN_PX:
            grp = "dual_ai_short"
        elif sent_rbs >= LONG_ENDURANCE_SENT_RBS_MIN and ai_rbs >= LONG_ENDURANCE_AI_RBS_MIN:
            grp = "long_endurance"
        elif sent_rbs >= MID_LONG_SENT_RBS_MIN:
            grp = "mid_long"
        else:
            grp = "short_mid"

        by_route[grp].append(slug)
        per_map[slug] = MapFiveRouteInfo(
            slug=slug,
            route_group=grp,
            sent_rbs=round(sent_rbs, 4),
            ai_rbs=round(ai_rbs, 4),
            num_ai_lanes=g.num_ai_lanes,
            num_sent_lanes=g.num_sent_lanes,
            ai_sep_min=g.ai_sep_min,
            same_paths=g.same_paths,
            split_tag=g.split_tag,
        )

    counts = {k: len(v) for k, v in by_route.items()}
    total = sum(counts.values())
    if counts != EXPECTED_5ROUTE_COUNTS or total != 66:
        raise RuntimeError(
            f"5-route geometric partition count mismatch! Got {counts} (total={total}), "
            f"expected {EXPECTED_5ROUTE_COUNTS} (total=66)."
        )
    if tuple(sorted(by_route["long_endurance"])) != EXPECTED_LONG_ENDURANCE_12:
        raise RuntimeError(
            f"long_endurance 12-map set mismatch! Got {sorted(by_route['long_endurance'])}, "
            f"expected {list(EXPECTED_LONG_ENDURANCE_12)}"
        )
    if by_route["dual_ai_short"] != ["indoor_pools"]:
        raise RuntimeError(f"dual_ai_short mismatch: got {by_route['dual_ai_short']}")

    return {
        "total_maps": total,
        "counts": counts,
        "by_route": by_route,
        "per_map": {k: asdict(v) for k, v in per_map.items()},
        "thresholds": {
            "dual_ai_sep_min_px": DUAL_AI_SEP_MIN_PX,
            "long_endurance_sent_rbs_min": LONG_ENDURANCE_SENT_RBS_MIN,
            "long_endurance_ai_rbs_min": LONG_ENDURANCE_AI_RBS_MIN,
            "mid_long_sent_rbs_min": MID_LONG_SENT_RBS_MIN,
        },
        "verified_66_exact": True,
    }


# =============================================================================
# 3. Historical Metrics, Diagnostics & Cached Payoff Matrix Loader
# =============================================================================

def _safe_load_json(path_str: str) -> Optional[Dict[str, Any]]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_candidate_telemetry(
    discovery: Mapping[str, Any],
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Load all available per-map `TRAIN_R14`, `OOD25`, `Offside Full`, critic diagnostics
    (`A_pre20`, `R7`, `BRF`, `GZ`, `mirror_r35_45`), and cached H2H cells across every
    discovered candidate without running any GPU work.
    """
    cands: Mapping[str, DiscoveredCandidate] = discovery["candidates"]
    r14_per_map: Dict[str, Dict[str, float]] = {}
    ood_per_map: Dict[str, Dict[str, float]] = {}
    off_full: Dict[str, Dict[str, Any]] = {}
    critic_diag: Dict[str, Dict[str, float]] = {}
    endurance_diag: Dict[str, Dict[str, float]] = {}
    cached_offside_matrix: Dict[str, Dict[str, float]] = {}   # defender -> {attacker: att_wr}
    cached_other19_matrix: Dict[str, Dict[str, float]] = {}   # defender -> {attacker: att_wr}
    cached_long4_matrix: Dict[str, Dict[str, float]] = {}     # defender -> {attacker: att_wr}
    raw_summaries: Dict[str, Dict[str, Any]] = {}

    # 1. Load summary JSONs for every discovered candidate
    for nm, cand in cands.items():
        sd = _safe_load_json(cand.summary_path)
        if sd is not None:
            raw_summaries[nm] = sd

    # 2. Load critic & endurance diagnostics from s20 (has s16..s20) and s19 fallback
    diag_src = (
        (raw_summaries.get("s20") or {}).get("diagnostics_ab")
        or (raw_summaries.get("s19") or {}).get("diagnostics_ab")
        or {}
    )
    c1_models = (diag_src.get("check1_critic_dv_offside") or {}).get("models") or {}
    c1b_models = ((diag_src.get("check1b_offside_r7_x0_to_x1_dv") or {}).get("r7_00_to_01") or {}).get("models") or {}
    c1c_models = ((diag_src.get("check1c_mondrian_brf30_gz03_critic_dv") or {}).get("brf_30_to_40") or {}).get("models") or {}
    c2_raw = diag_src.get("check2_mondrian_cash_ready_action_probe") or {}
    c2_models = c2_raw.get("models", c2_raw) if isinstance(c2_raw, Mapping) else {}

    for nm in ("s16", "s17", "s18", "s19", "s20"):
        if nm not in cands:
            continue
        canon = cands[nm].canonical_name
        a20 = float(((c1_models.get(canon) or {}).get("farm_00_to_01") or {}).get("mean", 0.0))
        r7 = float(((c1b_models.get(canon) or {}).get("dV_net") or {}).get("mean", 0.0))
        brf_dv = float(((c1c_models.get(canon) or {}).get("dV_net") or {}).get("mean", 0.0))
        brf42_p = float(((c2_models.get(canon) or {}).get("brf_4x_to_42") or {}).get("joint_p_pct", 0.0))
        gz_p = float(((c2_models.get(canon) or {}).get("gz_03_to_04") or {}).get("joint_p_pct", 0.0))
        critic_diag[nm] = {"a_pre20_dv": a20, "r7_dv": r7}
        # Mirror rounds from own summary
        sd = raw_summaries.get(nm) or {}
        m192 = ((sd.get("endurance_and_ptr_probe") or {}).get("mirror_192g") or {}).get("pooled") or {}
        endurance_diag[nm] = {
            "brf_30_40_dv": brf_dv,
            "brf_4x_42_joint_p_pct": brf42_p,
            "gz_03_04_joint_p_pct": gz_p,
            "mirror_avg_round": float(m192.get("avg_round", 0.0)),
            "mirror_pct_r35_plus": float(m192.get("pct_r35_plus", 0.0)),
        }

        # Multimap JSON per-map scores
        mm_raw = _safe_load_json(cands[nm].multimap_path)
        if mm_raw is not None:
            sub = mm_raw["subjects"][0]["suites"]
            r14_per_map[nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["train_r14"]["per_map"].items()}
            ood_per_map[nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["ood25"]["per_map"].items()}

        # Offside Full scores
        of_raw = _safe_load_json(cands[nm].offside_full_path)
        m4_by_opp: Dict[str, float] = {}
        if of_raw is not None:
            m4_matches = ((of_raw.get("modules") or {}).get("m4_v5_gauntlet") or {}).get("matches") or {}
            if isinstance(m4_matches, list):
                for rec in m4_matches:
                    lbl = str(rec.get("label", rec.get("opponent", "")))
                    m4_by_opp[lbl] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))
            elif isinstance(m4_matches, dict):
                for lbl, rec in m4_matches.items():
                    m4_by_opp[str(lbl)] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))

        off_s = next(iter((sd.get("offside_eval") or {}).values()), {}) if isinstance(sd.get("offside_eval"), Mapping) else {}
        if off_s:
            off_full[nm] = {
                "dfa_ref_wr": float(off_s["dfa_ref_wr"]),
                "r13_punisher_wr": float(off_s["r13_punisher_wr"]),
                "m2_10bot_macro_wr": float(off_s["m2_10bot_macro_wr"]),
                "m4_mean_wr": float(off_s["m4_mean_wr"]),
                "m4_worst_member": str(off_s["m4_worst_member"]),
                "m4_worst_wr": float(off_s["m4_worst_wr"]),
                "m4_per_opponent": m4_by_opp,
                "m5_passed_count": int(off_s["m5_passed_count"]),
                "w01_11": float(off_s.get("w01_11", 0.0)),
                "max_20_plus": float(off_s.get("max_20_plus", 0.0)),
            }

        # Cached Offside pool H2H cells from own summary
        pk = ALWAYS_CHAMPIONS[nm]["pool_key"]
        p_node = sd.get(pk) or {}
        if isinstance(p_node.get("offside_wrs"), Mapping):
            cached_offside_matrix.setdefault(nm, {}).update(
                {str(a): float(v) for a, v in p_node["offside_wrs"].items()}
            )
        # Cached Long-4 @ 42k frozen breaker cells (s19 & s20)
        for bk, b_sub in p_node.items():
            if bk.startswith("long4_42k_vs_frozen_") and isinstance(b_sub, Mapping) and "wr_pct" in b_sub:
                att_nm = bk.replace("long4_42k_vs_frozen_", "")
                cached_long4_matrix.setdefault(nm, {})[att_nm] = float(b_sub["wr_pct"])
        l5b = (sd.get("layer5b_hard_mode0_redteam") or {}).get("exploiters") or {}
        if "redteam_long4_endurance" in l5b and "best_wr_pct" in l5b["redteam_long4_endurance"]:
            cached_long4_matrix.setdefault(nm, {})[f"redteam_long4_endurance_{nm}"] = float(
                l5b["redteam_long4_endurance"]["best_wr_pct"]
            )

    # 3. Merge Portfolio v1's completed 3x47 Offside & 4x16 Other-19 cells!
    pv1_sum = _safe_load_json(str(repo_root / PORTFOLIO_V1_SUMMARY_REL))
    if pv1_sum is not None:
        m_off_v1 = (pv1_sum.get("step1a_offside_minimax") or {}).get("matrix_3x47") or {}
        for att_nm, row in m_off_v1.items():
            for d_nm, wr in row.items():
                cached_offside_matrix.setdefault(str(d_nm), {})[str(att_nm)] = float(wr)
        m_o19_v1 = (pv1_sum.get("step1b_non_offside_routes") or {}).get("matrix_other19_4x16") or {}
        for att_nm, row in m_o19_v1.items():
            for d_nm, wr in row.items():
                cached_other19_matrix.setdefault(str(d_nm), {})[str(att_nm)] = float(wr)
        # Also include Portfolio v1 red-team per-defender WRs!
        rt_v1 = (pv1_sum.get("step2_mode0_route_redteam") or {}).get("exploiters") or {}
        rt_alias_map = {
            "rt_off_s3_rush": ("rt_pv1_off_s3_rush", "offside"),
            "rt_off_s2_cross": ("rt_pv1_off_s2_cross", "offside"),
            "rt_off_s1_main": ("rt_pv1_off_s1_main", "offside"),
            "rt_default_s1_main": ("rt_pv1_default_s1_main", "other19"),
        }
        for old_k, (pool_k, reg) in rt_alias_map.items():
            rec = rt_v1.get(old_k) or {}
            per_d = rec.get("best_per_defender") or {}
            for d_nm, d_info in per_d.items():
                if isinstance(d_info, Mapping) and "wr_pct" in d_info:
                    if reg == "offside":
                        cached_offside_matrix.setdefault(str(d_nm), {})[pool_k] = float(d_info["wr_pct"])
                    else:
                        cached_other19_matrix.setdefault(str(d_nm), {})[pool_k] = float(d_info["wr_pct"])

    # 3B. Merge Portfolio v2's completed Offside, Long-4, & rt_v2_* per-defender cells!
    pv2_sum = _safe_load_json(str(repo_root / PORTFOLIO_V2_SUMMARY_REL))
    if pv2_sum is not None:
        m_off_v2 = (pv2_sum.get("step1a_offside_lp") or {}).get("matrix_offside") or {}
        for att_nm, row in m_off_v2.items():
            if isinstance(row, Mapping):
                for d_nm, wr in row.items():
                    cached_offside_matrix.setdefault(str(d_nm), {})[str(att_nm)] = float(wr)
        m_l4_v2 = (pv2_sum.get("step1b_long_dual_lp") or {}).get("matrix_long4") or {}
        for b_nm, row in m_l4_v2.items():
            if isinstance(row, Mapping):
                for d_nm, wr in row.items():
                    cached_long4_matrix.setdefault(str(d_nm), {})[str(b_nm)] = float(wr)
        rt_v2 = (pv2_sum.get("step2_mode0_route_redteam") or {}).get("exploiters") or {}
        for rt_k, reg in (
            ("rt_v2_off_s3_rush", "offside"),
            ("rt_v2_off_s2_cross", "offside"),
            ("rt_v2_off_s1_main", "offside"),
            ("rt_v2_long4_endurance", "long4"),
            ("rt_v2_default_s1_main", "other19"),
        ):
            per_d = (rt_v2.get(rt_k) or {}).get("best_per_defender") or {}
            for d_nm, d_info in per_d.items():
                if isinstance(d_info, Mapping) and "wr_pct" in d_info:
                    if reg == "offside":
                        cached_offside_matrix.setdefault(str(d_nm), {})[rt_k] = float(d_info["wr_pct"])
                    elif reg == "long4":
                        cached_long4_matrix.setdefault(str(d_nm), {})[rt_k] = float(d_info["wr_pct"])
                    else:
                        cached_other19_matrix.setdefault(str(d_nm), {})[rt_k] = float(d_info["wr_pct"])

    # 4. Ingest completed Wave-2 & Wave-3 specialist summaries if present on disk!
    def _ingest_offside_specialist(sp_key: str, short_alias: str, log_dir_name: str) -> None:
        if sp_key not in raw_summaries:
            return
        sp_sum = raw_summaries[sp_key]
        cd_root = (
            ((sp_sum.get("step5_critic_and_hygiene") or {}).get("critic_diagnostics") or {})
            or ((sp_sum.get("step3_critic_and_hygiene") or {}).get("critic_diagnostics") or {})
        )
        cd = cd_root.get(sp_key) or cd_root.get(short_alias) or {}
        if cd:
            critic_diag[sp_key] = {
                "a_pre20_dv": float(cd.get("a_pre20_dv", 0.0)),
                "r7_dv": float(cd.get("r7_dv", 0.0)),
            }
        s2_sel = sp_sum.get("step2_ckpt_selection") or {}
        w_it = s2_sel.get("selected_iterate") or s2_sel.get("winner_iterate")
        w_off = s2_sel.get("selected_offside_full") or (
            ((s2_sel.get("candidates") or {}).get(w_it) or {}).get("offside_full") if w_it else None
        )
        m4_by_opp_sp: Dict[str, float] = {}
        if isinstance(w_off, Mapping) and isinstance(w_off.get("m4_per_opponent"), Mapping) and w_off["m4_per_opponent"]:
            m4_by_opp_sp = {str(k): float(v) for k, v in w_off["m4_per_opponent"].items()}
        cand_of_paths: List[Path] = []
        if sp_key in cands and cands[sp_key].offside_full_path:
            cand_of_paths.append(Path(cands[sp_key].offside_full_path))
        if s2_sel.get("selected_offside_full_json"):
            cand_of_paths.append(Path(str(s2_sel["selected_offside_full_json"])))
        if w_it:
            cand_of_paths.append(repo_root / "logs" / log_dir_name / f"eval_offside_full_{w_it}.json")
        for of_p in cand_of_paths:
            if of_p.is_file():
                of_raw = json.loads(of_p.read_text(encoding="utf-8"))
                if not m4_by_opp_sp:
                    m4_matches = ((of_raw.get("modules") or {}).get("m4_v5_gauntlet") or {}).get("matches") or {}
                    if isinstance(m4_matches, dict):
                        for lbl, rec in m4_matches.items():
                            m4_by_opp_sp[str(lbl)] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))
                    elif isinstance(m4_matches, list):
                        for rec in m4_matches:
                            lbl = str(rec.get("label", rec.get("opponent", "")))
                            m4_by_opp_sp[lbl] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))
                pb = (((of_raw.get("modules") or {}).get("m2_bot_combat") or {}).get("gauntlet_10bot") or {}).get("per_bot") or {}
                if "Grandmaster" in pb and "ProFarm" in pb:
                    gm_wr = float(pb["Grandmaster"].get("wr_pct", pb["Grandmaster"].get("score_pct", 0.0)))
                    pf_wr = float(pb["ProFarm"].get("wr_pct", pb["ProFarm"].get("score_pct", 0.0)))
                    r14_per_map.setdefault(sp_key, {})["offside"] = round((gm_wr + pf_wr) / 2.0, 2)
                break
        if isinstance(w_off, Mapping):
            off_full[sp_key] = {
                "dfa_ref_wr": float(w_off.get("dfa_ref_wr", 0.0)),
                "r13_punisher_wr": float(w_off.get("r13_punisher_wr", 0.0)),
                "m2_10bot_macro_wr": float(w_off.get("m2_10bot_macro_wr", 0.0)),
                "m4_mean_wr": float(w_off.get("m4_mean_wr", 0.0)),
                "m4_worst_member": str(w_off.get("m4_worst_member", "")),
                "m4_worst_wr": float(w_off.get("m4_worst_wr", 0.0)),
                "m4_per_opponent": m4_by_opp_sp,
                "m5_passed_count": int(w_off.get("m5_passed_count", 3)),
                "w01_11": float(w_off.get("w01_11", 0.0)),
                "max_20_plus": float(w_off.get("max_20_plus", 0.0)),
            }
        # Ingest Step 2/Step 3 Offside payoff matrix cells
        s3_node = sp_sum.get("step3_matrix_and_lp") or {}
        m3 = s3_node.get("matrix_4xn") or s3_node.get("matrix") or {}
        for att_nm, row in m3.items():
            if isinstance(row, Mapping):
                for d_nm, wr in row.items():
                    mapped_d = sp_key if d_nm == short_alias else str(d_nm)
                    cached_offside_matrix.setdefault(mapped_d, {})[str(att_nm)] = float(wr)
        for wr_dict in (
            s3_node.get(f"{sp_key}_wrs"),
            s3_node.get(f"{short_alias}_offside_wrs"),
            s2_sel.get(f"{sp_key}_wrs"),
            s2_sel.get(f"{short_alias}_offside_wrs"),
            (((s2_sel.get("candidates") or {}).get(w_it) or {}).get("top12_wrs") if w_it else None),
        ):
            if isinstance(wr_dict, Mapping):
                for att_nm, wr in wr_dict.items():
                    cached_offside_matrix.setdefault(sp_key, {})[str(att_nm)] = float(wr)

    _ingest_offside_specialist("s21_offside", "s21", "s21_offside_specialist")
    _ingest_offside_specialist("s22_offside", "s22", "s22_offside_fortress")

    def _ingest_long4_specialist(sp_key: str, canon_key: str, rt_breaker_name: str) -> None:
        if sp_key not in raw_summaries:
            return
        sp_sum = raw_summaries[sp_key]
        ed_root = sp_sum.get("endurance_diagnostics") or {}
        ed = ed_root.get(canon_key) if isinstance(ed_root.get(canon_key), Mapping) else ed_root
        m_p = ((ed.get("mirror_192g") or ed.get("mirror_192g_48k") or {}).get("pooled")) or {}
        mon_probe = ((ed.get("ptr_and_critic_probe") or {}).get("mondrian_cash_ready_snaps")) or {}
        mon_legacy = ed.get("mondrian_500snap_probe") or {}
        if mon_probe:
            brf_dv_l4 = float((((mon_probe.get("critic_dv") or {}).get("brf_30_to_40") or {}).get("dV_net") or {}).get("mean", 0.0))
            pp = mon_probe.get("policy_probs") or {}
            brf42_p_l4 = float((pp.get("brf_4x_to_42") or {}).get("joint_p_pct") or 0.0)
            gz_p_l4 = float((pp.get("gz_03_to_04") or {}).get("joint_p_pct") or 0.0)
        else:
            brf_dv_l4 = float(mon_legacy.get("brf_30_40_dv", 0.05))
            brf42_p_l4 = float(mon_legacy.get("brf_4x_to_42_joint_p_pct", 0.0))
            gz_p_l4 = float(mon_legacy.get("gz_03_to_04_joint_p_pct", 0.0))
        endurance_diag[sp_key] = {
            "brf_30_40_dv": brf_dv_l4,
            "brf_4x_42_joint_p_pct": brf42_p_l4,
            "gz_03_04_joint_p_pct": gz_p_l4,
            "mirror_avg_round": float(m_p.get("avg_round", 0.0)),
            "mirror_pct_r35_plus": float(m_p.get("pct_r35_plus", 0.0)),
        }
        fg = sp_sum.get("frozen_endurance_gauntlet") or {}
        for bk, rec in (fg.get("results_48k") or fg.get("results_42k") or fg.get("eval_48k") or fg.get("eval_42k") or {}).items():
            if isinstance(rec, Mapping) and "wr_pct" in rec:
                cached_long4_matrix.setdefault(sp_key, {})[str(bk)] = float(rec["wr_pct"])
        frt = sp_sum.get("fresh_redteam_long4_48k") or {}
        if "best_wr_48k_pct" in frt:
            cached_long4_matrix.setdefault(sp_key, {})[rt_breaker_name] = float(frt["best_wr_48k_pct"])

    _ingest_long4_specialist("s21_long4", "main_s21_long4", "redteam_long4_endurance_s21")
    _ingest_long4_specialist("s22_long4", "main_s22_long4", "redteam_long4_endurance_s22")
    _ingest_long4_specialist("s22_long4_gz", "main_s22_long4", "redteam_long4_endurance_s22_gz")

    if "s21_midmap" in raw_summaries:
        s21m = raw_summaries["s21_midmap"]
        mm_s = s21m.get("step3_multimap_eval") or {}
        if isinstance(mm_s.get("train_r14_per_map"), Mapping):
            r14_per_map["s21_midmap"] = {str(k): float(v) for k, v in mm_s["train_r14_per_map"].items()}
        ood_pm_src = mm_s.get("ood25_per_map_wr") or mm_s.get("ood25_per_map")
        if isinstance(ood_pm_src, Mapping):
            ood_per_map["s21_midmap"] = {str(k): float(v) for k, v in ood_pm_src.items()}
        if ("s21_midmap" not in r14_per_map or "s21_midmap" not in ood_per_map) and cands["s21_midmap"].multimap_path:
            mm_raw = _safe_load_json(cands["s21_midmap"].multimap_path)
            if mm_raw is not None:
                sub = mm_raw["subjects"][0]["suites"]
                r14_per_map["s21_midmap"] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["train_r14"]["per_map"].items()}
                ood_per_map["s21_midmap"] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["ood25"]["per_map"].items()}

    # Also ingest any previously computed Portfolio v2/v3 cached eval_multimap_<nm>.json for specialists
    for sp_nm in ("s21_long4", "s21_midmap", "s22_long4", "s22_long4_gz"):
        if sp_nm not in cands:
            continue
        if sp_nm not in r14_per_map or sp_nm not in ood_per_map:
            for cand_mm in (
                Path(cands[sp_nm].multimap_path) if cands[sp_nm].multimap_path else Path(""),
                repo_root / "logs" / "portfolio_v3" / f"eval_multimap_{sp_nm}.json",
                repo_root / "logs" / "portfolio_v2" / f"eval_multimap_{sp_nm}.json",
            ):
                if str(cand_mm) and cand_mm.is_file():
                    mm_raw = json.loads(cand_mm.read_text(encoding="utf-8"))
                    sub = mm_raw["subjects"][0]["suites"]
                    r14_per_map[sp_nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["train_r14"]["per_map"].items()}
                    ood_per_map[sp_nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["ood25"]["per_map"].items()}
                    break

    return {
        "raw_summaries": raw_summaries,
        "portfolio_v1_summary": pv1_sum,
        "portfolio_v2_summary": pv2_sum,
        "r14_per_map": r14_per_map,
        "ood_per_map": ood_per_map,
        "off_full": off_full,
        "critic_diag": critic_diag,
        "endurance_diag": endurance_diag,
        "cached_offside_matrix": cached_offside_matrix,
        "cached_other19_matrix": cached_other19_matrix,
        "cached_long4_matrix": cached_long4_matrix,
    }


# =============================================================================
# 4. Multi-Constraint Minimax LP Solvers for All 5 Routes
# =============================================================================

def select_dual_ai_short_route(telemetry: Mapping[str, Any], discovery: Mapping[str, Any]) -> Dict[str, Any]:
    """
    `dual_ai_short` (`indoor_pools`): `main_c8` (`92.0%` verified 100g WR), OR `s21_midmap`
    if `s21_midmap` natively beats `main_c8` (`> 92.0%`) on `indoor_pools` via synthetic
    dual-lane training!
    """
    cands = discovery["candidates"]
    s21m_ip = (telemetry.get("ood_per_map") or {}).get("s21_midmap", {}).get("indoor_pools")
    if "s21_midmap" in cands and s21m_ip is not None and float(s21m_ip) > MAIN_C8_INDOOR_POOLS_WR:
        return {
            "weights": {"s21_midmap": 1.0},
            "selected_defender": "s21_midmap",
            "expected_indoor_pools_wr_pct": round(float(s21m_ip), 2),
            "main_c8_wr_pct": MAIN_C8_INDOOR_POOLS_WR,
            "reason": f"s21_midmap native indoor_pools ({float(s21m_ip):.2f}%) > main_c8 ({MAIN_C8_INDOOR_POOLS_WR:.2f}%)",
        }
    return {
        "weights": {"main_c8": 1.0},
        "selected_defender": "main_c8",
        "expected_indoor_pools_wr_pct": MAIN_C8_INDOOR_POOLS_WR,
        "s21_midmap_native_wr_pct": (None if s21m_ip is None else round(float(s21m_ip), 2)),
        "reason": f"main_c8 Track-C 100g-verified rescue ({MAIN_C8_INDOOR_POOLS_WR:.2f}%, +6.0pp over main_c11)",
    }


def solve_offside_route_lp(
    matrix_off: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    *,
    off_full: Mapping[str, Mapping[str, Any]],
    critic_diag: Mapping[str, Mapping[str, float]],
) -> Dict[str, Any]:
    """
    Solve the multi-constraint Offside minimax LP via `solve_route_minimax_lp` across
    `{s16, s18, s19, s20, [s21_offside]}` against the full expanded frozen Offside pool:
      - Tier 1 (`strict_v2`): `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 99.0%`,
        `M4_worst >= 82.0%`, `worst_rusher <= 40.0%`
      - Tier 2 (`tight_v2_m4_80`): `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 98.5%`,
        `M4_worst >= 80.0%`, `worst_rusher <= 42.0%`
      - Tier 3 (`gate3_antirush`): `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 97.5%`,
        `M4_worst >= 79.0%`, `worst_rusher <= 45.0%`
      - Tier 4 (`gate3_base`): `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 97.5%`,
        `M4_worst >= 75.0%`
    Selects the highest-priority feasible tier (always preferring `strict_v2` once feasible!).
    """
    defs = [str(d) for d in defenders]
    M_off, def_names, att_names = matrix_dict_to_array(matrix_off, defs)
    roles = classify_attackers_by_role(att_names)

    a20_vec = {d: float((critic_diag.get(d) or {}).get("a_pre20_dv", 0.0)) for d in defs}
    r7_vec = {d: float((critic_diag.get(d) or {}).get("r7_dv", 0.0)) for d in defs}
    dfa_vec = {d: float((off_full.get(d) or {}).get("dfa_ref_wr", 98.0)) for d in defs}
    r13_vec = {d: float((off_full.get(d) or {}).get("r13_punisher_wr", 98.0)) for d in defs}
    m4w_vec = {d: float((off_full.get(d) or {}).get("m4_worst_wr", 75.0)) for d in defs}

    critic_cons = [
        (a20_vec, "<=", 0.0),
        (r7_vec, "<=", 0.0),
    ]

    tier_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("strict_v2", {
            "max_rusher_wr": 0.40,
            "min_dfa_ref": 0.990,
            "min_m4_worst": 0.820,
            "extra_linear_constraints": critic_cons,
            "min_active_weight": 0.05,
        }),
        ("tight_v2_m4_80", {
            "max_rusher_wr": 0.42,
            "min_dfa_ref": 0.985,
            "min_m4_worst": 0.800,
            "extra_linear_constraints": critic_cons,
            "min_active_weight": 0.05,
        }),
        ("gate3_antirush", {
            "max_rusher_wr": 0.45,
            "min_dfa_ref": 0.975,
            "min_m4_worst": 0.790,
            "extra_linear_constraints": critic_cons,
            "min_active_weight": 0.05,
        }),
        ("gate3_base", {
            "max_rusher_wr": None,
            "min_dfa_ref": 0.975,
            "min_m4_worst": 0.750,
            "extra_linear_constraints": critic_cons,
            "min_active_weight": 0.05,
        }),
        ("unconstrained_reference", {
            "max_rusher_wr": None,
            "min_dfa_ref": None,
            "min_m4_worst": None,
            "extra_linear_constraints": None,
            "min_active_weight": 0.05,
        }),
    ]

    candidates_out: Dict[str, Any] = {}
    selected_tier: Optional[str] = None
    for t_name, kw in tier_specs:
        sol = solve_route_minimax_lp(
            M_off / 100.0,
            defender_names=def_names,
            attacker_names=att_names,
            wr_unit="frac",
            rusher_cols=roles["rusher_cols"],
            macro_cols=roles["macro_cols"],
            endurance_cols=roles["endurance_cols"],
            dfa_ref_wr=dfa_vec,
            r13p_wr=r13_vec,
            m4_worst_wr=m4w_vec,
            lexicographic_tiebreak=True,
            **kw,
        )
        if sol["feasible"]:
            w_act = sol["active_defenders"]
            sol["expected_a_pre20_dv"] = round(sum(w * a20_vec[d] for d, w in w_act.items()), 6)
            sol["expected_r7_dv"] = round(sum(w * r7_vec[d] for d, w in w_act.items()), 6)
            if selected_tier is None and t_name != "unconstrained_reference":
                selected_tier = t_name
        candidates_out[t_name] = sol

    # Pure defender baselines for transparent comparison
    pure_baselines: Dict[str, Any] = {}
    for d in defs:
        M_1, dn_1, an_1 = matrix_dict_to_array(matrix_off, [d])
        pure_baselines[f"pure_{d}"] = solve_route_minimax_lp(
            M_1 / 100.0,
            defender_names=dn_1,
            attacker_names=an_1,
            wr_unit="frac",
            rusher_cols=roles["rusher_cols"],
            macro_cols=roles["macro_cols"],
            endurance_cols=roles["endurance_cols"],
            dfa_ref_wr={d: dfa_vec[d]},
            r13p_wr={d: r13_vec[d]},
            m4_worst_wr={d: m4w_vec[d]},
            lexicographic_tiebreak=False,
        )

    if selected_tier is None:
        selected_tier = "unconstrained_reference"
    chosen = candidates_out[selected_tier]

    return {
        "defenders": defs,
        "num_attackers": len(att_names),
        "attacker_roles_counts": {k: len(v) for k, v in roles.items()},
        "lp_tiers": candidates_out,
        "pure_baselines": pure_baselines,
        "selected_tier": selected_tier,
        "selected_weights": chosen["active_defenders"],
        "selected_minimax_wr_pct": chosen["minimax_attacker_wr_pct"],
        "selected_worst_attacker": chosen["worst_attacker"],
        "selected_worst_rusher_wr_pct": chosen["worst_rusher_wr_pct"],
        "strict_v2_feasible": bool(candidates_out["strict_v2"]["feasible"]),
    }


def solve_long_endurance_route_lp(
    matrix_l4: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    *,
    endurance_diag: Mapping[str, Mapping[str, float]],
) -> Dict[str, Any]:
    """
    Solve the `long_endurance` route minimax LP over `{s19, [s21_long4], [s20]}`
    against ALL frozen Long-4 endurance breakers, enforcing Gate-4 endurance capability
    (`BRF dV > 0`, `BRF_42 >= 50%`, `GZ >= 15%`, `mirror_avg_round >= 35.0`).
    """
    defs = [str(d) for d in defenders]
    M_l4, def_names, att_names = matrix_dict_to_array(matrix_l4, defs)
    roles = classify_attackers_by_role(att_names)

    brf_dv = {d: float((endurance_diag.get(d) or {}).get("brf_30_40_dv", 0.0)) for d in defs}
    brf_p = {d: float((endurance_diag.get(d) or {}).get("brf_4x_42_joint_p_pct", 0.0)) for d in defs}
    gz_p = {d: float((endurance_diag.get(d) or {}).get("gz_03_04_joint_p_pct", 0.0)) for d in defs}
    mir_r = {d: float((endurance_diag.get(d) or {}).get("mirror_avg_round", 0.0)) for d in defs}

    gate4_endurance_cons = [
        (brf_dv, ">=", 0.005),
        (brf_p, ">=", 50.0),
        (gz_p, ">=", 15.0),
        (mir_r, ">=", 35.0),
    ]

    sol_gate4 = solve_route_minimax_lp(
        M_l4 / 100.0,
        defender_names=def_names,
        attacker_names=att_names,
        wr_unit="frac",
        endurance_cols=list(range(len(att_names))),
        extra_linear_constraints=gate4_endurance_cons,
        lexicographic_tiebreak=True,
        min_active_weight=0.05,
    )
    sol_unc = solve_route_minimax_lp(
        M_l4 / 100.0,
        defender_names=def_names,
        attacker_names=att_names,
        wr_unit="frac",
        endurance_cols=list(range(len(att_names))),
        lexicographic_tiebreak=True,
        min_active_weight=0.05,
    )

    selected_tier = "gate4_endurance_constrained" if sol_gate4["feasible"] else "unconstrained_fallback"
    chosen = sol_gate4 if sol_gate4["feasible"] else sol_unc
    w_act = chosen["active_defenders"]
    return {
        "defenders": defs,
        "num_breakers": len(att_names),
        "lp_tiers": {
            "gate4_endurance_constrained": sol_gate4,
            "unconstrained_fallback": sol_unc,
        },
        "selected_tier": selected_tier,
        "selected_weights": w_act,
        "selected_minimax_wr_pct": chosen["minimax_attacker_wr_pct"],
        "selected_worst_attacker": chosen["worst_attacker"],
        "expected_endurance": {
            "brf_30_40_dv": round(sum(w * brf_dv[d] for d, w in w_act.items()), 6),
            "brf_4x_42_joint_p_pct": round(sum(w * brf_p[d] for d, w in w_act.items()), 2),
            "gz_03_04_joint_p_pct": round(sum(w * gz_p[d] for d, w in w_act.items()), 2),
            "mirror_avg_round": round(sum(w * mir_r[d] for d, w in w_act.items()), 2),
        },
    }


def _compute_route_benchmark_coeffs(
    defenders: Sequence[str],
    *,
    route_maps_target: Sequence[str],
    fixed_map_scores: Mapping[str, float],
    per_map_scores: Mapping[str, Mapping[str, float]],
    total_suite_maps: int,
) -> Dict[str, float]:
    """
    Compute exact linear coefficients `c[d]` so that for route weights `w_d`,
    `sum_d w_d * c[d]` equals the exact suite mean WR when `route_maps_target`
    use `w_d` and all other maps in the suite are fixed at `fixed_map_scores`.
    """
    fixed_sum = sum(float(v) for v in fixed_map_scores.values())
    coeffs: Dict[str, float] = {}
    for d in defenders:
        d_map = per_map_scores.get(d) or {}
        d_sum = sum(float(d_map.get(m, 95.0)) for m in route_maps_target)
        coeffs[d] = (fixed_sum + d_sum) / float(max(total_suite_maps, 1))
    return coeffs


def _offside_r14_score(
    defender: str,
    r14_per_map: Mapping[str, Mapping[str, float]],
    off_full: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> float:
    """
    Resolve a defender's TRAIN_R14 `offside` map score without crashing when an
    Offside specialist hasn't been evaluated on the full 16-map multimap suite:
      1. Exact `r14_per_map[defender]["offside"]` (incl. GM+PF from `eval_offside_full`)
      2. Fallback to `off_full[defender]["m2_10bot_macro_wr"]` (e.g. 99.55% for `s22_offside`)
      3. Clean fallback to `r14_per_map["s16"]["offside"]` (or 95.0).
    """
    d_r14 = r14_per_map.get(defender) or {}
    if "offside" in d_r14 and d_r14["offside"] is not None:
        return float(d_r14["offside"])
    d_off = (off_full or {}).get(defender) or {}
    if "m2_10bot_macro_wr" in d_off and d_off["m2_10bot_macro_wr"] is not None:
        return float(d_off["m2_10bot_macro_wr"])
    return float((r14_per_map.get("s16") or {}).get("offside", 95.0))


def _compute_joint_mid_short_benchmark_inputs(
    *,
    defenders: Sequence[str],
    partition_66: Mapping[str, Any],
    r14_per_map: Mapping[str, Mapping[str, float]],
    ood_per_map: Mapping[str, Mapping[str, float]],
    off_full: Mapping[str, Mapping[str, Any]],
    offside_weights: Mapping[str, float],
    long_endurance_weights: Mapping[str, float],
    dual_ai_indoor_pools_wr: float,
) -> Dict[str, Any]:
    """
    Compute exact fixed-route sums and per-defender `(mid_long, short_mid)` sums for
    portfolio-wide `TRAIN_R14` and `OOD25` linear constraints in the joint LP.
    ZERO OOD map hardcoding — strictly driven by the 5-route geometric partition!
    """
    ref_r14 = "s16" if "s16" in r14_per_map else max(r14_per_map.keys(), key=lambda k: len(r14_per_map[k]))
    ref_ood = "s16" if "s16" in ood_per_map else max(ood_per_map.keys(), key=lambda k: len(ood_per_map[k]))
    r14_maps = sorted(r14_per_map[ref_r14].keys())
    ood_maps = sorted(ood_per_map[ref_ood].keys())
    per_map_5 = partition_66["per_map"]

    r14_ml_maps = [m for m in r14_maps if per_map_5[m]["route_group"] == "mid_long"]
    r14_sm_maps = [m for m in r14_maps if per_map_5[m]["route_group"] == "short_mid"]
    ood_ml_maps = [m for m in ood_maps if per_map_5[m]["route_group"] == "mid_long"]
    ood_sm_maps = [m for m in ood_maps if per_map_5[m]["route_group"] == "short_mid"]

    r14_fixed_sum = 0.0
    for m in r14_maps:
        grp = per_map_5[m]["route_group"]
        if grp in ("mid_long", "short_mid"):
            continue
        if grp == "dual_ai_short":
            r14_fixed_sum += float(dual_ai_indoor_pools_wr)
        elif grp == "long_endurance":
            r14_fixed_sum += sum(
                float(w) * float((r14_per_map.get(d) or r14_per_map["s19"]).get(m, r14_per_map["s19"].get(m, 95.0)))
                for d, w in long_endurance_weights.items()
                if float(w) > 1e-9
            )
        elif grp == "offside":
            r14_fixed_sum += sum(
                float(w) * _offside_r14_score(d, r14_per_map, off_full)
                for d, w in offside_weights.items()
                if float(w) > 1e-9
            )

    ood_fixed_sum = 0.0
    for m in ood_maps:
        grp = per_map_5[m]["route_group"]
        if grp in ("mid_long", "short_mid"):
            continue
        if grp == "dual_ai_short":
            ood_fixed_sum += float(dual_ai_indoor_pools_wr)
        elif grp == "long_endurance":
            ood_fixed_sum += sum(
                float(w) * float((ood_per_map.get(d) or ood_per_map["s19"]).get(m, ood_per_map["s19"].get(m, 95.0)))
                for d, w in long_endurance_weights.items()
                if float(w) > 1e-9
            )
        elif grp == "offside":
            ood_fixed_sum += sum(
                float(w) * float((ood_per_map.get(d) or ood_per_map["s16"]).get(m, 95.0))
                for d, w in offside_weights.items()
                if float(w) > 1e-9
            )

    r14_ml_sum = {
        str(d): sum(float((r14_per_map.get(d) or {}).get(m, 95.0)) for m in r14_ml_maps)
        for d in defenders
    }
    r14_sm_sum = {
        str(d): sum(float((r14_per_map.get(d) or {}).get(m, 95.0)) for m in r14_sm_maps)
        for d in defenders
    }
    ood_ml_sum = {
        str(d): sum(float((ood_per_map.get(d) or {}).get(m, 95.0)) for m in ood_ml_maps)
        for d in defenders
    }
    ood_sm_sum = {
        str(d): sum(float((ood_per_map.get(d) or {}).get(m, 95.0)) for m in ood_sm_maps)
        for d in defenders
    }
    return {
        "r14_maps": r14_maps,
        "ood_maps": ood_maps,
        "r14_ml_maps": r14_ml_maps,
        "r14_sm_maps": r14_sm_maps,
        "ood_ml_maps": ood_ml_maps,
        "ood_sm_maps": ood_sm_maps,
        "n_r14_maps": len(r14_maps),
        "n_ood_maps": len(ood_maps),
        "r14_fixed_sum": r14_fixed_sum,
        "ood_fixed_sum": ood_fixed_sum,
        "r14_ml_sum": r14_ml_sum,
        "r14_sm_sum": r14_sm_sum,
        "ood_ml_sum": ood_ml_sum,
        "ood_sm_sum": ood_sm_sum,
    }


def _round_simplex_respecting_cap(
    w_arr: np.ndarray,
    def_names: Sequence[str],
    *,
    max_single_weight: Optional[float] = None,
    round_digits: int = 6,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Round simplex weights to `round_digits` summing to 1.0 without violating `max_single_weight`."""
    w = np.clip(np.asarray(w_arr, dtype=np.float64), 0.0, 1.0)
    tot = float(w.sum())
    if tot <= 0.0:
        raise ValueError("Cannot round zero-sum simplex weights.")
    w = w / tot
    weights_dict = {def_names[i]: round(float(w[i]), round_digits) for i in range(len(def_names))}
    drift = round(1.0 - sum(weights_dict.values()), round_digits)
    if abs(drift) > 0.0:
        cap = 1.0 if max_single_weight is None else float(max_single_weight)
        cands_k = [
            k for k, v in weights_dict.items()
            if v > 0.0 and (0.0 <= round(v + drift, round_digits) <= cap + 1e-12)
        ]
        target_k = (
            max(cands_k, key=lambda k: (weights_dict[k], k))
            if cands_k
            else max(weights_dict.keys(), key=lambda k: (weights_dict[k], k))
        )
        weights_dict[target_k] = round(weights_dict[target_k] + drift, round_digits)
    w_final = np.array([weights_dict[d] for d in def_names], dtype=np.float64)
    return weights_dict, w_final


def solve_mid_short_joint_lp(
    *,
    matrix_mid_long: Mapping[str, Mapping[str, float]],
    matrix_short_mid: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    r14_fixed_sum: float,
    r14_ml_sum: Mapping[str, float],
    r14_sm_sum: Mapping[str, float],
    n_r14_maps: int,
    ood_fixed_sum: float,
    ood_ml_sum: Mapping[str, float],
    ood_sm_sum: Mapping[str, float],
    n_ood_maps: int,
    min_active_weight: float = 0.05,
    prune_max_vmax_delta_pp: float = 0.5,
    solver: str = "auto",
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Exact Joint `(mid_long, short_mid)` Minimax LP using the dependency-free `_solve_lp`
    backend from `scripts/build_portfolio_v2.py` (SciPy HiGHS when available, pure-NumPy
    Two-Phase Simplex otherwise).

    Solves simultaneously over `w_ml in Delta_D`, `w_sm in Delta_D`, `v_ml`, `v_sm`, `v_max`:
        min  v_max + 0.05 * (v_ml + v_sm) + 1e-4 * (mean_ml^T w_ml + mean_sm^T w_sm)
        s.t. (M_ml^T w_ml)_j <= v_ml <= v_max   for all mid_long attackers j
             (M_sm^T w_sm)_j <= v_sm <= v_max   for all short_mid attackers j
             sum(w_ml) == 1, sum(w_sm) == 1, 0 <= w_ml[d], w_sm[d] <= max_single_weight
             (r14_fixed + w_ml . r14_ml + w_sm . r14_sm) / n_r14_maps >= min_train_r14
             (ood_fixed + w_ml . ood_ml + w_sm . ood_sm) / n_ood_maps >= min_ood25

    Priority tier cascade (ZERO OOD map hardcoding!):
      1. `target_v2_99_99`:              TRAIN_R14 >= 99.00%, OOD25 >= 99.00%, max_w <= 0.70
      2. `strict_v2_99_98_5`:            TRAIN_R14 >= 99.00%, OOD25 >= 98.50%, max_w <= 0.70
      3. `gate3_strict_v1_dom`:          TRAIN_R14 >= 98.50%, OOD25 >= 98.00%, max_w <= 0.70
      4. `gate3_strict_v1_dom_uncapped`: TRAIN_R14 >= 98.50%, OOD25 >= 98.00%, max_w = None
      5. `ood_and_r14_soft`:             OOD25 >= 98.00%, TRAIN_R14 >= max_feasible_r14 - 0.15%, max_w <= 0.70
      6. `gate3_diverse_975`:            TRAIN_R14 >= 98.50%, OOD25 >= 97.50%, max_w <= 0.70
      7. `unconstrained_reference`:      unconstrained minimax baseline.

    Returns `(ml_lp_res, sm_lp_res, joint_meta)` 100% compatible with Step 1C, Step 1D,
    `run_dry_run_verification`, `summary.json`, and `render_portfolio_v2_report_md`.
    """
    defs = [str(d) for d in defenders]
    D = len(defs)
    M_ml_pct, def_names, att_ml = matrix_dict_to_array(matrix_mid_long, defs)
    M_sm_pct, _, att_sm = matrix_dict_to_array(matrix_short_mid, defs)
    M_ml = np.clip(M_ml_pct / 100.0, 0.0, 1.0)
    M_sm = np.clip(M_sm_pct / 100.0, 0.0, 1.0)
    A_ml, A_sm = int(M_ml.shape[1]), int(M_sm.shape[1])

    roles_ml = classify_attackers_by_role(att_ml)
    roles_sm = classify_attackers_by_role(att_sm)

    n_r14 = float(max(int(n_r14_maps), 1))
    n_ood = float(max(int(n_ood_maps), 1))
    r14_ml_vec = np.array([float(r14_ml_sum[d]) for d in def_names], dtype=np.float64)
    r14_sm_vec = np.array([float(r14_sm_sum[d]) for d in def_names], dtype=np.float64)
    ood_ml_vec = np.array([float(ood_ml_sum[d]) for d in def_names], dtype=np.float64)
    ood_sm_vec = np.array([float(ood_sm_sum[d]) for d in def_names], dtype=np.float64)

    r14_ml_frac = r14_ml_vec / (100.0 * n_r14)
    r14_sm_frac = r14_sm_vec / (100.0 * n_r14)
    r14_fix_frac = float(r14_fixed_sum) / (100.0 * n_r14)

    ood_ml_frac = ood_ml_vec / (100.0 * n_ood)
    ood_sm_frac = ood_sm_vec / (100.0 * n_ood)
    ood_fix_frac = float(ood_fixed_sum) / (100.0 * n_ood)

    def _eval_r14_pct(w_ml: np.ndarray, w_sm: np.ndarray) -> float:
        return float((float(r14_fixed_sum) + float(w_ml @ r14_ml_vec) + float(w_sm @ r14_sm_vec)) / n_r14)

    def _eval_ood_pct(w_ml: np.ndarray, w_sm: np.ndarray) -> float:
        return float((float(ood_fixed_sum) + float(w_ml @ ood_ml_vec) + float(w_sm @ ood_sm_vec)) / n_ood)

    def _top2_cap70(vec: np.ndarray) -> float:
        s = sorted(float(v) for v in vec)
        if len(s) >= 2:
            return 0.70 * s[-1] + 0.30 * s[-2]
        return s[-1]

    max_feasible_r14_pct = (float(r14_fixed_sum) + _top2_cap70(r14_ml_vec) + _top2_cap70(r14_sm_vec)) / n_r14
    max_feasible_ood25_pct = (float(ood_fixed_sum) + _top2_cap70(ood_ml_vec) + _top2_cap70(ood_sm_vec)) / n_ood

    # Exact max TRAIN_R14 achievable under OOD25 >= 98.00% and max_single_weight <= 0.70
    max_feasible_r14_under_ood98_pct: Optional[float] = None
    if D >= 2:
        c_maxr14 = np.concatenate([-r14_ml_frac, -r14_sm_frac])
        ub_rows_m: List[np.ndarray] = []
        ub_rhs_m: List[float] = []
        for i in range(D):
            e1 = np.zeros((2 * D,), dtype=np.float64)
            e1[i] = 1.0
            ub_rows_m.append(e1)
            ub_rhs_m.append(0.70)
            e2 = np.zeros((2 * D,), dtype=np.float64)
            e2[D + i] = 1.0
            ub_rows_m.append(e2)
            ub_rhs_m.append(0.70)
        ub_rows_m.append(np.concatenate([-ood_ml_frac, -ood_sm_frac]))
        ub_rhs_m.append(-(0.980 - ood_fix_frac))
        A_eq_m = np.zeros((2, 2 * D), dtype=np.float64)
        A_eq_m[0, :D] = 1.0
        A_eq_m[1, D:] = 1.0
        ok_m, x_m, _obj_m, _st_m, _su_m = _solve_lp(
            c=c_maxr14,
            A_ub=np.stack(ub_rows_m, axis=0),
            b_ub=np.array(ub_rhs_m, dtype=np.float64),
            A_eq=A_eq_m,
            b_eq=np.array([1.0, 1.0], dtype=np.float64),
            solver=solver,
        )
        if ok_m and x_m is not None:
            max_feasible_r14_under_ood98_pct = _eval_r14_pct(x_m[:D], x_m[D:])

    r14_soft_ref_pct = (
        max_feasible_r14_under_ood98_pct
        if max_feasible_r14_under_ood98_pct is not None
        else max_feasible_r14_pct
    )
    soft_r14_floor = max(0.0, (r14_soft_ref_pct - 0.15) / 100.0)

    def _solve_joint_subproblem(
        *,
        min_train_r14: Optional[float],
        min_ood25: Optional[float],
        max_single_weight: Optional[float],
        supp_ml: Optional[Sequence[int]] = None,
        supp_sm: Optional[Sequence[int]] = None,
    ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], str, str]:
        idx_ml = list(range(D)) if supp_ml is None else [int(i) for i in supp_ml]
        idx_sm = list(range(D)) if supp_sm is None else [int(i) for i in supp_sm]
        d_ml = len(idx_ml)
        d_sm = len(idx_sm)
        if d_ml == 0 or d_sm == 0:
            return False, None, None, "empty_support", "precheck"
        if max_single_weight is not None:
            if d_ml * float(max_single_weight) < 1.0 - 1e-9 or d_sm * float(max_single_weight) < 1.0 - 1e-9:
                return False, None, None, "support_cap_infeasible", "precheck"

        M_ml_sub = M_ml[idx_ml, :]  # (d_ml, A_ml)
        M_sm_sub = M_sm[idx_sm, :]  # (d_sm, A_sm)
        n_var = d_ml + d_sm + 3  # [w_ml, w_sm, v_ml, v_sm, v_max]
        iv_ml = d_ml + d_sm
        iv_sm = iv_ml + 1
        iv_max = iv_ml + 2

        c = np.zeros((n_var,), dtype=np.float64)
        c[:d_ml] = 1e-4 * np.mean(M_ml_sub, axis=1)
        c[d_ml : d_ml + d_sm] = 1e-4 * np.mean(M_sm_sub, axis=1)
        c[iv_ml] = 0.05
        c[iv_sm] = 0.05
        c[iv_max] = 1.0

        ub_rows: List[np.ndarray] = []
        ub_rhs: List[float] = []

        # (M_ml^T w_ml)_j - v_ml <= 0
        epi_ml = np.zeros((A_ml, n_var), dtype=np.float64)
        epi_ml[:, :d_ml] = M_ml_sub.T
        epi_ml[:, iv_ml] = -1.0
        ub_rows.append(epi_ml)
        ub_rhs.extend([0.0] * A_ml)

        # (M_sm^T w_sm)_j - v_sm <= 0
        epi_sm = np.zeros((A_sm, n_var), dtype=np.float64)
        epi_sm[:, d_ml : d_ml + d_sm] = M_sm_sub.T
        epi_sm[:, iv_sm] = -1.0
        ub_rows.append(epi_sm)
        ub_rhs.extend([0.0] * A_sm)

        # v_ml - v_max <= 0, v_sm - v_max <= 0
        epi_v = np.zeros((2, n_var), dtype=np.float64)
        epi_v[0, iv_ml] = 1.0
        epi_v[0, iv_max] = -1.0
        epi_v[1, iv_sm] = 1.0
        epi_v[1, iv_max] = -1.0
        ub_rows.append(epi_v)
        ub_rhs.extend([0.0, 0.0])

        # max_single_weight bounds
        if max_single_weight is not None:
            msw = float(max_single_weight)
            cap_mat = np.zeros((d_ml + d_sm, n_var), dtype=np.float64)
            for i in range(d_ml):
                cap_mat[i, i] = 1.0
            for i in range(d_sm):
                cap_mat[d_ml + i, d_ml + i] = 1.0
            ub_rows.append(cap_mat)
            ub_rhs.extend([msw] * (d_ml + d_sm))

        # Exact portfolio-wide TRAIN_R14 floor
        if min_train_r14 is not None:
            row_r14 = np.zeros((1, n_var), dtype=np.float64)
            row_r14[0, :d_ml] = -r14_ml_frac[idx_ml]
            row_r14[0, d_ml : d_ml + d_sm] = -r14_sm_frac[idx_sm]
            ub_rows.append(row_r14)
            ub_rhs.append(-(float(min_train_r14) - r14_fix_frac))

        # Exact portfolio-wide OOD25 floor
        if min_ood25 is not None:
            row_ood = np.zeros((1, n_var), dtype=np.float64)
            row_ood[0, :d_ml] = -ood_ml_frac[idx_ml]
            row_ood[0, d_ml : d_ml + d_sm] = -ood_sm_frac[idx_sm]
            ub_rows.append(row_ood)
            ub_rhs.append(-(float(min_ood25) - ood_fix_frac))

        A_ub = np.vstack(ub_rows)
        b_ub = np.array(ub_rhs, dtype=np.float64)
        A_eq = np.zeros((2, n_var), dtype=np.float64)
        A_eq[0, :d_ml] = 1.0
        A_eq[1, d_ml : d_ml + d_sm] = 1.0
        b_eq = np.array([1.0, 1.0], dtype=np.float64)

        ok, x, _obj, st, su = _solve_lp(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, solver=solver)
        if not ok or x is None:
            return False, None, None, st, su

        w_ml_full = np.zeros((D,), dtype=np.float64)
        w_sm_full = np.zeros((D,), dtype=np.float64)
        w_ml_sub = np.clip(x[:d_ml], 0.0, 1.0)
        w_sm_sub = np.clip(x[d_ml : d_ml + d_sm], 0.0, 1.0)
        w_ml_sub /= max(float(w_ml_sub.sum()), 1e-15)
        w_sm_sub /= max(float(w_sm_sub.sum()), 1e-15)
        w_ml_full[idx_ml] = w_ml_sub
        w_sm_full[idx_sm] = w_sm_sub
        return True, w_ml_full, w_sm_full, "optimal", su

    def _constraints_ok(
        w_ml: np.ndarray,
        w_sm: np.ndarray,
        min_train_r14: Optional[float],
        min_ood25: Optional[float],
        max_single_weight: Optional[float],
        tol: float = 1e-5,
    ) -> bool:
        if max_single_weight is not None:
            if float(np.max(w_ml)) > float(max_single_weight) + tol:
                return False
            if float(np.max(w_sm)) > float(max_single_weight) + tol:
                return False
        if min_train_r14 is not None:
            if _eval_r14_pct(w_ml, w_sm) / 100.0 < float(min_train_r14) - tol:
                return False
        if min_ood25 is not None:
            if _eval_ood_pct(w_ml, w_sm) / 100.0 < float(min_ood25) - tol:
                return False
        return True

    def _build_route_tier_dict(
        *,
        feasible: bool,
        status: str,
        solver_used: str,
        w_arr: Optional[np.ndarray],
        M_mat: np.ndarray,
        att_names: Sequence[str],
        roles: Mapping[str, Sequence[int]],
        r14_pct: Optional[float],
        ood_pct: Optional[float],
        max_single_weight: Optional[float],
        support_pruned: bool,
        v_max_pct: Optional[float],
    ) -> Dict[str, Any]:
        if not feasible or w_arr is None:
            return {
                "feasible": False,
                "status": "infeasible",
                "solver": solver_used,
                "wr_unit": "frac",
                "weights": {},
                "weights_array": [],
                "active_defenders": {},
                "minimax_attacker_wr": None,
                "minimax_attacker_wr_pct": None,
                "mean_attacker_wr": None,
                "mean_attacker_wr_pct": None,
                "worst_attacker": None,
                "worst_attacker_idx": None,
                "worst_rusher": None,
                "worst_rusher_wr": None,
                "worst_rusher_wr_pct": None,
                "worst_macro": None,
                "worst_macro_wr": None,
                "worst_macro_wr_pct": None,
                "worst_endurance": None,
                "worst_endurance_wr": None,
                "worst_endurance_wr_pct": None,
                "entropy": None,
                "effective_support": None,
                "max_weight": None,
                "expected_benchmarks": {},
                "mixture_attacker_wrs": {},
                "diagnostics": {
                    "infeasibility_reason": status,
                    "num_defenders": D,
                    "num_attackers": len(att_names),
                    "joint_lp": True,
                },
            }

        weights_dict, w_final = _round_simplex_respecting_cap(
            w_arr, def_names, max_single_weight=max_single_weight, round_digits=6
        )
        mix_frac = M_mat.T @ w_final
        worst_idx = int(np.argmax(mix_frac))
        worst_wr = float(mix_frac[worst_idx])
        mean_wr = float(np.mean(mix_frac))

        def _sub_worst(cols: Sequence[int]) -> Tuple[Optional[str], Optional[float], Optional[float]]:
            if not cols:
                return None, None, None
            wj, wv = max(((j, float(mix_frac[j])) for j in cols), key=lambda kv: kv[1])
            return str(att_names[wj]), round(wv, 6), round(wv * 100.0, 4)

        wr_nm, wr_f, wr_p = _sub_worst(roles["rusher_cols"])
        wm_nm, wm_f, wm_p = _sub_worst(roles["macro_cols"])
        we_nm, we_f, we_p = _sub_worst(roles["endurance_cols"])

        return {
            "feasible": True,
            "status": "optimal",
            "solver": solver_used,
            "wr_unit": "frac",
            "weights": weights_dict,
            "weights_array": [float(v) for v in w_final.tolist()],
            "active_defenders": {d: w for d, w in weights_dict.items() if w > 1e-6},
            "minimax_attacker_wr": round(worst_wr, 6),
            "minimax_attacker_wr_pct": round(worst_wr * 100.0, 4),
            "mean_attacker_wr": round(mean_wr, 6),
            "mean_attacker_wr_pct": round(mean_wr * 100.0, 4),
            "worst_attacker": str(att_names[worst_idx]),
            "worst_attacker_idx": worst_idx,
            "worst_rusher": wr_nm,
            "worst_rusher_wr": wr_f,
            "worst_rusher_wr_pct": wr_p,
            "worst_macro": wm_nm,
            "worst_macro_wr": wm_f,
            "worst_macro_wr_pct": wm_p,
            "worst_endurance": we_nm,
            "worst_endurance_wr": we_f,
            "worst_endurance_wr_pct": we_p,
            "entropy": round(_shannon_entropy(w_final), 6),
            "effective_support": round(_effective_support(w_final), 4),
            "max_weight": round(float(np.max(w_final)), 6),
            "expected_benchmarks": {
                "train_r14_wr": round(float(r14_pct), 4) if r14_pct is not None else None,
                "ood25_wr": round(float(ood_pct), 4) if ood_pct is not None else None,
            },
            "mixture_attacker_wrs": {
                str(att_names[j]): round(float(mix_frac[j]), 4) for j in range(len(att_names))
            },
            "diagnostics": {
                "num_defenders": D,
                "num_attackers": len(att_names),
                "joint_lp": True,
                "joint_v_max_pct": round(float(v_max_pct), 4) if v_max_pct is not None else None,
                "support_pruned": bool(support_pruned),
            },
        }

    tier_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("target_v2_99_99", {"min_train_r14": 0.990, "min_ood25": 0.990, "max_single_weight": 0.70}),
        ("strict_v2_99_98_5", {"min_train_r14": 0.990, "min_ood25": 0.985, "max_single_weight": 0.70}),
        ("gate3_strict_v1_dom", {"min_train_r14": 0.985, "min_ood25": 0.980, "max_single_weight": 0.70}),
        ("gate3_strict_v1_dom_uncapped", {"min_train_r14": 0.985, "min_ood25": 0.980, "max_single_weight": None}),
        ("ood_and_r14_soft", {"min_train_r14": soft_r14_floor, "min_ood25": 0.980, "max_single_weight": 0.70}),
        ("gate3_diverse_975", {"min_train_r14": 0.985, "min_ood25": 0.975, "max_single_weight": 0.70}),
        ("unconstrained_reference", {"min_train_r14": None, "min_ood25": None, "max_single_weight": None}),
    ]

    ml_tiers: Dict[str, Any] = {}
    sm_tiers: Dict[str, Any] = {}
    joint_tier_summary: Dict[str, Any] = {}
    selected_tier: Optional[str] = None
    last_solver_used = "numpy_simplex_2phase"

    for t_name, kw in tier_specs:
        min_r14 = kw["min_train_r14"]
        min_ood = kw["min_ood25"]
        msw = kw["max_single_weight"]

        ok, w_ml, w_sm, st, su = _solve_joint_subproblem(
            min_train_r14=min_r14, min_ood25=min_ood, max_single_weight=msw
        )
        last_solver_used = su

        if not ok or w_ml is None or w_sm is None:
            ml_tiers[t_name] = _build_route_tier_dict(
                feasible=False, status=st, solver_used=su, w_arr=None,
                M_mat=M_ml, att_names=att_ml, roles=roles_ml,
                r14_pct=None, ood_pct=None, max_single_weight=msw,
                support_pruned=False, v_max_pct=None,
            )
            sm_tiers[t_name] = _build_route_tier_dict(
                feasible=False, status=st, solver_used=su, w_arr=None,
                M_mat=M_sm, att_names=att_sm, roles=roles_sm,
                r14_pct=None, ood_pct=None, max_single_weight=msw,
                support_pruned=False, v_max_pct=None,
            )
            joint_tier_summary[t_name] = {"feasible": False, "status": st}
            continue

        v_ml_raw = float(np.max(M_ml.T @ w_ml))
        v_sm_raw = float(np.max(M_sm.T @ w_sm))
        v_max_raw = max(v_ml_raw, v_sm_raw)
        support_pruned = False

        # Clean support pruning: re-solve restricted to {d : w >= min_active_weight}
        if min_active_weight > 0.0 and (
            np.any((w_ml > 1e-6) & (w_ml < float(min_active_weight)))
            or np.any((w_sm > 1e-6) & (w_sm < float(min_active_weight)))
        ):
            min_k = 1 if msw is None else max(1, int(math.ceil(1.0 / float(msw) - 1e-9)))

            def _select_support(w_vec: np.ndarray) -> List[int]:
                kept = [i for i in range(D) if float(w_vec[i]) >= float(min_active_weight)]
                if len(kept) < min_k:
                    ranked = sorted(range(D), key=lambda i: float(w_vec[i]), reverse=True)
                    kept = sorted(set(kept + ranked[:min_k]))
                return kept

            supp_ml = _select_support(w_ml)
            supp_sm = _select_support(w_sm)
            ok_p, w_ml_p, w_sm_p, _st_p, _su_p = _solve_joint_subproblem(
                min_train_r14=min_r14,
                min_ood25=min_ood,
                max_single_weight=msw,
                supp_ml=supp_ml,
                supp_sm=supp_sm,
            )
            if ok_p and w_ml_p is not None and w_sm_p is not None:
                v_max_p = max(float(np.max(M_ml.T @ w_ml_p)), float(np.max(M_sm.T @ w_sm_p)))
                if (
                    v_max_p <= v_max_raw + float(prune_max_vmax_delta_pp) / 100.0 + 1e-9
                    and _constraints_ok(w_ml_p, w_sm_p, min_r14, min_ood, msw, tol=1e-5)
                ):
                    w_ml, w_sm = w_ml_p, w_sm_p
                    support_pruned = True

        # Drop < 1e-4 numerical noise and renormalize safely (preserving constraints)
        for eps_drop in (1e-4, 1e-6):
            w_ml_c = np.where(w_ml >= eps_drop, w_ml, 0.0)
            w_sm_c = np.where(w_sm >= eps_drop, w_sm, 0.0)
            if float(w_ml_c.sum()) > 0.0 and float(w_sm_c.sum()) > 0.0:
                w_ml_c /= float(w_ml_c.sum())
                w_sm_c /= float(w_sm_c.sum())
                if _constraints_ok(w_ml_c, w_sm_c, min_r14, min_ood, msw, tol=1e-5):
                    w_ml, w_sm = w_ml_c, w_sm_c
                    break

        # Finalize exact rounded simplex weights and exact joint metrics
        _, w_ml_fin = _round_simplex_respecting_cap(w_ml, def_names, max_single_weight=msw, round_digits=6)
        _, w_sm_fin = _round_simplex_respecting_cap(w_sm, def_names, max_single_weight=msw, round_digits=6)
        r14_pct = _eval_r14_pct(w_ml_fin, w_sm_fin)
        ood_pct = _eval_ood_pct(w_ml_fin, w_sm_fin)
        v_ml_pct = float(np.max(M_ml.T @ w_ml_fin)) * 100.0
        v_sm_pct = float(np.max(M_sm.T @ w_sm_fin)) * 100.0
        v_max_pct = max(v_ml_pct, v_sm_pct)

        ml_tiers[t_name] = _build_route_tier_dict(
            feasible=True, status="optimal", solver_used=su, w_arr=w_ml_fin,
            M_mat=M_ml, att_names=att_ml, roles=roles_ml,
            r14_pct=r14_pct, ood_pct=ood_pct, max_single_weight=msw,
            support_pruned=support_pruned, v_max_pct=v_max_pct,
        )
        sm_tiers[t_name] = _build_route_tier_dict(
            feasible=True, status="optimal", solver_used=su, w_arr=w_sm_fin,
            M_mat=M_sm, att_names=att_sm, roles=roles_sm,
            r14_pct=r14_pct, ood_pct=ood_pct, max_single_weight=msw,
            support_pruned=support_pruned, v_max_pct=v_max_pct,
        )
        joint_tier_summary[t_name] = {
            "feasible": True,
            "v_max_pct": round(v_max_pct, 4),
            "v_ml_pct": round(v_ml_pct, 4),
            "v_sm_pct": round(v_sm_pct, 4),
            "train_r14_pct": round(r14_pct, 4),
            "ood25_pct": round(ood_pct, 4),
            "max_weight_ml": ml_tiers[t_name]["max_weight"],
            "max_weight_sm": sm_tiers[t_name]["max_weight"],
            "support_pruned": support_pruned,
        }
        if selected_tier is None and t_name != "unconstrained_reference":
            selected_tier = t_name

    if selected_tier is None:
        selected_tier = "unconstrained_reference"

    ch_ml = ml_tiers[selected_tier]
    ch_sm = sm_tiers[selected_tier]
    ch_j = joint_tier_summary[selected_tier]

    ml_lp_res: Dict[str, Any] = {
        "route_name": "mid_long",
        "solver_mode": "joint_mid_short_lp",
        "defenders": def_names,
        "num_threats": A_ml,
        "max_feasible_r14_pct": round(max_feasible_r14_pct, 4),
        "max_feasible_ood25_pct": round(max_feasible_ood25_pct, 4),
        "ood_and_r14_soft_r14_floor_pct": round(soft_r14_floor * 100.0, 4),
        "lp_tiers": ml_tiers,
        "selected_tier": selected_tier,
        "selected_weights": ch_ml["active_defenders"],
        "selected_minimax_wr_pct": ch_ml["minimax_attacker_wr_pct"],
        "selected_worst_attacker": ch_ml["worst_attacker"],
        "expected_benchmarks": ch_ml["expected_benchmarks"],
        "strict_v2_feasible": bool(ml_tiers["strict_v2_99_98_5"]["feasible"]),
        "gate3_strict_v1_dom_feasible": bool(ml_tiers["gate3_strict_v1_dom"]["feasible"]),
        "ood_and_r14_soft_feasible": bool(ml_tiers["ood_and_r14_soft"]["feasible"]),
    }
    sm_lp_res: Dict[str, Any] = {
        "route_name": "short_mid",
        "solver_mode": "joint_mid_short_lp",
        "defenders": def_names,
        "num_threats": A_sm,
        "max_feasible_r14_pct": round(max_feasible_r14_pct, 4),
        "max_feasible_ood25_pct": round(max_feasible_ood25_pct, 4),
        "ood_and_r14_soft_r14_floor_pct": round(soft_r14_floor * 100.0, 4),
        "lp_tiers": sm_tiers,
        "selected_tier": selected_tier,
        "selected_weights": ch_sm["active_defenders"],
        "selected_minimax_wr_pct": ch_sm["minimax_attacker_wr_pct"],
        "selected_worst_attacker": ch_sm["worst_attacker"],
        "expected_benchmarks": ch_sm["expected_benchmarks"],
        "strict_v2_feasible": bool(sm_tiers["strict_v2_99_98_5"]["feasible"]),
        "gate3_strict_v1_dom_feasible": bool(sm_tiers["gate3_strict_v1_dom"]["feasible"]),
        "ood_and_r14_soft_feasible": bool(sm_tiers["ood_and_r14_soft"]["feasible"]),
    }
    joint_meta: Dict[str, Any] = {
        "solver": last_solver_used,
        "selected_tier": selected_tier,
        "selected_v_max_pct": ch_j.get("v_max_pct"),
        "selected_v_ml_pct": ch_j.get("v_ml_pct"),
        "selected_v_sm_pct": ch_j.get("v_sm_pct"),
        "selected_train_r14_pct": ch_j.get("train_r14_pct"),
        "selected_ood25_pct": ch_j.get("ood25_pct"),
        "selected_support_pruned": bool(ch_j.get("support_pruned", False)),
        "max_feasible_r14_pct": round(max_feasible_r14_pct, 4),
        "max_feasible_ood25_pct": round(max_feasible_ood25_pct, 4),
        "max_feasible_r14_under_ood98_pct": (
            None if max_feasible_r14_under_ood98_pct is None else round(max_feasible_r14_under_ood98_pct, 4)
        ),
        "ood_and_r14_soft_r14_floor_pct": round(soft_r14_floor * 100.0, 4),
        "tier_summary": joint_tier_summary,
    }
    return ml_lp_res, sm_lp_res, joint_meta


def solve_mid_short_route_lp(
    *,
    route_name: str,
    matrix_route: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    r14_coeff: Mapping[str, float],
    ood25_coeff: Mapping[str, float],
) -> Dict[str, Any]:
    """
    Solve the multi-constraint minimax LP for `mid_long` or `short_mid` across
    `{s16, s17, s18, s19, s20, [s21_midmap]}` against top-20 MM24 threats +
    `rt_default_s1_main` + `[rt_midmap_s1_main]` + `[rt_v2_default_s1_main]`:
      - Tier 1 (`target_v2_99_99`):   `TRAIN_R14 >= 99.0%`, `OOD25 >= 99.0%`
      - Tier 2 (`strict_v2_99_98_5`): `TRAIN_R14 >= 99.0%`, `OOD25 >= 98.5%`
      - Tier 3 (`gate3_diverse`):     `TRAIN_R14 >= 98.5%`, `OOD25 >= 97.5%`, `max_single_weight <= 0.70`
      - Tier 4 (`ood_and_r14_soft`):  `OOD25 >= 98.0%`, `TRAIN_R14 >= max_feasible_r14 - 0.15%`,
                                      `max_single_weight <= 0.70` (prevents 95% single-model collapse
                                      & strictly protects held-out OOD25 >= Portfolio v1's 98.00%!)
      - Tier 5 (`gate3_base`):        `TRAIN_R14 >= 98.5%`, `OOD25 >= 97.5%`
      - Tier 6 (`ood_and_r14_soft_capped`): safety net if `max_feasible_ood25 < 98.0%`, enforcing
                                      `OOD25 >= max(97.5%, max_feasible_ood25 - 0.15%)`,
                                      `TRAIN_R14 >= max_feasible_r14 - 0.15%`, `max_single_weight <= 0.70`
      - Tier 7 (`unconstrained_reference`): unconstrained minimax baseline.
    """
    defs = [str(d) for d in defenders]
    M_rt, def_names, att_names = matrix_dict_to_array(matrix_route, defs)
    roles = classify_attackers_by_role(att_names)

    r14_vec = {d: float(r14_coeff[d]) for d in defs}
    ood_vec = {d: float(ood25_coeff[d]) for d in defs}

    # Exact maximum achievable R14 & OOD25 under the diversity cap `max_single_weight <= 0.70`
    r14_sorted = sorted(r14_vec.values(), reverse=True)
    max_feasible_r14 = (
        0.70 * r14_sorted[0] + 0.30 * r14_sorted[1]
        if len(r14_sorted) >= 2 else r14_sorted[0]
    )
    ood_sorted = sorted(ood_vec.values(), reverse=True)
    max_feasible_ood25 = (
        0.70 * ood_sorted[0] + 0.30 * ood_sorted[1]
        if len(ood_sorted) >= 2 else ood_sorted[0]
    )
    soft_r14_floor = max(0.0, (max_feasible_r14 - 0.15) / 100.0)
    soft_ood_capped_floor = max(0.975, (max_feasible_ood25 - 0.15) / 100.0)

    tier_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("target_v2_99_99", {"min_train_r14": 0.990, "min_ood25": 0.990, "max_single_weight": None}),
        ("strict_v2_99_98_5", {"min_train_r14": 0.990, "min_ood25": 0.985, "max_single_weight": None}),
        ("gate3_diverse", {"min_train_r14": 0.985, "min_ood25": 0.975, "max_single_weight": 0.70}),
        ("ood_and_r14_soft", {"min_train_r14": soft_r14_floor, "min_ood25": 0.980, "max_single_weight": 0.70}),
        ("gate3_base", {"min_train_r14": 0.985, "min_ood25": 0.975, "max_single_weight": None}),
        ("ood_and_r14_soft_capped", {"min_train_r14": soft_r14_floor, "min_ood25": soft_ood_capped_floor, "max_single_weight": 0.70}),
        ("unconstrained_reference", {"min_train_r14": None, "min_ood25": None, "max_single_weight": None}),
    ]

    tiers_out: Dict[str, Any] = {}
    selected_tier: Optional[str] = None
    for t_name, kw in tier_specs:
        sol = solve_route_minimax_lp(
            M_rt / 100.0,
            defender_names=def_names,
            attacker_names=att_names,
            wr_unit="frac",
            rusher_cols=roles["rusher_cols"],
            macro_cols=roles["macro_cols"],
            endurance_cols=roles["endurance_cols"],
            train_r14_wr=r14_vec,
            ood25_wr=ood_vec,
            lexicographic_tiebreak=True,
            min_active_weight=0.05,
            **kw,
        )
        tiers_out[t_name] = sol
        if sol["feasible"] and selected_tier is None and t_name != "unconstrained_reference":
            selected_tier = t_name

    if selected_tier is None:
        selected_tier = "unconstrained_reference"
    chosen = tiers_out[selected_tier]
    return {
        "route_name": route_name,
        "defenders": defs,
        "num_threats": len(att_names),
        "r14_coeff": {k: round(v, 4) for k, v in r14_vec.items()},
        "ood25_coeff": {k: round(v, 4) for k, v in ood_vec.items()},
        "max_feasible_r14_pct": round(max_feasible_r14, 4),
        "max_feasible_ood25_pct": round(max_feasible_ood25, 4),
        "ood_and_r14_soft_r14_floor_pct": round(soft_r14_floor * 100.0, 4),
        "lp_tiers": tiers_out,
        "selected_tier": selected_tier,
        "selected_weights": chosen["active_defenders"],
        "selected_minimax_wr_pct": chosen["minimax_attacker_wr_pct"],
        "selected_worst_attacker": chosen["worst_attacker"],
        "expected_benchmarks": chosen["expected_benchmarks"],
        "strict_v2_feasible": bool(tiers_out["strict_v2_99_98_5"]["feasible"]),
        "ood_and_r14_soft_feasible": bool(tiers_out["ood_and_r14_soft"]["feasible"]),
    }


# =============================================================================
# 5. Router Export via `build_geometric_router_spec` + CPU RAM Deduplication Check
# =============================================================================

def build_portfolio_v2_router_payload(
    *,
    five_route_weights: Mapping[str, Mapping[str, float]],
    partition_66: Mapping[str, Any],
    discovery: Mapping[str, Any],
    lp_audit_summary: Mapping[str, Any],
    maps_dir: Path = REPO_ROOT / "data" / "maps",
    inspect_checkpoints: bool = True,
    out_path: Optional[Path] = None,
    display_name: str = "Portfolio v2",
) -> Dict[str, Any]:
    """
    Build the exact 66-map `v5_deploy_router_v1` JSON via `build_geometric_router_spec`
    (`scripts/build_portfolio_v2.py`) with ZERO OOD map-name overfitting!
      - `offside`         -> `offside_weights`
      - `dual_ai_short`   -> `dual_lane_weights` (`num_ai_lanes >= 2 AND ai_sep_min >= 50px`)
      - `long_endurance`  -> `long_endurance_weights` (`sent_rbs >= 21.8 AND ai_rbs >= 19.0`, 12 maps)
      - `mid_long`        -> `explicit_overrides` (22 maps, purely geometric `sent_rbs >= 17.5`)
      - `short_mid`       -> `default_weights` (30 maps, purely geometric `sent_rbs < 17.5`)
    """
    cands: Mapping[str, DiscoveredCandidate] = discovery["candidates"]
    ckpt_paths = {nm: c.ckpt_path for nm, c in cands.items()}
    canon_names = {nm: c.canonical_name for nm, c in cands.items()}

    by_route = partition_66["by_route"]
    long_12 = list(by_route["long_endurance"])
    mid_22 = list(by_route["mid_long"])

    mid_w = dict(five_route_weights["mid_long"])
    short_w = dict(five_route_weights["short_mid"])
    mid_overrides = {slug: mid_w for slug in mid_22} if not _weights_match(mid_w, short_w, tol=1e-6) else {}

    desc = (
        f"{display_name} Clean 5-Route Principled Geometric Router (ZERO OOD map-name overfitting): "
        f"offside={dict(five_route_weights['offside'])}, "
        f"dual_ai_short={dict(five_route_weights['dual_ai_short'])}, "
        f"long_endurance(12)={dict(five_route_weights['long_endurance'])}, "
        f"mid_long(22)={mid_w}, short_mid(30)={short_w}."
    )

    payload = build_geometric_router_spec(
        offside_weights=five_route_weights["offside"],
        default_weights=short_w,
        long_endurance_weights=five_route_weights["long_endurance"],
        dual_lane_weights=five_route_weights["dual_ai_short"],
        checkpoint_paths=ckpt_paths,
        canonical_names=canon_names,
        long_rbs_threshold=None,
        explicit_long_maps=long_12,
        dual_ai_sep_min_threshold=DUAL_AI_SEP_MIN_PX,
        explicit_overrides=mid_overrides,
        maps_dir=maps_dir,
        description=desc,
        lp_audit_summary=lp_audit_summary,
        inspect_checkpoints=inspect_checkpoints,
        out_path=None,
    )

    # Annotate explicit 5-route geometric partition metadata (strictly read-only metadata, schema intact!)
    payload["routing_policy"]["five_route_geometry"] = {
        "counts": dict(partition_66["counts"]),
        "thresholds": dict(partition_66["thresholds"]),
        "by_route": {k: list(v) for k, v in by_route.items()},
        "five_route_weights": {k: dict(v) for k, v in five_route_weights.items()},
        "mid_long_merged_into_default": (len(mid_overrides) == 0),
    }

    if out_path is not None:
        _write_json_atomic(out_path, payload)
    return payload


def run_cpu_router_dedup_smoke(
    router_json_path: Path,
    five_route_weights: Mapping[str, Mapping[str, float]],
    partition_66: Mapping[str, Any],
    campaign_log: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Verify on CPU that `V5LiveAgent(router_json=..., device='cpu')` loads every unique
    checkpoint EXACTLY ONCE in RAM and resolves representative maps from all 5 routes!
    """
    from btdb_live.v5_adapter import V5LiveAgent

    rss_before = _get_process_rss_mb()
    agent = V5LiveAgent(router_json=str(router_json_path), map_slug="offside", device="cpu", deterministic=True, seed=2026)
    rss_after_load = _get_process_rss_mb()

    by_route = partition_66["by_route"]
    sample_maps = [
        ("offside", "offside"),
        ("dual_ai_short", by_route["dual_ai_short"][0]),
        ("long_endurance", "vortex"),
        ("long_endurance", "bloon_circles"),
        ("long_endurance", "battle_park"),
        ("mid_long", "area_52"),
        ("mid_long", "mayan_temple"),
        ("short_mid", "a_game"),
        ("short_mid", "wizard_s_keep"),
    ]
    route_checks: Dict[str, Any] = {}
    for grp, slug in sample_maps:
        agent.set_map(slug)
        route_checks[slug] = {
            "expected_group": grp,
            "active_route": agent.active_route,
            "route_label": agent.active_route_label,
            "members": list(agent.member_names),
            "weights": [round(float(w), 4) for w in agent.member_weights.tolist()],
        }
    rss_after_switch = _get_process_rss_mb()

    unique_expected = len({
        d
        for rw in five_route_weights.values()
        for d, wf in rw.items()
        if float(wf) > 1e-9
    })
    if agent.num_unique_loaded_models != unique_expected:
        raise RuntimeError(
            f"RAM deduplication mismatch: V5LiveAgent loaded {agent.num_unique_loaded_models}, "
            f"expected {unique_expected} unique models!"
        )
    rss_delta = round(rss_after_load - rss_before, 2) if (rss_before > 0 and rss_after_load > 0) else -1.0
    _log(
        f"CPU Router Smoke PASS: unique_models={agent.num_unique_loaded_models} | "
        f"rss_delta={rss_delta}MB (loaded={rss_after_load}MB, post_switch={rss_after_switch}MB)",
        campaign_log,
    )
    return {
        "json_path": str(router_json_path),
        "unique_loaded_models": int(agent.num_unique_loaded_models),
        "unique_expected_models": int(unique_expected),
        "dedup_ok": True,
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_switch_mb": rss_after_switch,
        "rss_delta_mb": rss_delta,
        "sample_route_checks": route_checks,
    }


# =============================================================================
# 6. GPU Execution Helpers (H2H Chunked, Missing Core Evals, & Smart Red-Team)
# =============================================================================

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


def _build_redteam_cmd_with_updates(
    *,
    name: str,
    map_paths: Sequence[str],
    max_ticks: int,
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    seed: int,
    dpq_ltc: bool,
    updates: int,
    pfsp_mode: str,
    pfsp_k_sim: int,
    pfsp_init_weights_json: Optional[Path],
    fork_stages_json: Optional[Path],
    data_dir: str,
) -> List[str]:
    cmd = build_redteam_cmd(
        name=name,
        map_paths=list(map_paths),
        max_ticks=int(max_ticks),
        init_ckpt=init_ckpt,
        target_dir=target_dir,
        save_dir=save_dir,
        log_file=log_file,
        seed=int(seed),
        dpq_ltc=bool(dpq_ltc),
        fork_stages_json=fork_stages_json,
        data_dir=data_dir,
    )
    def _set_flag(flag: str, val: str) -> None:
        if flag in cmd:
            idx = cmd.index(flag)
            cmd[idx + 1] = val
        else:
            cmd.extend([flag, val])

    _set_flag("--updates", str(int(updates)))
    _set_flag("--pfsp-mode", str(pfsp_mode))
    _set_flag("--pfsp-k-sim", str(int(pfsp_k_sim)))
    if pfsp_init_weights_json is not None:
        _set_flag("--pfsp-init-weights-json", str(pfsp_init_weights_json))
        _set_flag("--pfsp-switch-every", "1")
    return cmd


def _try_reuse_specialist_redteam(
    *,
    job_name: str,
    route_key: str,
    route_weights: Mapping[str, float],
    required_updates: int,
    raw_summaries: Mapping[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Reuse exact apples-to-apples `500u` `mode=0` specialist red-team certification ONLY
    when the deployed route weights match the certified specialist/route weights within
    `1e-3`, `mode == 0`, and `updates >= required_updates`!
    """
    # 1. Long-4 endurance (`s21_long4`, `s22_long4`, or `s22_long4_gz` solo @ 48k, 500u mode=0)
    if job_name.endswith("_long4_endurance"):
        for sp_key, src_lbl in (
            ("s22_long4_gz", "logs/s22_long4_gz/summary.json"),
            ("s22_long4", "logs/s22_long4_polish/summary.json"),
            ("s21_long4", "logs/s21_long4_specialist/summary.json"),
        ):
            if not _weights_match(route_weights, {sp_key: 1.0}):
                continue
            sp_sum = raw_summaries.get(sp_key)
            if not sp_sum:
                continue
            frt = sp_sum.get("fresh_redteam_long4_48k") or {}
            if (
                int(frt.get("mode", -1)) == 0
                and int(frt.get("updates", 0)) >= int(required_updates)
                and int(frt.get("max_ticks", 0)) >= 48000
                and frt.get("best_wr_48k_pct") is not None
                and Path(str(frt.get("best_ckpt", ""))).is_file()
            ):
                iters_raw = frt.get("iterates_48k") or {}
                iter_wrs = {str(k): float(v["wr_pct"]) for k, v in iters_raw.items() if isinstance(v, Mapping)}
                return {
                    "name": job_name,
                    "route": route_key,
                    "route_weights": dict(route_weights),
                    "reused_from": src_lbl,
                    "mode": 0,
                    "updates": int(frt["updates"]),
                    "max_ticks": int(frt["max_ticks"]),
                    "best_iterate": str(frt["best_iterate"]),
                    "best_ckpt": str(frt["best_ckpt"]),
                    "best_wr_pct": float(frt["best_wr_48k_pct"]),
                    "best_wr_42k_pct": float((frt.get("best_eval_42k") or {}).get("wr_pct", frt["best_wr_48k_pct"])),
                    "best_paired_ci95_pct": frt.get("best_paired_ci95_48k_pct"),
                    "best_wilson_ci95_pct": frt.get("best_wilson_ci95_48k_pct"),
                    "iterates_wr_pct": iter_wrs,
                }

    # 2. Offside routes (`s21_offside` or `s22_offside` exact route weights, 500u mode=0)
    off_suffix_map = {
        "_off_s3_rush": ("rt_s21_s3_rush", "rt_s22_s3_rush"),
        "_off_s2_cross": ("rt_s21_s2_cross", "rt_s22_s2_cross"),
        "_off_s1_main": ("rt_s21_s1_main", "rt_s22_s1_main"),
    }
    for suf, (s21_exp_k, s22_exp_k) in off_suffix_map.items():
        if not job_name.endswith(suf):
            continue
        for sp_key, short_alias, exp_k, src_lbl in (
            ("s22_offside", "s22", s22_exp_k, "logs/s22_offside_fortress/summary.json"),
            ("s21_offside", "s21", s21_exp_k, "logs/s21_offside_specialist/summary.json"),
        ):
            sp_sum = raw_summaries.get(sp_key)
            if not sp_sum:
                continue
            s4 = sp_sum.get("step4_mode0_redteam") or {}
            if s4.get("skipped"):
                continue
            raw_tw = s4.get("target_route_weights") or {}
            mapped_tw = {(sp_key if k == short_alias else str(k)): float(v) for k, v in raw_tw.items()}
            exp = (s4.get("exploiters") or {}).get(exp_k) or {}
            if (
                _weights_match(route_weights, mapped_tw)
                and int(exp.get("mode", -1)) == 0
                and int(exp.get("updates", 0)) >= int(required_updates)
                and exp.get("best_wr_pct") is not None
                and Path(str(exp.get("best_ckpt", ""))).is_file()
            ):
                return {
                    "name": job_name,
                    "route": route_key,
                    "route_weights": dict(route_weights),
                    "reused_from": src_lbl,
                    "mode": 0,
                    "updates": int(exp["updates"]),
                    "max_ticks": int(exp.get("max_ticks", 28000)),
                    "best_iterate": str(exp["best_iterate"]),
                    "best_ckpt": str(exp["best_ckpt"]),
                    "best_wr_pct": float(exp["best_wr_pct"]),
                    "best_paired_ci95_pct": exp.get("best_paired_ci95_pct"),
                    "best_wilson_ci95_pct": exp.get("best_wilson_ci95_pct"),
                    "iterates_wr_pct": dict(exp.get("iterates_wr_pct") or {}),
                }

    # 3. Default midmap route (`s21_midmap` solo on BOTH mid_long & short_mid, 500u mode=0)
    if job_name.endswith("_default_s1_main") and _weights_match(route_weights, {"s21_midmap": 1.0}):
        s21m = raw_summaries.get("s21_midmap")
        if s21m:
            frt = s21m.get("step4_fresh_redteam") or {}
            if (
                int(frt.get("mode", -1)) == 0
                and int(frt.get("updates", 0)) >= int(required_updates)
                and frt.get("best_wr_pct") is not None
                and Path(str(frt.get("best_ckpt", ""))).is_file()
            ):
                iters_raw = frt.get("iterates") or {}
                iter_wrs = {str(k): float(v["wr_pct"]) for k, v in iters_raw.items() if isinstance(v, Mapping)}
                return {
                    "name": job_name,
                    "route": route_key,
                    "route_weights": dict(route_weights),
                    "reused_from": "logs/s21_midmap_specialist/summary.json",
                    "mode": 0,
                    "updates": int(frt["updates"]),
                    "max_ticks": int(frt.get("max_ticks", 28000)),
                    "best_iterate": str(frt["best_iterate"]),
                    "best_ckpt": str(frt["best_ckpt"]),
                    "best_wr_pct": float(frt["best_wr_pct"]),
                    "best_paired_ci95_pct": frt.get("best_paired_ci95_pct"),
                    "best_wilson_ci95_pct": frt.get("best_wilson_ci95_pct"),
                    "iterates_wr_pct": iter_wrs,
                    "route_breakdown": frt.get("route_breakdown"),
                }

    return None


# =============================================================================
# 7. Core Expectations, Strict Dominance Gate & Conditional Promotion
# =============================================================================

def compute_portfolio_v2_core_expectations(
    *,
    five_route_weights: Mapping[str, Mapping[str, float]],
    partition_66: Mapping[str, Any],
    r14_per_map: Mapping[str, Mapping[str, float]],
    ood_per_map: Mapping[str, Mapping[str, float]],
    off_full: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute exact 5-route portfolio-weighted TRAIN_R14, OOD25, and Offside Full expectations."""
    per_map_info = partition_66["per_map"]

    def _weights_for_slug(slug: str) -> Mapping[str, float]:
        grp = per_map_info[slug]["route_group"]
        return five_route_weights[grp]

    # TRAIN_R14 (16 maps)
    ref_d = "s16" if "s16" in r14_per_map else max(r14_per_map.keys(), key=lambda k: len(r14_per_map[k]))
    r14_maps = sorted(r14_per_map[ref_d].keys())
    r14_out: Dict[str, float] = {}
    for m in r14_maps:
        rw = _weights_for_slug(m)
        val = 0.0
        for d, w in rw.items():
            wf = float(w)
            if wf <= 1e-9:
                continue
            if m == "offside":
                val += wf * _offside_r14_score(d, r14_per_map, off_full)
            else:
                val += wf * float((r14_per_map.get(d) or {}).get(m, r14_per_map["s19"].get(m, 95.0)))
        r14_out[m] = round(val, 2)
    r14_mean = round(sum(r14_out.values()) / max(len(r14_out), 1), 2)
    r14_worst_m = min(r14_out, key=lambda k: r14_out[k])

    # OOD25 (25 maps)
    ref_ood = "s16" if "s16" in ood_per_map else max(ood_per_map.keys(), key=lambda k: len(ood_per_map[k]))
    ood_maps = sorted(ood_per_map[ref_ood].keys())
    ood_out: Dict[str, float] = {}
    for m in ood_maps:
        rw = _weights_for_slug(m)
        val = 0.0
        for d, w in rw.items():
            wf = float(w)
            if wf <= 1e-9:
                continue
            if d == "main_c8" and m == "indoor_pools":
                val += wf * MAIN_C8_INDOOR_POOLS_WR
            elif d == "main_c11" and m == "indoor_pools":
                val += wf * MAIN_C11_INDOOR_POOLS_WR
            else:
                val += wf * float((ood_per_map.get(d) or {}).get(m, ood_per_map["s19"].get(m, 95.0)))
        ood_out[m] = round(val, 2)
    ood_mean = round(sum(ood_out.values()) / max(len(ood_out), 1), 2)
    ood_worst_m = min(ood_out, key=lambda k: ood_out[k])

    # Offside Full (9,800g mixture expectation)
    off_w = {d: float(w) for d, w in five_route_weights["offside"].items() if float(w) > 1e-9}

    def _mix_off(key: str) -> float:
        return round(sum(w * float(off_full[d][key]) for d, w in off_w.items()), 2)

    m4_opps = sorted(off_full["s16"].get("m4_per_opponent", {}).keys())
    m4_mix_per_opp: Dict[str, float] = {}
    if m4_opps and all(bool(off_full[d].get("m4_per_opponent")) for d in off_w):
        m4_mix_per_opp = {
            opp: round(sum(w * float(off_full[d]["m4_per_opponent"][opp]) for d, w in off_w.items()), 2)
            for opp in m4_opps
        }
    m4_worst_opp = min(m4_mix_per_opp, key=lambda k: m4_mix_per_opp[k]) if m4_mix_per_opp else ""
    m4_worst_wr = m4_mix_per_opp[m4_worst_opp] if m4_worst_opp else _mix_off("m4_worst_wr")

    return {
        "train_r14": {
            "mean_wr_pct": r14_mean,
            "worst_map": r14_worst_m,
            "worst_wr_pct": r14_out[r14_worst_m],
            "per_map": r14_out,
        },
        "ood25": {
            "mean_wr_pct": ood_mean,
            "worst_map": ood_worst_m,
            "worst_wr_pct": ood_out[ood_worst_m],
            "indoor_pools_wr_pct": ood_out.get("indoor_pools", 0.0),
            "wizard_s_keep_wr_pct": ood_out.get("wizard_s_keep", 0.0),
            "bloon_circles_wr_pct": ood_out.get("bloon_circles", 0.0),
            "battle_river_wr_pct": ood_out.get("battle_river", 0.0),
            "battle_park_wr_pct": ood_out.get("battle_park", 0.0),
            "per_map": ood_out,
        },
        "offside_full_9800g_expectation": {
            "dfa_ref_wr_pct": _mix_off("dfa_ref_wr"),
            "r13_punisher_wr_pct": _mix_off("r13_punisher_wr"),
            "m2_10bot_macro_wr_pct": _mix_off("m2_10bot_macro_wr"),
            "m4_mean_wr_pct": _mix_off("m4_mean_wr"),
            "m4_worst_member": m4_worst_opp,
            "m4_worst_wr_pct": m4_worst_wr,
            "m4_per_opponent": m4_mix_per_opp,
            "m5_passed_count": min(int(off_full[d]["m5_passed_count"]) for d in off_w),
            "w01_11": round(sum(w * float(off_full[d]["w01_11"]) for d, w in off_w.items()), 4),
        },
    }


def evaluate_strict_v2_promotion_gate(
    *,
    all_5_gates_passed: bool,
    v2_summary_like: Mapping[str, Any],
    v1_summary: Mapping[str, Any],
    direct_h2h_vs_v1: Mapping[str, Any],
    verify_raw: Mapping[str, Any],
    display_name: str = "Portfolio v2",
    short_tag: str = "v2",
) -> Dict[str, Any]:
    """
    Step 5 Strict Dominance Promotion Gate (`PROMOTE_V2` / `PROMOTE_V3` vs `HOLD_V1`):
      1. ALL 5 Dual-Layer Gates PASS (including CPU 66-map `verify_btdb_live_release.py`
         5/5 PASS with `max_live_obs_diff == 0.0`, `lategame_max_live_obs_diff == 0.0`,
         `mask_mismatches == 0`).
      2. `compare_portfolios_from_summaries` reports strict dominance.
      3. Strict improvement on worst-case `mode=0` exploitability (`v2_g2b < v1_g2b`).
      4. Non-regression + improvement on `OOD25` & `TRAIN_R14` (`v2_ood25 >= v1_ood25` AND
         `v2_r14 >= v1_r14`).
      5. Direct Mirrored H2H vs Portfolio v1: 4-regime mean `> 50.0%` AND
         `24m >= 50.0%` AND `OOD25 >= 50.0%`.
    """
    comp = compare_portfolios_from_summaries(
        portfolio_v1_summary=v1_summary,
        candidate_summaries={display_name: v2_summary_like},
    )
    dom = comp["dominance"][display_name]

    v1_sc = v1_summary["scorecard"]
    v2_sc = v2_summary_like["scorecard"]
    v1_g2b = float(v1_sc["gate2b_mode0_per_route_redteam"]["worst_route_wr"])
    v2_g2b = float(v2_sc["gate2b_mode0_per_route_redteam"]["worst_route_wr"])
    v1_r14 = float(v1_sc["gate3_core_benchmarks"]["train_r14_wr_pct"])
    v2_r14 = float(v2_sc["gate3_core_benchmarks"]["train_r14_wr_pct"])
    v1_ood = float(v1_sc["gate3_core_benchmarks"]["ood25_wr_pct"])
    v2_ood = float(v2_sc["gate3_core_benchmarks"]["ood25_wr_pct"])

    h2h_24m = float(direct_h2h_vs_v1["mm24"]["wr_pct"])
    h2h_off = float(direct_h2h_vs_v1["offside"]["wr_pct"])
    h2h_ood = float(direct_h2h_vs_v1["ood25"]["wr_pct"])
    h2h_l4 = float(direct_h2h_vs_v1["long4_42k"]["wr_pct"])
    h2h_mean4 = round((h2h_24m + h2h_off + h2h_ood + h2h_l4) / 4.0, 2)

    g5 = verify_raw["gate5_rust_btdb_env_parity"]
    live_bit_exact = bool(
        verify_raw.get("all_passed")
        and float(g5.get("max_live_obs_diff", 1.0)) == 0.0
        and float(g5.get("lategame_max_live_obs_diff", 1.0)) == 0.0
        and int(g5.get("live_type_mask_mismatches", 1)) == 0
        and int(g5.get("live_ptr_mask_mismatches", 1)) == 0
        and int(g5.get("live_cand_mask_mismatches", 1)) == 0
        and int(g5.get("lategame_mask_mismatches", 1)) == 0
    )

    checks = {
        "all_5_dual_layer_gates_passed": bool(all_5_gates_passed),
        "live_66map_bit_exact_passed": live_bit_exact,
        "compare_portfolios_strict_dominance": bool(dom["strictly_dominates"]),
        "mode0_worst_exploitability_strictly_better": bool(v2_g2b < v1_g2b - 1e-6),
        "train_r14_non_regression": bool(v2_r14 >= v1_r14 - 1e-6),
        "ood25_non_regression": bool(v2_ood >= v1_ood - 1e-6),
        "direct_h2h_beats_v1": bool(h2h_mean4 > 50.0 and h2h_24m >= 50.0 and h2h_ood >= 50.0),
    }
    promote = all(checks.values())

    reasons: List[str] = []
    if not checks["all_5_dual_layer_gates_passed"]:
        reasons.append("Not all 5 Dual-Layer Gates passed.")
    if not checks["live_66map_bit_exact_passed"]:
        reasons.append("CPU 66-map verify_btdb_live_release.py failed bit-exact live_obs/lategame/mask parity.")
    if not checks["compare_portfolios_strict_dominance"]:
        reasons.extend(dom.get("reasons") or ["compare_portfolios_from_summaries did not pass strict dominance."])
    if not checks["mode0_worst_exploitability_strictly_better"]:
        reasons.append(f"Worst mode=0 exploitability did not strictly improve ({v1_g2b:.2f}% -> {v2_g2b:.2f}%).")
    if not checks["train_r14_non_regression"]:
        reasons.append(f"TRAIN_R14 regressed ({v1_r14:.2f}% -> {v2_r14:.2f}%).")
    if not checks["ood25_non_regression"]:
        reasons.append(f"OOD25 regressed ({v1_ood:.2f}% -> {v2_ood:.2f}%).")
    if not checks["direct_h2h_beats_v1"]:
        reasons.append(
            f"Direct H2H vs Portfolio v1 insufficient (mean4={h2h_mean4:.2f}%, 24m={h2h_24m:.2f}%, OOD25={h2h_ood:.2f}%)."
        )

    promote_label = f"PROMOTE_{short_tag.upper()}"
    return {
        "decision": promote_label if promote else "HOLD_V1",
        "promote_v2": promote,
        "promote_candidate": promote,
        "checks": checks,
        "deltas_v2_minus_v1": {
            "mode0_worst_route_wr_pp": round(v2_g2b - v1_g2b, 2),
            "train_r14_pp": round(v2_r14 - v1_r14, 2),
            "ood25_pp": round(v2_ood - v1_ood, 2),
            "direct_h2h_vs_v1_mean4_pct": h2h_mean4,
            "direct_h2h_vs_v1_24m_pct": h2h_24m,
            "direct_h2h_vs_v1_ood25_pct": h2h_ood,
            "direct_h2h_vs_v1_offside_pct": h2h_off,
            "direct_h2h_vs_v1_long4_42k_pct": h2h_l4,
        },
        "compare_portfolios_dominance": dom,
        "comparison_markdown": comp["markdown"],
        "reasons": reasons,
    }


def apply_promotion_and_run_cpu_tests(
    *,
    router_v2_rel: str,
    campaign_log: Path,
) -> Dict[str, Any]:
    """
    Update `DEFAULT_V5_RELEASE_ROUTER` in `btdb_live/run_live.py` to `router_v2_rel`
    and execute ALL 10+ CPU `btdb_live` test suites (`CUDA_VISIBLE_DEVICES=""`).
    Automatically reverts `btdb_live/run_live.py` if ANY test fails!
    """
    run_live_path = REPO_ROOT / RUN_LIVE_REL
    orig_text = run_live_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'^DEFAULT_V5_RELEASE_ROUTER\s*=\s*PROJECT_ROOT\s*/.*$',
        flags=re.MULTILINE,
    )
    parts = [p for p in router_v2_rel.replace("\\", "/").split("/") if p]
    expr = " / ".join(f'"{p}"' for p in parts)
    replacement = f"DEFAULT_V5_RELEASE_ROUTER = PROJECT_ROOT / {expr}"
    new_text, n_sub = pattern.subn(replacement, orig_text, count=1)
    if n_sub != 1:
        raise RuntimeError(f"Could not locate DEFAULT_V5_RELEASE_ROUTER assignment in {run_live_path}")

    run_live_path.write_text(new_text, encoding="utf-8")
    _log(f"Updated DEFAULT_V5_RELEASE_ROUTER in {RUN_LIVE_REL} -> {router_v2_rel}", campaign_log)

    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", RAYON_NUM_THREADS="4")
    suite_results: Dict[str, Any] = {}
    all_tests_ok = True
    for rel_test in BTDB_LIVE_CPU_TEST_SUITES:
        tp = REPO_ROOT / rel_test
        if not tp.is_file():
            continue
        t0 = time.perf_counter()
        proc = subprocess.run(
            [PY_EXE, "-m", "unittest", str(tp), "-v"],
            cwd=str(REPO_ROOT),
            env=cpu_env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        ok = (proc.returncode == 0)
        if not ok:
            all_tests_ok = False
        suite_results[rel_test] = {
            "passed": ok,
            "returncode": int(proc.returncode),
            "wall_s": round(time.perf_counter() - t0, 2),
            "stderr_tail": (proc.stderr or "").splitlines()[-8:],
        }
        _log(f"CPU Test Suite {rel_test}: {'PASS' if ok else 'FAIL'} ({suite_results[rel_test]['wall_s']}s)", campaign_log)

    reverted = False
    if not all_tests_ok:
        run_live_path.write_text(orig_text, encoding="utf-8")
        reverted = True
        _log("CPU btdb_live test failure detected — REVERTED btdb_live/run_live.py back to Portfolio v1!", campaign_log)

    return {
        "promoted": bool(all_tests_ok),
        "reverted": reverted,
        "router_v2_rel": router_v2_rel,
        "suites_executed": len(suite_results),
        "suites_passed": sum(1 for r in suite_results.values() if r["passed"]),
        "suite_results": suite_results,
    }


# =============================================================================
# 8. Markdown Certification Report Generator
# =============================================================================

def render_portfolio_v2_report_md(summary: Mapping[str, Any]) -> str:
    display_name = str(summary.get("display_name") or "Portfolio v2")
    sc = summary["scorecard"]
    promo = summary["step5_promotion_gate"]
    part = summary["step0_discovery"]["partition_66"]
    routes = summary["five_route_weights"]
    rt = summary["step2_mode0_route_redteam"]["exploiters"]
    ce = summary["step3_benchmarks_and_h2h"]["core_expectations"]
    off_exp = ce["offside_full_9800g_expectation"]
    g5 = summary["step4_verify_66map"]
    dh = summary["step3_benchmarks_and_h2h"]["direct_h2h_vs_all"]

    lines: List[str] = [
        f"# {display_name} — Master Certification Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Portfolio Tag:** `{summary.get('portfolio_tag', 'portfolio_v2')}`",
        f"- **Release Router:** `{summary['router_json']}` (`v5_deploy_router_v1`)",
        f"- **Summary Artifact:** `{summary['summary_json']}`",
        f"- **Orchestrator:** `scripts/run_portfolio_v2_certification.py`",
        f"- **Discovered Wave-2 Specialists:** `{summary['step0_discovery']['wave2_present']}` (pending: `{summary['step0_discovery']['wave2_pending']}`)",
        f"- **Discovered Wave-3 Specialists:** `{summary['step0_discovery'].get('wave3_present', [])}` (pending: `{summary['step0_discovery'].get('wave3_pending', [])}`)",
        f"- **Strict Dominance Promotion Gate:** **`{promo['decision']}`** (all 5 gates: `{sc['all_5_gates_passed']}`)",
        "",
        "---",
        "",
        "## 1. Executive Scorecard (All 5 Dual-Layer Gates)",
        "",
        "| Gate | Result | Status |",
        "|:---|:---|:---:|",
        f"| **Gate 1 — Direct Mirrored H2H** | vs `portfolio_v1`: `{dh['portfolio_v1']['mean4_pct']:.2f}%` (24m `{dh['portfolio_v1']['mm24']['wr_pct']:.2f}%`, OOD25 `{dh['portfolio_v1']['ood25']['wr_pct']:.2f}%`) | **{'PASS' if sc['gate1_direct_h2h']['passed'] else 'FAIL'}** |",
        f"| **Gate 2A — Widened Known Pool + Fresh (`<= 68.0%`)** | Worst: `{sc['gate2a_widened_known_plus_fresh']['effective_worst_attacker_wr']:.2f}%` via `{sc['gate2a_widened_known_plus_fresh']['worst_regime']}:{sc['gate2a_widened_known_plus_fresh']['worst_attacker_name']}` | **{'PASS' if sc['gate2a_widened_known_plus_fresh']['passed'] else 'FAIL'}** |",
        f"| **Gate 2B — Per-Route `500u` `mode=0` Red-Team (`<= 68.0%`)** | Worst: `{sc['gate2b_mode0_per_route_redteam']['worst_route_wr']:.2f}%` via `{sc['gate2b_mode0_per_route_redteam']['worst_route']}` | **{'PASS' if sc['gate2b_mode0_per_route_redteam']['passed'] else 'FAIL'}** |",
        f"| **Gate 3 — Core Benchmarks** | `TRAIN_R14={ce['train_r14']['mean_wr_pct']:.2f}%`, `OOD25={ce['ood25']['mean_wr_pct']:.2f}%` (`indoor_pools={ce['ood25']['indoor_pools_wr_pct']:.1f}%`), `DfaRef={off_exp['dfa_ref_wr_pct']:.2f}%`, `R13P={off_exp['r13_punisher_wr_pct']:.2f}%`, `M4_worst={off_exp['m4_worst_wr_pct']:.2f}%` | **{'PASS' if sc['gate3_core_benchmarks']['passed'] else 'FAIL'}** |",
        f"| **Gate 4 — Mechanistic + 66-Map CPU Live Parity** | `verify_66map={sc['gate4_mechanistic_and_live_parity']['verify_66map_all_passed']}`, `max_live_obs_diff={sc['gate4_mechanistic_and_live_parity']['checks']['live_obs_parity']['max_live_obs_diff']}`, `mask_mismatches={sc['gate4_mechanistic_and_live_parity']['checks']['live_obs_parity']['mask_mismatches']}` | **{'PASS' if sc['gate4_mechanistic_and_live_parity']['passed'] else 'FAIL'}** |",
        "",
        "---",
        "",
        "## 2. Clean 5-Route Principled Geometric Architecture (66/66 Maps, ZERO OOD Overfitting)",
        "",
        "| Route | Geometric Rule | Maps | Deployed Weights |",
        "|:---|:---|---:|:---|",
        f"| `offside` | `slug == 'offside'` | {part['counts']['offside']} | `{routes['offside']}` |",
        f"| `dual_ai_short` | `num_ai_lanes >= 2 AND ai_sep_min >= 50.0px` | {part['counts']['dual_ai_short']} | `{routes['dual_ai_short']}` |",
        f"| `long_endurance` | `sent_rbs >= 21.8 AND ai_rbs >= 19.0` | {part['counts']['long_endurance']} | `{routes['long_endurance']}` |",
        f"| `mid_long` | `sent_rbs >= 17.5` (excl. `long_endurance`) | {part['counts']['mid_long']} | `{routes['mid_long']}` |",
        f"| `short_mid` | `sent_rbs < 17.5` (excl. `offside`/`dual_ai_short`) | {part['counts']['short_mid']} | `{routes['short_mid']}` |",
        "",
        "---",
        "",
        "## 3. Per-Route `500u` `mode=0` (`512/512`, ZERO Bots!) Red-Team Results",
        "",
        "| Exploiter | Target Route | Reused Cert? | Best Iter | Best WR | Full 24m WR | Status (`<= 68%`) |",
        "|:---|:---|:---|:---:|---:|---:|:---:|",
    ]
    for nm, rec in rt.items():
        reused = rec.get("reused_from") or "fresh_500u"
        st = "PASS" if float(rec["best_wr_pct"]) <= 68.0 else "FAIL"
        lines.append(
            f"| `{nm}` | `{rec['route']}` | `{reused}` | `{rec['best_iterate']}` | "
            f"**{float(rec['best_wr_pct']):.2f}%** | {float(rec.get('full_24m_portfolio_wr_pct', 0.0)):.2f}% | **{st}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Direct Mirrored H2H (`Portfolio v2` vs `Portfolio v1` & Every Single Champion)",
        "",
        "| Opponent | 24m Routed | Offside | OOD25 Routed | Long-4 @ 42k | 4-Regime Mean |",
        "|:---|---:|---:|---:|---:|---:|",
    ])
    for opp, r in dh.items():
        lines.append(
            f"| **`{opp}`** | {r['mm24']['wr_pct']:.2f}% | {r['offside']['wr_pct']:.2f}% | "
            f"{r['ood25']['wr_pct']:.2f}% | {r['long4_42k']['wr_pct']:.2f}% | **{r['mean4_pct']:.2f}%** |"
        )

    lines.extend([
        "",
        "---",
        "",
        promo["comparison_markdown"].strip(),
        "",
        "---",
        "",
        "## 5. Promotion Decision & Disk Hygiene",
        "",
        f"- **Promotion Decision:** `{promo['decision']}` (`--allow-promote` applied: `{summary.get('step5_promotion_action', {}).get('promoted', False)}`)",
        f"- **Notes:** `{promo['reasons'] or ['All strict dominance criteria met!']}`",
        f"- **Disk Cleanup:** pruned `{summary['disk_hygiene']['pruned_files_count']}` files (`{summary['disk_hygiene']['pruned_gb']:.3f} GB` reclaimed; `C:` free `{summary['disk_hygiene']['c_free_gb_end']:.2f} GB`).",
        f"- **66-Map CPU Verify Target:** `{g5.get('target', '')}` | `all_passed={g5.get('all_passed', False)}`",
        "",
    ])
    return "\n".join(lines)


# =============================================================================
# 9. CPU-Only `--dry-run` Full Verification Harness
# =============================================================================

def _partner_route_placeholder_score(
    m: str,
    *,
    suite: str,
    ms_defs: Sequence[str],
    route_group: str,
    suite_maps: Sequence[str],
    per_map_5: Mapping[str, Mapping[str, Any]],
    telemetry: Mapping[str, Any],
) -> float:
    """
    Purely geometric 0.70/0.30 top-2 defender placeholder score on `route_group`
    for `suite` (`r14` or `ood`) so solving `mid_long` before `short_mid` does
    not artificially depress `ood25_coeff` below 98.0% (ZERO OOD map hardcoding!).
    """
    src = telemetry["r14_per_map"] if suite == "r14" else telemetry["ood_per_map"]
    grp_maps = [x for x in suite_maps if per_map_5[x]["route_group"] == route_group]
    avail = [d for d in ms_defs if d in src]
    if not avail:
        return 95.0
    ranked = sorted(
        avail,
        key=lambda d: sum(float(src[d].get(x, 95.0)) for x in grp_maps),
        reverse=True,
    )
    if len(ranked) >= 2:
        return 0.70 * float(src[ranked[0]].get(m, 95.0)) + 0.30 * float(src[ranked[1]].get(m, 95.0))
    return float(src[ranked[0]].get(m, 95.0))


def run_dry_run_verification(
    *,
    maps_dir: Path,
    tag_cfg: Mapping[str, Any],
    ckpt_root: Path,
    log_root: Path,
    report_md_path: Path,
) -> Dict[str, Any]:
    """
    Strictly CPU-only `--dry-run` verification (ZERO GPU usage, ZERO heavy checkpoints written):
      1. Auto-discovers all existing champions (`s16..s20` + `main_c8`) + Wave-2 (`s21_*`)
         + Wave-3 (`s22_long4`, `s22_offside`) specialists.
      2. Auto-discovers expanded frozen opponent pool (`pool_71+`, incl. `rt_v2_*` exploiters).
      3. Verifies exact 66-map 5-route geometric partition (`1 + 1 + 12 + 22 + 30 = 66`,
         exact 12 `long_endurance` maps, `indoor_pools` = sole `dual_ai_short` map).
      4. Loads historical telemetry & runs multi-constraint minimax LP smoke across ALL 5 routes
         (verifying `ood_and_r14_soft` prevents 95% single-model collapse and preserves
         `OOD25 >= 98.0%` & `max_single_weight <= 0.70` with ZERO OOD map hardcoding!).
      5. Verifies `build_geometric_router_spec(..., inspect_checkpoints=False)` export schema
         and exact `compute_exact_nash_raw_weights` inverse-mix math (`drift < 1e-6`).
      6. Verifies `compare_portfolios_from_summaries` against `logs/portfolio_v1/summary.json`.
    """
    t0 = time.perf_counter()
    discovery = discover_candidates(REPO_ROOT)
    pool_info = discover_expanded_opponent_pool(REPO_ROOT)
    partition_66 = partition_66_maps_five_routes(maps_dir=maps_dir)
    telemetry = load_candidate_telemetry(discovery, REPO_ROOT)

    # Verify zero-leakage training pool helper is intact
    _slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(maps_dir))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Training pool zero-leakage check failed: {leak_audit}")

    # 1. Offside LP smoke using real cached Offside cells across discovered Offside defenders
    off_defs_smoke = [d for d in discovery["route_defenders"]["offside"] if d in telemetry["cached_offside_matrix"]]
    common_off_att = sorted(
        set.intersection(*(set(telemetry["cached_offside_matrix"][d].keys()) for d in off_defs_smoke))
    )
    M_off_real = {
        a: {d: float(telemetry["cached_offside_matrix"][d][a]) for d in off_defs_smoke}
        for a in common_off_att
    }
    off_lp_real = solve_offside_route_lp(
        M_off_real,
        off_defs_smoke,
        off_full=telemetry["off_full"],
        critic_diag=telemetry["critic_diag"],
    )

    # 2. Synthetic Wave-3 Offside LP smoke (proving strict_v2 tier solves when s22_offside arrives!)
    synth_d = "s22_offside_synth" if "s22_offside" in off_defs_smoke else "s22_offside"
    M_off_w3 = {a: dict(row, **{synth_d: max(0.0, min(42.0, min(row.values()) - 3.0))}) for a, row in M_off_real.items()}
    off_full_w3 = dict(telemetry["off_full"], **{synth_d: {"dfa_ref_wr": 99.5, "r13_punisher_wr": 99.2, "m4_worst_wr": 86.0}})
    critic_w3 = dict(telemetry["critic_diag"], **{synth_d: {"a_pre20_dv": -0.0012, "r7_dv": -0.0008}})
    off_lp_w3_smoke = solve_offside_route_lp(
        M_off_w3,
        off_defs_smoke + [synth_d],
        off_full=off_full_w3,
        critic_diag=critic_w3,
    )
    if not off_lp_w3_smoke["strict_v2_feasible"]:
        raise RuntimeError("Synthetic Wave-3 strict_v2 Offside LP unexpectedly infeasible!")

    # 3. dual_ai_short route selection (`main_c8` 92.0%!)
    dual_sel = select_dual_ai_short_route(telemetry, discovery)

    # 4. long_endurance LP smoke on real cached frozen breakers
    l4_defs_smoke = [d for d in discovery["route_defenders"]["long_endurance"] if d in telemetry["cached_long4_matrix"]]
    common_l4_att = sorted(
        set.intersection(*(set(telemetry["cached_long4_matrix"][d].keys()) for d in l4_defs_smoke))
    )
    M_l4_real = {
        a: {d: float(telemetry["cached_long4_matrix"][d][a]) for d in l4_defs_smoke}
        for a in common_l4_att
    }
    l4_lp_real = solve_long_endurance_route_lp(
        M_l4_real,
        l4_defs_smoke,
        endurance_diag=telemetry["endurance_diag"],
    )

    # 5. mid_long & short_mid LP smoke (prefers real Portfolio v2 Step 1C matrices when present!)
    pv2_s1c = _safe_load_json(str(REPO_ROOT / "logs" / "portfolio_v2" / "step1c_mid_short_lp.json"))
    if pv2_s1c and pv2_s1c.get("matrix_mid_long") and pv2_s1c.get("matrix_short_mid"):
        M_ml_smoke = pv2_s1c["matrix_mid_long"]
        M_sm_smoke = pv2_s1c["matrix_short_mid"]
        sample_row = next(iter(M_ml_smoke.values()))
        ms_defs_smoke = [d for d in discovery["route_defenders"]["mid_long"] if d in sample_row]
        ms_matrix_source = "logs/portfolio_v2/step1c_mid_short_lp.json"
    else:
        ms_defs_smoke = [d for d in ("s16", "s17", "s18", "s19") if d in telemetry["cached_other19_matrix"]]
        common_o19_att = sorted(
            set.intersection(*(set(telemetry["cached_other19_matrix"][d].keys()) for d in ms_defs_smoke))
        )
        M_ml_smoke = {a: {d: float(telemetry["cached_other19_matrix"][d][a]) for d in ms_defs_smoke} for a in common_o19_att}
        M_sm_smoke = M_ml_smoke
        ms_matrix_source = "cached_other19_matrix"

    ms_bench = _compute_joint_mid_short_benchmark_inputs(
        defenders=ms_defs_smoke,
        partition_66=partition_66,
        r14_per_map=telemetry["r14_per_map"],
        ood_per_map=telemetry["ood_per_map"],
        off_full=telemetry["off_full"],
        offside_weights=off_lp_real["selected_weights"],
        long_endurance_weights=l4_lp_real["selected_weights"],
        dual_ai_indoor_pools_wr=dual_sel["expected_indoor_pools_wr_pct"],
    )
    ml_lp_real, sm_lp_real, ms_joint_meta = solve_mid_short_joint_lp(
        matrix_mid_long=M_ml_smoke,
        matrix_short_mid=M_sm_smoke,
        defenders=ms_defs_smoke,
        r14_fixed_sum=ms_bench["r14_fixed_sum"],
        r14_ml_sum=ms_bench["r14_ml_sum"],
        r14_sm_sum=ms_bench["r14_sm_sum"],
        n_r14_maps=ms_bench["n_r14_maps"],
        ood_fixed_sum=ms_bench["ood_fixed_sum"],
        ood_ml_sum=ms_bench["ood_ml_sum"],
        ood_sm_sum=ms_bench["ood_sm_sum"],
        n_ood_maps=ms_bench["n_ood_maps"],
    )

    # Assert Step 1C joint LP fix: never collapses >0.70 onto one model when constrained tier solves!
    assert ml_lp_real["selected_tier"] != "unconstrained_reference", "mid_long unexpectedly fell to unconstrained_reference!"
    assert sm_lp_real["selected_tier"] != "unconstrained_reference", "short_mid unexpectedly fell to unconstrained_reference!"
    assert max(ml_lp_real["selected_weights"].values()) <= 0.70 + 1e-6
    assert max(sm_lp_real["selected_weights"].values()) <= 0.70 + 1e-6

    five_route_weights = {
        "offside": off_lp_real["selected_weights"],
        "dual_ai_short": dual_sel["weights"],
        "long_endurance": l4_lp_real["selected_weights"],
        "mid_long": ml_lp_real["selected_weights"],
        "short_mid": sm_lp_real["selected_weights"],
    }

    # 6. Build in-memory 66-map geometric router spec (ZERO files written during --dry-run!)
    router_payload = build_portfolio_v2_router_payload(
        five_route_weights=five_route_weights,
        partition_66=partition_66,
        discovery=discovery,
        lp_audit_summary={
            "portfolio_tag": tag_cfg["portfolio_tag"],
            "offside_tier": off_lp_real["selected_tier"],
            "offside_minimax_wr_pct": off_lp_real["selected_minimax_wr_pct"],
            "long_endurance_minimax_wr_pct": l4_lp_real["selected_minimax_wr_pct"],
            "mid_long_tier": ml_lp_real["selected_tier"],
            "mid_long_minimax_wr_pct": ml_lp_real["selected_minimax_wr_pct"],
            "short_mid_tier": sm_lp_real["selected_tier"],
            "short_mid_minimax_wr_pct": sm_lp_real["selected_minimax_wr_pct"],
        },
        maps_dir=maps_dir,
        inspect_checkpoints=False,
        out_path=None,
        display_name=tag_cfg["display_name"],
    )

    # 7. Exact inverse-mix Nash weight math verification
    _, eff_w = compute_exact_nash_raw_weights({"s16": 0.40, "s18": 0.25, "s19": 0.35})
    inv_mix_err = max(abs(eff_w[k] - v) for k, v in {"s16": 0.40, "s18": 0.25, "s19": 0.35}.items())
    if inv_mix_err > 1e-6:
        raise RuntimeError(f"Inverse-mix Nash weight drift too high: {inv_mix_err}")

    # 8. Core expectation & Portfolio v1 comparison sanity check
    core_exp = compute_portfolio_v2_core_expectations(
        five_route_weights=five_route_weights,
        partition_66=partition_66,
        r14_per_map=telemetry["r14_per_map"],
        ood_per_map=telemetry["ood_per_map"],
        off_full=telemetry["off_full"],
    )
    assert core_exp["train_r14"]["mean_wr_pct"] >= 98.5 - 1e-6, (
        f"Expected TRAIN_R14 >= 98.5% under joint mid/short LP, got {core_exp['train_r14']['mean_wr_pct']}"
    )
    assert core_exp["ood25"]["mean_wr_pct"] >= 98.0 - 1e-6, (
        f"Expected OOD25 >= 98.0% under joint mid/short LP, got {core_exp['ood25']['mean_wr_pct']}"
    )
    v1_comp = compare_portfolios_from_summaries(portfolio_v1_summary=telemetry["portfolio_v1_summary"])

    return {
        "dry_run": "PASS",
        "device": "cpu_only",
        "portfolio_tag": tag_cfg["portfolio_tag"],
        "display_name": tag_cfg["display_name"],
        "output_paths": {
            "ckpt_root": str(ckpt_root),
            "log_root": str(log_root),
            "report_md": str(report_md_path),
            "router_json": str(log_root / tag_cfg["router_name"]),
            "verify_66map_json": str(log_root / tag_cfg["verify_json_name"]),
            "redteam_names": dict(tag_cfg["rt_names"]),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
        "c_free_gb": _c_free_gb(),
        "candidates_discovered": discovery["candidate_names"],
        "wave2_present": discovery["wave2_present"],
        "wave2_pending": discovery["wave2_pending"],
        "wave3_present": discovery["wave3_present"],
        "wave3_pending": discovery["wave3_pending"],
        "route_defenders": discovery["route_defenders"],
        "expanded_pool_count": pool_info["pool_count"],
        "expanded_pool_s20_pv1_added": len(pool_info["added_s20_pv1"]),
        "expanded_pool_s21_added": len(pool_info["added_s21"]),
        "expanded_pool_pv2_rt_added": list(pool_info["added_pv2"]),
        "expanded_pool_s22_added": list(pool_info["added_s22"]),
        "long4_breakers_discovered": pool_info["long4_breaker_names"],
        "mm24_threats_count": len(pool_info["mm24_threat_names"]),
        "partition_66_counts": partition_66["counts"],
        "partition_66_total": partition_66["total_maps"],
        "partition_66_long_endurance_12": partition_66["by_route"]["long_endurance"],
        "partition_66_dual_ai_short": partition_66["by_route"]["dual_ai_short"],
        "lp_smoke": {
            "offside_real": {
                "defenders": off_defs_smoke,
                "common_attackers": len(common_off_att),
                "strict_v2_feasible": off_lp_real["strict_v2_feasible"],
                "selected_tier": off_lp_real["selected_tier"],
                "minimax_wr_pct": off_lp_real["selected_minimax_wr_pct"],
                "worst_rusher_wr_pct": off_lp_real["selected_worst_rusher_wr_pct"],
                "weights": off_lp_real["selected_weights"],
            },
            "offside_synthetic_wave3_strict_v2": {
                "strict_v2_feasible": off_lp_w3_smoke["strict_v2_feasible"],
                "selected_tier": off_lp_w3_smoke["selected_tier"],
                "minimax_wr_pct": off_lp_w3_smoke["selected_minimax_wr_pct"],
                "weights": off_lp_w3_smoke["selected_weights"],
            },
            "dual_ai_short": dual_sel,
            "long_endurance_real": {
                "defenders": l4_defs_smoke,
                "breakers": len(common_l4_att),
                "selected_tier": l4_lp_real["selected_tier"],
                "minimax_wr_pct": l4_lp_real["selected_minimax_wr_pct"],
                "weights": l4_lp_real["selected_weights"],
            },
            "mid_long_real": {
                "matrix_source": ms_matrix_source,
                "selected_tier": ml_lp_real["selected_tier"],
                "ood_and_r14_soft_feasible": ml_lp_real["ood_and_r14_soft_feasible"],
                "minimax_wr_pct": ml_lp_real["selected_minimax_wr_pct"],
                "weights": ml_lp_real["selected_weights"],
                "expected_benchmarks": ml_lp_real["expected_benchmarks"],
            },
            "short_mid_real": {
                "matrix_source": ms_matrix_source,
                "selected_tier": sm_lp_real["selected_tier"],
                "ood_and_r14_soft_feasible": sm_lp_real["ood_and_r14_soft_feasible"],
                "minimax_wr_pct": sm_lp_real["selected_minimax_wr_pct"],
                "weights": sm_lp_real["selected_weights"],
                "expected_benchmarks": sm_lp_real["expected_benchmarks"],
            },
            "mid_short_joint_meta": ms_joint_meta,
        },
        "router_spec_smoke": {
            "schema": router_payload["schema"],
            "num_routes_in_json": len(router_payload["routes"]),
            "num_unique_defenders": router_payload["portfolio_v2_audit"]["num_unique_defenders"],
            "unique_defenders": router_payload["portfolio_v2_audit"]["unique_defenders"],
            "num_total_maps_audited": router_payload["routing_policy"]["num_total_maps_audited"],
            "route_rule_counts": router_payload["routing_policy"]["route_rule_counts"],
        },
        "core_expectation_smoke": {
            "train_r14_mean_wr_pct": core_exp["train_r14"]["mean_wr_pct"],
            "ood25_mean_wr_pct": core_exp["ood25"]["mean_wr_pct"],
            "indoor_pools_wr_pct": core_exp["ood25"]["indoor_pools_wr_pct"],
            "wizard_s_keep_wr_pct": core_exp["ood25"]["wizard_s_keep_wr_pct"],
            "offside_dfa_ref_pct": core_exp["offside_full_9800g_expectation"]["dfa_ref_wr_pct"],
            "offside_m4_worst_pct": core_exp["offside_full_9800g_expectation"]["m4_worst_wr_pct"],
        },
        "inverse_mix_max_err": round(inv_mix_err, 9),
        "v1_baseline_loaded_ok": bool(v1_comp["baseline"]["dual_layer_passed"]),
        "v2_summary_cached_ok": bool(telemetry["portfolio_v2_summary"] is not None),
        "btdb_live_cpu_test_suites_count": sum(1 for p in BTDB_LIVE_CPU_TEST_SUITES if (REPO_ROOT / p).is_file()),
        "log_root_configured": str(log_root),
    }


# =============================================================================
# 10. Full Resumable Master Orchestrator (`main`)
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Portfolio v2/v3 Master Certification & Conditional Promotion Orchestrator."
    )
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument(
        "--portfolio-tag",
        type=str,
        default=DEFAULT_PORTFOLIO_TAG,
        help="Portfolio tag (default: portfolio_v2; overridable to portfolio_v3 to isolate logs/ckpts/report/router).",
    )
    ap.add_argument("--ckpt-root", type=str, default="", help="Override checkpoints root (default: checkpoints_<portfolio-tag>).")
    ap.add_argument("--log-root", type=str, default="", help="Override logs root (default: logs/<portfolio-tag>).")
    ap.add_argument("--report-md", type=str, default="", help="Override report path (default: docs/<portfolio-tag>_certification_report.md).")
    ap.add_argument("--redteam-updates", type=int, default=DEFAULT_REDTEAM_UPDATES)
    ap.add_argument("--allow-promote", action="store_true", help="Allow updating DEFAULT_V5_RELEASE_ROUTER in btdb_live/run_live.py ONLY if strict dominance passes.")
    ap.add_argument("--skip-prune", action="store_true", help="Skip disk cleanup of intermediate red-team checkpoints.")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry-run verification (candidate discovery, 66-map partition, LP smoke, router schema).")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    ap.add_argument("--mix-bot-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        run_h2h_worker(Path(args.h2h_worker_json))
        return 0
    if args.mix_bot_worker_json:
        run_mix_bot_verify_worker(Path(args.mix_bot_worker_json))
        return 0

    tag_cfg = _resolve_portfolio_tag_config(
        args.portfolio_tag,
        ckpt_root_arg=args.ckpt_root,
        log_root_arg=args.log_root,
        report_md_arg=args.report_md,
    )
    portfolio_tag = tag_cfg["portfolio_tag"]
    short_tag = tag_cfg["short_tag"]
    display_name = tag_cfg["display_name"]
    base_seed = int(tag_cfg["base_seed"])
    rt_names = tag_cfg["rt_names"]
    rt_seeds = tag_cfg["rt_seeds"]

    maps_dir = (REPO_ROOT / args.data_dir / "maps").resolve()
    ckpt_root = (REPO_ROOT / tag_cfg["ckpt_root_rel"]).resolve()
    log_root = (REPO_ROOT / tag_cfg["log_root_rel"]).resolve()
    report_md_path = (REPO_ROOT / tag_cfg["report_md_rel"]).resolve()

    if args.dry_run:
        res = run_dry_run_verification(
            maps_dir=maps_dir,
            tag_cfg=tag_cfg,
            ckpt_root=ckpt_root,
            log_root=log_root,
            report_md_path=report_md_path,
        )
        print(json.dumps(res, indent=2))
        return 0

    # =========================================================================
    # STEP 0: Discovery, 66-Map Partition & Expanded Frozen Pool Hardlinking
    # =========================================================================
    t_start = time.perf_counter()
    c_free_start = _c_free_gb()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    discovery = discover_candidates(REPO_ROOT)
    pool_info = discover_expanded_opponent_pool(REPO_ROOT)
    partition_66 = partition_66_maps_five_routes(maps_dir=maps_dir)
    telemetry = load_candidate_telemetry(discovery, REPO_ROOT)

    cands: Mapping[str, DiscoveredCandidate] = discovery["candidates"]
    v1_summary = telemetry["portfolio_v1_summary"]
    if v1_summary is None:
        raise FileNotFoundError(f"Missing baseline Portfolio v1 summary: {PORTFOLIO_V1_SUMMARY_REL}")

    # Hardlink expanded opponent pool into checkpoints_portfolio_v2/pool_expanded/
    pool_dir = ckpt_root / f"pool_{pool_info['pool_count']}"
    pool_dir.mkdir(parents=True, exist_ok=True)
    wanted_pts = {f"{nm}.pt" for nm in pool_info["pool_names"]}
    for old in pool_dir.glob("*.pt"):
        if old.name not in wanted_pts:
            old.unlink()
    for nm, src_p in sorted(pool_info["pool_entries"].items()):
        _link_or_copy(src_p, pool_dir / f"{nm}.pt")

    _slot_paths, unique_train_paths, leak_audit = validate_training_pool(maps_dir=str(maps_dir))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    offside_map = resolve_map_paths(["offside"], maps_dir=str(maps_dir))
    long4_paths = resolve_map_paths(LONG_ENDURANCE_MAPS, maps_dir=str(maps_dir))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(maps_dir))
    long4_slug_set = set(LONG4_SLUGS)
    other19_paths = [p for p in unique_train_paths if Path(p).stem not in ({"offside"} | long4_slug_set)]
    per_map_5 = partition_66["per_map"]
    mid_long_train_paths = [p for p in other19_paths if per_map_5[Path(p).stem]["route_group"] == "mid_long"]
    short_mid_train_paths = [p for p in other19_paths if per_map_5[Path(p).stem]["route_group"] == "short_mid"]
    if not mid_long_train_paths or not short_mid_train_paths:
        raise RuntimeError(
            f"Empty mid_long ({len(mid_long_train_paths)}) or short_mid ({len(short_mid_train_paths)}) training subset!"
        )

    _mark_done(log_root, "step0_setup", {
        "portfolio_tag": portfolio_tag,
        "candidates": discovery["candidate_names"],
        "wave2_present": discovery["wave2_present"],
        "wave3_present": discovery["wave3_present"],
        "pool_count": pool_info["pool_count"],
        "c_free_gb": c_free_start,
    })
    _log(
        f"=== STEP 0 COMPLETE [{portfolio_tag}]: candidates={discovery['candidate_names']} | "
        f"wave2={discovery['wave2_present']} | wave3={discovery['wave3_present']} | "
        f"pool={pool_info['pool_count']} | 66-map partition={partition_66['counts']} | C_free={c_free_start:.2f}GB ===",
        campaign_log,
    )

    # Ensure every discovered Wave-2/Wave-3 multimap/long specialist has measured TRAIN_R14 + OOD25 per-map JSON
    for sp_i, sp_nm in enumerate(("s21_long4", "s21_midmap", "s22_long4", "s22_long4_gz")):
        if sp_nm not in cands:
            continue
        if sp_nm in telemetry["r14_per_map"] and sp_nm in telemetry["ood_per_map"]:
            continue
        mm_out = log_root / f"eval_multimap_{sp_nm}.json"
        if not _done_marker(log_root, f"step0_multimap_{sp_nm}").is_file() or not mm_out.is_file():
            _log(f"Running missing TRAIN_R14 + OOD25 eval for discovered specialist `{sp_nm}`...", campaign_log)
            _run_cmd(
                [
                    PY_EXE, str(REPO_ROOT / "scripts" / "eval_r14_multimap_suite.py"),
                    "--ckpts", f"{cands[sp_nm].canonical_name}={cands[sp_nm].ckpt_path}",
                    "--suites", "train_r14,ood25",
                    "--ood-games", "50",
                    "--batch-size", "128",
                    "--max-ticks", "28000",
                    "--data-dir", args.data_dir,
                    "--seed", str(base_seed + 50 + sp_i),
                    "--out-json", str(mm_out),
                    "--out-md", str(log_root / f"eval_multimap_{sp_nm}.md"),
                ],
                log_path=log_root / f"eval_multimap_{sp_nm}.log",
                label=f"multimap:{sp_nm}",
            )
            _mark_done(log_root, f"step0_multimap_{sp_nm}", {"out_json": str(mm_out)})
        mm_raw = json.loads(mm_out.read_text(encoding="utf-8"))
        sub = mm_raw["subjects"][0]["suites"]
        telemetry["r14_per_map"][sp_nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["train_r14"]["per_map"].items()}
        telemetry["ood_per_map"][sp_nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["ood25"]["per_map"].items()}

    # =========================================================================
    # STEP 1A: Fill Missing Offside Matrix Cells & Solve Offside Minimax LP
    # =========================================================================
    step1a_path = log_root / "step1a_offside_lp.json"
    if _done_marker(log_root, "step1a_offside_lp").is_file() and step1a_path.is_file():
        step1a = json.loads(step1a_path.read_text(encoding="utf-8"))
    else:
        off_defs = discovery["route_defenders"]["offside"]
        _log(f"=== STEP 1A: Offside Matrix ({len(off_defs)} x {pool_info['pool_count']}) & Minimax LP ===", campaign_log)
        missing_off_pairs: List[Dict[str, Any]] = []
        p_idx = 0
        for d_nm in off_defs:
            d_cache = telemetry["cached_offside_matrix"].get(d_nm) or {}
            d_ckpt = cands[d_nm].ckpt_path
            for a_nm in pool_info["pool_names"]:
                if a_nm in d_cache:
                    continue
                ng = 200 if _is_high_threat_offside(a_nm) else 100
                missing_off_pairs.append({
                    "label": f"off__{d_nm}__{a_nm}",
                    "ckpt_a": str(pool_dir / f"{a_nm}.pt"),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(offside_map),
                    "n_games": ng,
                    "batch_size": 100,
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO_V2 + 100 + p_idx,
                })
                p_idx += 1

        _log(f"Evaluating {len(missing_off_pairs)} missing Offside (defender, attacker) pairs...", campaign_log)
        new_off = run_h2h_chunked(
            missing_off_pairs, work_dir=log_root / "h2h", tag="step1a_offside_missing",
            data_dir=args.data_dir, log_file=campaign_log,
        ) if missing_off_pairs else {}

        M_off: Dict[str, Dict[str, float]] = {}
        for a_nm in pool_info["pool_names"]:
            M_off[a_nm] = {}
            for d_nm in off_defs:
                d_cache = telemetry["cached_offside_matrix"].get(d_nm) or {}
                if a_nm in d_cache:
                    M_off[a_nm][d_nm] = round(float(d_cache[a_nm]), 2)
                else:
                    M_off[a_nm][d_nm] = round(float(new_off[f"off__{d_nm}__{a_nm}"]["wr_pct"]), 2)

        off_lp = solve_offside_route_lp(
            M_off,
            off_defs,
            off_full=telemetry["off_full"],
            critic_diag=telemetry["critic_diag"],
        )
        step1a = {
            "missing_pairs_evaluated": len(missing_off_pairs),
            "matrix_offside": M_off,
            **off_lp,
        }
        _write_json_atomic(step1a_path, step1a)
        _mark_done(log_root, "step1a_offside_lp", {
            "selected_tier": step1a["selected_tier"],
            "minimax_wr": step1a["selected_minimax_wr_pct"],
            "weights": step1a["selected_weights"],
        })

    _log(
        f"Step 1A Offside LP -> tier={step1a['selected_tier']} weights={step1a['selected_weights']} "
        f"(worst={step1a['selected_minimax_wr_pct']:.2f}% via {step1a['selected_worst_attacker']}, "
        f"worst_rusher={step1a['selected_worst_rusher_wr_pct']}%)",
        campaign_log,
    )

    # =========================================================================
    # STEP 1B: `dual_ai_short` & `long_endurance` (12 maps) Minimax LP
    # =========================================================================
    step1b_path = log_root / "step1b_long_dual_lp.json"
    if _done_marker(log_root, "step1b_long_dual_lp").is_file() and step1b_path.is_file():
        step1b = json.loads(step1b_path.read_text(encoding="utf-8"))
    else:
        dual_sel = select_dual_ai_short_route(telemetry, discovery)
        l4_defs = discovery["route_defenders"]["long_endurance"]
        breakers = pool_info["long4_breakers"]
        _log(f"=== STEP 1B: dual_ai_short ({dual_sel['selected_defender']}) & long_endurance ({l4_defs} x {len(breakers)} breakers) ===", campaign_log)

        missing_l4_pairs: List[Dict[str, Any]] = []
        p_idx = 0
        for d_nm in l4_defs:
            d_cache = telemetry["cached_long4_matrix"].get(d_nm) or {}
            d_ckpt = cands[d_nm].ckpt_path
            for b_nm, b_path in sorted(breakers.items()):
                if b_nm in d_cache:
                    continue
                missing_l4_pairs.append({
                    "label": f"l4__{d_nm}__{b_nm}",
                    "ckpt_a": str(b_path),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(long4_paths),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 48000,
                    "seed": SEED_PORTFOLIO_V2 + 500 + p_idx,
                })
                p_idx += 1

        new_l4 = run_h2h_chunked(
            missing_l4_pairs, work_dir=log_root / "h2h", tag="step1b_long4_missing",
            data_dir=args.data_dir, log_file=campaign_log,
        ) if missing_l4_pairs else {}

        M_l4: Dict[str, Dict[str, float]] = {}
        for b_nm in sorted(breakers.keys()):
            M_l4[b_nm] = {}
            for d_nm in l4_defs:
                d_cache = telemetry["cached_long4_matrix"].get(d_nm) or {}
                if b_nm in d_cache:
                    M_l4[b_nm][d_nm] = round(float(d_cache[b_nm]), 2)
                else:
                    M_l4[b_nm][d_nm] = round(float(new_l4[f"l4__{d_nm}__{b_nm}"]["wr_pct"]), 2)

        l4_lp = solve_long_endurance_route_lp(
            M_l4,
            l4_defs,
            endurance_diag=telemetry["endurance_diag"],
        )
        step1b = {
            "dual_ai_short": dual_sel,
            "missing_l4_pairs_evaluated": len(missing_l4_pairs),
            "matrix_long4": M_l4,
            "long_endurance": l4_lp,
        }
        _write_json_atomic(step1b_path, step1b)
        _mark_done(log_root, "step1b_long_dual_lp", {
            "dual_ai_short": dual_sel["weights"],
            "long_endurance": l4_lp["selected_weights"],
        })

    _log(
        f"Step 1B -> dual_ai_short={step1b['dual_ai_short']['weights']} ({step1b['dual_ai_short']['expected_indoor_pools_wr_pct']:.1f}%) | "
        f"long_endurance={step1b['long_endurance']['selected_weights']} "
        f"(worst={step1b['long_endurance']['selected_minimax_wr_pct']:.2f}% via {step1b['long_endurance']['selected_worst_attacker']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 1C: `mid_long` (22 maps) & `short_mid` (30 maps) Minimax LPs
    # =========================================================================
    step1c_path = log_root / "step1c_mid_short_lp.json"
    if _done_marker(log_root, "step1c_mid_short_lp").is_file() and step1c_path.is_file():
        step1c = json.loads(step1c_path.read_text(encoding="utf-8"))
    else:
        ms_defs = discovery["route_defenders"]["mid_long"]
        threats = pool_info["mm24_threat_names"]
        _log(f"=== STEP 1C: mid_long & short_mid Payoff Matrices ({len(ms_defs)} x {len(threats)} threats) ===", campaign_log)

        ml_pairs: List[Dict[str, Any]] = []
        sm_pairs: List[Dict[str, Any]] = []
        p_idx = 0
        for d_nm in ms_defs:
            d_ckpt = cands[d_nm].ckpt_path
            for a_nm in threats:
                ng_ml = 120 if ("default" in a_nm or "midmap" in a_nm or "s20" in a_nm or "s19" in a_nm) else 80
                ml_pairs.append({
                    "label": f"ml__{d_nm}__{a_nm}",
                    "ckpt_a": str(pool_dir / f"{a_nm}.pt"),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(mid_long_train_paths),
                    "n_games": ng_ml,
                    "batch_size": min(100, ng_ml),
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO_V2 + 1000 + p_idx,
                })
                p_idx += 1
                ng_sm = 120 if ("default" in a_nm or "midmap" in a_nm or "s20" in a_nm or "s19" in a_nm) else 80
                sm_pairs.append({
                    "label": f"sm__{d_nm}__{a_nm}",
                    "ckpt_a": str(pool_dir / f"{a_nm}.pt"),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(short_mid_train_paths),
                    "n_games": ng_sm,
                    "batch_size": min(100, ng_sm),
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO_V2 + 2000 + p_idx,
                })
                p_idx += 1

        res_ml_sm = run_h2h_chunked(
            ml_pairs + sm_pairs, work_dir=log_root / "h2h", tag="step1c_mid_short_matrices",
            data_dir=args.data_dir, log_file=campaign_log,
        )
        M_ml: Dict[str, Dict[str, float]] = {
            a_nm: {d_nm: round(float(res_ml_sm[f"ml__{d_nm}__{a_nm}"]["wr_pct"]), 2) for d_nm in ms_defs}
            for a_nm in threats
        }
        M_sm: Dict[str, Dict[str, float]] = {
            a_nm: {d_nm: round(float(res_ml_sm[f"sm__{d_nm}__{a_nm}"]["wr_pct"]), 2) for d_nm in ms_defs}
            for a_nm in threats
        }

        # Solve exact Joint (mid_long, short_mid) Minimax LP with exact portfolio-wide TRAIN_R14 & OOD25 constraints
        ms_bench = _compute_joint_mid_short_benchmark_inputs(
            defenders=ms_defs,
            partition_66=partition_66,
            r14_per_map=telemetry["r14_per_map"],
            ood_per_map=telemetry["ood_per_map"],
            off_full=telemetry["off_full"],
            offside_weights=step1a["selected_weights"],
            long_endurance_weights=step1b["long_endurance"]["selected_weights"],
            dual_ai_indoor_pools_wr=float(step1b["dual_ai_short"]["expected_indoor_pools_wr_pct"]),
        )
        ml_lp, sm_lp, ms_joint_meta = solve_mid_short_joint_lp(
            matrix_mid_long=M_ml,
            matrix_short_mid=M_sm,
            defenders=ms_defs,
            r14_fixed_sum=ms_bench["r14_fixed_sum"],
            r14_ml_sum=ms_bench["r14_ml_sum"],
            r14_sm_sum=ms_bench["r14_sm_sum"],
            n_r14_maps=ms_bench["n_r14_maps"],
            ood_fixed_sum=ms_bench["ood_fixed_sum"],
            ood_ml_sum=ms_bench["ood_ml_sum"],
            ood_sm_sum=ms_bench["ood_sm_sum"],
            n_ood_maps=ms_bench["n_ood_maps"],
        )
        _log(
            f"Step 1C Joint (mid_long, short_mid) LP -> tier={ms_joint_meta['selected_tier']} | "
            f"v_ml={ml_lp['selected_minimax_wr_pct']:.2f}% ({ml_lp['selected_weights']}) | "
            f"v_sm={sm_lp['selected_minimax_wr_pct']:.2f}% ({sm_lp['selected_weights']}) | "
            f"R14={ms_joint_meta['selected_train_r14_pct']:.2f}% OOD25={ms_joint_meta['selected_ood25_pct']:.2f}%",
            campaign_log,
        )

        step1c = {
            "matrix_mid_long": M_ml,
            "matrix_short_mid": M_sm,
            "mid_long": ml_lp,
            "short_mid": sm_lp,
            "joint_meta": ms_joint_meta,
        }
        _write_json_atomic(step1c_path, step1c)
        _mark_done(log_root, "step1c_mid_short_lp", {
            "selected_tier": ms_joint_meta["selected_tier"],
            "mid_long": ml_lp["selected_weights"],
            "short_mid": sm_lp["selected_weights"],
        })

    five_route_weights: Dict[str, Dict[str, float]] = {
        "offside": dict(step1a["selected_weights"]),
        "dual_ai_short": dict(step1b["dual_ai_short"]["weights"]),
        "long_endurance": dict(step1b["long_endurance"]["selected_weights"]),
        "mid_long": dict(step1c["mid_long"]["selected_weights"]),
        "short_mid": dict(step1c["short_mid"]["selected_weights"]),
    }

    # =========================================================================
    # STEP 1D: Export `deploy_router_<portfolio_tag>.json` & CPU RAM Dedup Smoke
    # =========================================================================
    router_json_path = log_root / tag_cfg["router_name"]
    step1d_path = log_root / "step1d_router_export.json"
    if _done_marker(log_root, "step1d_router_export").is_file() and router_json_path.is_file() and step1d_path.is_file():
        router_export_meta = json.loads(step1d_path.read_text(encoding="utf-8"))
    else:
        _log(f"=== STEP 1D: Exporting {router_json_path} via build_geometric_router_spec ===", campaign_log)
        build_portfolio_v2_router_payload(
            five_route_weights=five_route_weights,
            partition_66=partition_66,
            discovery=discovery,
            lp_audit_summary={
                "portfolio_tag": portfolio_tag,
                "offside_tier": step1a["selected_tier"],
                "offside_minimax_wr_pct": step1a["selected_minimax_wr_pct"],
                "long_endurance_minimax_wr_pct": step1b["long_endurance"]["selected_minimax_wr_pct"],
                "mid_long_tier": step1c["mid_long"]["selected_tier"],
                "mid_long_minimax_wr_pct": step1c["mid_long"]["selected_minimax_wr_pct"],
                "short_mid_tier": step1c["short_mid"]["selected_tier"],
                "short_mid_minimax_wr_pct": step1c["short_mid"]["selected_minimax_wr_pct"],
            },
            maps_dir=maps_dir,
            inspect_checkpoints=True,
            out_path=router_json_path,
            display_name=display_name,
        )
        router_export_meta = run_cpu_router_dedup_smoke(
            router_json_path, five_route_weights, partition_66, campaign_log=campaign_log
        )
        _write_json_atomic(step1d_path, router_export_meta)
        _mark_done(log_root, "step1d_router_export", {"unique_models": router_export_meta["unique_loaded_models"]})

    # =========================================================================
    # STEP 2: Fresh `500u` `mode=0` (`512/512`, ZERO Bots!) Per-Route Red-Team
    # =========================================================================
    step2_path = log_root / "step2_mode0_route_redteam.json"
    if _done_marker(log_root, "step2_mode0_redteam").is_file() and step2_path.is_file():
        step2_rt = json.loads(step2_path.read_text(encoding="utf-8"))
    else:
        rt_upds = int(args.redteam_updates)
        rt_iters = _redteam_iterates(rt_upds)
        _log(f"=== STEP 2: Per-Route {rt_upds}u mode=0 (512/512, ZERO Bots!) Red-Team Certification ===", campaign_log)

        def _prepare_route_target(route_tag: str, weights: Mapping[str, float]) -> Tuple[Path, Optional[Path], str, int, Dict[str, float]]:
            t_dir = ckpt_root / f"target_route_{route_tag}"
            t_dir.mkdir(parents=True, exist_ok=True)
            active = {d: float(w) for d, w in weights.items() if float(w) > 1e-9}
            wanted = {f"{cands[d].canonical_name}.pt" for d in active}
            for old in t_dir.glob("*.pt"):
                if old.name not in wanted:
                    old.unlink()
            for d in active:
                _link_or_copy(Path(cands[d].ckpt_path), t_dir / f"{cands[d].canonical_name}.pt")
            if len(active) == 1:
                only_d = next(iter(active))
                return t_dir, None, "uniform", 1, {cands[only_d].canonical_name: 1.0}
            canon_target = {cands[d].canonical_name: w for d, w in active.items()}
            raw_w, eff_w = compute_exact_nash_raw_weights(canon_target)
            iw_path = log_root / f"pfsp_route_target_{route_tag}.json"
            _write_json_atomic(iw_path, {
                "schema": "v5_pfsp_init_weights_v1",
                "created_utc": _utc_now(),
                "description": f"Exact inverse-mix Nash weights for mode=0 red-team vs Portfolio v2 route `{route_tag}`.",
                "weights": raw_w,
            })
            return t_dir, iw_path, "nash", 8, eff_w

        # Combine mid_long + short_mid weights proportionally across Other-19 maps for rt_v2_default_s1_main
        n_ml_t = float(len(mid_long_train_paths))
        n_sm_t = float(len(short_mid_train_paths))
        default_o19_weights: Dict[str, float] = {}
        for d, w in five_route_weights["mid_long"].items():
            default_o19_weights[d] = default_o19_weights.get(d, 0.0) + (n_ml_t / (n_ml_t + n_sm_t)) * float(w)
        for d, w in five_route_weights["short_mid"].items():
            default_o19_weights[d] = default_o19_weights.get(d, 0.0) + (n_sm_t / (n_ml_t + n_sm_t)) * float(w)

        top_off = max(five_route_weights["offside"], key=lambda d: float(five_route_weights["offside"][d]))
        top_l4 = max(five_route_weights["long_endurance"], key=lambda d: float(five_route_weights["long_endurance"][d]))
        top_def = max(default_o19_weights, key=lambda d: float(default_o19_weights[d]))

        # Long-4 red-team 15%->0% annealed fork stages JSON (matching s21_long4 500u protocol)
        rt_l4_fork_path = log_root / f"fork_stages_{rt_names['long4_endurance']}.json"
        _write_json_atomic(rt_l4_fork_path, {
            "schema": "v5_fork_stages_v1",
            "stages": [
                {
                    "name": "long4_rt_anneal_15_to_00",
                    "start_upd": 0,
                    "end_upd": int(rt_upds * 0.4),
                    "schedule": "linear",
                    "prob_start": 0.15,
                    "prob_end": 0.00,
                    "archives": [{"path": LONG4_ARCHIVE_REL, "weight": 1.0}],
                },
                {
                    "name": "long4_rt_pure_r1_tail",
                    "start_upd": int(rt_upds * 0.4),
                    "end_upd": rt_upds,
                    "schedule": "linear",
                    "prob_start": 0.00,
                    "prob_end": 0.00,
                    "archives": [],
                },
            ],
        })

        rt_specs = [
            {"name": rt_names["off_s3_rush"], "route": "offside", "weights": five_route_weights["offside"], "map_paths": [OFFSIDE_MAP_REL], "eval_maps": list(offside_map), "max_ticks": 28000, "init_ckpt": (REPO_ROOT / RUSH_INIT_REL).resolve(), "dpq_ltc": False, "fork_json": None, "seed": rt_seeds[rt_names["off_s3_rush"]]},
            {"name": rt_names["off_s2_cross"], "route": "offside", "weights": five_route_weights["offside"], "map_paths": [OFFSIDE_MAP_REL], "eval_maps": list(offside_map), "max_ticks": 28000, "init_ckpt": (REPO_ROOT / CROSS_INIT_REL).resolve(), "dpq_ltc": False, "fork_json": None, "seed": rt_seeds[rt_names["off_s2_cross"]]},
            {"name": rt_names["off_s1_main"], "route": "offside", "weights": five_route_weights["offside"], "map_paths": [OFFSIDE_MAP_REL], "eval_maps": list(offside_map), "max_ticks": 42000, "init_ckpt": Path(cands[top_off].ckpt_path), "dpq_ltc": True, "fork_json": None, "seed": rt_seeds[rt_names["off_s1_main"]]},
            {"name": rt_names["long4_endurance"], "route": "long_endurance", "weights": five_route_weights["long_endurance"], "map_paths": list(long4_paths), "eval_maps": list(long4_paths), "max_ticks": 48000, "init_ckpt": Path(cands[top_l4].ckpt_path), "dpq_ltc": True, "fork_json": rt_l4_fork_path, "seed": rt_seeds[rt_names["long4_endurance"]]},
            {"name": rt_names["default_s1_main"], "route": "default_mid_short", "weights": default_o19_weights, "map_paths": list(other19_paths), "eval_maps": list(other19_paths), "max_ticks": 28000, "init_ckpt": Path(cands[top_def].ckpt_path), "dpq_ltc": True, "fork_json": None, "seed": rt_seeds[rt_names["default_s1_main"]]},
        ]

        rt_results: Dict[str, Any] = {}
        for r_i, sp in enumerate(rt_specs):
            nm = sp["name"]
            rt_eval_p = log_root / f"eval_{nm}.json"
            if rt_eval_p.is_file():
                rt_results[nm] = json.loads(rt_eval_p.read_text(encoding="utf-8"))
                continue

            reused = _try_reuse_specialist_redteam(
                job_name=nm,
                route_key=sp["route"],
                route_weights=sp["weights"],
                required_updates=rt_upds,
                raw_summaries=telemetry["raw_summaries"],
            )
            if reused is not None:
                _log(f"[{nm}] Reusing exact apples-to-apples {rt_upds}u mode=0 cert from {reused['reused_from']} (best={reused['best_wr_pct']:.2f}%)", campaign_log)
                _write_json_atomic(rt_eval_p, reused)
                rt_results[nm] = reused
                continue

            t_dir, iw_path, pfsp_mode, k_sim, eff_p = _prepare_route_target(sp["route"], sp["weights"])
            rt_dir = ckpt_root / nm
            rt_log = log_root / f"train_{nm}.log"
            best_pt = rt_dir / "best.pt"
            train_wall_s = 0.0

            if not best_pt.is_file() and not (rt_dir / "latest.pt").is_file():
                _log(f"Training `{nm}` ({rt_upds}u, mode=0, 512/512 ZERO bots, route={sp['route']}, ticks={sp['max_ticks']})...", campaign_log)
                cmd = _build_redteam_cmd_with_updates(
                    name=f"p{short_tag}_{nm}",
                    map_paths=sp["map_paths"],
                    max_ticks=sp["max_ticks"],
                    init_ckpt=sp["init_ckpt"],
                    target_dir=t_dir,
                    save_dir=rt_dir,
                    log_file=rt_log,
                    seed=sp["seed"],
                    dpq_ltc=sp["dpq_ltc"],
                    updates=rt_upds,
                    pfsp_mode=pfsp_mode,
                    pfsp_k_sim=k_sim,
                    pfsp_init_weights_json=iw_path,
                    fork_stages_json=sp["fork_json"],
                    data_dir=args.data_dir,
                )
                train_wall_s = _run_cmd(cmd, label=f"mode0_rt:{nm}:{rt_upds}u")

            active_defs = sorted(d for d, w in sp["weights"].items() if float(w) > 1e-9)
            eval_pairs: List[Dict[str, Any]] = []
            iter_paths: Dict[str, Path] = {}
            n_eval_g = 200 if sp["route"] != "default_mid_short" else 190
            bs_eval = 100 if sp["route"] != "default_mid_short" else 95
            for u in rt_iters:
                p_u = rt_dir / f"ckpt_u{u}.pt"
                if not p_u.is_file() and u == rt_upds and (rt_dir / "latest.pt").is_file():
                    p_u = rt_dir / "latest.pt"
                if not p_u.is_file():
                    raise FileNotFoundError(f"Missing red-team iterate for {nm}: {p_u}")
                iter_paths[f"u{u}"] = p_u
                for d_i, d_nm in enumerate(active_defs):
                    eval_pairs.append({
                        "label": f"{nm}:u{u}__vs__{d_nm}",
                        "ckpt_a": str(p_u),
                        "ckpt_b": cands[d_nm].ckpt_path,
                        "map_paths": list(sp["eval_maps"]),
                        "n_games": n_eval_g,
                        "batch_size": bs_eval,
                        "max_ticks": int(sp["max_ticks"]),
                        "seed": SEED_PORTFOLIO_V2 + 5000 + r_i * 300 + (u // 100) * 10 + d_i,
                    })

            h2h_rt = run_h2h_chunked(
                eval_pairs, work_dir=log_root / "h2h", tag=f"rt_{nm}",
                data_dir=args.data_dir, log_file=campaign_log,
            )
            iter_map = {
                f"u{u}": combine_weighted_h2h(
                    {d_nm: h2h_rt[f"{nm}:u{u}__vs__{d_nm}"] for d_nm in active_defs},
                    sp["weights"],
                    flip_perspective=False,
                )
                for u in rt_iters
            }
            best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
            shutil.copy2(iter_paths[best_it], best_pt)
            rec = {
                "name": nm,
                "route": sp["route"],
                "route_weights": dict(sp["weights"]),
                "reused_from": "",
                "eff_pfsp_probs": eff_p,
                "mode": 0,
                "updates": rt_upds,
                "max_ticks": int(sp["max_ticks"]),
                "init_ckpt": str(sp["init_ckpt"]),
                "seed": int(sp["seed"]),
                "train_wall_s": round(train_wall_s, 2),
                "train_curve": _parse_train_curve(rt_log),
                "iterates": iter_map,
                "iterates_wr_pct": {k: float(v["wr_pct"]) for k, v in iter_map.items()},
                "best_iterate": best_it,
                "best_ckpt": str(best_pt),
                "best_wr_pct": float(iter_map[best_it]["wr_pct"]),
                "best_paired_ci95_pct": iter_map[best_it]["paired_ci95_pct"],
                "best_wilson_ci95_pct": iter_map[best_it]["wilson_ci95_pct"],
                "best_seat_skew_pp": float(iter_map[best_it]["seat_skew_pp"]),
                "best_avg_round": float(iter_map[best_it]["avg_round"]),
                "best_per_defender": iter_map[best_it]["per_defender"],
            }
            _write_json_atomic(rt_eval_p, rec)
            rt_results[nm] = rec

        # Cross-evaluate every best exploiter across FULL 24m Portfolio v2 routing
        off_act = sorted(d for d, w in five_route_weights["offside"].items() if float(w) > 1e-9)
        l4_act = sorted(d for d, w in five_route_weights["long_endurance"].items() if float(w) > 1e-9)
        ml_act = sorted(d for d, w in five_route_weights["mid_long"].items() if float(w) > 1e-9)
        sm_act = sorted(d for d, w in five_route_weights["short_mid"].items() if float(w) > 1e-9)

        cross_pairs: List[Dict[str, Any]] = []
        c_idx = 0
        for nm, rec in rt_results.items():
            b_pt = rec["best_ckpt"]
            for d in off_act:
                cross_pairs.append({"label": f"x24_off__{nm}__{d}", "ckpt_a": b_pt, "ckpt_b": cands[d].ckpt_path, "map_paths": list(offside_map), "n_games": 100, "batch_size": 100, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 8000 + c_idx}); c_idx += 1
            for d in l4_act:
                cross_pairs.append({"label": f"x24_l4__{nm}__{d}", "ckpt_a": b_pt, "ckpt_b": cands[d].ckpt_path, "map_paths": list(long4_paths), "n_games": 80, "batch_size": 80, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 8000 + c_idx}); c_idx += 1
            for d in ml_act:
                cross_pairs.append({"label": f"x24_ml__{nm}__{d}", "ckpt_a": b_pt, "ckpt_b": cands[d].ckpt_path, "map_paths": list(mid_long_train_paths), "n_games": 120, "batch_size": 100, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 8000 + c_idx}); c_idx += 1
            for d in sm_act:
                cross_pairs.append({"label": f"x24_sm__{nm}__{d}", "ckpt_a": b_pt, "ckpt_b": cands[d].ckpt_path, "map_paths": list(short_mid_train_paths), "n_games": 120, "batch_size": 100, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 8000 + c_idx}); c_idx += 1

        x_raw = run_h2h_chunked(cross_pairs, work_dir=log_root / "h2h", tag="rt_full24m_cross", data_dir=args.data_dir, log_file=campaign_log)
        for nm, rec in rt_results.items():
            off_w_wr = float(combine_weighted_h2h({d: x_raw[f"x24_off__{nm}__{d}"] for d in off_act}, five_route_weights["offside"])["wr_pct"])
            l4_w_wr = float(combine_weighted_h2h({d: x_raw[f"x24_l4__{nm}__{d}"] for d in l4_act}, five_route_weights["long_endurance"])["wr_pct"])
            ml_w_wr = float(combine_weighted_h2h({d: x_raw[f"x24_ml__{nm}__{d}"] for d in ml_act}, five_route_weights["mid_long"])["wr_pct"])
            sm_w_wr = float(combine_weighted_h2h({d: x_raw[f"x24_sm__{nm}__{d}"] for d in sm_act}, five_route_weights["short_mid"])["wr_pct"])
            full_24m = round((1.0 * off_w_wr + 4.0 * l4_w_wr + n_ml_t * ml_w_wr + n_sm_t * sm_w_wr) / 24.0, 2)
            rec["full_24m_portfolio_wr_pct"] = full_24m
            rec["full_24m_breakdown"] = {
                "offside": round(off_w_wr, 2),
                "long4": round(l4_w_wr, 2),
                "mid_long": round(ml_w_wr, 2),
                "short_mid": round(sm_w_wr, 2),
            }

        step2_rt = {"redteam_updates": rt_upds, "exploiters": rt_results}
        _write_json_atomic(step2_path, step2_rt)
        _mark_done(log_root, "step2_mode0_redteam", {nm: rec["best_wr_pct"] for nm, rec in rt_results.items()})

    # =========================================================================
    # STEP 3: Core Benchmarks, Direct Mixed-Rollout, & Direct H2H vs V1 + Singles
    # =========================================================================
    step3_path = log_root / "step3_benchmarks_and_h2h.json"
    if _done_marker(log_root, "step3_benchmarks_h2h").is_file() and step3_path.is_file():
        step3 = json.loads(step3_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 3: Core Benchmarks, Offside Direct Mixed-Rollout, & Direct H2H (vs Portfolio v1 + All Singles) ===", campaign_log)
        core_exp = compute_portfolio_v2_core_expectations(
            five_route_weights=five_route_weights,
            partition_66=partition_66,
            r14_per_map=telemetry["r14_per_map"],
            ood_per_map=telemetry["ood_per_map"],
            off_full=telemetry["off_full"],
        )

        # 3A: Direct Mixed-Rollout Verification on Offside (400g DfaRef, 400g R13P, 400g mirrored M4 worst)
        off_act = sorted(d for d, w in five_route_weights["offside"].items() if float(w) > 1e-9)
        bot_job_p = log_root / "mix_bot_verify_job.json"
        bot_out_p = log_root / "mix_bot_verify_out.json"
        _write_json_atomic(bot_job_p, {
            "data_dir": args.data_dir,
            "offside_map": str(offside_map[0]),
            "max_ticks": 28000,
            "n_games": 400,
            "seed": SEED_PORTFOLIO_V2 + 9100,
            "members": [{"name": d, "ckpt": cands[d].ckpt_path, "weight": float(five_route_weights["offside"][d])} for d in off_act],
            "out_json": str(bot_out_p),
        })
        _run_cmd([PY_EXE, str(Path(__file__).resolve()), "--mix-bot-worker-json", str(bot_job_p)], log_path=campaign_log, label="offside_mix_bot_verify")
        bot_direct = json.loads(bot_out_p.read_text(encoding="utf-8"))

        m4_pairs = [
            {"label": f"m4_worst__{d}", "ckpt_a": cands[d].ckpt_path, "ckpt_b": str((REPO_ROOT / M4_WORST_CKPT_REL).resolve()), "map_paths": list(offside_map), "n_games": 400, "batch_size": 100, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 9200 + i}
            for i, d in enumerate(off_act)
        ]
        m4_raw = run_h2h_chunked(m4_pairs, work_dir=log_root / "h2h", tag="offside_m4_worst_verify", data_dir=args.data_dir, log_file=campaign_log)
        m4_direct = combine_weighted_h2h({d: m4_raw[f"m4_worst__{d}"] for d in off_act}, five_route_weights["offside"])

        # 3B: Direct Mirrored H2H — Portfolio v2 vs Portfolio v1 AND vs every single champion!
        v1_routes = v1_summary["routes_spec"]
        l4_act = sorted(d for d, w in five_route_weights["long_endurance"].items() if float(w) > 1e-9)
        ml_act = sorted(d for d, w in five_route_weights["mid_long"].items() if float(w) > 1e-9)
        sm_act = sorted(d for d, w in five_route_weights["short_mid"].items() if float(w) > 1e-9)
        dual_act = sorted(d for d, w in five_route_weights["dual_ai_short"].items() if float(w) > 1e-9)

        # Group OOD25 maps by our 5-route geometric partition
        ood_by_grp: Dict[str, List[str]] = {"dual_ai_short": [], "long_endurance": [], "mid_long": [], "short_mid": []}
        for mp in ood25_paths:
            grp = per_map_5[Path(mp).stem]["route_group"]
            if grp in ood_by_grp:
                ood_by_grp[grp].append(mp)

        # Resolve Portfolio v1 opponent checkpoints (including main_c11)
        v1_ckpt_map = {nm: cands[nm].ckpt_path for nm in cands}
        v1_ckpt_map["main_c11"] = str((REPO_ROOT / "checkpoints_multimap_league/main_c11.pt").resolve())

        def _v1_weights_for_group(grp: str) -> Dict[str, float]:
            if grp == "offside":
                return dict(v1_routes["offside"])
            if grp == "long_endurance":
                return {"s19": 1.0}
            if grp == "dual_ai_short":
                return {"main_c11": 1.0}
            return dict(v1_routes["default"])

        all_opps = ["portfolio_v1"] + list(discovery["single_h2h_opponents"])
        h2h_jobs: List[Dict[str, Any]] = []
        j_idx = 0

        def _opp_weights(opp: str, grp: str) -> Dict[str, float]:
            return _v1_weights_for_group(grp) if opp == "portfolio_v1" else {opp: 1.0}

        for opp in all_opps:
            # 1) Offside 200g
            for da in off_act:
                for db in sorted(_opp_weights(opp, "offside").keys()):
                    h2h_jobs.append({"label": f"h2h__{opp}__off__{da}__{db}", "ckpt_a": cands[da].ckpt_path, "ckpt_b": v1_ckpt_map[db], "map_paths": list(offside_map), "n_games": 200, "batch_size": 100, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 10000 + j_idx}); j_idx += 1
            # 2) Long-4 @ 42k (200g) & 28k (80g)
            for da in l4_act:
                for db in sorted(_opp_weights(opp, "long_endurance").keys()):
                    h2h_jobs.append({"label": f"h2h__{opp}__l4_42k__{da}__{db}", "ckpt_a": cands[da].ckpt_path, "ckpt_b": v1_ckpt_map[db], "map_paths": list(long4_paths), "n_games": 200, "batch_size": 100, "max_ticks": 42000, "seed": SEED_PORTFOLIO_V2 + 10000 + j_idx}); j_idx += 1
                    h2h_jobs.append({"label": f"h2h__{opp}__l4_28k__{da}__{db}", "ckpt_a": cands[da].ckpt_path, "ckpt_b": v1_ckpt_map[db], "map_paths": list(long4_paths), "n_games": 80, "batch_size": 80, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 10000 + j_idx}); j_idx += 1
            # 3) mid_long & short_mid (train maps, for 24m composite)
            for grp, mpaths, act_list in (("mid_long", mid_long_train_paths, ml_act), ("short_mid", short_mid_train_paths, sm_act)):
                ng_g = max(80, 10 * len(mpaths))
                for da in act_list:
                    for db in sorted(_opp_weights(opp, grp).keys()):
                        h2h_jobs.append({"label": f"h2h__{opp}__{grp}__{da}__{db}", "ckpt_a": cands[da].ckpt_path, "ckpt_b": v1_ckpt_map[db], "map_paths": list(mpaths), "n_games": ng_g, "batch_size": min(100, ng_g), "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 10000 + j_idx}); j_idx += 1
            # 4) OOD25 grouped by exact 5-route partition
            for grp, act_list in (("dual_ai_short", dual_act), ("long_endurance", l4_act), ("mid_long", ml_act), ("short_mid", sm_act)):
                mpaths = ood_by_grp[grp]
                if not mpaths:
                    continue
                ng_g = max(40, 10 * len(mpaths))
                for da in act_list:
                    for db in sorted(_opp_weights(opp, grp).keys()):
                        h2h_jobs.append({"label": f"h2h__{opp}__ood_{grp}__{da}__{db}", "ckpt_a": cands[da].ckpt_path, "ckpt_b": v1_ckpt_map[db], "map_paths": list(mpaths), "n_games": ng_g, "batch_size": min(100, ng_g), "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 10000 + j_idx}); j_idx += 1

        h2h_raw = run_h2h_chunked(h2h_jobs, work_dir=log_root / "h2h", tag="portfolio_v2_vs_all", data_dir=args.data_dir, log_file=campaign_log)

        def _combine_bilinear(prefix: str, wa: Mapping[str, float], wb: Mapping[str, float]) -> Dict[str, Any]:
            flat_res: Dict[str, Any] = {}
            flat_w: Dict[str, float] = {}
            for da, p_a in wa.items():
                if float(p_a) <= 1e-9:
                    continue
                for db, p_b in wb.items():
                    if float(p_b) <= 1e-9:
                        continue
                    k = f"{da}__{db}"
                    flat_res[k] = h2h_raw[f"{prefix}__{k}"]
                    flat_w[k] = float(p_a) * float(p_b)
            return combine_weighted_h2h(flat_res, flat_w, flip_perspective=False)

        direct_vs_all: Dict[str, Any] = {}
        n_ml_t = float(len(mid_long_train_paths))
        n_sm_t = float(len(short_mid_train_paths))
        for opp in all_opps:
            off_c = _combine_bilinear(f"h2h__{opp}__off", five_route_weights["offside"], _opp_weights(opp, "offside"))
            l4_42 = _combine_bilinear(f"h2h__{opp}__l4_42k", five_route_weights["long_endurance"], _opp_weights(opp, "long_endurance"))
            l4_28 = _combine_bilinear(f"h2h__{opp}__l4_28k", five_route_weights["long_endurance"], _opp_weights(opp, "long_endurance"))
            ml_c = _combine_bilinear(f"h2h__{opp}__mid_long", five_route_weights["mid_long"], _opp_weights(opp, "mid_long"))
            sm_c = _combine_bilinear(f"h2h__{opp}__short_mid", five_route_weights["short_mid"], _opp_weights(opp, "short_mid"))
            mm24_c = combine_weighted_h2h(
                {"off": off_c, "l4": l4_28, "ml": ml_c, "sm": sm_c},
                {"off": 1.0 / 24.0, "l4": 4.0 / 24.0, "ml": n_ml_t / 24.0, "sm": n_sm_t / 24.0},
            )
            ood_parts: Dict[str, Any] = {}
            ood_w: Dict[str, float] = {}
            for grp in ("dual_ai_short", "long_endurance", "mid_long", "short_mid"):
                if not ood_by_grp[grp]:
                    continue
                ood_parts[grp] = _combine_bilinear(f"h2h__{opp}__ood_{grp}", five_route_weights[grp], _opp_weights(opp, grp))
                ood_w[grp] = len(ood_by_grp[grp]) / 25.0
            ood25_c = combine_weighted_h2h(ood_parts, ood_w)
            mean4 = round((mm24_c["wr_pct"] + off_c["wr_pct"] + ood25_c["wr_pct"] + l4_42["wr_pct"]) / 4.0, 2)
            direct_vs_all[opp] = {
                "mm24": mm24_c,
                "offside": off_c,
                "ood25": ood25_c,
                "long4_42k": l4_42,
                "mean4_pct": mean4,
            }

        # 3C: Exact known_mm24 WRs for all top-20 threats across 24m Portfolio v2 routing
        threats = pool_info["mm24_threat_names"]
        l4_th_jobs = [
            {"label": f"l4_28k__{a_nm}__{d}", "ckpt_a": str(pool_dir / f"{a_nm}.pt"), "ckpt_b": cands[d].ckpt_path, "map_paths": list(long4_paths), "n_games": 80, "batch_size": 80, "max_ticks": 28000, "seed": SEED_PORTFOLIO_V2 + 15000 + i * 10 + di}
            for i, a_nm in enumerate(threats) for di, d in enumerate(l4_act)
        ]
        l4_th_raw = run_h2h_chunked(l4_th_jobs, work_dir=log_root / "h2h", tag="top20_l4_28k", data_dir=args.data_dir, log_file=campaign_log)
        known_mm24_v2: Dict[str, float] = {}
        for a_nm in threats:
            off_a = sum(float(w) * float(step1a["matrix_offside"][a_nm][d]) for d, w in five_route_weights["offside"].items())
            l4_a = sum(float(w) * float(l4_th_raw[f"l4_28k__{a_nm}__{d}"]["wr_pct"]) for d, w in five_route_weights["long_endurance"].items())
            ml_a = sum(float(w) * float(step1c["matrix_mid_long"][a_nm][d]) for d, w in five_route_weights["mid_long"].items())
            sm_a = sum(float(w) * float(step1c["matrix_short_mid"][a_nm][d]) for d, w in five_route_weights["short_mid"].items())
            known_mm24_v2[a_nm] = round((1.0 * off_a + 4.0 * l4_a + n_ml_t * ml_a + n_sm_t * sm_a) / 24.0, 2)

        step3 = {
            "core_expectations": core_exp,
            "offside_direct_mixed_rollout_verify": {
                "dfa_ref_400g": bot_direct["dfa_ref_400g"],
                "r13_punisher_400g": bot_direct["r13_punisher_400g"],
                "m4_worst_r17_s3_tempo_jugg_400g": m4_direct,
                "member_game_counts": bot_direct["member_game_counts"],
            },
            "direct_h2h_vs_all": direct_vs_all,
            "known_mm24_portfolio_top20": known_mm24_v2,
        }
        _write_json_atomic(step3_path, step3)
        _mark_done(log_root, "step3_benchmarks_h2h", {
            "train_r14": core_exp["train_r14"]["mean_wr_pct"],
            "ood25": core_exp["ood25"]["mean_wr_pct"],
            "vs_portfolio_v1_mean4": direct_vs_all["portfolio_v1"]["mean4_pct"],
        })

    # =========================================================================
    # STEP 4: CPU-Only `scripts/verify_btdb_live_release.py` (5/5 PASS!)
    # =========================================================================
    verify_path = log_root / tag_cfg["verify_json_name"]
    if not _done_marker(log_root, "step4_verify_66map").is_file() or not verify_path.is_file():
        _log("=== STEP 4: CPU-Only 66-Map verify_btdb_live_release.py (Bit-Exact Gate 5!) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ensemble-json", str(router_json_path),
                "--ticks-per-map", "10",
                "--out-json", str(verify_path),
            ],
            log_path=log_root / tag_cfg["verify_log_name"],
            label=f"verify_66map:{portfolio_tag}",
            extra_env={"CUDA_VISIBLE_DEVICES": "", "RAYON_NUM_THREADS": "4"},
        )
        _mark_done(log_root, "step4_verify_66map", {"out_json": str(verify_path)})

    verify_raw = json.loads(verify_path.read_text(encoding="utf-8"))
    verify_packed = _pack_verify(portfolio_tag, str(router_json_path), verify_path)
    g5 = verify_raw["gate5_rust_btdb_env_parity"]
    g5_mask_mm = (
        int(g5["live_type_mask_mismatches"])
        + int(g5["live_ptr_mask_mismatches"])
        + int(g5["live_cand_mask_mismatches"])
    )
    g5_lg_mask_mm = int(g5.get("lategame_mask_mismatches", 0))

    # =========================================================================
    # STEP 4B: Widened Dual-Layer Verdict (ALL 5 GATES!)
    # =========================================================================
    known_offside_all = {
        a_nm: round(sum(float(w) * float(step1a["matrix_offside"][a_nm][d]) for d, w in five_route_weights["offside"].items()), 2)
        for a_nm in pool_info["pool_names"]
    }
    known_mm24_all = dict(step3["known_mm24_portfolio_top20"])
    known_long4_all = {
        b_nm: round(sum(float(w) * float(step1b["matrix_long4"][b_nm][d]) for d, w in five_route_weights["long_endurance"].items()), 2)
        for b_nm in sorted(step1b["matrix_long4"].keys())
    }

    rt_exps = step2_rt["exploiters"]
    k_rush = rt_names["off_s3_rush"]
    k_cross = rt_names["off_s2_cross"]
    k_main = rt_names["off_s1_main"]
    k_l4 = rt_names["long4_endurance"]
    k_def = rt_names["default_s1_main"]
    fresh_off_3seed = {
        k: rt_exps[k]["iterates_wr_pct"]
        for k in (k_rush, k_cross, k_main)
    }
    fresh_mm24_seeds = {
        k_def: {
            "route_default_best": float(rt_exps[k_def]["best_wr_pct"]),
            "full_24m": float(rt_exps[k_def]["full_24m_portfolio_wr_pct"]),
        },
        k_main: float(rt_exps[k_main]["full_24m_portfolio_wr_pct"]),
        k_cross: float(rt_exps[k_cross]["full_24m_portfolio_wr_pct"]),
        k_rush: float(rt_exps[k_rush]["full_24m_portfolio_wr_pct"]),
    }
    gate2b_routes = {
        "off100_s3_rush": {"mode": 0, "iterates": rt_exps[k_rush]["iterates_wr_pct"]},
        "off100_s2_cross": {"mode": 0, "iterates": rt_exps[k_cross]["iterates_wr_pct"]},
        "off100_s1_main": {"mode": 0, "iterates": rt_exps[k_main]["iterates_wr_pct"]},
        "default_s1_main": {"mode": 0, "iterates": rt_exps[k_def]["iterates_wr_pct"]},
        "long4_endurance_42k": {"mode": 0, "iterates": rt_exps[k_l4]["iterates_wr_pct"]},
    }

    a_pre20_mix = round(sum(float(w) * float((telemetry["critic_diag"].get(d) or {}).get("a_pre20_dv", 0.0)) for d, w in five_route_weights["offside"].items()), 6)
    r7_mix = round(sum(float(w) * float((telemetry["critic_diag"].get(d) or {}).get("r7_dv", 0.0)) for d, w in five_route_weights["offside"].items()), 6)
    exp_end = step1b["long_endurance"]["expected_endurance"]

    gate4_payload = {
        "A_pre20": {"passed": bool(a_pre20_mix <= 0.0), "value": a_pre20_mix, "max": 0.0},
        "R7": {"passed": bool(r7_mix <= 0.0), "value": r7_mix, "max": 0.0},
        "BRF": {"passed": bool(exp_end["brf_30_40_dv"] > 0.0 and exp_end["brf_4x_42_joint_p_pct"] >= 50.0), "brf_30_40_dv": exp_end["brf_30_40_dv"], "brf_4x_42_joint_p_pct": exp_end["brf_4x_42_joint_p_pct"]},
        "GZ": {"passed": bool(exp_end["gz_03_04_joint_p_pct"] >= 15.0), "gz_03_04_joint_p_pct": exp_end["gz_03_04_joint_p_pct"]},
        "mirror_r35_45": {"passed": bool(exp_end["mirror_avg_round"] >= 35.0), "avg_round": exp_end["mirror_avg_round"]},
        "live_obs_parity": {
            "passed": bool(
                verify_raw["all_passed"]
                and float(g5["max_live_obs_diff"]) == 0.0
                and float(g5.get("lategame_max_live_obs_diff", 0.0)) == 0.0
                and g5_mask_mm == 0
                and g5_lg_mask_mm == 0
                and bool(g5["spikes_cd_4s_parity_ok"])
                and float(g5["argmax_match_pct"]) == 100.0
            ),
            "max_live_obs_diff": float(g5["max_live_obs_diff"]),
            "lategame_max_live_obs_diff": float(g5.get("lategame_max_live_obs_diff", 0.0)),
            "mask_mismatches": int(g5_mask_mm + g5_lg_mask_mm),
            "spikes_cd_4s_ok": bool(g5["spikes_cd_4s_parity_ok"]),
            "argmax_match_pct": float(g5["argmax_match_pct"]),
        },
    }

    dual_layer_verdict = evaluate_dual_layer_verdict(
        policy_name=portfolio_tag,
        known_offside=known_offside_all,
        known_mm24=known_mm24_all,
        known_long4_42k=known_long4_all,
        fresh_3seed_mm24=fresh_mm24_seeds,
        fresh_3seed_offside=fresh_off_3seed,
        gate2b_routes=gate2b_routes,
        gate4=gate4_payload,
        threshold=68.0,
        wr_unit="pct",
        min_fresh_seeds=3,
    )

    dh = step3["direct_h2h_vs_all"]
    h2h_means = {opp: float(r["mean4_pct"]) for opp, r in dh.items()}
    gate1_passed = all(v >= 50.0 for v in h2h_means.values())

    ce = step3["core_expectations"]
    off_exp = ce["offside_full_9800g_expectation"]
    gate3_train_r14_ok = float(ce["train_r14"]["mean_wr_pct"]) >= 98.5
    gate3_ood25_ok = float(ce["ood25"]["mean_wr_pct"]) >= 97.5
    gate3_offside_ok = (
        float(off_exp["dfa_ref_wr_pct"]) >= 97.5
        and float(off_exp["r13_punisher_wr_pct"]) >= 98.0
        and float(off_exp["m2_10bot_macro_wr_pct"]) >= 98.5
        and float(off_exp["m4_mean_wr_pct"]) >= 93.0
        and float(off_exp["m4_worst_wr_pct"]) >= 75.0
        and int(off_exp["m5_passed_count"]) == 3
    )
    gate3_passed = bool(gate3_train_r14_ok and gate3_ood25_ok and gate3_offside_ok)

    all_5_gates_passed = bool(
        gate1_passed
        and dual_layer_verdict["gate_2a_passed"]
        and dual_layer_verdict["gate_2b_passed"]
        and gate3_passed
        and dual_layer_verdict["gate_4_passed"]
        and verify_raw["all_passed"]
    )

    scorecard = {
        "gate1_direct_h2h": {"passed": gate1_passed, "mean_4regime_wr_vs_all": h2h_means},
        "gate2a_widened_known_plus_fresh": {
            "passed": dual_layer_verdict["gate_2a_passed"],
            "effective_worst_attacker_wr": dual_layer_verdict["effective_worst_attacker_wr"],
            "worst_attacker_name": dual_layer_verdict["worst_attacker_name"],
            "worst_regime": dual_layer_verdict["worst_regime"],
            "attackers_over_threshold": dual_layer_verdict["attackers_over_threshold"],
        },
        "gate2b_mode0_per_route_redteam": {
            "passed": dual_layer_verdict["gate_2b_passed"],
            "worst_route": dual_layer_verdict["gate_2b"]["worst_route"],
            "worst_route_wr": dual_layer_verdict["gate_2b"]["worst_route_wr"],
            "per_route": dual_layer_verdict["gate_2b"]["per_route"],
        },
        "gate3_core_benchmarks": {
            "passed": gate3_passed,
            "train_r14_ok": gate3_train_r14_ok,
            "ood25_ok": gate3_ood25_ok,
            "offside_full_ok": gate3_offside_ok,
            "train_r14_wr_pct": ce["train_r14"]["mean_wr_pct"],
            "ood25_wr_pct": ce["ood25"]["mean_wr_pct"],
            "offside_full_expectation": off_exp,
        },
        "gate4_mechanistic_and_live_parity": {
            "passed": dual_layer_verdict["gate_4_passed"],
            "checks": dual_layer_verdict["gate_4"]["checks"],
            "verify_66map_all_passed": bool(verify_raw["all_passed"]),
        },
        "all_5_gates_passed": all_5_gates_passed,
    }

    # =========================================================================
    # STEP 5: Strict Dominance Promotion Gate (+ Conditional Promotion & CPU Tests)
    # =========================================================================
    v2_proto = {
        "dual_layer_verdict": dual_layer_verdict,
        "scorecard": scorecard,
        "offside_minimax_wr_pct": step1a["selected_minimax_wr_pct"],
        "default_minimax_wr_pct": max(
            float(step1c["mid_long"]["selected_minimax_wr_pct"]),
            float(step1c["short_mid"]["selected_minimax_wr_pct"]),
        ),
    }
    promo_gate = evaluate_strict_v2_promotion_gate(
        all_5_gates_passed=all_5_gates_passed,
        v2_summary_like=v2_proto,
        v1_summary=v1_summary,
        direct_h2h_vs_v1=dh["portfolio_v1"],
        verify_raw=verify_raw,
        display_name=display_name,
        short_tag=short_tag,
    )
    promo_action: Dict[str, Any] = {"promoted": False, "allow_promote_flag": bool(args.allow_promote)}
    if promo_gate["promote_v2"] and args.allow_promote:
        router_v2_rel = str(router_json_path.relative_to(REPO_ROOT)).replace("\\", "/")
        promo_action = apply_promotion_and_run_cpu_tests(router_v2_rel=router_v2_rel, campaign_log=campaign_log)
    else:
        _log(
            f"Step 5 Promotion Gate -> {promo_gate['decision']} "
            f"(--allow-promote={args.allow_promote}, reasons={promo_gate['reasons']})",
            campaign_log,
        )

    # =========================================================================
    # STEP 6: Disk Hygiene (Keep best.pt Only), summary.json & Report MD
    # =========================================================================
    pruned_files: List[str] = []
    pruned_bytes = 0
    if not args.skip_prune:
        for rt_d in sorted(ckpt_root.glob(f"rt_{short_tag}_*")):
            if not rt_d.is_dir() or not (rt_d / "best.pt").is_file():
                continue
            for pt in sorted(rt_d.glob("*.pt")):
                if pt.name == "best.pt":
                    continue
                pruned_bytes += pt.stat().st_size
                pruned_files.append(str(pt.relative_to(REPO_ROOT)))
                pt.unlink()
        for td in sorted(ckpt_root.glob("target_route_*")):
            if td.is_dir():
                shutil.rmtree(td, ignore_errors=True)
    c_free_end = _c_free_gb()

    summary_path = log_root / "summary.json"
    summary: Dict[str, Any] = {
        "schema": "portfolio_v2_master_certification_v1",
        "portfolio_tag": portfolio_tag,
        "display_name": display_name,
        "timestamp_utc": _utc_now(),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "router_json": str(router_json_path),
        "summary_json": str(summary_path),
        "report_md": str(report_md_path),
        "five_route_weights": five_route_weights,
        "step0_discovery": {
            "candidate_names": discovery["candidate_names"],
            "wave2_present": discovery["wave2_present"],
            "wave2_pending": discovery["wave2_pending"],
            "wave3_present": discovery["wave3_present"],
            "wave3_pending": discovery["wave3_pending"],
            "pool_count": pool_info["pool_count"],
            "added_pv2": pool_info["added_pv2"],
            "added_s22": pool_info["added_s22"],
            "partition_66": partition_66,
        },
        "step1a_offside_lp": step1a,
        "step1b_long_dual_lp": step1b,
        "step1c_mid_short_lp": step1c,
        "step1d_router_export": router_export_meta,
        "step2_mode0_route_redteam": step2_rt,
        "step3_benchmarks_and_h2h": step3,
        "step4_verify_66map": verify_packed,
        "dual_layer_verdict": dual_layer_verdict,
        "scorecard": scorecard,
        "step5_promotion_gate": promo_gate,
        "step5_promotion_action": promo_action,
        "disk_hygiene": {
            "pruned_files_count": len(pruned_files),
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_free_gb_start": c_free_start,
            "c_free_gb_end": c_free_end,
        },
    }
    _write_json_atomic(summary_path, summary)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(render_portfolio_v2_report_md(summary), encoding="utf-8")
    _mark_done(log_root, "step6_finalize", {
        "portfolio_tag": portfolio_tag,
        "summary_json": str(summary_path),
        "report_md": str(report_md_path),
        "decision": promo_gate["decision"],
        "promoted": promo_action.get("promoted", False),
    })

    _log(
        f"=== {display_name.upper()} CERTIFICATION COMPLETE ({summary['total_wall_s']}s) === "
        f"ALL_5_GATES={all_5_gates_passed} | DECISION={promo_gate['decision']} | "
        f"PROMOTED={promo_action.get('promoted', False)} | summary={summary_path} | report={report_md_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
