"""
S21 Long-4 Endurance Specialist Training & Certification Orchestrator
(`scripts/run_s21_long4_specialist.py` — Track A Blueprint / Track K Builder).

Trains `checkpoints_s21_long4/main_s21_long4.pt` (`600u`, `mode=35`, `N=256`, `T=256`,
`max_ticks=48000`, `H=240`, seed `224001`) warm-started from `main_s20_search_v8.pt` (if
present and `--prefer-s20`) or `main_s19_search_v7.pt` on a dedicated Zero-Leakage 16-slot
Long-4 + Long-RBS proxy pool and a dedicated Zero-Rusher `pool_long4` league:

  - Pure RL invariants:
      `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay`
      (NO `--forbid-subbrf-farm-p2`, NO surgical weight resets!)
  - Zero-Leakage 16-slot `--map-paths` (enforced via `assert_zero_leakage`; NEVER includes
    `bloon_circles`, `battle_river`, `battle_park`, or any `OOD25` map):
      * 12/16 (75%): `vortex x 3`, `mondrian x 3`, `race_track x 3`, `marsh x 3`
      *  4/16 (25% `TRAIN_R14` Long-RBS proxies): `roadblock`, `concrete_alley`, `area_52`, `inlets`
  - Dedicated Zero-Rusher `pool_long4` (hardlinked into `checkpoints_s21_long4/pool_long4/`):
      * Endurance breakers (`56%` L4 prior): `redteam_long4_endurance_s19`, optional
        `redteam_long4_endurance_s20`, `redteam_long4_endurance_s18`,
        `redteam_long4_endurance_s17`, `long4_endurance` (`0.0` Offside rushers!)
      * Macro champions & main audits (`44%` L4 prior): `main_s19_search_v7`, optional
        `main_s20_search_v8`, `main_s18_search_v6`, `main_s17_search_v5`, `main_s16_search_v4`,
        `audit_s1_main_{s19,s18,s17,s16,s15}`, optional `audit_s1_main_s20`
      * Regime-Scoped PFSP (`--pfsp-regime-scoped --pfsp-mode nash_adapt --pfsp-k-sim 8
        --pfsp-offside-slots 0 --pfsp-long4-slots 6 --pfsp-switch-every 1
        --pfsp-nash-min-explore 20 --pfsp-nash-min-floor 0.015 --pfsp-continuous-severity`,
        `single_cap_l4=0.28`, `single_cap_mm=0.25`): `long4_slots=6` keeps fork-EMA gating
        active on BOTH `league_long4_ema_wr` AND `league_non_offside_ema_wr`!
  - 3-Stage Annealed Bridge + Ready Fork Curriculum (`fork_stages_s21_long4.json`):
      * Stage 0 (`u0..175`, `0.30 -> 0.15`): `65%` R12-24 bridge + `35%` BRF/GZ ready
      * Stage 1 (`u175..350`, `0.15 -> 0.00`): `75%` R12-24 bridge + `25%` BRF/GZ ready
      * Stage 2 (`u350..600`, `0.00 -> 0.00`): `[]` (`250` consecutive pure-R1 updates @ `48k`)
  - Deep Search (`H=240`, `8` SP + `16` PFSP [`0` off, `12` l4, `4` mm], `max_per_map=6`,
    `K=8`, `R=8`, `c_scale=0.80`, `ptr_c_scale=1.20`, `ptr_kl_weight=1.4`,
    `distill_actor_lr=1.5e-4`, `distill_critic_lr=2.0e-4`, `distill_steps=3`,
    `--search-probe-ptr --force-macro-probe`).

Resumable Steps 2-6 Certification Pipeline (`.done_*.json` markers):
  - Step 2: Direct Mirrored H2H vs `s19` (and `s20` if present), `s18`, `s16` on Long-4 R1
            @ `42k` & `48k` (`200g` each) + Long-4 Forks (`160g` each @ `48k`).
  - Step 3: Frozen Endurance Gauntlet (`200g` mirrored @ `42k` & `48k` vs ALL frozen breakers
            `RT_s19`, `RT_s18`, `RT_s17`, `long4_endurance`, optional `RT_s20`) +
            `TRAIN_R14` Long-4 & OOD long maps (`bloon_circles`, `battle_river`, `battle_park`)
            bot check (`Grandmaster`, `ProFarm`, `DfaReferenceBot` @ `48k`).
  - Step 4: `192g` Pure-R1 R35-R48 Mirror (`bloon_circles/vortex/mondrian`, `max_ticks=48000`)
            + `160g` Long-4 Forks vs bots + Mondrian 500-snap BRF/GZ/Ace diagnostic +
            `SellDart_SMFC` churn comparison (`main_s21_long4` vs `init_ckpt`).
  - Step 5: Fresh `500u` `mode=0` (`512/512`, ZERO Bots!) `redteam_long4_endurance` @ `48k`
            (eval `u100..u500` @ `48k`, plus `200g` mirrored @ `42k` & `48k` + `160g` forks on
            best iterate -> target `< 55.0%`!).
  - Step 6: Disk cleanup (keep `main_s21_long4.pt` + `redteam_long4_endurance/best.pt`),
            `logs/s21_long4_specialist/summary.json`, and `docs/s21_long4_specialist_report.md`.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import (
    HELD_OUT_ALL_SET,
    TRAIN_R14_SET,
    assert_zero_leakage,
    resolve_map_paths,
)
from rl.train_v5 import (
    ForkStageScheduler,
    load_and_validate_pfsp_init_weights,
    parse_args as parse_train_v5_args,
)
from scripts.run_phase2_search_ab import count_nan_lines
from scripts.run_phase2_search_v5 import (
    FIVE_MAP_ARCHIVE_REL,
    LONG4_ARCHIVE_REL,
    LONG4_MAPS,
    LONG4_SLUGS,
    MIRROR_MAPS,
    _c_free_gb,
    _extract_player_board_stats,
    _link_or_copy,
    _parse_train_curve,
    _run_cmd,
    _summarize_endurance_arrays,
    _utc_now,
    _write_json_atomic,
    run_h2h_worker,
)

PY_EXE = sys.executable

DEFAULT_UPDATES = 600
DEFAULT_SEED = 224001
DEFAULT_REDTEAM_UPDATES = 500
REDTEAM_TARGET_WR_PCT = 55.0

# Zero-Leakage 16-slot map pool (ALL in TRAIN_R14; ZERO OOD25 leakage!)
# 12/16 (75%): vortex x 3, mondrian x 3, race_track x 3, marsh x 3
#  4/16 (25% TRAIN_R14 Long-RBS proxies): roadblock x 1, concrete_alley x 1, area_52 x 1, inlets x 1
LONG4_PRIMARY_SLUGS: Tuple[str, ...] = ("vortex", "mondrian", "race_track", "marsh")
LONG4_PROXY_SLUGS: Tuple[str, ...] = ("roadblock", "concrete_alley", "area_52", "inlets")
S21_LONG4_16SLOT_SLUGS: Tuple[str, ...] = (
    "vortex", "vortex", "vortex",
    "mondrian", "mondrian", "mondrian",
    "race_track", "race_track", "race_track",
    "marsh", "marsh", "marsh",
    "roadblock", "concrete_alley", "area_52", "inlets",
)
FORBIDDEN_OOD_LONG_SLUGS: Tuple[str, ...] = ("bloon_circles", "battle_river", "battle_park")

# Evaluation map groups
OOD_LONG_EVAL_SLUGS: Tuple[str, ...] = ("bloon_circles", "battle_river", "battle_park")
BOT_CHECK_EVAL_SLUGS: Tuple[str, ...] = LONG4_PRIMARY_SLUGS + OOD_LONG_EVAL_SLUGS

# Fork archives
BRIDGE_ARCHIVE_REL = "data/fork_archives/multimap_long4_r12_24_bridge_train.btdbarch"
READY_ARCHIVE_REL = "data/fork_archives/multimap_long4_brf_gz_ready_train.btdbarch"
BRIDGE_FALLBACK_ARCHIVE_REL = "data/fork_archives/multimap_long4_r20_28_brf_gz_train.btdbarch"

# Source checkpoints
S20_MAIN_REL = "checkpoints_phase2_v8/main_s20_search_v8.pt"
S20_RT_L4_REL = "checkpoints_phase2_v8/redteam_long4_endurance/best.pt"
S20_AUDIT_S1_REL = "checkpoints_phase2_v8/audit_s1_main/best.pt"

S19_MAIN_REL = "checkpoints_phase2_v7/main_s19_search_v7.pt"
S18_MAIN_REL = "checkpoints_phase2_v6/main_s18_search_v6.pt"
S17_MAIN_REL = "checkpoints_phase2_v5/main_s17_search_v5.pt"
S16_MAIN_REL = "checkpoints_phase2_v4/main_s16_search_v4.pt"
S15_MAIN_REL = "checkpoints_phase2_v3/main_s15_search_v3.pt"

POOL47_DIR_REL = "checkpoints_portfolio_v1/pool_47"

# Pool definitions: (pool_member_name, group, optional_s20, candidate_relative_paths)
# group in {"breaker", "macro"}
POOL_LONG4_SPECS: Tuple[Tuple[str, str, bool, Tuple[str, ...]], ...] = (
    # --- Endurance Breakers (56% L4 prior) ---
    (
        "redteam_long4_endurance_s20",
        "breaker",
        True,
        (S20_RT_L4_REL,),
    ),
    (
        "redteam_long4_endurance_s19",
        "breaker",
        False,
        (
            f"{POOL47_DIR_REL}/redteam_long4_endurance_s19.pt",
            "checkpoints_phase2_v7/redteam_long4_endurance/best.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s18",
        "breaker",
        False,
        (
            f"{POOL47_DIR_REL}/redteam_long4_endurance_s18.pt",
            "checkpoints_phase2_v6/redteam_long4_endurance/best.pt",
        ),
    ),
    (
        "redteam_long4_endurance_s17",
        "breaker",
        False,
        (
            f"{POOL47_DIR_REL}/redteam_long4_endurance_s17.pt",
            "checkpoints_phase2_v5/redteam_long4_endurance/best.pt",
        ),
    ),
    (
        "long4_endurance",
        "breaker",
        False,
        (f"{POOL47_DIR_REL}/long4_endurance.pt",),
    ),
    # --- Macro Champions & Main Audits (44% L4 prior) ---
    (
        "main_s20_search_v8",
        "macro",
        True,
        (S20_MAIN_REL,),
    ),
    (
        "audit_s1_main_s20",
        "macro",
        True,
        (S20_AUDIT_S1_REL,),
    ),
    (
        "main_s19_search_v7",
        "macro",
        False,
        (
            S19_MAIN_REL,
            f"{POOL47_DIR_REL}/main_s19_search_v7_snap.pt",
        ),
    ),
    (
        "main_s18_search_v6",
        "macro",
        False,
        (
            S18_MAIN_REL,
            f"{POOL47_DIR_REL}/main_s18_search_v6_snap.pt",
        ),
    ),
    (
        "main_s17_search_v5",
        "macro",
        False,
        (
            S17_MAIN_REL,
            f"{POOL47_DIR_REL}/main_s17_search_v5_snap.pt",
        ),
    ),
    (
        "main_s16_search_v4",
        "macro",
        False,
        (
            S16_MAIN_REL,
            f"{POOL47_DIR_REL}/main_s16_search_v4_snap.pt",
        ),
    ),
    (
        "audit_s1_main_s19",
        "macro",
        False,
        (
            f"{POOL47_DIR_REL}/audit_s1_main_s19.pt",
            "checkpoints_phase2_v7/audit_s1_main/best.pt",
        ),
    ),
    (
        "audit_s1_main_s18",
        "macro",
        False,
        (
            f"{POOL47_DIR_REL}/audit_s1_main_s18.pt",
            "checkpoints_phase2_v6/audit_s1_main/best.pt",
        ),
    ),
    (
        "audit_s1_main_s17",
        "macro",
        False,
        (
            f"{POOL47_DIR_REL}/audit_s1_main_s17.pt",
            "checkpoints_phase2_v5/audit_s1_main/best.pt",
        ),
    ),
    (
        "audit_s1_main_s16",
        "macro",
        False,
        (
            f"{POOL47_DIR_REL}/audit_s1_main_s16.pt",
            "checkpoints_phase2_v4/audit_s1_main/best.pt",
        ),
    ),
    (
        "audit_s1_main_s15",
        "macro",
        False,
        (f"{POOL47_DIR_REL}/audit_s1_main_s15.pt",),
    ),
)

# Relative L4 weights (subgroup-normalized to EXACT 56.0% breakers + 44.0% macro/audits)
L4_BREAKER_RAW_S19: Dict[str, float] = {
    "redteam_long4_endurance_s19": 0.20,
    "long4_endurance": 0.14,
    "redteam_long4_endurance_s18": 0.11,
    "redteam_long4_endurance_s17": 0.11,
}
L4_BREAKER_RAW_S20: Dict[str, float] = {
    "redteam_long4_endurance_s20": 0.16,
    "redteam_long4_endurance_s19": 0.15,
    "long4_endurance": 0.10,
    "redteam_long4_endurance_s18": 0.08,
    "redteam_long4_endurance_s17": 0.07,
}

L4_MACRO_RAW_S19: Dict[str, float] = {
    "main_s19_search_v7": 0.08,
    "audit_s1_main_s19": 0.08,
    "main_s18_search_v6": 0.06,
    "audit_s1_main_s18": 0.06,
    "main_s17_search_v5": 0.05,
    "main_s16_search_v4": 0.04,
    "audit_s1_main_s17": 0.03,
    "audit_s1_main_s16": 0.02,
    "audit_s1_main_s15": 0.02,
}
L4_MACRO_RAW_S20: Dict[str, float] = {
    "main_s20_search_v8": 0.07,
    "audit_s1_main_s20": 0.07,
    "main_s19_search_v7": 0.06,
    "audit_s1_main_s19": 0.06,
    "main_s18_search_v6": 0.04,
    "audit_s1_main_s18": 0.04,
    "main_s17_search_v5": 0.03,
    "main_s16_search_v4": 0.025,
    "audit_s1_main_s17": 0.02,
    "audit_s1_main_s16": 0.015,
    "audit_s1_main_s15": 0.01,
}

# Relative MM weights for the 2 Long-RBS proxy PFSP slots (macro-heavy ~73-76%, breakers ~24-27%)
MM_RAW_S19: Dict[str, float] = {
    "audit_s1_main_s19": 0.15,
    "main_s19_search_v7": 0.12,
    "audit_s1_main_s18": 0.10,
    "main_s18_search_v6": 0.09,
    "audit_s1_main_s17": 0.08,
    "main_s17_search_v5": 0.07,
    "main_s16_search_v4": 0.05,
    "audit_s1_main_s16": 0.04,
    "audit_s1_main_s15": 0.03,
    "redteam_long4_endurance_s19": 0.10,
    "long4_endurance": 0.07,
    "redteam_long4_endurance_s18": 0.05,
    "redteam_long4_endurance_s17": 0.05,
}
MM_RAW_S20: Dict[str, float] = {
    "audit_s1_main_s20": 0.12,
    "main_s20_search_v8": 0.11,
    "audit_s1_main_s19": 0.11,
    "main_s19_search_v7": 0.09,
    "audit_s1_main_s18": 0.07,
    "main_s18_search_v6": 0.06,
    "audit_s1_main_s17": 0.06,
    "main_s17_search_v5": 0.05,
    "main_s16_search_v4": 0.04,
    "audit_s1_main_s16": 0.03,
    "audit_s1_main_s15": 0.02,
    "redteam_long4_endurance_s20": 0.08,
    "redteam_long4_endurance_s19": 0.06,
    "long4_endurance": 0.04,
    "redteam_long4_endurance_s18": 0.03,
    "redteam_long4_endurance_s17": 0.03,
}

RUSHER_FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "rush",
    "cross",
    "jugg",
    "off100",
    "exp_league_c13",
)

SINGLE_CAP_L4 = 0.28
SINGLE_CAP_MM = 0.25

ACT_SELL_DART = 11
ACT_ABILITY = 16

_SEARCH_TELEM_RE = re.compile(
    r"\[SEARCH U(?P<upd>\d+)\]\s+B=(?P<B>\d+)\s+"
    r"\(sp_roots=(?P<sp>\d+),\s*pfsp_roots=(?P<pfsp>\d+)\s*"
    r"(?:\[off=(?P<pfsp_off>\d+),\s*l4=(?P<pfsp_l4>\d+),\s*mm=(?P<pfsp_mm>\d+)\])?,\s*"
    r"unique_maps=(?P<umaps>\d+)\)\s+"
    r"K=(?P<K>\d+)\s+R=(?P<R>\d+)\s+H=(?P<H>\d+)\s+\|\s+"
    r"Q_spread=(?P<q_mean>[-+0-9.eE]+)\s+\(max\s+(?P<q_max>[-+0-9.eE]+)\)\s+\|\s+"
    r"n_ptr_targets=(?P<n_ptr>\d+)\s+\|\s+"
    r"KL\s+(?P<kl_b>[-+0-9.eE]+)->(?P<kl_a>[-+0-9.eE]+)\s+\|\s+"
    r"PtrKL\s+(?P<pkl_b>[-+0-9.eE]+)->(?P<pkl_a>[-+0-9.eE]+)\s+\|\s+"
    r"VF\s+(?P<vf_b>[-+0-9.eE]+)->(?P<vf_a>[-+0-9.eE]+)\s+\((?P<el>[0-9.]+)s\)"
)

_PFSP_ROTATE_RE = re.compile(
    r"\[V5-PFSP\]\s+Rotate@U(?P<upd>\d+):\s+slot(?P<slot>\d+)\[(?P<reg>OFF|L4|MM)\]\s+"
    r"(?P<old>[^\s]+)->(?P<new>[^\s]+)\s+\("
)

_PFSP_STARTUP_SLOT_RE = re.compile(
    r"slot(?P<slot>\d+)\[(?P<reg>OFF|L4|MM)\]=(?P<opp>[^(\s,]+)\("
)


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][S21Long4] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _done_marker(log_root: Path, step_name: str) -> Path:
    return log_root / f".done_{step_name}.json"


def _mark_done(log_root: Path, step_name: str, payload: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_marker(log_root, step_name), {"completed_utc": _utc_now(), **payload})


def _resolve_first_existing(rel_candidates: Sequence[str]) -> Optional[Path]:
    for rel in rel_candidates:
        p = REPO_ROOT / rel
        if p.is_file():
            return p
    return None


def _normalize_weights(
    pool_names: Sequence[str],
    raw_weights: Mapping[str, float],
    *,
    regime_label: str,
) -> Dict[str, float]:
    missing = [k for k in raw_weights if k not in pool_names]
    if missing:
        raise ValueError(f"Weight keys for {regime_label} not in pool_long4: {missing}")
    bad = [k for k, v in raw_weights.items() if float(v) < 0.0]
    if bad:
        raise ValueError(f"Negative weight keys for {regime_label}: {bad}")
    tot = sum(float(raw_weights.get(nm, 0.0)) for nm in pool_names)
    if tot <= 0.0:
        raise ValueError(f"Total weight sum for {regime_label} must be > 0")
    out: Dict[str, float] = {}
    for nm in pool_names:
        v = float(raw_weights.get(nm, 0.0))
        out[nm] = round(v / tot, 8) if v > 0.0 else 0.0
    drift = round(1.0 - sum(out.values()), 8)
    if abs(drift) > 0.0:
        top_k = max(pool_names, key=lambda k: out[k])
        out[top_k] = round(out[top_k] + drift, 8)
    return out


def _build_l4_56_44_weights(
    pool_names: Sequence[str],
    breaker_names: Set[str],
    macro_names: Set[str],
    *,
    use_s20_table: bool,
) -> Dict[str, float]:
    """Build exact 56.0% endurance-breaker / 44.0% macro+audit L4 prior weights."""
    b_src = L4_BREAKER_RAW_S20 if use_s20_table else L4_BREAKER_RAW_S19
    m_src = L4_MACRO_RAW_S20 if use_s20_table else L4_MACRO_RAW_S19

    b_present = {nm: float(b_src[nm]) for nm in pool_names if nm in breaker_names}
    m_present = {nm: float(m_src[nm]) for nm in pool_names if nm in macro_names}
    if not b_present or not m_present:
        raise RuntimeError(f"pool_long4 requires both breakers ({len(b_present)}) and macros ({len(m_present)})")

    b_tot = sum(b_present.values())
    m_tot = sum(m_present.values())
    raw: Dict[str, float] = {}
    for nm in pool_names:
        if nm in b_present:
            raw[nm] = 0.56 * (b_present[nm] / b_tot)
        elif nm in m_present:
            raw[nm] = 0.44 * (m_present[nm] / m_tot)
        else:
            raise RuntimeError(f"Unclassified pool_long4 member: {nm}")
    return _normalize_weights(pool_names, raw, regime_label="L4")


def validate_s21_map_pool(maps_dir: str = "data/maps") -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Build & strictly validate the 16-slot Zero-Leakage S21 Long-4 training map pool."""
    slot_paths = resolve_map_paths(S21_LONG4_16SLOT_SLUGS, maps_dir=maps_dir)
    leak_audit = assert_zero_leakage(slot_paths, allow_held_out=False)

    # Extra defense-in-depth guards
    unique_slugs = list(dict.fromkeys(S21_LONG4_16SLOT_SLUGS))
    if len(slot_paths) != 16:
        raise RuntimeError(f"Expected 16 map slots, got {len(slot_paths)}")
    if len(unique_slugs) != 8:
        raise RuntimeError(f"Expected 8 unique maps, got {len(unique_slugs)}: {unique_slugs}")
    forbidden_hit = [s for s in unique_slugs if s in FORBIDDEN_OOD_LONG_SLUGS or s in HELD_OUT_ALL_SET]
    if forbidden_hit:
        raise ValueError(f"Forbidden held-out/OOD map(s) found in S21 training pool: {forbidden_hit}")
    non_train_r14 = [s for s in unique_slugs if s not in TRAIN_R14_SET]
    if non_train_r14:
        raise ValueError(f"Map(s) outside TRAIN_R14 found in S21 training pool: {non_train_r14}")
    if "offside" in unique_slugs:
        raise ValueError("S21 Long-4 specialist training pool must NOT include offside.")

    unique_paths = resolve_map_paths(unique_slugs, maps_dir=maps_dir)
    return slot_paths, unique_paths, leak_audit


def resolve_init_ckpt(init_ckpt_arg: str, *, prefer_s20: bool) -> Tuple[Path, str]:
    """Resolve Step 1 init checkpoint (explicit `--init-ckpt`, else `s20` if present & `--prefer-s20`, else `s19`)."""
    if init_ckpt_arg.strip():
        p = Path(init_ckpt_arg)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --init-ckpt not found: {p}")
        return p, p.stem

    s20_p = REPO_ROOT / S20_MAIN_REL
    s19_p = REPO_ROOT / S19_MAIN_REL
    if prefer_s20 and s20_p.is_file():
        return s20_p, "main_s20_search_v8"
    if s19_p.is_file():
        return s19_p, "main_s19_search_v7"
    raise FileNotFoundError(f"Neither {s20_p} nor {s19_p} exists on disk.")


def resolve_include_s20(include_s20_arg: Optional[bool], *, dry_run: bool) -> Tuple[bool, Dict[str, bool]]:
    """Determine whether optional `s20` checkpoints should be included in `pool_long4`."""
    s20_status = {
        "main_s20_search_v8": (REPO_ROOT / S20_MAIN_REL).is_file(),
        "redteam_long4_endurance_s20": (REPO_ROOT / S20_RT_L4_REL).is_file(),
        "audit_s1_main_s20": (REPO_ROOT / S20_AUDIT_S1_REL).is_file(),
    }
    core_s20_ready = s20_status["main_s20_search_v8"] and s20_status["redteam_long4_endurance_s20"]
    if include_s20_arg is None:
        return core_s20_ready, s20_status
    if include_s20_arg:
        if core_s20_ready:
            return True, s20_status
        if dry_run:
            return False, s20_status
        # Cleanly fall back if s20 files are not yet present (spec: cleanly falls back to s19 pool weights!)
        return False, s20_status
    return False, s20_status


def build_fork_stages_payload(
    *,
    updates: int,
    dry_run: bool,
    allow_bridge_fallback: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build the 3-Stage Annealed Bridge + Ready Fork Curriculum (`fork_stages_s21_long4.json`):
      - Stage 0 (u0..175, 0.30 -> 0.15): 65% bridge + 35% ready
      - Stage 1 (u175..350, 0.15 -> 0.00): 75% bridge + 25% ready
      - Stage 2 (u350..updates, 0.00 -> 0.00): [] (250 consecutive pure-R1 updates @ 48k for u=600)
    """
    bridge_p = REPO_ROOT / BRIDGE_ARCHIVE_REL
    ready_p = REPO_ROOT / READY_ARCHIVE_REL
    fallback_p = REPO_ROOT / BRIDGE_FALLBACK_ARCHIVE_REL

    if not ready_p.is_file():
        raise FileNotFoundError(f"Required Long-4 ready fork archive missing: {ready_p}")

    bridge_fallback_used = False
    if bridge_p.is_file():
        bridge_rel_used = BRIDGE_ARCHIVE_REL
    elif dry_run or allow_bridge_fallback:
        if not fallback_p.is_file():
            raise FileNotFoundError(
                f"Bridge archive missing ({bridge_p}) and fallback archive also missing ({fallback_p})."
            )
        bridge_rel_used = BRIDGE_FALLBACK_ARCHIVE_REL
        bridge_fallback_used = True
    else:
        raise FileNotFoundError(
            f"Required R12-24 bridge fork archive missing: {bridge_p}. "
            "Run scripts/harvest_long4_r12_24_bridge_forks.py first (or pass --allow-bridge-fallback)."
        )

    u_tot = int(updates)
    s0_end = min(175, u_tot)
    s1_end = min(350, u_tot)
    s2_end = max(s1_end, u_tot)
    pure_r1_tail_updates = max(0, s2_end - s1_end)

    payload: Dict[str, Any] = {
        "schema": "v5_fork_stages_v1",
        "created_utc": _utc_now(),
        "description": (
            f"S21 Long-4 Specialist 3-Stage Annealed Bridge+Ready Fork Curriculum ({u_tot}u @ 48k): "
            f"Stage 0 u0..{s0_end} (0.30->0.15, 65% bridge + 35% ready), "
            f"Stage 1 u{s0_end}..{s1_end} (0.15->0.00, 75% bridge + 25% ready), "
            f"Stage 2 u{s1_end}..{s2_end} (0.00->0.00, [] pure-R1 tail = {pure_r1_tail_updates}u)."
        ),
        "bridge_archive_requested": BRIDGE_ARCHIVE_REL,
        "bridge_archive_used": bridge_rel_used,
        "bridge_archive_fallback_used": bridge_fallback_used,
        "ready_archive_used": READY_ARCHIVE_REL,
        "stages": [
            {
                "name": "stage0_bridge65_ready35_anneal_30_to_15",
                "start_upd": 0,
                "end_upd": s0_end,
                "schedule": "linear",
                "prob_start": 0.30,
                "prob_end": 0.15,
                "archives": [
                    {"path": bridge_rel_used, "weight": 0.65},
                    {"path": READY_ARCHIVE_REL, "weight": 0.35},
                ],
            },
            {
                "name": "stage1_bridge75_ready25_anneal_15_to_00",
                "start_upd": s0_end,
                "end_upd": s1_end,
                "schedule": "linear",
                "prob_start": 0.15,
                "prob_end": 0.00,
                "archives": [
                    {"path": bridge_rel_used, "weight": 0.75},
                    {"path": READY_ARCHIVE_REL, "weight": 0.25},
                ],
            },
            {
                "name": "stage2_pure_r1_tail_48k",
                "start_upd": s1_end,
                "end_upd": s2_end,
                "schedule": "linear",
                "prob_start": 0.00,
                "prob_end": 0.00,
                "archives": [],
            },
        ],
    }
    meta = {
        "bridge_archive_used": bridge_rel_used,
        "bridge_archive_fallback_used": bridge_fallback_used,
        "ready_archive_used": READY_ARCHIVE_REL,
        "pure_r1_tail_updates": pure_r1_tail_updates,
        "stage_boundaries": [0, s0_end, s1_end, s2_end],
    }
    return payload, meta


# =============================================================================
# STEP 0: Disk Check, Zero-Leakage 16-Slot Maps, Zero-Rusher pool_long4 & Forks
# =============================================================================

def setup_step0(
    *,
    ckpt_root: Path,
    log_root: Path,
    campaign_log: Path,
    updates: int,
    redteam_updates: int,
    include_s20_arg: Optional[bool],
    dry_run: bool,
    allow_bridge_fallback: bool = False,
    data_dir: str = "data",
) -> Dict[str, Any]:
    free_gb = _c_free_gb()
    slot_paths, unique_paths, leak_audit = validate_s21_map_pool(maps_dir=str(Path(data_dir) / "maps"))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    include_s20, s20_file_status = resolve_include_s20(include_s20_arg, dry_run=dry_run)

    # Assemble dedicated Zero-Rusher pool_long4
    pool_entries: Dict[str, Path] = {}
    breaker_names: Set[str] = set()
    macro_names: Set[str] = set()
    skipped_optional_s20: List[str] = []

    for nm, grp, is_opt_s20, rel_cands in POOL_LONG4_SPECS:
        if is_opt_s20 and not include_s20:
            skipped_optional_s20.append(nm)
            continue
        src = _resolve_first_existing(rel_cands)
        if src is None:
            if is_opt_s20:
                skipped_optional_s20.append(nm)
                continue
            raise FileNotFoundError(
                f"Required pool_long4 opponent `{nm}` missing. Tried: {list(rel_cands)}"
            )
        pool_entries[nm] = src
        if grp == "breaker":
            breaker_names.add(nm)
        else:
            macro_names.add(nm)

    pool_names = sorted(pool_entries.keys())
    # Strict Zero-Rusher invariant
    rusher_hits = [nm for nm in pool_names if any(tok in nm.lower() for tok in RUSHER_FORBIDDEN_TOKENS)]
    if rusher_hits:
        raise RuntimeError(f"Zero-Rusher pool_long4 violation: found forbidden opponent(s) {rusher_hits}")

    # Hardlink pool into checkpoints_s21_long4/pool_long4/
    pool_long4_dir = ckpt_root / "pool_long4"
    pool_long4_dir.mkdir(parents=True, exist_ok=True)
    wanted_files = {f"{nm}.pt" for nm in pool_names}
    for old in pool_long4_dir.glob("*.pt"):
        if old.name not in wanted_files:
            old.unlink()
    for nm, src in sorted(pool_entries.items()):
        _link_or_copy(src, pool_long4_dir / f"{nm}.pt")

    actual_files = sorted(p.stem for p in pool_long4_dir.glob("*.pt"))
    if actual_files != pool_names:
        raise RuntimeError(f"pool_long4 mismatch on disk: expected {pool_names}, got {actual_files}")

    use_s20_weights = include_s20 and ("redteam_long4_endurance_s20" in breaker_names)
    weights_l4 = _build_l4_56_44_weights(
        pool_names, breaker_names, macro_names, use_s20_table=use_s20_weights
    )
    mm_src = MM_RAW_S20 if use_s20_weights else MM_RAW_S19
    mm_raw = {nm: float(mm_src[nm]) for nm in pool_names}
    weights_mm = _normalize_weights(pool_names, mm_raw, regime_label="MM")

    # Pooled fallback weights reflect the 6 L4 + 2 MM slot split (75% L4 + 25% MM)
    pooled_raw = {nm: 0.75 * weights_l4[nm] + 0.25 * weights_mm[nm] for nm in pool_names}
    weights_pooled = _normalize_weights(pool_names, pooled_raw, regime_label="POOLED")

    l4_breaker_mass_pct = round(100.0 * sum(weights_l4[nm] for nm in breaker_names), 4)
    l4_macro_mass_pct = round(100.0 * sum(weights_l4[nm] for nm in macro_names), 4)
    if abs(l4_breaker_mass_pct - 56.0) > 1e-3 or abs(l4_macro_mass_pct - 44.0) > 1e-3:
        raise RuntimeError(
            f"Expected exact 56%/44% L4 split, got breakers={l4_breaker_mass_pct}%, macro={l4_macro_mass_pct}%"
        )

    pfsp_payload: Dict[str, Any] = {
        "schema": "v5_pfsp_init_weights_v2_regime_scoped",
        "created_utc": _utc_now(),
        "description": (
            "S21 Long-4 Endurance Specialist zero-rusher regime-scoped PFSP priors "
            "(6 L4 slots @ cap=0.28 [56% endurance breakers / 44% macro+audits], "
            "2 MM proxy slots @ cap=0.25, 0 Offside slots, 0.0 Offside rushers)."
        ),
        "regime_scoped": True,
        "single_cap_l4": SINGLE_CAP_L4,
        "single_cap_mm": SINGLE_CAP_MM,
        "pool_count": len(pool_names),
        "active_counts": {
            "off": 0,
            "l4": sum(1 for v in weights_l4.values() if v > 0.0),
            "mm": sum(1 for v in weights_mm.values() if v > 0.0),
        },
        "pool_names": pool_names,
        "weights": weights_pooled,
        "weights_l4": weights_l4,
        "weights_mm": weights_mm,
    }

    # Strict pre-flight validation via rl.train_v5.load_and_validate_pfsp_init_weights!
    validated_pfsp = load_and_validate_pfsp_init_weights(
        pfsp_payload,
        league_names=pool_names,
        default_single_cap=SINGLE_CAP_MM,
        default_regime_scoped=True,
        allow_unknown_keys=False,
        pfsp_mode="nash_adapt",
    )
    if not validated_pfsp["regime_scoped"]:
        raise RuntimeError("Validated PFSP payload must have regime_scoped=True.")
    if abs(float(validated_pfsp["single_cap_l4"]) - SINGLE_CAP_L4) > 1e-9:
        raise RuntimeError(f"Unexpected validated single_cap_l4: {validated_pfsp['single_cap_l4']}")
    if abs(float(validated_pfsp["single_cap_mm"]) - SINGLE_CAP_MM) > 1e-9:
        raise RuntimeError(f"Unexpected validated single_cap_mm: {validated_pfsp['single_cap_mm']}")

    pfsp_init_path = log_root / "pfsp_init_weights_s21_long4.json"
    _write_json_atomic(pfsp_init_path, pfsp_payload)

    # 3-Stage Annealed Bridge + Ready Fork Curriculum (Step 1)
    fork_payload, fork_meta = build_fork_stages_payload(
        updates=updates,
        dry_run=dry_run,
        allow_bridge_fallback=allow_bridge_fallback,
    )
    fork_stages_path = log_root / "fork_stages_s21_long4.json"
    _write_json_atomic(fork_stages_path, fork_payload)
    # Validate directly with rl.train_v5.ForkStageScheduler!
    sched = ForkStageScheduler.from_json(fork_stages_path)
    if len(sched.stages) != 3:
        raise RuntimeError(f"Expected 3 fork stages, got {len(sched.stages)}")
    r0 = sched.resolve(0)
    r_mid = sched.resolve(min(175, max(0, updates - 1)))
    r_tail = sched.resolve(max(0, updates - 1))
    fork_meta["resolved_probes"] = {
        "u0_prob": round(float(r0["fork_prob"]), 4),
        "u175_prob": round(float(r_mid["fork_prob"]), 4),
        "u_last_prob": round(float(r_tail["fork_prob"]), 4),
    }

    # Step 5 Fresh Red-Team Long-4 @ 48k fork schedule (anneal 0.20->0.0 over u0..250, pure R1 u250..redteam_updates)
    rt_fork_path = log_root / "fork_stages_redteam_long4_48k.json"
    rt_mid = min(250, int(redteam_updates))
    rt_fork_payload = {
        "schema": "v5_fork_stages_v1",
        "created_utc": _utc_now(),
        "description": (
            f"Step 5 Fresh mode=0 Red-Team Long-4 endurance @ 48k ({redteam_updates}u): "
            f"anneal 0.20 -> 0.0 over u0..{rt_mid}, then 0.0 pure R1 over u{rt_mid}..{redteam_updates}."
        ),
        "stages": [
            {
                "name": "rt_long4_anneal_20_to_0",
                "start_upd": 0,
                "end_upd": rt_mid,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.00,
                "archives": [{"path": FIVE_MAP_ARCHIVE_REL, "weight": 1.0}],
            },
            {
                "name": "rt_long4_pure_r1_tail",
                "start_upd": rt_mid,
                "end_upd": int(redteam_updates),
                "schedule": "linear",
                "prob_start": 0.00,
                "prob_end": 0.00,
                "archives": [],
            },
        ],
    }
    _write_json_atomic(rt_fork_path, rt_fork_payload)
    ForkStageScheduler.from_json(rt_fork_path)

    _log(
        f"Step 0 ready | C: free={free_gb:.2f} GB | slots={len(slot_paths)} unique_maps={len(unique_paths)} "
        f"ood25_leak={len(leak_audit['offending_slugs'])} | pool_long4={len(pool_names)} "
        f"(include_s20={include_s20}, breakers={len(breaker_names)} [{l4_breaker_mass_pct:.1f}% L4], "
        f"macro={len(macro_names)} [{l4_macro_mass_pct:.1f}% L4], 0% rushers) | "
        f"caps=(L4={SINGLE_CAP_L4}, MM={SINGLE_CAP_MM}) | "
        f"forks: bridge={fork_meta['bridge_archive_used']} (fallback={fork_meta['bridge_archive_fallback_used']}), "
        f"ready={READY_ARCHIVE_REL}, pure_r1_tail={fork_meta['pure_r1_tail_updates']}u",
        campaign_log,
    )

    return {
        "c_free_gb_start": free_gb,
        "slot_paths": slot_paths,
        "unique_paths": unique_paths,
        "leak_audit": leak_audit,
        "include_s20": include_s20,
        "s20_file_status": s20_file_status,
        "skipped_optional_s20": skipped_optional_s20,
        "pool_long4_dir": str(pool_long4_dir),
        "pool_names": pool_names,
        "breaker_names": sorted(breaker_names),
        "macro_names": sorted(macro_names),
        "pfsp_init_path": str(pfsp_init_path),
        "fork_stages_path": str(fork_stages_path),
        "rt_fork_path": str(rt_fork_path),
        "weights_l4": weights_l4,
        "weights_mm": weights_mm,
        "weights_pooled": weights_pooled,
        "l4_breaker_mass_pct": l4_breaker_mass_pct,
        "l4_macro_mass_pct": l4_macro_mass_pct,
        "fork_meta": fork_meta,
    }


# =============================================================================
# STEP 1 COMMAND BUILDER & TELEMETRY PARSER
# =============================================================================

def build_train_s21_long4_cmd(
    *,
    slot_paths: Sequence[str],
    init_ckpt: Path,
    pool_long4_dir: Path,
    pfsp_init_path: Path,
    fork_stages_path: Path,
    save_dir: Path,
    log_file: Path,
    updates: int = DEFAULT_UPDATES,
    seed: int = DEFAULT_SEED,
    data_dir: str = "data",
) -> List[str]:
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(slot_paths),
        "--init-ckpt", str(init_ckpt),
        "--tower-encoder-mode", "decoupled_v1",
        "--decoupled-ptr-query",
        "--legal-target-cond",
        "--map-summary-dim", "48",
        # Pure RL invariants (NO --forbid-subbrf-farm-p2, NO surgical resets!)
        "--sim2real",
        "--shaping", "0.0",
        "--kl-anchor-coef", "0.0",
        "--wait1-only",
        "--disable-reserve",
        "--no-dual-selfplay",
        "--v4-league-frac", "0",
        "--allow-hash-mismatch",
        # Mode 35 Long-4 Specialist Rollout & PPO Schedule (@ 48k max_ticks!)
        "--mode", "35",
        "--num-envs", "256",
        "--rollout-steps", "256",
        "--ppo-epochs", "2",
        "--minibatches", "8",
        "--updates", str(int(updates)),
        "--save-every", "150",
        "--max-ticks", "48000",
        "--seed", str(int(seed)),
        "--lr", "5.0e-5",
        "--lr-end", "1.0e-5",
        "--critic-lr", "2.0e-4",
        "--critic-warmup-updates", "10",
        "--ent-coef", "0.0022",
        "--ent-coef-end", "0.00035",
        "--sub-ent-mult", "0.08",
        "--actor-adam-eps", "1e-7",
        "--clip-coef", "0.15",
        "--target-kl", "0.02",
        "--gamma", "1.0",
        "--gae-lambda", "0.997",
        # 3-Stage Annealed Bridge + Ready Fork Curriculum (250u pure-R1 tail @ 48k)
        "--fork-stages-json", str(fork_stages_path),
        "--fork-match-map",
        "--fork-burnin", "4",
        # Zero-Rusher Regime-Scoped PFSP (0 Offside + 6 Long-4 + 2 MM Proxy = 8 slots)
        "--league-dir", str(pool_long4_dir),
        "--league-frac", "0.8462",
        "--pfsp-regime-scoped",
        "--pfsp-mode", "nash_adapt",
        "--pfsp-k-sim", "8",
        "--pfsp-offside-slots", "0",
        "--pfsp-long4-slots", "6",
        "--pfsp-switch-every", "1",
        "--pfsp-nash-min-explore", "20",
        "--pfsp-nash-min-floor", "0.015",
        "--pfsp-nash-single-cap", str(SINGLE_CAP_MM),
        "--pfsp-continuous-severity",
        "--pfsp-init-weights-json", str(pfsp_init_path),
        # Deep Search H=240 (8 SP + 16 PFSP [0 off, 12 l4, 4 mm], max_per_map=6)
        "--search-every", "12",
        "--search-roots", "8",
        "--search-pfsp-roots", "16",
        "--search-pfsp-offside-roots", "0",
        "--search-pfsp-long4-roots", "12",
        "--search-max-per-map", "6",
        "--search-k", "8",
        "--search-r", "8",
        "--search-h", "240",
        "--search-c-scale", "0.80",
        "--search-ptr-c-scale", "1.20",
        "--search-ptr-kl-weight", "1.4",
        "--search-distill-actor-lr", "1.5e-4",
        "--search-distill-critic-lr", "2.0e-4",
        "--search-distill-steps", "3",
        "--search-probe-ptr",
        "--force-macro-probe",
        "--save-dir", str(save_dir),
        "--run-name", "s21_long4_specialist",
        "--log-file", str(log_file),
    ]


def build_redteam_long4_48k_cmd(
    *,
    init_ckpt: Path,
    target_dir: Path,
    save_dir: Path,
    log_file: Path,
    fork_stages_json: Path,
    seed: int,
    updates: int = DEFAULT_REDTEAM_UPDATES,
    data_dir: str = "data",
) -> List[str]:
    """Step 5: Fresh 500u mode=0 (512/512, ZERO bots!) Long-4 endurance red-team @ 48k."""
    return [
        PY_EXE, "-m", "rl.train_v5",
        "--data-dir", data_dir,
        "--map-paths", *list(LONG4_MAPS),
        "--save-dir", str(save_dir),
        "--run-name", "s21_redteam_long4_endurance_48k",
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
        "--gae-lambda", "0.997",
        "--kl-anchor-coef", "0.0",
        "--shaping", "0.0",
        "--max-ticks", "48000",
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
        "--fork-stages-json", str(fork_stages_json),
        "--fork-match-map",
        "--fork-burnin", "4",
        "--updates", str(int(updates)),
        "--save-every", "100",
        "--exploiter-early-stop-wr", "0.0",
        "--seed", str(int(seed)),
        "--log-file", str(log_file),
    ]


def parse_s21_training_telemetry(
    train_log: Path,
    *,
    active_sets: Mapping[str, Set[str]],
    metrics_jsonl: Optional[Path] = None,
    pure_r1_start_upd: int = 350,
    total_updates: int = DEFAULT_UPDATES,
) -> Dict[str, Any]:
    if not train_log.is_file():
        return {"rounds": [], "count": 0, "nan_lines": -1, "masked_regime_violations": -1}
    text = train_log.read_text(encoding="utf-8", errors="replace")
    nan_lines = count_nan_lines(train_log)

    rounds: List[Dict[str, Any]] = []
    pfsp_rotations_by_reg: Dict[str, int] = {"OFF": 0, "L4": 0, "MM": 0}
    pfsp_unique_opps_by_reg: Dict[str, Set[str]] = {"OFF": set(), "L4": set(), "MM": set()}
    masked_violations: List[str] = []
    pfsp_header_lines: List[str] = []

    for line in text.splitlines():
        if line.startswith(("[PFSP-OFF] active=", "[PFSP-L4] active=", "[PFSP-MM] active=")):
            pfsp_header_lines.append(line.strip())
        if "[V5-PFSP] Startup K_sim=" in line:
            for ms in _PFSP_STARTUP_SLOT_RE.finditer(line):
                reg = ms.group("reg")
                opp = ms.group("opp")
                pfsp_unique_opps_by_reg[reg].add(opp)
                if opp not in active_sets.get(reg, set()):
                    masked_violations.append(f"Startup:slot{ms.group('slot')}[{reg}]={opp}")
        mr = _PFSP_ROTATE_RE.search(line)
        if mr:
            reg = mr.group("reg")
            opp_new = mr.group("new")
            pfsp_rotations_by_reg[reg] = pfsp_rotations_by_reg.get(reg, 0) + 1
            pfsp_unique_opps_by_reg[reg].add(opp_new)
            if opp_new not in active_sets.get(reg, set()):
                masked_violations.append(f"U{mr.group('upd')}:slot{mr.group('slot')}[{reg}]->{opp_new}")
        m = _SEARCH_TELEM_RE.search(line)
        if m:
            rounds.append({
                "upd": int(m.group("upd")),
                "B": int(m.group("B")),
                "sp_roots": int(m.group("sp")),
                "pfsp_roots": int(m.group("pfsp")),
                "pfsp_off_roots": int(m.group("pfsp_off")) if m.group("pfsp_off") is not None else 0,
                "pfsp_l4_roots": int(m.group("pfsp_l4")) if m.group("pfsp_l4") is not None else 0,
                "pfsp_mm_roots": int(m.group("pfsp_mm")) if m.group("pfsp_mm") is not None else 0,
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
        "pfsp_regime_headers": pfsp_header_lines,
        "pfsp_rotations_by_regime": pfsp_rotations_by_reg,
        "pfsp_unique_opps_rotated_by_regime": {k: sorted(v) for k, v in pfsp_unique_opps_by_reg.items()},
        "pfsp_unique_counts_by_regime": {k: len(v) for k, v in pfsp_unique_opps_by_reg.items()},
        "masked_regime_violations": len(masked_violations),
        "masked_regime_violation_samples": masked_violations[:20],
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
            "mean_pfsp_off_roots": round(sum(r["pfsp_off_roots"] for r in rounds) / n, 2),
            "mean_pfsp_l4_roots": round(sum(r["pfsp_l4_roots"] for r in rounds) / n, 2),
            "mean_pfsp_mm_roots": round(sum(r["pfsp_mm_roots"] for r in rounds) / n, 2),
            "mean_unique_maps": round(sum(r["unique_maps"] for r in rounds) / n, 2),
            "q_spread_mean_avg": round(mean_q, 5),
            "q_spread_max_overall": round(max_q, 5),
            "n_ptr_targets_total": sum(r["n_ptr_targets"] for r in rounds),
            "n_ptr_targets_mean": round(sum(r["n_ptr_targets"] for r in rounds) / n, 2),
            "kl_before_avg": round(mean_kl_b, 5),
            "kl_after_avg": round(mean_kl_a, 5),
            "kl_reduction_pct": round(100.0 * (mean_kl_b - mean_kl_a) / max(mean_kl_b, 1e-9), 2),
            "ptr_kl_before_avg": round(mean_pkl_b, 5),
            "ptr_kl_after_avg": round(mean_pkl_a, 5),
            "ptr_kl_reduction_pct": round(100.0 * (mean_pkl_b - mean_pkl_a) / max(mean_pkl_b, 1e-9), 2),
            "vf_before_avg": round(mean_vf_b, 5),
            "vf_after_avg": round(mean_vf_a, 5),
            "total_search_rollout_s": round(tot_s, 2),
        })

    pure_r1_tail: Dict[str, Any] = {}
    all_summary: Dict[str, Any] = {}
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

        def _summarize_recs(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {}

            def _agg(k: str) -> Dict[str, float]:
                vals = [float(r.get(k, 0.0) or 0.0) for r in sub]
                return {
                    "mean": round(sum(vals) / len(vals), 3),
                    "max": round(max(vals), 3),
                    "last": round(vals[-1], 3),
                }

            return {
                "n_logged_updates": len(sub),
                "upd_range": [
                    int(sub[0].get("update", sub[0].get("upd", 0))),
                    int(sub[-1].get("update", sub[-1].get("upd", 0))),
                ],
                "fork_prob_max": max(float(r.get("fork_prob", 0.0) or 0.0) for r in sub),
                "fp1_30_40": _agg("upg_f_30_40"),
                "brf_42": _agg("upg_f_brf_42"),
                "bank_x3": _agg("upg_f_bank_x3"),
                "bia_x4": _agg("upg_f_bia_x4"),
                "wasted_01_11": _agg("upg_f_wasted_01_11"),
                "farm_places": _agg("farm_places_upd"),
                "set_ace": _agg("set_ace_upd"),
                "wr_pct": _agg("wr_pct"),
                "avg_round": _agg("avg_round"),
            }

        tail_recs = [
            r for r in recs
            if pure_r1_start_upd <= int(r.get("update", r.get("upd", 0))) <= total_updates
        ]
        pure_r1_tail = _summarize_recs(tail_recs)
        all_summary = _summarize_recs(recs)
    out["pure_r1_tail"] = pure_r1_tail
    out["all_updates"] = all_summary
    return out


# =============================================================================
# CHUNKED H2H + ISOLATED GPU WORKERS (BOT CHECK & 48K ENDURANCE + SELLDART_SMFC)
# =============================================================================

def run_h2h_chunked(
    pairs: Sequence[Dict[str, Any]],
    *,
    work_dir: Path,
    tag: str,
    fork_h2h_pairs: Sequence[Dict[str, Any]] = (),
    chunk_size: int = 12,
    data_dir: str = "data",
    log_file: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = {}
    merged_forks: Dict[str, Any] = {}
    pairs_list = list(pairs)
    fork_list = list(fork_h2h_pairs)
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size) if pairs_list else 1
    for c_i in range(n_chunks):
        chunk_p = pairs_list[c_i * chunk_size : (c_i + 1) * chunk_size]
        chunk_f = fork_list if c_i == n_chunks - 1 else []
        if not chunk_p and not chunk_f:
            continue
        job_p = work_dir / f"h2h_{tag}_c{c_i}.json"
        out_p = work_dir / f"h2h_{tag}_c{c_i}_out.json"
        _write_json_atomic(
            job_p,
            {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk_p, "fork_h2h_pairs": chunk_f},
        )
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
            log_path=log_file,
            label=f"h2h:{tag}:c{c_i}",
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        merged.update(data.get("results") or {})
        merged_forks.update(data.get("fork_h2h_results") or {})
    return merged, merged_forks


def run_long_bot_check_worker(job_json_path: Path) -> int:
    """
    Isolated worker for Step 3B: evaluates `TRAIN_R14` Long-4 (`vortex`, `mondrian`,
    `race_track`, `marsh`) & OOD long maps (`bloon_circles`, `battle_river`, `battle_park`)
    against `Grandmaster` (mode=21), `ProFarm` (mode=5), and `DfaReferenceBot` (mode=26)
    at `max_ticks=48000` (50g per map per bot).
    """
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_v5_model,
    )
    from scripts.eval_v5_scoreboard import wilson_ci

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    data_dir = str(spec.get("data_dir", "data"))
    ckpt_path = str(spec["ckpt"])
    map_slugs: List[str] = list(spec["map_slugs"])
    games_per_map = int(spec.get("games_per_map", 50))
    max_ticks = int(spec.get("max_ticks", 48000))
    base_seed = int(spec.get("seed", DEFAULT_SEED + 310))
    out_json = Path(spec["out_json"])
    log_file = Path(spec["log_file"]) if spec.get("log_file") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, _ = load_v5_model(ckpt_path, device, allow_hash_mismatch=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    bot_specs: Tuple[Tuple[str, int], ...] = (
        ("Grandmaster", 21),
        ("ProFarm", 5),
        ("DfaReferenceBot", 26),
    )
    map_paths = resolve_map_paths(map_slugs, maps_dir=str(Path(data_dir) / "maps"))
    per_map: Dict[str, Any] = {}

    with torch.no_grad():
        for m_i, (slug, mp) in enumerate(zip(map_slugs, map_paths)):
            by_bot: Dict[str, Any] = {}
            tot_w, tot_d, tot_l = 0, 0, 0
            all_rnds: List[int] = []
            for b_i, (b_name, b_mode) in enumerate(bot_specs):
                B = games_per_map
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, max_ticks, b_mode, 0.0, False, [mp], 0, True, False,
                    base_seed + m_i * 100 + b_i * 17,
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok_g = model.encode_oracle_static_keys(cf_g)

                obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb_np = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw, dt = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                env.reset_v5_into_bf16(
                    obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                )
                h_l = model.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                w_b, d_b_cnt, l_b = 0, 0, 0
                r_b: List[int] = []

                for _ in range(max_ticks // 6 + 32):
                    if finished.all():
                        break
                    obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    obs_act = apply_sim2real_obs_mask(
                        torch.from_numpy(obs_f).to(device=device, dtype=torch.float32), s2r_mask
                    )
                    tm_g = torch.from_numpy(tm_np).to(device=device)
                    tm_g[:, 1:3] = False
                    tm_g[:, 18:24] = False
                    pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
                    pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)
                    out_a = act_v5_batch(
                        model=model, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                        place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32,
                        map_summaries=ms_g,
                    )
                    h_l = out_a["h"]
                    env.step_v5_into_bf16(
                        out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                        obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                        place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                    )
                    d_mask = done > 0.5
                    if d_mask.any():
                        jd = d_mask & (~finished)
                        for ei in np.flatnonzero(jd):
                            finished[ei] = True
                            r_b.append(int(rnd[ei]))
                            if win[ei] > 0:
                                w_b += 1
                            elif win[ei] < 0:
                                l_b += 1
                            else:
                                d_b_cnt += 1
                        h_l[:, torch.from_numpy(d_mask).to(device=device), :] = 0.0

                wr, lo, hi = wilson_ci(w_b + 0.5 * d_b_cnt, w_b + d_b_cnt + l_b)
                by_bot[b_name] = {
                    "bot_mode": b_mode,
                    "games": w_b + d_b_cnt + l_b,
                    "wdl": f"{w_b}-{d_b_cnt}-{l_b}",
                    "wr_pct": round(100.0 * wr, 2),
                    "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                    "avg_round": round(float(np.mean(r_b)), 2) if r_b else 0.0,
                }
                tot_w += w_b
                tot_d += d_b_cnt
                tot_l += l_b
                all_rnds.extend(r_b)

            c_wr, c_lo, c_hi = wilson_ci(tot_w + 0.5 * tot_d, tot_w + tot_d + tot_l)
            per_map[slug] = {
                "split": "train_r14_long4" if slug in LONG4_PRIMARY_SLUGS else "ood_long3",
                "by_bot": by_bot,
                "combined": {
                    "games": tot_w + tot_d + tot_l,
                    "wdl": f"{tot_w}-{tot_d}-{tot_l}",
                    "wr_pct": round(100.0 * c_wr, 2),
                    "wilson_ci95_pct": [round(100.0 * c_lo, 2), round(100.0 * c_hi, 2)],
                    "avg_round": round(float(np.mean(all_rnds)), 2) if all_rnds else 0.0,
                },
            }
            _log(
                f"[BotCheck48k][{slug}] combined={per_map[slug]['combined']['wr_pct']:.2f}% "
                f"(GM={by_bot['Grandmaster']['wr_pct']:.1f}%, PF={by_bot['ProFarm']['wr_pct']:.1f}%, "
                f"DfaRef={by_bot['DfaReferenceBot']['wr_pct']:.1f}%)",
                log_file,
            )

    def _group_mean(slugs_grp: Sequence[str]) -> float:
        vals = [float(per_map[s]["combined"]["wr_pct"]) for s in slugs_grp if s in per_map]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    def _group_worst(slugs_grp: Sequence[str]) -> Tuple[str, float]:
        sub = [(s, float(per_map[s]["combined"]["wr_pct"])) for s in slugs_grp if s in per_map]
        if not sub:
            return "", 0.0
        w_s, w_v = min(sub, key=lambda kv: kv[1])
        return w_s, w_v

    l4_wm, l4_wv = _group_worst(LONG4_PRIMARY_SLUGS)
    ood_wm, ood_wv = _group_worst(OOD_LONG_EVAL_SLUGS)
    payload = {
        "schema": "s21_long_bot_check_v1",
        "timestamp_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ckpt": ckpt_path,
        "max_ticks": max_ticks,
        "games_per_map_per_bot": games_per_map,
        "train_r14_long4_mean_wr": _group_mean(LONG4_PRIMARY_SLUGS),
        "train_r14_long4_worst_map": l4_wm,
        "train_r14_long4_worst_wr": l4_wv,
        "ood_long3_mean_wr": _group_mean(OOD_LONG_EVAL_SLUGS),
        "ood_long3_worst_map": ood_wm,
        "ood_long3_worst_wr": ood_wv,
        "per_map": per_map,
    }
    _write_json_atomic(out_json, payload)
    return 0


def run_s21_endurance_worker(job_json_path: Path) -> int:
    """
    Isolated GPU subprocess for Step 4 mechanistic probes @ `max_ticks=48000`:
      1. `192g` (64g/map x `bloon_circles`, `vortex`, `mondrian`) Pure-R1 R35-R48 Mirror
         (`max_ticks=48000`) with full BRF/Bank/BIA/GZ/SMFC telemetry PLUS `SellDart` /
         `SellDart_SMFC` churn metrics (`sell_dart_per_game`, `sell_dart_while_smfc_per_game`,
         `sell_smfc_direct_per_game`) and R30-R48 state harvesting.
      2. `160g` Long-4 Cash-Ready Forks (`40g/map x 4 maps`, `max_ticks=48000`) vs
         `DfaReferenceBot` (mode=26) & `GrandmasterDfaBot` (mode=21).
      3. Mondrian 500-snap BRF (`3-0->4-0`, `4-x->4-2`) & GZ (`0-3->0-4`) policy probs,
         raw `tower_ptr_logits(verb=P2)` (`{ace_03, dart, farm_sub, farm_brf}` + margin),
         & critic `dV_net` on BOTH Mondrian 500 snaps AND harvested R30-R48 mirror states.
    """
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        NUM_TOWER_SLOTS,
        OWN_TOWERS_END,
        OWN_TOWERS_START,
        TOWER_FEAT_DIM,
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_v5_model,
    )
    from scripts.build_fork_archive import load_fork_archive
    from scripts.eval_v5_scoreboard import wilson_ci
    from scripts.probe_stage10_critic_dv import (
        _bootstrap_mean_ci,
        _get_cash_from_obs,
        _recompute_own_farm_econ_tail,
        _set_cash_in_obs,
    )

    spec = json.loads(job_json_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    data_dir = str(spec.get("data_dir", "data"))
    v5_ckpt = str(spec["v5_ckpt"])
    label_tag = str(spec.get("label", Path(v5_ckpt).stem))
    long4_arch = str(spec["long4_archive"])
    max_ticks = int(spec.get("max_ticks", 48000))
    run_forks_vs_bots = bool(spec.get("run_forks_vs_bots", True))
    seed_base = int(spec.get("seed", DEFAULT_SEED + 410))
    out_json = Path(spec["out_json"])
    log_file = Path(spec["log_file"]) if spec.get("log_file") else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, _ = load_v5_model(v5_ckpt, device, allow_hash_mismatch=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    # 1. 192g Pure-R1 R35-R48 Mirror (64g/map x 3 maps, max_ticks=48000) + SellDart_SMFC churn
    t_m0 = time.perf_counter()
    mirror_per_map: Dict[str, Any] = {}
    pooled_m: Dict[str, List[Any]] = {
        "rounds": [], "last_farm_r": [], "peak_30_plus": [], "peak_40_brf": [], "peak_42_brf": [],
        "peak_bank": [], "peak_bia": [], "gz_built": [], "peak_gz": [], "gz_abilities": [],
        "smfc_per_game": [], "peak_smfc": [], "smfc_abilities": [], "has_ace": [], "peak_cash": [],
    }
    pooled_churn: Dict[str, List[int]] = {
        "sell_dart": [],
        "sell_dart_while_smfc": [],
        "sell_smfc_direct": [],
    }
    harvested_mirror: List[Dict[str, Any]] = []
    cap_per_map = 70

    with torch.no_grad():
        for m_idx, mp in enumerate(MIRROR_MAPS):
            slug = Path(mp).stem
            B = 64
            env = btdb_env.VecOffsideEnv(
                data_dir, B, 6, max_ticks, 0, 0.0, False, [mp], 0, True, False, seed_base + m_idx * 101
            )
            env.set_disable_reserve(True)
            env.set_wait1_only(True)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
            cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
            ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
            ok_g = model.encode_oracle_static_keys(cf_g)

            obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb0 = np.empty((B, 3, 2), dtype=np.uint64)
            obs1 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
            tm1 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
            pm1 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pb1 = np.empty((B, 3, 2), dtype=np.uint64)
            mids = np.zeros((B,), dtype=np.int64)
            rew = np.empty((B,), dtype=np.float32)
            done = np.empty((B,), dtype=np.float32)
            rnd = np.empty((B,), dtype=np.int32)
            win = np.empty((B,), dtype=np.int32)
            aw0, dt0 = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
            aw1, dt1 = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
            z_a2 = np.zeros((B,), dtype=np.int64)

            env.reset_v5_into_bf16(
                obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1, map_ids=mids,
            )
            h0 = model.init_hidden(B, device, dtype=torch.float32)
            hc0 = model.init_critic_hidden(B, device, dtype=torch.float32)
            h1 = model.init_hidden(B, device, dtype=torch.float32)
            hc1 = model.init_critic_hidden(B, device, dtype=torch.float32)

            finished = np.zeros((B,), dtype=np.bool_)
            cur_rnd = np.ones((B,), dtype=np.int32)

            lfr = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p30 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p40 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            p42 = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pbnk = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pbia = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            pgz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            prev_gz = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gzb = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            gza = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            psmfc = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            smfca = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            hace = [np.zeros(B, dtype=np.bool_), np.zeros(B, dtype=np.bool_)]
            pcash = [np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64)]

            # SellDart / SellDart_SMFC churn counters
            sd_all = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            sd_smfc_owned = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]
            sd_smfc_direct = [np.zeros(B, dtype=np.int32), np.zeros(B, dtype=np.int32)]

            end_rounds_m: List[int] = []
            p0_w, dr_m, p1_w = 0, 0, 0
            map_h_cnt = 0
            last_cap = [np.full(B, -999, dtype=np.int32), np.full(B, -999, dtype=np.int32)]

            for st_i in range(max_ticks // 6 + 32):
                if finished.all():
                    break
                o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                o1_f = (obs1.astype(np.uint32) << np.uint32(16)).view(np.float32)
                st0 = _extract_player_board_stats(o0_f)
                st1 = _extract_player_board_stats(o1_f)
                active = ~finished

                for seat, st in ((0, st0), (1, st1)):
                    has_f = active & (st["n_farm"] > 0)
                    lfr[seat] = np.where(has_f, np.maximum(lfr[seat], cur_rnd), lfr[seat])
                    p30[seat] = np.where(active, np.maximum(p30[seat], st["n_30_plus"]), p30[seat])
                    p40[seat] = np.where(active, np.maximum(p40[seat], st["n_40_brf"]), p40[seat])
                    p42[seat] = np.where(active, np.maximum(p42[seat], st["n_42_brf"]), p42[seat])
                    pbnk[seat] = np.where(active, np.maximum(pbnk[seat], st["n_bank"]), pbnk[seat])
                    pbia[seat] = np.where(active, np.maximum(pbia[seat], st["n_bia"]), pbia[seat])
                    pgz[seat] = np.where(active, np.maximum(pgz[seat], st["n_gz"]), pgz[seat])
                    gzb[seat] = np.where(active, gzb[seat] + np.maximum(0, st["n_gz"] - prev_gz[seat]), gzb[seat])
                    prev_gz[seat] = np.where(active, st["n_gz"], prev_gz[seat])
                    psmfc[seat] = np.where(active, np.maximum(psmfc[seat], st["n_smfc"]), psmfc[seat])
                    hace[seat] = np.where(active, hace[seat] | st["has_ace"], hace[seat])
                    pcash[seat] = np.where(active, np.maximum(pcash[seat], st["cash"]), pcash[seat])

                if map_h_cnt < cap_per_map and len(harvested_mirror) < 200:
                    for seat, o_f, tm_s, pm_s, st, h_s, hc_s in (
                        (0, o0_f, tm0, pm0, st0, h0, hc0),
                        (1, o1_f, tm1, pm1, st1, h1, hc1),
                    ):
                        if map_h_cnt >= cap_per_map or len(harvested_mirror) >= 200:
                            break
                        elig = (
                            active & (cur_rnd >= 30) & (cur_rnd <= 48)
                            & ((st["cash"] >= 14000.0) | st["has_zomg"])
                            & ((st_i - last_cap[seat]) >= 25)
                        )
                        if elig.any():
                            for ei in np.flatnonzero(elig):
                                if map_h_cnt >= cap_per_map or len(harvested_mirror) >= 200:
                                    break
                                tm_c = tm_s[ei].copy()
                                tm_c[1:3] = False
                                tm_c[18:24] = False
                                harvested_mirror.append({
                                    "map_slug": slug,
                                    "seat": seat,
                                    "round": int(cur_rnd[ei]),
                                    "cash": float(st["cash"][ei]),
                                    "has_zomg": bool(st["has_zomg"][ei]),
                                    "obs": o_f[ei].copy(),
                                    "tm": tm_c,
                                    "pm": pm_s[ei].copy(),
                                    "h_act": h_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "hc": hc_s[:, ei : ei + 1, :].detach().cpu().clone(),
                                    "map_summary": ms_g[0:1].detach().cpu().clone(),
                                })
                                last_cap[seat][ei] = st_i
                                map_h_cnt += 1

                o0_g = torch.from_numpy(o0_f).to(device=device, dtype=torch.float32)
                o1_g = torch.from_numpy(o1_f).to(device=device, dtype=torch.float32)
                o0_act = apply_sim2real_obs_mask(o0_g, s2r_mask)
                o1_act = apply_sim2real_obs_mask(o1_g, s2r_mask)
                tm0_g = torch.from_numpy(tm0).to(device=device)
                tm1_g = torch.from_numpy(tm1).to(device=device)
                tm0_g[:, 1:3] = False
                tm0_g[:, 18:24] = False
                tm1_g[:, 1:3] = False
                tm1_g[:, 18:24] = False
                pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                pm1_g = torch.from_numpy(pm1.view(np.int32)).to(device=device)
                pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                pb1_g = torch.from_numpy(pb1.view(np.int64)).to(device=device)
                mi_g = torch.from_numpy(mids).to(device=device)
                ms_step = ms_g.index_select(0, mi_g) if model.map_summary_dim > 0 else None

                out0 = act_v5_batch(
                    model=model, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=o0_act, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                    place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                out1 = act_v5_batch(
                    model=model, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=o1_act, obs_priv_gpu=None, tmask_gpu=tm1_g, pmask_gpu=pm1_g,
                    place_bits_gpu=pb1_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                    h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                    oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                    z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                )
                h0, h1 = out0["h"], out1["h"]
                _, hc0 = model.forward_critic_step(o0_g, hc0, z=None, map_summary=ms_step)
                _, hc1 = model.forward_critic_step(o1_g, hc1, z=None, map_summary=ms_step)

                for seat, out_s, st in ((0, out0, st0), (1, out1, st1)):
                    ab_mask = active & (out_s["at_np"] == ACT_ABILITY)
                    if ab_mask.any():
                        for ei in np.flatnonzero(ab_mask):
                            sl = int(out_s["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS:
                                if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    gza[seat][ei] += 1
                                elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                    smfca[seat][ei] += 1

                    sd_mask = active & (out_s["at_np"] == ACT_SELL_DART)
                    if sd_mask.any():
                        for ei in np.flatnonzero(sd_mask):
                            sd_all[seat][ei] += 1
                            if st["n_smfc"][ei] > 0:
                                sd_smfc_owned[seat][ei] += 1
                            sl = int(out_s["arg1_np"][ei])
                            if 0 <= sl < NUM_TOWER_SLOTS and st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                sd_smfc_direct[seat][ei] += 1

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], z_a2,
                    out1["at_np"], out1["arg1_np"], z_a2,
                    obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                    place_mode="oracle_ptr", cand_bits_p0=pb0,
                    obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=pb1,
                    awake_p1=aw1, dt_p1=dt1, map_ids=mids,
                )
                cur_rnd = rnd.copy()
                d_b = done > 0.5
                if d_b.any():
                    jd = d_b & (~finished)
                    for ei in np.flatnonzero(jd):
                        finished[ei] = True
                        end_rounds_m.append(int(rnd[ei]))
                        if win[ei] > 0:
                            p0_w += 1
                        elif win[ei] < 0:
                            p1_w += 1
                        else:
                            dr_m += 1
                    d_g = torch.from_numpy(d_b).to(device=device)
                    h0[:, d_g, :] = 0.0
                    hc0[:, d_g, :] = 0.0
                    h1[:, d_g, :] = 0.0
                    hc1[:, d_g, :] = 0.0
                    cur_rnd[d_b] = 1

            m_lfr = np.concatenate([lfr[0], lfr[1]]).tolist()
            m_p30 = np.concatenate([p30[0], p30[1]]).tolist()
            m_p40 = np.concatenate([p40[0], p40[1]]).tolist()
            m_p42 = np.concatenate([p42[0], p42[1]]).tolist()
            m_pbnk = np.concatenate([pbnk[0], pbnk[1]]).tolist()
            m_pbia = np.concatenate([pbia[0], pbia[1]]).tolist()
            m_gzb = np.concatenate([gzb[0], gzb[1]]).tolist()
            m_pgz = np.concatenate([pgz[0], pgz[1]]).tolist()
            m_gza = np.concatenate([gza[0], gza[1]]).tolist()
            m_psmfc = np.concatenate([psmfc[0], psmfc[1]]).tolist()
            m_smfca = np.concatenate([smfca[0], smfca[1]]).tolist()
            m_smfc = np.maximum(np.concatenate([psmfc[0], psmfc[1]]), np.concatenate([smfca[0], smfca[1]])).tolist()
            m_ace = np.concatenate([hace[0], hace[1]]).tolist()
            m_cash = np.concatenate([pcash[0], pcash[1]]).tolist()
            m_sd_all = np.concatenate([sd_all[0], sd_all[1]]).tolist()
            m_sd_owned = np.concatenate([sd_smfc_owned[0], sd_smfc_owned[1]]).tolist()
            m_sd_direct = np.concatenate([sd_smfc_direct[0], sd_smfc_direct[1]]).tolist()

            m_sum = _summarize_endurance_arrays(
                rounds=end_rounds_m, last_farm_r=m_lfr, peak_30_plus=m_p30, peak_40_brf=m_p40,
                peak_42_brf=m_p42, peak_bank=m_pbnk, peak_bia=m_pbia,
                gz_built=m_gzb, peak_gz=m_pgz, gz_abilities=m_gza,
                smfc_per_game=m_smfc, peak_smfc=m_psmfc, smfc_abilities=m_smfca,
                has_ace=m_ace, peak_cash=m_cash,
            )
            r_arr = np.asarray(end_rounds_m, dtype=np.float64)
            m_sum["pct_r45_plus"] = round(100.0 * float((r_arr >= 45).mean()), 2) if r_arr.size else 0.0
            m_sum["sell_dart_per_game"] = round(float(np.mean(m_sd_all)), 3)
            m_sum["sell_dart_while_smfc_per_game"] = round(float(np.mean(m_sd_owned)), 3)
            m_sum["sell_smfc_direct_per_game"] = round(float(np.mean(m_sd_direct)), 3)
            m_sum["mirror_p0_wdl"] = f"{p0_w}-{dr_m}-{p1_w}"
            m_sum["harvested_r30_48_states"] = int(map_h_cnt)
            mirror_per_map[slug] = m_sum

            for k_arr, vals in (
                ("rounds", end_rounds_m), ("last_farm_r", m_lfr), ("peak_30_plus", m_p30),
                ("peak_40_brf", m_p40), ("peak_42_brf", m_p42), ("peak_bank", m_pbnk),
                ("peak_bia", m_pbia), ("gz_built", m_gzb), ("peak_gz", m_pgz),
                ("gz_abilities", m_gza), ("smfc_per_game", m_smfc), ("peak_smfc", m_psmfc),
                ("smfc_abilities", m_smfca), ("has_ace", m_ace), ("peak_cash", m_cash),
            ):
                pooled_m[k_arr].extend(vals)
            pooled_churn["sell_dart"].extend(m_sd_all)
            pooled_churn["sell_dart_while_smfc"].extend(m_sd_owned)
            pooled_churn["sell_smfc_direct"].extend(m_sd_direct)
            _log(
                f"[Mirror192@48k][{label_tag}][{slug}] avgR={m_sum['avg_round']} maxR={m_sum['max_round']} "
                f"R35/40/45={m_sum['pct_r35_plus']:.1f}/{m_sum['pct_r40_plus']:.1f}/{m_sum['pct_r45_plus']:.1f}% | "
                f"40={m_sum['peak_40_brf']:.2f} 42={m_sum['peak_42_brf']:.2f} bnk={m_sum['peak_bank']:.2f} "
                f"bia={m_sum['peak_bia']:.2f} GZ={m_sum['gz_built_per_game']:.3f} Ace={m_sum['ace_pct']:.1f}% | "
                f"SellDart={m_sum['sell_dart_per_game']:.2f} (while_SMFC={m_sum['sell_dart_while_smfc_per_game']:.2f}, "
                f"direct_SMFC={m_sum['sell_smfc_direct_per_game']:.2f})",
                log_file,
            )

    mirror_pooled = _summarize_endurance_arrays(**pooled_m)
    r_pool_arr = np.asarray(pooled_m["rounds"], dtype=np.float64)
    mirror_pooled["pct_r45_plus"] = round(100.0 * float((r_pool_arr >= 45).mean()), 2) if r_pool_arr.size else 0.0
    mirror_pooled["sell_dart_per_game"] = round(float(np.mean(pooled_churn["sell_dart"])), 3)
    mirror_pooled["sell_dart_while_smfc_per_game"] = round(float(np.mean(pooled_churn["sell_dart_while_smfc"])), 3)
    mirror_pooled["sell_smfc_direct_per_game"] = round(float(np.mean(pooled_churn["sell_smfc_direct"])), 3)
    mirror_pooled["harvested_r30_48_states_total"] = len(harvested_mirror)
    mirror_res = {
        "max_ticks": max_ticks,
        "games_per_map": 64,
        "total_games": 192,
        "elapsed_s": round(time.perf_counter() - t_m0, 2),
        "per_map": mirror_per_map,
        "pooled": mirror_pooled,
    }

    # 2. Optional 160g Long-4 Cash-Ready Forks @ 48k vs DfaRef (26) + Grandmaster (21)
    snaps_all, _ = load_fork_archive(long4_arch)
    forks_160_res: Dict[str, Any] = {}
    if run_forks_vs_bots:
        t_f0 = time.perf_counter()
        rng_f = np.random.default_rng(seed_base + 501)
        snaps_40_by_map: Dict[str, Tuple[str, List[Any]]] = {}
        for slug, mp in zip(LONG4_SLUGS, LONG4_MAPS):
            pool_s = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == slug]
            pick = rng_f.choice(len(pool_s), size=min(40, len(pool_s)), replace=False)
            snaps_40_by_map[slug] = (mp, [pool_s[int(i)] for i in pick])

        with torch.no_grad():
            for b_idx, (bot_name, bot_mode) in enumerate((("DfaReferenceBot", 26), ("GrandmasterDfaBot", 21))):
                wins, draws, losses = 0, 0, 0
                per_map_f: Dict[str, Any] = {}
                all_r, all_lfr, all_p30, all_p40, all_p42, all_n42 = [], [], [], [], [], []
                all_pbnk, all_pbia, all_gzb, all_pgz, all_ngz, all_gza = [], [], [], [], [], []
                all_smfc, all_psmfc, all_smfca, all_ace, all_cash = [], [], [], [], []

                for m_i, (slug, (mp, sn_list)) in enumerate(snaps_40_by_map.items()):
                    B = len(sn_list)
                    env = btdb_env.VecOffsideEnv(
                        data_dir, B, 6, max_ticks, bot_mode, 0.0, False, [mp], 0, True, False,
                        seed_base + 520 + b_idx * 50 + m_i * 11,
                    )
                    env.set_disable_reserve(True)
                    env.set_wait1_only(True)
                    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                    cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                    cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                    ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                    ok_g = model.encode_oracle_static_keys(cf_g)

                    obs_u16 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                    tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                    pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                    pb_np = np.empty((B, 3, 2), dtype=np.uint64)
                    mids = np.zeros((B,), dtype=np.int64)
                    rew = np.empty((B,), dtype=np.float32)
                    done = np.empty((B,), dtype=np.float32)
                    rnd = np.empty((B,), dtype=np.int32)
                    win = np.empty((B,), dtype=np.int32)
                    aw, dt = np.ones((B,), np.uint8), np.ones((B,), np.uint8)
                    z_a2 = np.zeros((B,), dtype=np.int64)

                    for i, sn in enumerate(sn_list):
                        env.restore_env(i, sn)
                    env.extract_obs_v5_into_bf16(
                        obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids
                    )
                    obs0_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    st_init = _extract_player_board_stats(obs0_f)
                    cur_rnd = np.rint(obs0_f[:, 0] * 40.0).astype(np.int32)

                    lfr_m = np.where(st_init["n_farm"] > 0, cur_rnd, 0).astype(np.int32)
                    p30_m = st_init["n_30_plus"].copy()
                    p40_m = st_init["n_40_brf"].copy()
                    p42_m = st_init["n_42_brf"].copy()
                    init_42 = st_init["n_42_brf"].copy()
                    pbnk_m = st_init["n_bank"].copy()
                    pbia_m = st_init["n_bia"].copy()
                    pgz_m = st_init["n_gz"].copy()
                    init_gz = st_init["n_gz"].copy()
                    prev_gz_m = st_init["n_gz"].copy()
                    gzb_m = np.zeros(B, dtype=np.int32)
                    gza_m = np.zeros(B, dtype=np.int32)
                    psmfc_m = st_init["n_smfc"].copy()
                    smfca_m = np.zeros(B, dtype=np.int32)
                    hace_m = st_init["has_ace"].copy()
                    pcash_m = st_init["cash"].copy()

                    h_l = model.init_hidden(B, device, dtype=torch.float32)
                    finished = np.zeros((B,), dtype=np.bool_)
                    w_m, d_m, l_m = 0, 0, 0
                    r_m: List[int] = []

                    for _ in range(max_ticks // 6 + 32):
                        if finished.all():
                            break
                        obs_f = (obs_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                        st = _extract_player_board_stats(obs_f)
                        active = ~finished
                        lfr_m = np.where(active & (st["n_farm"] > 0), np.maximum(lfr_m, cur_rnd), lfr_m)
                        p30_m = np.where(active, np.maximum(p30_m, st["n_30_plus"]), p30_m)
                        p40_m = np.where(active, np.maximum(p40_m, st["n_40_brf"]), p40_m)
                        p42_m = np.where(active, np.maximum(p42_m, st["n_42_brf"]), p42_m)
                        pbnk_m = np.where(active, np.maximum(pbnk_m, st["n_bank"]), pbnk_m)
                        pbia_m = np.where(active, np.maximum(pbia_m, st["n_bia"]), pbia_m)
                        pgz_m = np.where(active, np.maximum(pgz_m, st["n_gz"]), pgz_m)
                        gzb_m = np.where(active, gzb_m + np.maximum(0, st["n_gz"] - prev_gz_m), gzb_m)
                        prev_gz_m = np.where(active, st["n_gz"], prev_gz_m)
                        psmfc_m = np.where(active, np.maximum(psmfc_m, st["n_smfc"]), psmfc_m)
                        hace_m = np.where(active, hace_m | st["has_ace"], hace_m)
                        pcash_m = np.where(active, np.maximum(pcash_m, st["cash"]), pcash_m)

                        obs_act = apply_sim2real_obs_mask(
                            torch.from_numpy(obs_f).to(device=device, dtype=torch.float32), s2r_mask
                        )
                        tm_g = torch.from_numpy(tm_np).to(device=device)
                        tm_g[:, 1:3] = False
                        tm_g[:, 18:24] = False
                        pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device=device)
                        pb_g = torch.from_numpy(pb_np.view(np.int64)).to(device=device)
                        mi_g = torch.from_numpy(mids).to(device=device)
                        out_a = act_v5_batch(
                            model=model, env=env, player_idx=0, env_indices_np=None,
                            obs_actor_gpu=obs_act, obs_priv_gpu=None, tmask_gpu=tm_g, pmask_gpu=pm_g,
                            place_bits_gpu=pb_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                            h=h_l, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                            oracle_static_keys=ok_g, oracle_cand_xy=cxy_g, static_map_grid=None,
                            z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32,
                            map_summaries=ms_g,
                        )
                        h_l = out_a["h"]

                        ab_mask = active & (out_a["at_np"] == ACT_ABILITY)
                        if ab_mask.any():
                            for ei in np.flatnonzero(ab_mask):
                                sl = int(out_a["arg1_np"][ei])
                                if 0 <= sl < NUM_TOWER_SLOTS:
                                    if st["is_ace"][ei, sl] and st["p2"][ei, sl] >= 4:
                                        gza_m[ei] += 1
                                    elif st["is_dart"][ei, sl] and st["p2"][ei, sl] >= 4:
                                        smfca_m[ei] += 1

                        env.step_v5_into_bf16(
                            out_a["at_np"], out_a["arg1_np"], z_a2, None, None, None,
                            obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                            place_mode="oracle_ptr", cand_bits_p0=pb_np, map_ids=mids,
                        )
                        cur_rnd = rnd.copy()
                        d_b = done > 0.5
                        if d_b.any():
                            jd = d_b & (~finished)
                            for ei in np.flatnonzero(jd):
                                finished[ei] = True
                                r_m.append(int(rnd[ei]))
                                if win[ei] > 0:
                                    w_m += 1
                                elif win[ei] < 0:
                                    l_m += 1
                                else:
                                    d_m += 1
                            h_l[:, torch.from_numpy(d_b).to(device=device), :] = 0.0

                    n42_m = np.maximum(0, p42_m - init_42)
                    ngz_m = np.maximum(0, pgz_m - init_gz)
                    smfc_m = np.maximum(psmfc_m, smfca_m)
                    wr_m, lo_m, hi_m = wilson_ci(w_m + 0.5 * d_m, w_m + d_m + l_m)
                    msum = _summarize_endurance_arrays(
                        rounds=r_m, last_farm_r=lfr_m.tolist(), peak_30_plus=p30_m.tolist(),
                        peak_40_brf=p40_m.tolist(), peak_42_brf=p42_m.tolist(), peak_bank=pbnk_m.tolist(),
                        peak_bia=pbia_m.tolist(), gz_built=gzb_m.tolist(), peak_gz=pgz_m.tolist(),
                        gz_abilities=gza_m.tolist(), smfc_per_game=smfc_m.tolist(), peak_smfc=psmfc_m.tolist(),
                        smfc_abilities=smfca_m.tolist(), has_ace=hace_m.tolist(), peak_cash=pcash_m.tolist(),
                        net_new_42_brf=n42_m.tolist(), net_new_gz=ngz_m.tolist(),
                    )
                    msum.update({
                        "wdl": f"{w_m}-{d_m}-{l_m}",
                        "wr_pct": round(100.0 * wr_m, 2),
                        "wilson_ci95_pct": [round(100.0 * lo_m, 2), round(100.0 * hi_m, 2)],
                    })
                    per_map_f[slug] = msum
                    wins += w_m
                    draws += d_m
                    losses += l_m
                    all_r.extend(r_m)
                    all_lfr.extend(lfr_m.tolist())
                    all_p30.extend(p30_m.tolist())
                    all_p40.extend(p40_m.tolist())
                    all_p42.extend(p42_m.tolist())
                    all_n42.extend(n42_m.tolist())
                    all_pbnk.extend(pbnk_m.tolist())
                    all_pbia.extend(pbia_m.tolist())
                    all_gzb.extend(gzb_m.tolist())
                    all_pgz.extend(pgz_m.tolist())
                    all_ngz.extend(ngz_m.tolist())
                    all_gza.extend(gza_m.tolist())
                    all_smfc.extend(smfc_m.tolist())
                    all_psmfc.extend(psmfc_m.tolist())
                    all_smfca.extend(smfca_m.tolist())
                    all_ace.extend(hace_m.tolist())
                    all_cash.extend(pcash_m.tolist())

                tot = wins + draws + losses
                wr, lo, hi = wilson_ci(wins + 0.5 * draws, tot)
                bsum = _summarize_endurance_arrays(
                    rounds=all_r, last_farm_r=all_lfr, peak_30_plus=all_p30, peak_40_brf=all_p40,
                    peak_42_brf=all_p42, peak_bank=all_pbnk, peak_bia=all_pbia,
                    gz_built=all_gzb, peak_gz=all_pgz, gz_abilities=all_gza,
                    smfc_per_game=all_smfc, peak_smfc=all_psmfc, smfc_abilities=all_smfca,
                    has_ace=all_ace, peak_cash=all_cash, net_new_42_brf=all_n42, net_new_gz=all_ngz,
                )
                bsum.update({
                    "bot_mode": bot_mode,
                    "wdl": f"{wins}-{draws}-{losses}",
                    "wr_pct": round(100.0 * wr, 2),
                    "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                    "per_map": per_map_f,
                })
                forks_160_res[bot_name] = bsum
        forks_160_res["_meta"] = {
            "max_ticks": max_ticks,
            "games_per_bot": 160,
            "elapsed_s": round(time.perf_counter() - t_f0, 2),
        }

    # 3. Mondrian 500-snap + harvested mirror states: BRF/GZ/Ace policy probs, ptr logits, critic dV_net
    t_c0 = time.perf_counter()

    def _stats_1d(vals: np.ndarray) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return {"n_slots": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
        return {
            "n_slots": int(arr.size),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    @torch.no_grad()
    def _analyze_batch(
        label: str,
        obs_np: np.ndarray,
        tm_np_in: np.ndarray,
        pm_np_in: np.ndarray,
        ms_t: torch.Tensor,
        h_in: Optional[torch.Tensor],
        hc_in: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        N = int(obs_np.shape[0])
        if N == 0:
            return {"label": label, "n_states": 0}
        tm_use = tm_np_in.copy()
        tm_use[:, 1:3] = False
        tm_use[:, 18:24] = False

        obs_g = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        obs_act = apply_sim2real_obs_mask(obs_g, s2r_mask)
        tm_g = torch.from_numpy(tm_use).to(device=device)
        pm_g = torch.from_numpy(pm_np_in.view(np.int32)).to(device=device)
        pm_p12_bool = (pm_g[:, :2].unsqueeze(-1) & bm24.view(1, 1, 24)) != 0
        ms_u = ms_t.to(device=device, dtype=torch.float32) if model.map_summary_dim > 0 else None
        h0 = h_in.to(device=device, dtype=torch.float32) if h_in is not None else model.init_hidden(N, device, dtype=torch.float32)
        hc0 = hc_in.to(device=device, dtype=torch.float32) if hc_in is not None else model.init_critic_hidden(N, device, dtype=torch.float32)

        if bool(getattr(model, "legal_target_cond", False)):
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u, ptr_mask=pm_p12_bool)
        else:
            tl, ho, _ = model.forward_actor_step(obs_act, h0, z=None, map_summary=ms_u)
        tl_m = tl.masked_fill(~tm_g, -1e9)
        p_type = torch.softmax(tl_m, dim=-1).cpu().numpy()

        rv_base, _ = model.forward_critic_step(obs_g, hc0, z=None, map_summary=ms_u)
        v_base = model.value_from_raw(rv_base).cpu().numpy()

        v_p1 = torch.zeros((N,), device=device, dtype=torch.long)
        v_p2 = torch.ones((N,), device=device, dtype=torch.long)
        pl_p1 = model.tower_ptr_logits(ho, obs_act, v_p1).cpu().numpy()
        pl_p2 = model.tower_ptr_logits(ho, obs_act, v_p2).cpu().numpy()

        tw = obs_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(N, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        pres = tw[:, :, 0] > 0.5
        is_dart = pres & (tw[:, :, 1] > 0.5)
        is_farm = pres & (tw[:, :, 2] > 0.5)
        is_ace = pres & (tw[:, :, 3] > 0.5)
        p1 = np.rint(tw[:, :, 6] * 4.0).astype(np.int32)
        p2 = np.rint(tw[:, :, 7] * 4.0).astype(np.int32)

        bits24 = (np.uint32(1) << np.arange(24, dtype=np.uint32))[None, :]
        pm_p1_b = (pm_np_in[:, 0:1] & bits24) != 0
        pm_p2_b = (pm_np_in[:, 1:2] & bits24) != 0

        brf30_slot = is_farm & (p1 == 3) & pm_p1_b & tm_use[:, 6:7]
        brf4x_slot = is_farm & (p1 == 4) & (p2 < 2) & pm_p2_b & tm_use[:, 7:8]
        gz03_slot = is_ace & (p2 == 3) & pm_p2_b & tm_use[:, 7:8]

        idx_brf30 = np.flatnonzero(brf30_slot.any(axis=1))
        idx_brf4x = np.flatnonzero(brf4x_slot.any(axis=1))
        idx_gz03 = np.flatnonzero(gz03_slot.any(axis=1))

        def _probe_prob(idxs: np.ndarray, act_idx: int, pl_mat: np.ndarray, tgt_mask: np.ndarray, legal_mask: np.ndarray) -> Dict[str, Any]:
            if idxs.size == 0:
                return {"n_legal": 0, "p_type_pct": None, "p_ptr_given_type_pct": None, "joint_p_pct": None, "p_wait1_pct": None}
            lm = legal_mask[idxs]
            pl_sub = np.where(lm, pl_mat[idxs], -1e9)
            pl_shift = pl_sub - pl_sub.max(axis=1, keepdims=True)
            ex = np.exp(pl_shift) * lm.astype(np.float64)
            p_ptr = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            p_tgt = (p_ptr * tgt_mask[idxs].astype(np.float64)).sum(axis=1)
            pt = p_type[idxs, act_idx]
            pw = p_type[idxs, 0]
            return {
                "n_legal": int(idxs.size),
                "p_type_pct": round(100.0 * float(pt.mean()), 4),
                "p_ptr_given_type_pct": round(100.0 * float(p_tgt.mean()), 4),
                "joint_p_pct": round(100.0 * float((pt * p_tgt).mean()), 4),
                "p_wait1_pct": round(100.0 * float(pw.mean()), 4),
            }

        cls_present = {
            "ace_03": is_ace & (p2 == 3),
            "dart": is_dart,
            "farm_sub": is_farm & (p1 < 4),
            "farm_brf": is_farm & (p1 >= 4),
        }
        cls_legal = {k: (m & pm_p2_b) for k, m in cls_present.items()}

        gz_h2h: Dict[str, Any] = {"n_states": int(idx_gz03.size)}
        if idx_gz03.size > 0:
            gz_h2h["legal_p2_logits"] = {
                k: _stats_1d(pl_p2[idx_gz03][cls_legal[k][idx_gz03]])
                for k in ("ace_03", "dart", "farm_sub", "farm_brf")
            }
            margins: List[float] = []
            argmax_ace = 0
            for si in idx_gz03:
                ace_slots = np.flatnonzero(gz03_slot[si])
                other_slots = np.flatnonzero(pm_p2_b[si] & (~gz03_slot[si]))
                best_ace = float(pl_p2[si, ace_slots].max())
                if other_slots.size == 0:
                    argmax_ace += 1
                    continue
                bo_val = float(pl_p2[si, other_slots].max())
                margins.append(best_ace - bo_val)
                if best_ace > bo_val:
                    argmax_ace += 1
            gz_h2h["ace_minus_best_other_legal"] = _stats_1d(np.asarray(margins, dtype=np.float64))
            gz_h2h["pct_ace03_is_argmax"] = round(100.0 * argmax_ace / float(idx_gz03.size), 2)

        critic_dv: Dict[str, Any] = {}
        for cname, idxs, smask, kind, post_p1, post_p2, cost in (
            ("brf_30_to_40", idx_brf30[:150], brf30_slot, "farm", 4, None, 12500.0),
            ("gz_03_to_04", idx_gz03[:150], gz03_slot, "ace", None, 4, 14000.0),
        ):
            n_c = int(idxs.size)
            if n_c == 0:
                critic_dv[cname] = {"n": 0, "dV_net": None, "dV_gross": None}
                continue
            o_pre = obs_np[idxs].copy()
            o_net = obs_np[idxs].copy()
            o_grs = obs_np[idxs].copy()
            for j, si in enumerate(idxs):
                sl = int(np.flatnonzero(smask[si])[0])
                off = OWN_TOWERS_START + sl * TOWER_FEAT_DIM
                for arr in (o_net, o_grs):
                    if post_p1 is not None:
                        arr[j, off + 6] = post_p1 * 0.25
                    if post_p2 is not None:
                        arr[j, off + 7] = post_p2 * 0.25
                c_pre = max(_get_cash_from_obs(o_pre[j]), cost + 250.0)
                _set_cash_in_obs(o_pre[j], c_pre)
                _set_cash_in_obs(o_net[j], max(0.0, c_pre - cost))
                _set_cash_in_obs(o_grs[j], c_pre)
                if kind == "farm":
                    _recompute_own_farm_econ_tail(o_pre[j])
                    _recompute_own_farm_econ_tail(o_net[j])
                    _recompute_own_farm_econ_tail(o_grs[j])
            pre_g = torch.from_numpy(o_pre).to(device=device, dtype=torch.float32)
            net_g = torch.from_numpy(o_net).to(device=device, dtype=torch.float32)
            grs_g = torch.from_numpy(o_grs).to(device=device, dtype=torch.float32)
            hc_sub = hc0[:, idxs, :].contiguous()
            ms_sub = ms_u[idxs] if ms_u is not None else None
            vp = model.value_from_raw(model.forward_critic_step(pre_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vn = model.value_from_raw(model.forward_critic_step(net_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            vg = model.value_from_raw(model.forward_critic_step(grs_g, hc_sub, z=None, map_summary=ms_sub)[0]).cpu().numpy()
            critic_dv[cname] = {
                "n": n_c,
                "dV_net": _bootstrap_mean_ci(vn - vp, n_boot=3000, seed=seed_base + 701),
                "dV_gross": _bootstrap_mean_ci(vg - vp, n_boot=3000, seed=seed_base + 702),
            }

        return {
            "label": label,
            "n_states": N,
            "critic_v_mean": round(float(v_base.mean()), 5),
            "critic_v_std": round(float(v_base.std()), 5),
            "policy_probs": {
                "brf_30_to_40": _probe_prob(idx_brf30, 6, pl_p1, brf30_slot, pm_p1_b),
                "brf_4x_to_42": _probe_prob(idx_brf4x, 7, pl_p2, brf4x_slot, pm_p2_b),
                "gz_03_to_04": _probe_prob(idx_gz03, 7, pl_p2, gz03_slot, pm_p2_b),
            },
            "raw_tower_ptr_logits_verb_p2": {
                "all_states_present_slots": {k: _stats_1d(pl_p2[m]) for k, m in cls_present.items()},
                "all_states_legal_p2_slots": {k: _stats_1d(pl_p2[m]) for k, m in cls_legal.items()},
                "gz03_legal_states_h2h": gz_h2h,
            },
            "critic_dv": critic_dv,
        }

    if harvested_mirror:
        hm_obs = np.stack([x["obs"] for x in harvested_mirror], axis=0)
        hm_tm = np.stack([x["tm"] for x in harvested_mirror], axis=0)
        hm_pm = np.stack([x["pm"] for x in harvested_mirror], axis=0)
        hm_h = torch.cat([x["h_act"] for x in harvested_mirror], dim=1)
        hm_hc = torch.cat([x["hc"] for x in harvested_mirror], dim=1)
        hm_ms = torch.cat([x["map_summary"] for x in harvested_mirror], dim=0)
        c_mirror = _analyze_batch("mirror_r30_48_states", hm_obs, hm_tm, hm_pm, hm_ms, hm_h, hm_hc)
    else:
        c_mirror = {"label": "mirror_r30_48_states", "n_states": 0}

    mondrian_snaps = [s for s in snaps_all if str(getattr(s, "map_slug", "")) == "mondrian"]
    env_m = btdb_env.VecOffsideEnv(
        data_dir, 1, 6, max_ticks, 26, 0.0, False, ["data/maps/mondrian.toml"], 0, True, False, seed_base + 770
    )
    env_m.set_disable_reserve(True)
    env_m.set_wait1_only(True)
    cf_m, _ = env_m.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    ms_m1 = build_cand_map_summary(torch.from_numpy(cf_m).to(device=device, dtype=torch.float32)).to(device=device, dtype=torch.float32)

    m_obs_l, m_tm_l, m_pm_l = [], [], []
    o1_m = np.empty((1, V5_OBS_DIM), np.uint16)
    tm1_m = np.empty((1, V5_NUM_TYPES), np.bool_)
    pm1_m = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
    pb1_m = np.empty((1, 3, 2), np.uint64)
    mi1_m = np.zeros((1,), np.int64)
    for sn in mondrian_snaps:
        env_m.restore_env(0, sn)
        env_m.extract_obs_v5_into_bf16(o1_m, tm1_m, pm1_m, place_mode="oracle_ptr", cand_bits_p0=pb1_m, map_ids=mi1_m)
        m_obs_l.append(((o1_m[0].astype(np.uint32) << np.uint32(16)).view(np.float32)).copy())
        m_tm_l.append(tm1_m[0].copy())
        m_pm_l.append(pm1_m[0].copy())
    c_mondrian = _analyze_batch(
        "mondrian_cash_ready_500_snaps",
        np.stack(m_obs_l, axis=0),
        np.stack(m_tm_l, axis=0),
        np.stack(m_pm_l, axis=0),
        ms_m1.expand(len(mondrian_snaps), -1),
        None,
        None,
    )
    _log(
        f"[Mondrian500][{label_tag}] P(30->40)={c_mondrian['policy_probs']['brf_30_to_40']['joint_p_pct']}% | "
        f"P(4x->42)={c_mondrian['policy_probs']['brf_4x_to_42']['joint_p_pct']}% | "
        f"P(03->04 GZ)={c_mondrian['policy_probs']['gz_03_to_04']['joint_p_pct']}% | "
        f"ace03_argmax={c_mondrian['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('pct_ace03_is_argmax')}%",
        log_file,
    )

    _write_json_atomic(
        out_json,
        {
            "schema": "s21_long4_endurance_and_ptr_probe_v1",
            "timestamp_utc": _utc_now(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "label": label_tag,
            "v5_ckpt": v5_ckpt,
            "max_ticks": max_ticks,
            "mirror_192g": mirror_res,
            "long4_forks_160g_vs_bots": forks_160_res,
            "ptr_and_critic_probe": {
                "elapsed_s": round(time.perf_counter() - t_c0, 2),
                "mirror_r30_48_states": c_mirror,
                "mondrian_cash_ready_snaps": c_mondrian,
            },
        },
    )
    return 0


# =============================================================================
# STEP 6: SCORECARD & MARKDOWN REPORT GENERATOR
# =============================================================================

def evaluate_s21_scorecard(summary: Mapping[str, Any]) -> Dict[str, Any]:
    h2h = summary["direct_h2h"]
    frozen = summary["frozen_endurance_gauntlet"]
    bots = summary["long_bot_check"]
    diag = summary["endurance_diagnostics"]
    rt = summary["fresh_redteam_long4_48k"]
    telem = summary["training"]["main_s21_long4"]["search_telemetry"]

    # Direct H2H beats s19 (and s20 if present) on Long-4 R1 @ 42k & 48k
    s19_42k = float(h2h["s21_vs_s19_l4_42k"]["wr_pct"])
    s19_48k = float(h2h["s21_vs_s19_l4_48k"]["wr_pct"])
    s19_fk = float(h2h["s21_vs_s19_l4_forks"]["wr_pct"])
    s18_48k = float(h2h["s21_vs_s18_l4_48k"]["wr_pct"])
    s16_48k = float(h2h["s21_vs_s16_l4_48k"]["wr_pct"])
    has_s20 = "s21_vs_s20_l4_48k" in h2h
    s20_42k = float(h2h["s21_vs_s20_l4_42k"]["wr_pct"]) if has_s20 else None
    s20_48k = float(h2h["s21_vs_s20_l4_48k"]["wr_pct"]) if has_s20 else None

    h2h_ok = (
        s19_42k >= 50.0
        and s19_48k >= 50.0
        and s18_48k >= 50.0
        and s16_48k >= 50.0
        and (True if s20_48k is None else (s20_42k >= 50.0 and s20_48k >= 50.0))
    )

    frozen_worst_42k = float(frozen["worst_42k_wr_pct"])
    frozen_worst_48k = float(frozen["worst_48k_wr_pct"])
    frozen_ok = max(frozen_worst_42k, frozen_worst_48k) < REDTEAM_TARGET_WR_PCT

    rt_best_42k = float(rt["best_eval_42k"]["wr_pct"])
    rt_best_48k = float(rt["best_wr_48k_pct"])
    rt_forks = float(rt["best_long4_forks_160g"]["wr_pct"])
    rt_under_55_48k = rt_best_48k < REDTEAM_TARGET_WR_PCT
    rt_under_55_42k = rt_best_42k < REDTEAM_TARGET_WR_PCT
    rt_ok = rt_under_55_48k and rt_under_55_42k

    bots_ok = (
        float(bots["train_r14_long4_mean_wr"]) >= 96.0
        and float(bots["ood_long3_mean_wr"]) >= 92.0
    )

    s21_m = diag["main_s21_long4"]["mirror_192g"]["pooled"]
    base_m = diag["baseline"]["mirror_192g"]["pooled"]
    s21_mond = diag["main_s21_long4"]["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]
    base_mond = diag["baseline"]["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]

    brf42_p = float(s21_mond["policy_probs"]["brf_4x_to_42"]["joint_p_pct"] or 0.0)
    gz_p = float(s21_mond["policy_probs"]["gz_03_to_04"]["joint_p_pct"] or 0.0)
    mech_ok = (
        float(s21_m["avg_round"]) >= 35.0
        and float(s21_m["pct_r35_plus"]) >= 70.0
        and brf42_p >= 50.0
        and gz_p >= 15.0
        and int(telem.get("nan_lines", 1)) == 0
        and int(telem.get("masked_regime_violations", 1)) == 0
    )

    return {
        "direct_h2h": {
            "passed": h2h_ok,
            "vs_s19_42k": s19_42k,
            "vs_s19_48k": s19_48k,
            "vs_s19_forks": s19_fk,
            "vs_s20_42k": s20_42k,
            "vs_s20_48k": s20_48k,
            "vs_s18_48k": s18_48k,
            "vs_s16_48k": s16_48k,
        },
        "frozen_endurance_gauntlet": {
            "passed": frozen_ok,
            "target_lt_pct": REDTEAM_TARGET_WR_PCT,
            "worst_42k_wr_pct": frozen_worst_42k,
            "worst_42k_breaker": frozen["worst_42k_breaker"],
            "worst_48k_wr_pct": frozen_worst_48k,
            "worst_48k_breaker": frozen["worst_48k_breaker"],
        },
        "fresh_redteam_500u_48k": {
            "passed": rt_ok,
            "target_lt_pct": REDTEAM_TARGET_WR_PCT,
            "best_iterate": rt["best_iterate"],
            "best_wr_48k_pct": rt_best_48k,
            "best_wr_42k_pct": rt_best_42k,
            "best_forks_160g_wr_pct": rt_forks,
            "under_55_at_48k": rt_under_55_48k,
            "under_55_at_42k": rt_under_55_42k,
        },
        "long_bot_check": {
            "passed": bots_ok,
            "train_r14_long4_mean_wr": float(bots["train_r14_long4_mean_wr"]),
            "ood_long3_mean_wr": float(bots["ood_long3_mean_wr"]),
        },
        "mechanistic_and_churn": {
            "passed": mech_ok,
            "s21_mirror_avg_round": float(s21_m["avg_round"]),
            "s21_mirror_pct_r35_plus": float(s21_m["pct_r35_plus"]),
            "s21_mirror_pct_r40_plus": float(s21_m["pct_r40_plus"]),
            "s21_mirror_pct_r45_plus": float(s21_m["pct_r45_plus"]),
            "s21_sell_dart_while_smfc": float(s21_m["sell_dart_while_smfc_per_game"]),
            "baseline_sell_dart_while_smfc": float(base_m["sell_dart_while_smfc_per_game"]),
            "sell_dart_while_smfc_delta": round(
                float(s21_m["sell_dart_while_smfc_per_game"]) - float(base_m["sell_dart_while_smfc_per_game"]), 3
            ),
            "s21_mondrian_brf42_joint_p_pct": brf42_p,
            "baseline_mondrian_brf42_joint_p_pct": float(base_mond["policy_probs"]["brf_4x_to_42"]["joint_p_pct"] or 0.0),
            "s21_mondrian_gz_joint_p_pct": gz_p,
            "baseline_mondrian_gz_joint_p_pct": float(base_mond["policy_probs"]["gz_03_to_04"]["joint_p_pct"] or 0.0),
        },
        "all_gates_passed": bool(h2h_ok and frozen_ok and rt_ok and bots_ok and mech_ok),
    }


def write_s21_markdown_report(summary: Mapping[str, Any], out_md: Path) -> None:
    sc = summary["scorecard"]
    h2h = summary["direct_h2h"]
    frozen = summary["frozen_endurance_gauntlet"]
    bots = summary["long_bot_check"]
    diag = summary["endurance_diagnostics"]
    rt = summary["fresh_redteam_long4_48k"]
    s0 = summary["step0_setup"]

    s21_m = diag["main_s21_long4"]["mirror_192g"]["pooled"]
    base_m = diag["baseline"]["mirror_192g"]["pooled"]
    base_lbl = diag["baseline"]["label"]
    s21_mond = diag["main_s21_long4"]["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]
    base_mond = diag["baseline"]["ptr_and_critic_probe"]["mondrian_cash_ready_snaps"]

    lines: List[str] = [
        "# S21 Long-4 Endurance Specialist Report (`main_s21_long4.pt`)",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Init Checkpoint:** `{summary['init_ckpt']}`",
        f"- **Release Checkpoint:** `{summary['release_ckpt']}`",
        f"- **Training Horizon:** `{summary['updates']}` updates (`mode=35`, `N=256`, `T=256`, `max_ticks=48000`, `H=240`, seed `{summary['seed']}`)",
        f"- **Zero-Leakage Map Pool:** `16` slots (`12/16` Long-4 `vortex/mondrian/race_track/marsh` + `4/16` `TRAIN_R14` Long-RBS proxies; OOD25 leakage = `{s0['ood25_leakage']}`)",
        f"- **Dedicated Zero-Rusher `pool_long4`:** `{s0['pool_count']}` members (`include_s20={s0['include_s20']}`, L4 prior `{s0['l4_breaker_mass_pct']:.1f}%` endurance breakers / `{s0['l4_macro_mass_pct']:.1f}%` macro+audits, `0.0%` Offside rushers)",
        f"- **Overall Verdict:** `{'PASS' if sc['all_gates_passed'] else 'IN_PROGRESS / CHECK GATES'}`",
        "",
        "## 1. Step 2 — Direct Mirrored H2H (`main_s21_long4` vs Champions)",
        "",
        "| Matchup | Long-4 R1 @ 42k (`200g`) | Long-4 R1 @ 48k (`200g`) | Long-4 Forks @ 48k (`160g`) |",
        "|---|---:|---:|---:|",
    ]
    for opp_tag, opp_disp in (("s20", "main_s20_search_v8"), ("s19", "main_s19_search_v7"), ("s18", "main_s18_search_v6"), ("s16", "main_s16_search_v4")):
        k42 = f"s21_vs_{opp_tag}_l4_42k"
        k48 = f"s21_vs_{opp_tag}_l4_48k"
        kfk = f"s21_vs_{opp_tag}_l4_forks"
        if k48 not in h2h:
            continue
        r42 = h2h[k42]
        r48 = h2h[k48]
        rfk = h2h.get(kfk)
        fk_str = f"{rfk['wr_pct']:.2f}% (`{rfk['wdl']}`)" if rfk else "n/a"
        lines.append(
            f"| vs `{opp_disp}` | {r42['wr_pct']:.2f}% (`{r42['wdl']}`) | "
            f"{r48['wr_pct']:.2f}% (`{r48['wdl']}`) | {fk_str} |"
        )

    lines.extend([
        "",
        "## 2. Step 3 — Frozen Endurance Gauntlet & Long-Map Bot Check",
        "",
        "| Frozen Endurance Breaker (Attacker WR vs `s21`) | @ 42k (`200g`) | @ 48k (`200g`) |",
        "|---|---:|---:|",
    ])
    for brk_nm in frozen["breakers"]:
        r42 = frozen["results_42k"][brk_nm]
        r48 = frozen["results_48k"][brk_nm]
        lines.append(
            f"| `{brk_nm}` | {r42['wr_pct']:.2f}% (`{r42['wdl']}`) | {r48['wr_pct']:.2f}% (`{r48['wdl']}`) |"
        )
    lines.extend([
        "",
        f"- **Frozen Worst Attacker:** @ 42k = `{frozen['worst_42k_wr_pct']:.2f}%` (`{frozen['worst_42k_breaker']}`), "
        f"@ 48k = `{frozen['worst_48k_wr_pct']:.2f}%` (`{frozen['worst_48k_breaker']}`)",
        f"- **Bot Check @ 48k:** `TRAIN_R14` Long-4 mean = `{bots['train_r14_long4_mean_wr']:.2f}%` "
        f"(worst `{bots['train_r14_long4_worst_map']}` `{bots['train_r14_long4_worst_wr']:.2f}%`) | "
        f"OOD Long-3 (`bloon_circles`, `battle_river`, `battle_park`) mean = `{bots['ood_long3_mean_wr']:.2f}%` "
        f"(worst `{bots['ood_long3_worst_map']}` `{bots['ood_long3_worst_wr']:.2f}%`)",
        "",
        "## 3. Step 4 — `192g` Pure-R1 R35-R48 Mirror, Mondrian 500-Snap & `SellDart_SMFC` Churn",
        "",
        f"| Metric | `{base_lbl}` (Baseline) | `main_s21_long4` |",
        "|---|---:|---:|",
        f"| Mirror Avg / Max Round (`192g` @ 48k) | {base_m['avg_round']:.2f} / R{base_m['max_round']} | {s21_m['avg_round']:.2f} / R{s21_m['max_round']} |",
        f"| Mirror `% R35+ / R40+ / R45+` | {base_m['pct_r35_plus']:.1f}% / {base_m['pct_r40_plus']:.1f}% / {base_m['pct_r45_plus']:.1f}% | {s21_m['pct_r35_plus']:.1f}% / {s21_m['pct_r40_plus']:.1f}% / {s21_m['pct_r45_plus']:.1f}% |",
        f"| Peak `4-0` BRF / `4-2` BRF / Bank / BIA | {base_m['peak_40_brf']:.2f} / {base_m['peak_42_brf']:.2f} / {base_m['peak_bank']:.2f} / {base_m['peak_bia']:.2f} | {s21_m['peak_40_brf']:.2f} / {s21_m['peak_42_brf']:.2f} / {s21_m['peak_bank']:.2f} / {s21_m['peak_bia']:.2f} |",
        f"| GZ Built / Game & Ace % | {base_m['gz_built_per_game']:.3f} / {base_m['ace_pct']:.1f}% | {s21_m['gz_built_per_game']:.3f} / {s21_m['ace_pct']:.1f}% |",
        f"| `SellDart` / Game (All) | {base_m['sell_dart_per_game']:.3f} | {s21_m['sell_dart_per_game']:.3f} |",
        f"| `SellDart_SMFC` (while SMFC owned) | {base_m['sell_dart_while_smfc_per_game']:.3f} | {s21_m['sell_dart_while_smfc_per_game']:.3f} |",
        f"| `SellDart_SMFC` (direct SMFC slot sold) | {base_m['sell_smfc_direct_per_game']:.3f} | {s21_m['sell_smfc_direct_per_game']:.3f} |",
        f"| Mondrian 500 `P(3-0->4-0)` / `P(4-x->4-2)` | {base_mond['policy_probs']['brf_30_to_40']['joint_p_pct']}% / {base_mond['policy_probs']['brf_4x_to_42']['joint_p_pct']}% | {s21_mond['policy_probs']['brf_30_to_40']['joint_p_pct']}% / {s21_mond['policy_probs']['brf_4x_to_42']['joint_p_pct']}% |",
        f"| Mondrian 500 `P(0-3->0-4 GZ)` & `ace_03` argmax % | {base_mond['policy_probs']['gz_03_to_04']['joint_p_pct']}% / {base_mond['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('pct_ace03_is_argmax')}% | {s21_mond['policy_probs']['gz_03_to_04']['joint_p_pct']}% / {s21_mond['raw_tower_ptr_logits_verb_p2']['gz03_legal_states_h2h'].get('pct_ace03_is_argmax')}% |",
        "",
        f"## 4. Step 5 — Fresh `{rt['updates']}u` Hard `mode=0` Red-Team Long-4 Endurance @ `48k` (Target `< {REDTEAM_TARGET_WR_PCT:.1f}%`)",
        "",
        f"- **Init:** `{rt['init_ckpt']}` | **Best Iterate:** `{rt['best_iterate']}`",
        f"- **Best @ `48k` (`200g` mirrored):** `{rt['best_wr_48k_pct']:.2f}%` (`{rt['best_wdl_48k']}`, paired CI `{rt['best_paired_ci95_48k_pct']}`)",
        f"- **Best @ `42k` (`200g` mirrored):** `{rt['best_eval_42k']['wr_pct']:.2f}%` (`{rt['best_eval_42k']['wdl']}`, paired CI `{rt['best_eval_42k']['paired_ci95_pct']}`)",
        f"- **Best on Long-4 Forks @ `48k` (`160g`):** `{rt['best_long4_forks_160g']['wr_pct']:.2f}%` (`{rt['best_long4_forks_160g']['wdl']}`)",
        "- **Iterate Trajectory (@ 48k):** " + " | ".join(
            f"`{k}`={v['wr_pct']:.2f}% (`{v['wdl']}`)" for k, v in rt["iterates_48k"].items()
        ),
        "",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_md.with_suffix(".md.tmp")
    tmp_p.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_p, out_md)


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="S21 Long-4 Endurance Specialist Training & Certification Orchestrator."
    )
    ap.add_argument("--dry-run", action="store_true", help="CPU-only pre-flight: build pool, write JSONs, validate leakage & PFSP weights, print train_v5 CLI, and exit 0.")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional explicit init checkpoint path (default: auto-select s20 if present & --prefer-s20, else s19).")
    pref_grp = ap.add_mutually_exclusive_group()
    pref_grp.add_argument("--prefer-s20", dest="prefer_s20", action="store_true", help="Prefer checkpoints_phase2_v8/main_s20_search_v8.pt over s19 when present (default: True).")
    pref_grp.add_argument("--no-prefer-s20", dest="prefer_s20", action="store_false", help="Always default init-ckpt to main_s19_search_v7.pt.")
    ap.set_defaults(prefer_s20=True)

    inc_grp = ap.add_mutually_exclusive_group()
    inc_grp.add_argument("--include-s20", dest="include_s20", action="store_true", default=None, help="Include s20 checkpoints in pool_long4 when present (default: auto True if s20 main + redteam_long4 exist).")
    inc_grp.add_argument("--no-include-s20", dest="include_s20", action="store_false", help="Exclude s20 checkpoints from pool_long4 and use s19 pool weights.")

    ap.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help=f"Step 1 training updates (default: {DEFAULT_UPDATES}).")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Base RNG seed (default: {DEFAULT_SEED}).")
    ap.add_argument("--redteam-updates", type=int, default=DEFAULT_REDTEAM_UPDATES, help=f"Step 5 fresh mode=0 red-team updates (default: {DEFAULT_REDTEAM_UPDATES}).")
    ap.add_argument("--redteam-init", choices=("s15_v3", "s19"), default="s15_v3", help="Init checkpoint for Step 5 fresh mode=0 red-team (default: s15_v3).")
    ap.add_argument("--allow-bridge-fallback", action="store_true", help="Allow falling back to multimap_long4_r20_28_brf_gz_train.btdbarch outside --dry-run if bridge archive is missing.")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_s21_long4", help="Checkpoint root directory (default: checkpoints_s21_long4).")
    ap.add_argument("--log-root", type=str, default="logs/s21_long4_specialist", help="Log & artifact root directory (default: logs/s21_long4_specialist).")
    ap.add_argument("--report-md", type=str, default="docs/s21_long4_specialist_report.md", help="Output markdown report path (Step 6).")
    ap.add_argument("--data-dir", type=str, default="data", help="Simulator data directory (default: data).")
    ap.add_argument("--skip-prune", action="store_true", help="Skip intermediate checkpoint cleanup in Step 6.")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    ap.add_argument("--endurance-worker-json", type=str, default="")
    ap.add_argument("--bot-check-worker-json", type=str, default="")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        return run_h2h_worker(Path(args.h2h_worker_json))
    if args.endurance_worker_json:
        return run_s21_endurance_worker(Path(args.endurance_worker_json))
    if args.bot_check_worker_json:
        return run_long_bot_check_worker(Path(args.bot_check_worker_json))

    t_campaign_start = time.perf_counter()
    ckpt_root = REPO_ROOT / args.ckpt_root
    log_root = REPO_ROOT / args.log_root
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    init_ckpt, init_label = resolve_init_ckpt(args.init_ckpt, prefer_s20=bool(args.prefer_s20))
    s19_ckpt = REPO_ROOT / S19_MAIN_REL
    s18_ckpt = REPO_ROOT / S18_MAIN_REL
    s16_ckpt = REPO_ROOT / S16_MAIN_REL
    s15_ckpt = REPO_ROOT / S15_MAIN_REL
    s20_ckpt = REPO_ROOT / S20_MAIN_REL
    long4_arch = REPO_ROOT / LONG4_ARCHIVE_REL
    for req_p in (init_ckpt, s19_ckpt, s18_ckpt, s16_ckpt, s15_ckpt, long4_arch):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required input missing: {req_p}")

    # =========================================================================
    # STEP 0 — Zero-Leakage 16-Slot Maps, Zero-Rusher pool_long4 & Fork Stages
    # =========================================================================
    step0 = setup_step0(
        ckpt_root=ckpt_root,
        log_root=log_root,
        campaign_log=campaign_log,
        updates=int(args.updates),
        redteam_updates=int(args.redteam_updates),
        include_s20_arg=args.include_s20,
        dry_run=bool(args.dry_run),
        allow_bridge_fallback=bool(args.allow_bridge_fallback),
        data_dir=args.data_dir,
    )
    slot_paths: List[str] = step0["slot_paths"]
    pool_long4_dir = Path(step0["pool_long4_dir"])
    pool_names: List[str] = step0["pool_names"]
    breaker_names: List[str] = step0["breaker_names"]
    pfsp_init_path = Path(step0["pfsp_init_path"])
    fork_stages_path = Path(step0["fork_stages_path"])
    rt_fork_path = Path(step0["rt_fork_path"])

    active_sets: Dict[str, Set[str]] = {
        "OFF": set(),
        "L4": {nm for nm, w in step0["weights_l4"].items() if w > 0.0},
        "MM": {nm for nm, w in step0["weights_mm"].items() if w > 0.0},
    }

    long4_paths = resolve_map_paths(LONG4_PRIMARY_SLUGS, maps_dir=str(Path(args.data_dir) / "maps"))
    train_dir = ckpt_root / "main_s21_long4_run"
    train_log = log_root / "train_main_s21_long4.log"
    main_s21_release = ckpt_root / "main_s21_long4.pt"

    train_cmd = build_train_s21_long4_cmd(
        slot_paths=slot_paths,
        init_ckpt=init_ckpt,
        pool_long4_dir=pool_long4_dir,
        pfsp_init_path=pfsp_init_path,
        fork_stages_path=fork_stages_path,
        save_dir=train_dir,
        log_file=train_log,
        updates=int(args.updates),
        seed=int(args.seed),
        data_dir=args.data_dir,
    )

    # Validate exact train_v5 CLI syntax on CPU!
    parsed_v5 = parse_train_v5_args(train_cmd[3:])
    assert int(parsed_v5.mode) == 35
    assert int(parsed_v5.num_envs) == 256
    assert int(parsed_v5.rollout_steps) == 256
    assert int(parsed_v5.max_ticks) == 48000
    assert int(parsed_v5.search_h) == 240
    assert int(parsed_v5.pfsp_offside_slots) == 0
    assert int(parsed_v5.pfsp_long4_slots) == 6
    assert int(parsed_v5.pfsp_k_sim) == 8
    assert bool(parsed_v5.pfsp_regime_scoped) is True
    assert str(parsed_v5.pfsp_mode) == "nash_adapt"

    if args.dry_run:
        assert len(slot_paths) == 16
        assert len(step0["leak_audit"]["offending_slugs"]) == 0
        assert "--forbid-subbrf-farm-p2" not in train_cmd
        assert "--reset-ace-p2-crater-lift" not in train_cmd
        assert "--reset-critic-farm-inc-res-only" not in train_cmd
        assert "--sim2real" in train_cmd
        assert "--wait1-only" in train_cmd
        assert "--disable-reserve" in train_cmd
        assert "--no-dual-selfplay" in train_cmd
        assert "--pfsp-regime-scoped" in train_cmd
        assert "--pfsp-continuous-severity" in train_cmd
        assert "--search-probe-ptr" in train_cmd
        assert "--force-macro-probe" in train_cmd
        assert abs(sum(step0["weights_l4"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights_mm"].values()) - 1.0) < 1e-6
        assert abs(sum(step0["weights_pooled"].values()) - 1.0) < 1e-6
        assert abs(step0["l4_breaker_mass_pct"] - 56.0) < 1e-3
        assert abs(step0["l4_macro_mass_pct"] - 44.0) < 1e-3
        # Re-read written JSON from disk & re-validate strictly via rl.train_v5!
        disk_pfsp = json.loads(pfsp_init_path.read_text(encoding="utf-8"))
        load_and_validate_pfsp_init_weights(
            disk_pfsp,
            league_names=pool_names,
            default_single_cap=SINGLE_CAP_MM,
            default_regime_scoped=True,
            allow_unknown_keys=False,
            pfsp_mode="nash_adapt",
        )
        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": step0["c_free_gb_start"],
            "init_ckpt": str(init_ckpt),
            "init_label": init_label,
            "include_s20": step0["include_s20"],
            "s20_file_status": step0["s20_file_status"],
            "skipped_optional_s20": step0["skipped_optional_s20"],
            "map_pool_slots": len(slot_paths),
            "map_pool_unique": step0["leak_audit"]["unique_slugs"],
            "map_pool_counts": step0["leak_audit"]["slug_counts"],
            "zero_leakage_ok": step0["leak_audit"]["ok"],
            "pool_long4_dir": str(pool_long4_dir),
            "pool_long4_count": len(pool_names),
            "pool_long4_breakers": breaker_names,
            "pool_long4_macros": step0["macro_names"],
            "l4_breaker_mass_pct": step0["l4_breaker_mass_pct"],
            "l4_macro_mass_pct": step0["l4_macro_mass_pct"],
            "pfsp_init_weights_json": str(pfsp_init_path),
            "fork_stages_json": str(fork_stages_path),
            "fork_meta": step0["fork_meta"],
            "top5_l4": sorted(step0["weights_l4"].items(), key=lambda kv: kv[1], reverse=True)[:5],
            "top5_mm": sorted(step0["weights_mm"].items(), key=lambda kv: kv[1], reverse=True)[:5],
            "train_cmd": train_cmd,
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {
        "c_free_gb": step0["c_free_gb_start"],
        "pool_long4_count": len(pool_names),
        "include_s20": step0["include_s20"],
        "init_ckpt": str(init_ckpt),
    })

    # =========================================================================
    # STEP 1 — Train checkpoints_s21_long4/main_s21_long4.pt (600u @ 48k, H=240)
    # =========================================================================
    train_meta_path = log_root / "train_meta.json"
    train_meta: Dict[str, Any] = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.is_file() else {}
    if not _done_marker(log_root, "step1_train").is_file() or not main_s21_release.is_file():
        _log(
            f"=== STEP 1: Training main_s21_long4 ({args.updates}u, mode=35, max_ticks=48000, H=240, "
            f"3-Stage Bridge+Ready Forks, Zero-Rusher pool_long4[{len(pool_names)}]) ===",
            campaign_log,
        )
        t_wall = _run_cmd(train_cmd, label="train:main_s21_long4")
        src_final = train_dir / f"ckpt_u{int(args.updates)}.pt"
        if not src_final.is_file():
            src_final = train_dir / "latest.pt"
        if not src_final.is_file():
            raise FileNotFoundError(f"Expected final checkpoint missing in {train_dir}")
        shutil.copy2(src_final, main_s21_release)
        train_meta["main_s21_long4"] = {
            "updates": int(args.updates),
            "wall_s": t_wall,
            "completed_utc": _utc_now(),
            "init_ckpt": str(init_ckpt),
            "source_ckpt": str(src_final),
            "release_ckpt": str(main_s21_release),
            "log_file": str(train_log),
            "metrics_jsonl": str(train_dir / "train_metrics.jsonl"),
        }
        _write_json_atomic(train_meta_path, train_meta)
        _mark_done(log_root, "step1_train", {"wall_s": t_wall, "release_ckpt": str(main_s21_release)})

    search_telem = parse_s21_training_telemetry(
        train_log,
        active_sets=active_sets,
        metrics_jsonl=(train_dir / "train_metrics.jsonl"),
        pure_r1_start_upd=min(350, int(args.updates)),
        total_updates=int(args.updates),
    )
    train_meta.setdefault("main_s21_long4", {})["search_telemetry"] = search_telem
    train_meta["main_s21_long4"]["nan_lines"] = search_telem["nan_lines"]
    train_meta["main_s21_long4"]["masked_regime_violations"] = search_telem["masked_regime_violations"]
    _write_json_atomic(train_meta_path, train_meta)
    _log(
        f"Step 1 complete: wall={train_meta['main_s21_long4'].get('wall_s')}s | "
        f"PFSP rotations={search_telem.get('pfsp_rotations_by_regime')} "
        f"masked_violations={search_telem['masked_regime_violations']} | "
        f"search_rounds={search_telem['count']} Q_spread={search_telem.get('q_spread_mean_avg')} | "
        f"KL={search_telem.get('kl_before_avg')}->{search_telem.get('kl_after_avg')} | "
        f"PtrKL={search_telem.get('ptr_kl_before_avg')}->{search_telem.get('ptr_kl_after_avg')} | "
        f"NaNs={search_telem['nan_lines']}",
        campaign_log,
    )
    if search_telem["nan_lines"] != 0:
        raise RuntimeError(f"Non-zero NaN lines ({search_telem['nan_lines']}) in {train_log}")
    if search_telem["masked_regime_violations"] != 0:
        raise RuntimeError(
            f"Masked-regime PFSP rotation violation(s): {search_telem['masked_regime_violation_samples']}"
        )

    # =========================================================================
    # STEP 2 — Direct Mirrored H2H vs s19 (and s20 if present), s18, s16
    # =========================================================================
    direct_h2h_path = log_root / "step2_direct_h2h.json"
    if _done_marker(log_root, "step2_direct_h2h").is_file() and direct_h2h_path.is_file():
        direct_h2h = json.loads(direct_h2h_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 2: Direct Mirrored H2H (Long-4 R1 @ 42k & 48k [200g] + Long-4 Forks [160g]) ===", campaign_log)
        champs: List[Tuple[str, Path]] = [
            ("s19", s19_ckpt),
            ("s18", s18_ckpt),
            ("s16", s16_ckpt),
        ]
        if s20_ckpt.is_file():
            champs.insert(0, ("s20", s20_ckpt))

        direct_pairs: List[Dict[str, Any]] = []
        fork_pairs: List[Dict[str, Any]] = []
        for idx, (tag, opp_p) in enumerate(champs):
            direct_pairs.append({
                "label": f"s21_vs_{tag}_l4_42k",
                "ckpt_a": str(main_s21_release),
                "ckpt_b": str(opp_p),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 42000,
                "seed": int(args.seed) + 101 + idx * 10,
            })
            direct_pairs.append({
                "label": f"s21_vs_{tag}_l4_48k",
                "ckpt_a": str(main_s21_release),
                "ckpt_b": str(opp_p),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 48000,
                "seed": int(args.seed) + 102 + idx * 10,
            })
            fork_pairs.append({
                "label": f"s21_vs_{tag}_l4_forks",
                "ckpt_a": str(main_s21_release),
                "ckpt_b": str(opp_p),
                "archive": str(long4_arch),
                "snaps_per_map": 20,  # 20 x 4 maps x 2 seats = 160g
                "max_ticks": 48000,
                "seed": int(args.seed) + 105 + idx * 10,
            })

        res_p, res_f = run_h2h_chunked(
            direct_pairs, work_dir=log_root / "h2h", tag="step2_direct",
            fork_h2h_pairs=fork_pairs, data_dir=args.data_dir, log_file=campaign_log,
        )
        direct_h2h = {**res_p, **res_f}
        _write_json_atomic(direct_h2h_path, direct_h2h)
        _mark_done(log_root, "step2_direct_h2h", {"keys": list(direct_h2h.keys())})

    _log(
        "Step 2 Direct H2H: "
        + " | ".join(
            f"vs {t} [42k={direct_h2h[f's21_vs_{t}_l4_42k']['wr_pct']:.2f}% "
            f"48k={direct_h2h[f's21_vs_{t}_l4_48k']['wr_pct']:.2f}% "
            f"forks={direct_h2h[f's21_vs_{t}_l4_forks']['wr_pct']:.2f}%]"
            for t in ("s20", "s19", "s18", "s16")
            if f"s21_vs_{t}_l4_48k" in direct_h2h
        ),
        campaign_log,
    )

    # =========================================================================
    # STEP 3 — Frozen Endurance Gauntlet (@ 42k & 48k) + Long-Map Bot Check
    # =========================================================================
    frozen_path = log_root / "step3a_frozen_endurance_gauntlet.json"
    if _done_marker(log_root, "step3a_frozen_breakers").is_file() and frozen_path.is_file():
        frozen_gauntlet = json.loads(frozen_path.read_text(encoding="utf-8"))
    else:
        _log(
            f"=== STEP 3A: Frozen Endurance Gauntlet (200g mirrored @ 42k & 48k vs {breaker_names}) ===",
            campaign_log,
        )
        f_pairs: List[Dict[str, Any]] = []
        for b_i, brk_nm in enumerate(breaker_names):
            brk_p = pool_long4_dir / f"{brk_nm}.pt"
            f_pairs.append({
                "label": f"42k::{brk_nm}",
                "ckpt_a": str(brk_p),
                "ckpt_b": str(main_s21_release),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 42000,
                "seed": int(args.seed) + 200 + b_i * 2,
            })
            f_pairs.append({
                "label": f"48k::{brk_nm}",
                "ckpt_a": str(brk_p),
                "ckpt_b": str(main_s21_release),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 48000,
                "seed": int(args.seed) + 201 + b_i * 2,
            })
        f_res, _ = run_h2h_chunked(
            f_pairs, work_dir=log_root / "h2h", tag="step3a_frozen", data_dir=args.data_dir, log_file=campaign_log
        )
        res_42k = {nm: f_res[f"42k::{nm}"] for nm in breaker_names}
        res_48k = {nm: f_res[f"48k::{nm}"] for nm in breaker_names}
        w42_nm = max(res_42k, key=lambda k: float(res_42k[k]["wr_pct"]))
        w48_nm = max(res_48k, key=lambda k: float(res_48k[k]["wr_pct"]))
        frozen_gauntlet = {
            "breakers": list(breaker_names),
            "results_42k": res_42k,
            "results_48k": res_48k,
            "worst_42k_breaker": w42_nm,
            "worst_42k_wr_pct": float(res_42k[w42_nm]["wr_pct"]),
            "worst_48k_breaker": w48_nm,
            "worst_48k_wr_pct": float(res_48k[w48_nm]["wr_pct"]),
        }
        _write_json_atomic(frozen_path, frozen_gauntlet)
        _mark_done(log_root, "step3a_frozen_breakers", {
            "worst_42k": frozen_gauntlet["worst_42k_wr_pct"],
            "worst_48k": frozen_gauntlet["worst_48k_wr_pct"],
        })

    _log(
        f"Step 3A Frozen Breakers (Attacker WR): "
        f"worst@42k={frozen_gauntlet['worst_42k_wr_pct']:.2f}% ({frozen_gauntlet['worst_42k_breaker']}) | "
        f"worst@48k={frozen_gauntlet['worst_48k_wr_pct']:.2f}% ({frozen_gauntlet['worst_48k_breaker']})",
        campaign_log,
    )

    bot_check_path = log_root / "step3b_long_bot_check.json"
    if _done_marker(log_root, "step3b_long_bots").is_file() and bot_check_path.is_file():
        long_bot_check = json.loads(bot_check_path.read_text(encoding="utf-8"))
    else:
        _log(
            "=== STEP 3B: TRAIN_R14 Long-4 & OOD Long-3 (bloon_circles, battle_river, battle_park) Bot Check @ 48k ===",
            campaign_log,
        )
        bot_job = log_root / "step3b_bot_check_job.json"
        _write_json_atomic(bot_job, {
            "data_dir": args.data_dir,
            "ckpt": str(main_s21_release),
            "map_slugs": list(BOT_CHECK_EVAL_SLUGS),
            "games_per_map": 50,
            "max_ticks": 48000,
            "seed": int(args.seed) + 310,
            "out_json": str(bot_check_path),
            "log_file": str(campaign_log),
        })
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--bot-check-worker-json", str(bot_job)],
            log_path=log_root / "step3b_bot_check.log",
            label="bot_check:long7_48k",
        )
        long_bot_check = json.loads(bot_check_path.read_text(encoding="utf-8"))
        _mark_done(log_root, "step3b_long_bots", {
            "train_r14_long4_mean_wr": long_bot_check["train_r14_long4_mean_wr"],
            "ood_long3_mean_wr": long_bot_check["ood_long3_mean_wr"],
        })

    # =========================================================================
    # STEP 4 — 192g R35-R48 Mirror @ 48k + Mondrian 500-Snap + SellDart_SMFC Churn
    # =========================================================================
    diag_s21_path = log_root / "step4_endurance_s21.json"
    diag_base_path = log_root / "step4_endurance_baseline.json"
    if not _done_marker(log_root, "step4_endurance_diag").is_file() or not diag_s21_path.is_file() or not diag_base_path.is_file():
        _log(
            f"=== STEP 4: 192g Pure-R1 R35-R48 Mirror @ 48k + Mondrian 500-Snap + SellDart_SMFC Churn "
            f"(main_s21_long4 vs {init_label}) ===",
            campaign_log,
        )
        for tag, ckpt_p, out_p, run_fb, sd_off in (
            ("main_s21_long4", main_s21_release, diag_s21_path, True, 410),
            (init_label, init_ckpt, diag_base_path, False, 460),
        ):
            if out_p.is_file():
                continue
            job_p = log_root / f"step4_endurance_{tag}_job.json"
            _write_json_atomic(job_p, {
                "data_dir": args.data_dir,
                "label": tag,
                "v5_ckpt": str(ckpt_p),
                "long4_archive": str(long4_arch),
                "max_ticks": 48000,
                "run_forks_vs_bots": run_fb,
                "seed": int(args.seed) + sd_off,
                "out_json": str(out_p),
                "log_file": str(campaign_log),
            })
            _run_cmd(
                [PY_EXE, str(Path(__file__).resolve()), "--endurance-worker-json", str(job_p)],
                log_path=log_root / f"step4_endurance_{tag}.log",
                label=f"endurance48k:{tag}",
            )
        _mark_done(log_root, "step4_endurance_diag", {
            "s21_json": str(diag_s21_path),
            "baseline_json": str(diag_base_path),
        })

    endurance_diag = {
        "main_s21_long4": json.loads(diag_s21_path.read_text(encoding="utf-8")),
        "baseline": json.loads(diag_base_path.read_text(encoding="utf-8")),
    }

    # =========================================================================
    # STEP 5 — Fresh 500u mode=0 (512/512, ZERO Bots!) redteam_long4_endurance @ 48k
    # =========================================================================
    target_s21_dir = ckpt_root / "target_main_s21_long4"
    target_s21_dir.mkdir(parents=True, exist_ok=True)
    for old in target_s21_dir.glob("*.pt"):
        if old.name != "main_s21_long4.pt":
            old.unlink()
    _link_or_copy(main_s21_release, target_s21_dir / "main_s21_long4.pt")

    rt_eval_path = log_root / "step5_redteam_long4_48k.json"
    if _done_marker(log_root, "step5_redteam_long4_48k").is_file() and rt_eval_path.is_file():
        fresh_rt = json.loads(rt_eval_path.read_text(encoding="utf-8"))
    else:
        rt_init_ckpt = s15_ckpt if args.redteam_init == "s15_v3" else s19_ckpt
        rt_dir = ckpt_root / "redteam_long4_endurance"
        rt_log = log_root / "train_redteam_long4_endurance_48k.log"
        rt_best_pt = rt_dir / "best.pt"
        rt_upds = int(args.redteam_updates)
        rt_iters = tuple(u for u in range(100, rt_upds + 1, 100))
        if rt_upds not in rt_iters:
            rt_iters = rt_iters + (rt_upds,)
        final_rt_it = rt_dir / f"ckpt_u{rt_upds}.pt"

        train_wall_s = 0.0
        if not rt_best_pt.is_file() and not final_rt_it.is_file():
            _log(
                f"=== STEP 5: Fresh {rt_upds}u mode=0 (512/512, ZERO Bots!) redteam_long4_endurance @ 48k "
                f"(init={rt_init_ckpt.name}) ===",
                campaign_log,
            )
            rt_cmd = build_redteam_long4_48k_cmd(
                init_ckpt=rt_init_ckpt,
                target_dir=target_s21_dir,
                save_dir=rt_dir,
                log_file=rt_log,
                fork_stages_json=rt_fork_path,
                seed=int(args.seed) + 601,
                updates=rt_upds,
                data_dir=args.data_dir,
            )
            train_wall_s = _run_cmd(rt_cmd, label=f"redteam_l4_48k:{rt_upds}u")
            _log(f"[Step 5 Red-Team] Finished training in {train_wall_s:.1f}s", campaign_log)

        pairs_48k: List[Dict[str, Any]] = []
        iter_paths: Dict[str, Path] = {}
        for u in rt_iters:
            p_u = rt_dir / f"ckpt_u{u}.pt"
            if not p_u.is_file() and u == rt_upds and (rt_dir / "latest.pt").is_file():
                p_u = rt_dir / "latest.pt"
            if not p_u.is_file():
                raise FileNotFoundError(f"Missing Step 5 red-team iterate: {p_u}")
            iter_paths[f"u{u}"] = p_u
            pairs_48k.append({
                "label": f"rt_l4_48k:u{u}",
                "ckpt_a": str(p_u),
                "ckpt_b": str(main_s21_release),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 48000,
                "seed": int(args.seed) + 700 + (u // 100),
            })

        h2h_48k, _ = run_h2h_chunked(
            pairs_48k, work_dir=log_root / "h2h", tag="step5_rt_48k", data_dir=args.data_dir, log_file=campaign_log
        )
        iter_map_48k = {f"u{u}": h2h_48k[f"rt_l4_48k:u{u}"] for u in rt_iters}
        best_it = max(iter_map_48k, key=lambda k: float(iter_map_48k[k]["wr_pct"]))
        shutil.copy2(iter_paths[best_it], rt_best_pt)

        # Evaluate best iterate on BOTH 42k (200g mirrored) AND 160g Long-4 Forks @ 48k!
        res_42k_best, res_fk_best = run_h2h_chunked(
            [{
                "label": f"rt_l4_best_{best_it}_42k",
                "ckpt_a": str(rt_best_pt),
                "ckpt_b": str(main_s21_release),
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 42000,
                "seed": int(args.seed) + 790,
            }],
            work_dir=log_root / "h2h",
            tag="step5_rt_best_42k_forks",
            fork_h2h_pairs=[{
                "label": f"rt_l4_best_{best_it}_forks_160g",
                "ckpt_a": str(rt_best_pt),
                "ckpt_b": str(main_s21_release),
                "archive": str(long4_arch),
                "snaps_per_map": 20,
                "max_ticks": 48000,
                "seed": int(args.seed) + 795,
            }],
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        best_42k = res_42k_best[f"rt_l4_best_{best_it}_42k"]
        best_fk = res_fk_best[f"rt_l4_best_{best_it}_forks_160g"]

        fresh_rt = {
            "name": "redteam_long4_endurance",
            "mode": 0,
            "updates": rt_upds,
            "max_ticks": 48000,
            "init_ckpt": str(rt_init_ckpt),
            "seed": int(args.seed) + 601,
            "train_wall_s": train_wall_s,
            "train_curve": _parse_train_curve(rt_log),
            "iterates_48k": iter_map_48k,
            "best_iterate": best_it,
            "best_ckpt": str(rt_best_pt),
            "best_wr_48k_pct": float(iter_map_48k[best_it]["wr_pct"]),
            "best_wdl_48k": str(iter_map_48k[best_it]["wdl"]),
            "best_paired_ci95_48k_pct": iter_map_48k[best_it]["paired_ci95_pct"],
            "best_wilson_ci95_48k_pct": iter_map_48k[best_it]["wilson_ci95_pct"],
            "best_eval_42k": best_42k,
            "best_long4_forks_160g": best_fk,
            "target_lt_pct": REDTEAM_TARGET_WR_PCT,
        }
        _write_json_atomic(rt_eval_path, fresh_rt)
        _mark_done(log_root, "step5_redteam_long4_48k", {
            "best_iterate": best_it,
            "best_wr_48k_pct": fresh_rt["best_wr_48k_pct"],
            "best_wr_42k_pct": float(best_42k["wr_pct"]),
        })

    _log(
        f"Step 5 Fresh Red-Team Long-4 @ 48k: BEST={fresh_rt['best_iterate']} | "
        f"@48k={fresh_rt['best_wr_48k_pct']:.2f}% ({fresh_rt['best_wdl_48k']}) | "
        f"@42k={fresh_rt['best_eval_42k']['wr_pct']:.2f}% ({fresh_rt['best_eval_42k']['wdl']}) | "
        f"Forks={fresh_rt['best_long4_forks_160g']['wr_pct']:.2f}% (target < {REDTEAM_TARGET_WR_PCT:.1f}%)",
        campaign_log,
    )

    # =========================================================================
    # STEP 6 — Disk Cleanup, summary.json & docs/s21_long4_specialist_report.md
    # =========================================================================
    pruned_files, pruned_bytes = 0, 0
    if not args.skip_prune:
        if target_s21_dir.is_dir():
            for f in target_s21_dir.rglob("*"):
                if f.is_file():
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
            shutil.rmtree(target_s21_dir, ignore_errors=True)
        if train_dir.is_dir() and main_s21_release.is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in train_dir.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()
        rt_dir_p = ckpt_root / "redteam_long4_endurance"
        if rt_dir_p.is_dir() and (rt_dir_p / "best.pt").is_file():
            for pat in ("ckpt_u*.pt", "latest.pt"):
                for f in rt_dir_p.glob(pat):
                    pruned_files += 1
                    pruned_bytes += f.stat().st_size
                    f.unlink()

    c_free_end = _c_free_gb()
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)

    summary: Dict[str, Any] = {
        "schema": "s21_long4_specialist_summary_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": total_wall_s,
        "updates": int(args.updates),
        "seed": int(args.seed),
        "redteam_updates": int(args.redteam_updates),
        "init_ckpt": str(init_ckpt),
        "release_ckpt": str(main_s21_release),
        "step0_setup": {
            "c_free_gb_start": step0["c_free_gb_start"],
            "map_pool_slots": len(slot_paths),
            "map_pool_unique": step0["leak_audit"]["unique_slugs"],
            "ood25_leakage": len(step0["leak_audit"]["offending_slugs"]),
            "include_s20": step0["include_s20"],
            "pool_count": len(pool_names),
            "pool_names": pool_names,
            "breaker_names": breaker_names,
            "macro_names": step0["macro_names"],
            "l4_breaker_mass_pct": step0["l4_breaker_mass_pct"],
            "l4_macro_mass_pct": step0["l4_macro_mass_pct"],
            "pfsp_init_path": str(pfsp_init_path),
            "fork_stages_path": str(fork_stages_path),
            "fork_meta": step0["fork_meta"],
        },
        "training": train_meta,
        "direct_h2h": direct_h2h,
        "frozen_endurance_gauntlet": frozen_gauntlet,
        "long_bot_check": long_bot_check,
        "endurance_diagnostics": endurance_diag,
        "fresh_redteam_long4_48k": fresh_rt,
        "disk_hygiene": {
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_drive_free_gb_start": step0["c_free_gb_start"],
            "c_drive_free_gb_end": c_free_end,
        },
    }
    summary["scorecard"] = evaluate_s21_scorecard(summary)

    summary_path = log_root / "summary.json"
    _write_json_atomic(summary_path, summary)
    report_path = REPO_ROOT / args.report_md
    write_s21_markdown_report(summary, report_path)
    _mark_done(log_root, "step6_finalize", {
        "summary_json": str(summary_path),
        "report_md": str(report_path),
        "all_gates_passed": summary["scorecard"]["all_gates_passed"],
    })

    sc = summary["scorecard"]
    _log(
        f"=== S21 LONG-4 SPECIALIST COMPLETE === wall={total_wall_s:.1f}s | "
        f"H2H={sc['direct_h2h']['passed']} Frozen={sc['frozen_endurance_gauntlet']['passed']} "
        f"FreshRT(<55%)={sc['fresh_redteam_500u_48k']['passed']} "
        f"(48k={sc['fresh_redteam_500u_48k']['best_wr_48k_pct']:.2f}%, 42k={sc['fresh_redteam_500u_48k']['best_wr_42k_pct']:.2f}%) "
        f"Bots={sc['long_bot_check']['passed']} Mech={sc['mechanistic_and_churn']['passed']} | "
        f"ALL={sc['all_gates_passed']} | Pruned {pruned_files} files ({summary['disk_hygiene']['pruned_gb']:.2f} GB) | "
        f"C: free={c_free_end:.2f} GB -> {summary_path}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
