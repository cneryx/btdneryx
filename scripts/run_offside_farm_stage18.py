"""
Offside-Only Stage-18 Unrestricted Pure-RL GOLD Unconditional Graduation GPU Campaign Orchestrator
(`scripts/run_offside_farm_stage18.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only` with automatic `set_wait1_only_split(True, False)`,
`--disable-reserve`, canonical `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`),
**100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2=False` ALWAYS on every Stage-18 main, defender,
exploiter, parity anchor, and all 14 lossless core opponents — masked Stage-9 mains & retired
`offside_s12_rush_defender` / `offside_s15_rush_defender` strictly excluded),
**Stage-11.0 Bit-Exact `decoupled_v1`**, **Cash-Gated Conv-Steer (`--kl-anchor-conv-steer-cash-gate`)
+ `--kl-anchor-dead-ll-only`** (strictly annealing to exact `0.0` at `u200` / `u150`, followed by
strict `>= 500u` `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tails on all Farming mains),
**Parity-Matched `farm_s18_flagship`** (dedicated 17-agent parity training league
`league_flagship_s18`, `--league-frac 0.50`, `init & anchor = farm_s13_flagship/ckpt_u750.pt`,
preserved `9/10` critic, pre-registered 2-endpoint lexicographic retention on `{ckpt_u750.pt, ckpt_u700.pt}`),
**Truly Orthogonal Lineage-B2 Peer `farm_s18_counter`** (`init & anchor = farm_s16_flagship/ckpt_u750.pt`,
ZERO `s16_wB` ancestry, `kl_max_round=10` freeing R11-R45, preserved `8/10` critic),
**Patched Rush Partner `offside_s18_rush_defender`** (`init & anchor = offside_s16_rush_defender.pt`,
light R1-R10 identity anchor `u0..u100`, `400u` pure-RL tail, keeping `offside_s14_jugg_defender` FROZEN!),
**Zero-Blind-Spot `20x18` / `19x17` Rectangular R1.5-in-PreM6 Attacker-Row Matrix**, and
**Unified Stage-18 Anti-Clone Selector v3** (Explicit `LINEAGE_CONFLICT_GROUPS` Anti-Clone Guard +
`r_ff <= 0.85/0.88` + Permanent Defender Hygiene & Non-Free-Rider Cross-Archetype `1 Jugg + 1 Rush`
Merit vs `KEY_4_EXPLOITERS_S18` + Tightened `tau_self=0.58/0.60/0.62`, `tau_cross=0.45/0.48/0.50` +
Zero Band Inversion + Pass 2 Dominant-Champion Safety Net + Adversarial Honest `self_init`!).

All Efficiency & Reliability Upgrades built in from Step 18.0:
  1. Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker + fresh-process eager
     fallback) to prevent Windows WDDM `cudaErrorStreamCaptureInvalidated` crashes.
  2. Shared deterministic `M5d` seeds across all Stage-18 agents (`145500` for DfaRef `200g`,
     `145600` for Grandmaster `200g`) eliminating cross-seed snap variance.
  3. CUDA-Graph `--batch-size 200` evals & H2H (`eval_offside_farm_suite.py` & `eval_v5_scoreboard.py`).
  4. Lossless 14-agent unrestricted Active Core (`logs/offside_farm_s17/active_lp_core_s18.json`,
     `91/91` pre-cached 400g pairs, `0.000000 pp` delta across all 9 minimax LPs + Symmetric Nash).
  5. Zero duplicate final-update evals: `--tier fast` runs ONLY at `u200`/`u150` pure-RL tail starts;
     final fast-gate metrics are derived directly from `--tier full`; H2H matchups are read from
     `payoff_cache.json`.
  6. `--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/defenders), `--pfsp-k-sim 5` (exploiters).
  7. Fail-fast runaway early-stop (`>= 94%` WR, `min_upd=250`, `streak=50`) on all exploiters.

Resumable via `.done_*.json` markers under `logs/offside_farm_s18/`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.nash_psro import (
    PayoffMatrixCache,
    _simplex_min_lp,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    sha256_file,
    solve_basin_floored_deploy_minimax,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.train_v5 import (
    ForkStageScheduler,
    SPATIAL_WORDS,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask,
    load_v5_model,
)
from scripts.eval_offside_farm_suite import (
    BatchFarmTracker,
    GATE_THRESHOLDS,
    GameTelemetryStore,
    V5PolicyRunner,
    load_v5_policy,
    summarize_telemetry,
)
from scripts.eval_r14_multimap_suite import (
    paired_bootstrap_ci,
    select_stratified_fork_snaps,
    summarize_wdl_scores,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
)
from scripts.probe_stage10_critic_dv import (
    harvest_lategame_brf_states,
    harvest_real_offside_states,
    run_gate4_counterfactual_dv_probe,
)


# =============================================================================
# Constants & Canonical Paths
# =============================================================================

PY_EXE = sys.executable
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"

FORK_ARCHIVE_V4_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
FORK_ARCHIVE_V5_TRAIN = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
FORK_ARCHIVE_V5_EVAL = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
FORK_ARCHIVE_V13_ANTICROSS_TRAIN = "data/fork_archives/offside_v2026_13_r11_20_anticross_train.btdbarch"
FORK_ARCHIVE_V14_S13EXP_TRAIN = "data/fork_archives/offside_v2026_14_r11_31_s13exp_train.btdbarch"
FORK_ARCHIVE_V15_ANTICROSS14_TRAIN = "data/fork_archives/offside_v2026_15_r11_16_anticross14_train.btdbarch"
FORK_ARCHIVE_V16_S15EXP_TRAIN = "data/fork_archives/offside_v2026_16_r10_22_s15exp_train.btdbarch"
FORK_ARCHIVE_V18_S17EXP_TRAIN = "data/fork_archives/offside_v2026_18_r12_42_s17exp_train.btdbarch"

# Read-only prior source assets (NEVER modified!)
S6_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s6" / ".done_step_6_5_wave_b_35x35.json"
S7_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s7" / ".done_step_7_5_wave_b_40x40.json"
S8_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s8"
S8_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s8" / ".done_step_8_5_wave_b_23x23.json"
S10_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s10" / ".done_step_10_5_wave_b_26x26.json"
S11_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s11" / ".done_step_11_5_wave_b_23x23.json"
S12_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s12" / ".done_step_12_5_wave_b_22x22.json"
S13_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s13"
S13_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s13"
S13_DONE_WAVE_B = S13_LOG_ROOT / ".done_step_13_5_wave_b_18x18.json"
S14_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s14"
S14_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s14"
S14_DONE_WAVE_B = S14_LOG_ROOT / ".done_step_14_5_wave_b_18x18.json"
S15_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s15"
S15_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s15"
S15_DONE_WAVE_B = S15_LOG_ROOT / ".done_step_15_5_wave_b_18x18.json"
S16_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s16"
S16_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s16"
S16_DONE_WAVE_B = S16_LOG_ROOT / ".done_step_16_5_wave_b_18x18.json"
S17_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s17"
S17_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s17"
S17_CORE_S18_JSON = S17_LOG_ROOT / "active_lp_core_s18.json"
S17_PAYOFF_CACHE = S17_LOG_ROOT / "payoff_cache.json"
S17_DONE_WAVE_B = S17_LOG_ROOT / ".done_step_17_5_wave_b_18x18.json"

# Owned Stage-18 directories
CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s18"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s18"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

FORK_STAGES_FLAGSHIP_JSON = LOG_ROOT / "fork_stages_s18_flagship.json"
FORK_STAGES_COUNTER_JSON = LOG_ROOT / "fork_stages_s18_counter.json"
FORK_STAGES_RUSH_DEF_JSON = LOG_ROOT / "fork_stages_s18_rush_defender.json"
FORK_STAGES_WB_JSON = LOG_ROOT / "fork_stages_s18_wB.json"

LEAGUE_CORE_14_DIR = CKPT_ROOT / "league_core_14"
LEAGUE_FLAGSHIP_S18_DIR = CKPT_ROOT / "league_flagship_s18"
LEAGUE_CORE_15_DIR = CKPT_ROOT / "league_core_15"
LEAGUE_CORE_16_DIR = CKPT_ROOT / "league_core_16"
LEAGUE_WB_8_DIR = CKPT_ROOT / "league_wB_s18"
M6_R15_LEAGUE_DIR = CKPT_ROOT / "m6_r15_deploy_league"
M6_FINAL_LEAGUE_DIR = CKPT_ROOT / "m6_final_deploy_league"

FLAGSHIP_SAVE_DIR = CKPT_ROOT / "farm_s18_flagship"
COUNTER_SAVE_DIR = CKPT_ROOT / "farm_s18_counter"
RUSH_DEF_SAVE_DIR = CKPT_ROOT / "offside_s18_rush_defender"
WB_SAVE_DIR = CKPT_ROOT / "farm_s18_wB"

# Exact 110001..110200 cache key range for 91/91 zero-recompute lossless core import!
H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 200
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000
SUITE_BATCH_SIZE = 200

# Shared deterministic M5d seeds across ALL Stage-18 agents (eliminates cross-seed snap variance!)
M5D_SEED_DFAREF = 145500
M5D_SEED_GRANDMASTER = 145600

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

WAIT1_SPLIT_LOG_MARKER = "[wait1_only] split=(p0=True, p1=False) active"
FORBID_SUBBRF_TRUE_MARKER = "[forbid_subbrf_farm_p2] split=(p0=True"
CONV_CASH_GATE_MARKER = "conv_cash_gate=1"
TOWER_ENC_EXPAND_MARKER = "[V5-TOWER-ENC] Expanded flat -> decoupled_v1"
CRITIC_RESID_RESET_MARKER = "[V5-TOWER-ENC] Reset critic farm residuals & critic_enc_farm p2 cols on warm-start"
EARLY_STOP_LOG_MARKER = "[V5-EARLY-STOP]"

# Retired defenders (permanently excluded from Stage-18 core & deploy selection!)
RETIRED_DEFENDER_NAMES: Tuple[str, ...] = (
    "offside_s12_rush_defender",
    "offside_s15_rush_defender",
)

# All *_flagship agents subject to combined `*_flagship <= 30%` cap
PASSIVE_FLAGSHIP_NAMES: Tuple[str, ...] = (
    "farm_s18_flagship",
    "farm_s17_flagship",
    "farm_s16_flagship",
    "farm_s15_flagship",
    "farm_s14_flagship",
    "farm_s13_flagship",
)
# Tier-A candidates: primary farm_s18_flagship if Pillar-1 PASS;
# fallback {farm_s18_flagship, farm_s17_counter, farm_s16_flagship, farm_s17_wB}
TIER_A_FALLBACK_NAMES: Tuple[str, ...] = (
    "farm_s18_flagship",
    "farm_s17_counter",
    "farm_s16_flagship",
    "farm_s17_wB",
)
# Tier-B supporting canonical farmers: Hybrid + 2-Plantation (NO ConvRatio gate!)
TIER_B_FARM_CANDIDATES: Tuple[str, ...] = (
    "farm_s18_counter",
    "farm_s18_wB",
    "farm_s17_wB",
    "farm_s17_counter",
    "farm_s17_flagship",
    "farm_s16_wB",
    "farm_s16_flagship",
    "farm_s15_wB",
    "farm_s14_flagship",
)
CANONICAL_FARM_CANDIDATES: Tuple[str, ...] = tuple(
    dict.fromkeys(("farm_s18_flagship",) + PASSIVE_FLAGSHIP_NAMES + TIER_B_FARM_CANDIDATES)
)
S18_FARM_NAMES: Tuple[str, ...] = (
    "farm_s18_flagship",
    "farm_s18_counter",
    "farm_s18_wB",
)

# Explicit Anti-Lineage-Clone Guard (MANDATORY!)
# Lineage A clones (max 1 allowed in any deploy subset!):
LINEAGE_A_CLONES_BASE: Tuple[str, ...] = (
    "farm_s16_wB",
    "farm_s17_wB",
    "farm_s17_counter",
)
# Direct parent-child / sibling farmer edges (forbid co-selection!):
LINEAGE_CONFLICT_EDGES_BASE: Tuple[Tuple[str, str], ...] = (
    ("farm_s16_flagship", "farm_s18_counter"),
    ("farm_s15_wB", "farm_s16_flagship"),
    ("farm_s17_flagship", "farm_s18_flagship"),
    ("farm_s14_flagship", "farm_s18_flagship"),
    ("farm_s14_flagship", "farm_s17_flagship"),
)

DEFENDER_S18_RUSH_NAME = "offside_s18_rush_defender"
DEFENDER_S14_JUGG_NAME = "offside_s14_jugg_defender"
DEFENDER_S16_RUSH_NAME = "offside_s16_rush_defender"
DEFENDER_S17_JUGG_NAME = "offside_s17_jugg_defender"

# Canonical orthogonal defender candidate pool for Stage-18 Non-Free-Rider Dual-Defender Merit
# (`offside_s12_rush_defender` permanently deleted!)
S18_DEPLOY_DEFENDER_POOL: Tuple[str, ...] = (
    DEFENDER_S18_RUSH_NAME,
    DEFENDER_S14_JUGG_NAME,
    DEFENDER_S16_RUSH_NAME,
    DEFENDER_S17_JUGG_NAME,
)
ALL_CANONICAL_DEFENDER_NAMES: Tuple[str, ...] = S18_DEPLOY_DEFENDER_POOL
KEY_4_EXPLOITERS_S18: Tuple[str, ...] = (
    "exp_farm17_self",
    "exp_farm17_cross",
    "exp_farm16_self",
    "exp_farm16_cross",
)
NEWEST_2_EXPLOITERS_S18: Tuple[str, ...] = (
    "exp_farm17_self",
    "exp_farm17_cross",
)

M1B_TELEM_KEYS: Tuple[str, ...] = (
    "upg_f_00_10",
    "upg_f_10_20",
    "upg_f_20_30",
    "upg_f_30_40",
    "upg_f_wasted_01_11",
    "upg_f_wasted_21_31",
    "stranded_x1_frac",
    "upg_f_vb_x2",
    "upg_f_vb_02_12",
    "upg_f_vb_22_32",
    "upg_f_bank_x3",
    "upg_f_bia_x4",
    "peak_bank_x3",
    "peak_bia_x4",
    "peak_dead_ll",
    "collect_bank_cnt",
    "collect_bank_mean_fill",
    "upg_f_brf_41",
    "upg_f_brf_42",
)


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS18] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "campaign.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _done_path(tag: str) -> Path:
    return LOG_ROOT / f".done_{tag}.json"


def _is_done(tag: str) -> bool:
    return _done_path(tag).is_file()


def _mark_done(tag: str, info: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_path(tag), {"tag": tag, "completed_utc": _utc_now(), **dict(info)})


def _free_gb_c() -> float:
    usage = shutil.disk_usage(str(REPO_ROOT))
    return float(usage.free) / (1024.0 ** 3)


def _is_farming_main(member: Mapping[str, Any]) -> bool:
    return str(member["role"]) == "main" and str(member["name"]).startswith("farm_")


def _defender_archetype(name: str) -> str:
    low = str(name).lower()
    if "jugg" in low:
        return "jugg"
    if "rush" in low:
        return "rush"
    return "other"


def _is_cross_archetype_def_pair(d1: str, d2: str) -> bool:
    a1, a2 = _defender_archetype(d1), _defender_archetype(d2)
    return {a1, a2} == {"jugg", "rush"}


def _build_lineage_conflict_rules(
    wb_init_name: Optional[str] = None,
) -> Tuple[Set[str], List[Tuple[str, str]]]:
    lineage_a: Set[str] = set(LINEAGE_A_CLONES_BASE)
    edges: List[Tuple[str, str]] = list(LINEAGE_CONFLICT_EDGES_BASE)
    if wb_init_name:
        edges.append((str(wb_init_name), "farm_s18_wB"))
        if str(wb_init_name) in lineage_a:
            lineage_a.add("farm_s18_wB")
    return lineage_a, edges


def _violates_lineage_conflicts(
    sub_names: Sequence[str],
    lineage_a: Set[str],
    conflict_edges: Sequence[Tuple[str, str]],
) -> Optional[str]:
    s_set = set(sub_names)
    lin_a_hits = sorted(s_set.intersection(lineage_a))
    if len(lin_a_hits) > 1:
        return f"lineage_A_clones({','.join(lin_a_hits)})"
    for a, b in conflict_edges:
        if a in s_set and b in s_set:
            return f"lineage_edge({a}+{b})"
    return None


def _load_prior_full_summaries() -> Dict[str, Dict[str, Any]]:
    """
    Loads read-only Stage-6..Stage-17 official `--tier full` summaries AND backfills
    `m4_mean_abs_skew` directly from canonical full-eval JSONs on disk so Tier-B's
    `M4 Mean|skew| <= 4.0pp` check is exact on every prior farming main.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for p, key in (
        (S6_DONE_WAVE_B, "full_summaries"),
        (S7_DONE_WAVE_B, "full_summaries"),
        (S8_DONE_WAVE_B, "full_summaries"),
        (S10_DONE_WAVE_B, "s10_full_summaries"),
        (S11_DONE_WAVE_B, "s11_full_summaries"),
        (S12_DONE_WAVE_B, "s12_full_summaries"),
        (S13_DONE_WAVE_B, "s13_full_summaries"),
        (S14_DONE_WAVE_B, "s14_full_summaries"),
        (S15_DONE_WAVE_B, "s15_full_summaries"),
        (S16_DONE_WAVE_B, "s16_full_summaries"),
        (S17_DONE_WAVE_B, "s17_full_summaries"),
    ):
        if p.is_file():
            d = _read_json(p)
            for nm, fs in dict(d.get(key, {})).items():
                out[str(nm)] = dict(fs)

    # Backfill m4_mean_abs_skew for canonical Stage-13..17 agents from their full eval JSONs
    known_full_jsons = {
        "farm_s13_flagship": S13_LOG_ROOT / "farm_s13_flagship_u0750_full.json",
        "farm_s14_flagship": S14_LOG_ROOT / "farm_s14_flagship_u0750_full.json",
        "farm_s14_wB": S14_LOG_ROOT / "farm_s14_wB_u0700_full.json",
        "farm_s15_wB": S15_LOG_ROOT / "farm_s15_wB_u0700_full.json",
        "farm_s16_flagship": S16_LOG_ROOT / "farm_s16_flagship_u0750_full.json",
        "farm_s16_counter": S16_LOG_ROOT / "farm_s16_counter_u0750_full.json",
        "farm_s16_wB": S16_LOG_ROOT / "farm_s16_wB_u0700_full.json",
        "offside_s16_rush_defender": S16_LOG_ROOT / "offside_s16_rush_defender_u0500_full.json",
        "farm_s17_flagship": S17_LOG_ROOT / "farm_s17_flagship_u0750_full.json",
        "farm_s17_counter": S17_LOG_ROOT / "farm_s17_counter_u0750_full.json",
        "farm_s17_wB": S17_LOG_ROOT / "farm_s17_wB_u0650_full.json",
        "offside_s17_jugg_defender": S17_LOG_ROOT / "offside_s17_jugg_defender_u0500_full.json",
    }
    for nm, fj in known_full_jsons.items():
        if nm in out and "m4_mean_abs_skew" not in out[nm] and fj.is_file():
            rep = _read_json(fj)
            m4 = rep.get("modules", {}).get("m4_v5_gauntlet", {})
            if "mean_abs_seat_skew_pp" in m4:
                out[nm]["m4_mean_abs_skew"] = float(m4["mean_abs_seat_skew_pp"])
            elif "matches" in m4 and m4["matches"]:
                sks = [abs(float(v.get("seat_skew_pp", 0.0))) for v in m4["matches"].values()]
                out[nm]["m4_mean_abs_skew"] = round(float(np.mean(sks)), 2)
    return out


def _assert_unmasked_ckpt(path: Path, label: str = "") -> Dict[str, Any]:
    d = torch.load(str(path), map_location="cpu", weights_only=False)
    fsb = bool(d.get("forbid_subbrf_farm_p2", False))
    if fsb:
        raise RuntimeError(
            f"UNRESTRICTED PURE-RL VIOLATION: {label or path.name} ({path}) has forbid_subbrf_farm_p2=True!"
        )
    return d


def _assert_league_all_unmasked(league_dir: Path) -> int:
    pts = sorted(league_dir.glob("*.pt"))
    if not pts:
        raise RuntimeError(f"League dir has no checkpoints: {league_dir}")
    for p in pts:
        if p.stem.startswith("farm_s9_") or p.stem in RETIRED_DEFENDER_NAMES:
            raise RuntimeError(f"Excluded agent leaked into league {league_dir}: {p.name}")
        _assert_unmasked_ckpt(p, label=f"{league_dir.name}/{p.name}")
    return len(pts)


def _assert_canonical_s18_ckpt(
    path: Path,
    *,
    label: str,
    require_decoupled: bool = True,
) -> Dict[str, Any]:
    d = _assert_unmasked_ckpt(path, label=label)
    sh = str(d.get("sim_hash", ""))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"Canonical sim_hash mismatch on {label}: {sh} != {EXPECTED_SIM_HASH}")
    if not bool(d.get("wait1_only", False)):
        raise RuntimeError(f"Canonical wait1_only=False on {label}: {path}")
    tmode = str(d.get("tower_encoder_mode") or "flat")
    if require_decoupled and tmode != "decoupled_v1":
        raise RuntimeError(f"Expected tower_encoder_mode='decoupled_v1' on {label}, got {tmode!r}")
    return {
        "forbid_subbrf_farm_p2": False,
        "sim_hash": sh,
        "wait1_only": True,
        "tower_encoder_mode": tmode,
        "map_summary_dim": int(d.get("map_summary_dim", 0)),
        "update": int(d.get("update", -1)),
        "kl_anchor_conv_steer_cash_gate": bool(d.get("kl_anchor_conv_steer_cash_gate", False)),
    }


def _load_core_14_specs() -> List[Dict[str, str]]:
    """
    Loads the lossless 14-agent unrestricted core from `logs/offside_farm_s17/active_lp_core_s18.json`.
    Strictly excludes masked Stage-9 mains and retired defenders (`offside_s12_rush_defender`,
    `offside_s15_rush_defender`), and asserts `forbid_subbrf_farm_p2 == False` on ALL 14!
    """
    d = _read_json(S17_CORE_S18_JSON)
    summary = d.get("summary", {})
    if not bool(summary.get("lossless_verified", False)) or int(summary.get("core_agent_count", 0)) != 14:
        raise RuntimeError(f"active_lp_core_s18.json invalid: {summary}")
    if float(summary.get("max_lp_delta_pp", 99.0)) != 0.0:
        raise RuntimeError(f"active_lp_core_s18.json not exact lossless: {summary}")

    specs: List[Dict[str, str]] = []
    for row in d["kept_agents"]:
        nm = str(row["name"])
        if nm.startswith("farm_s9_") or nm in RETIRED_DEFENDER_NAMES:
            raise RuntimeError(f"Excluded agent leaked into Stage-18 core spec: {nm}")
        p = Path(str(row["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Missing core-14 checkpoint ({nm}): {p}")
        _assert_unmasked_ckpt(p, label=nm)
        specs.append({
            "name": nm,
            "role": str(row["role"]),
            "src": str(p.resolve()),
            "expected_sha256": str(row["sha256"]),
        })

    assert len(specs) == 14
    return specs


def _parity_anchor_3_specs() -> List[Dict[str, str]]:
    """
    The 3 additional parity anchors for the dedicated 17-agent Flagship training league
    (`checkpoints_offside_farm_s18/league_flagship_s18/`). ALL 3 verified unmasked!
    """
    items = [
        ("farm_s13_flagship", "main", S13_CKPT_ROOT / "farm_s13_flagship" / "ckpt_u750.pt"),
        ("exp_farm15_self", "exploiter", S15_CKPT_ROOT / "exp_farm15_self" / "latest.pt"),
        ("exp_farm15_cross", "exploiter", S15_CKPT_ROOT / "exp_farm15_cross" / "latest.pt"),
    ]
    specs: List[Dict[str, str]] = []
    for nm, role, p in items:
        if not p.is_file():
            raise FileNotFoundError(f"Missing parity anchor checkpoint ({nm}): {p}")
        _assert_canonical_s18_ckpt(p, label=f"parity_anchor:{nm}", require_decoupled=True)
        specs.append({
            "name": nm,
            "role": role,
            "src": str(p.resolve()),
            "expected_sha256": sha256_file(p),
        })
    return specs


def _verify_env() -> str:
    sh = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sh}, expected {EXPECTED_SIM_HASH}")
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for req in (
        REPO_ROOT / OFFSIDE_MAP,
        REPO_ROOT / FORK_ARCHIVE_V4_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V5_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V5_EVAL,
        REPO_ROOT / FORK_ARCHIVE_V13_ANTICROSS_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V14_S13EXP_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V15_ANTICROSS14_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V16_S15EXP_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V18_S17EXP_TRAIN,
        S17_CORE_S18_JSON,
        S17_PAYOFF_CACHE,
        S17_DONE_WAVE_B,
        S16_DONE_WAVE_B,
        S15_DONE_WAVE_B,
        S14_DONE_WAVE_B,
        S13_DONE_WAVE_B,
        S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt",
        S13_CKPT_ROOT / "farm_s13_flagship" / "ckpt_u750.pt",
        S15_CKPT_ROOT / "exp_farm15_self" / "latest.pt",
        S15_CKPT_ROOT / "exp_farm15_cross" / "latest.pt",
        S16_CKPT_ROOT / "farm_s16_flagship" / "ckpt_u750.pt",
        S17_CKPT_ROOT / "farm_s17_wB" / "ckpt_u650.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    _load_core_14_specs()
    _parity_anchor_3_specs()
    return sh


def _hardlink_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.is_file():
        try:
            if os.stat(src).st_ino == os.stat(dst).st_ino:
                return src_sha
        except OSError:
            pass
        if sha256_file(dst) == src_sha:
            try:
                dst.unlink()
                os.link(src, dst)
            except OSError:
                if not dst.is_file():
                    shutil.copy2(src, dst)
            return src_sha
        dst.unlink()
    try:
        os.link(src, dst)
        return src_sha
    except OSError:
        shutil.copy2(src, dst)
        dst_sha = sha256_file(dst)
        if dst_sha != src_sha:
            raise RuntimeError(f"SHA256 mismatch copying {src} -> {dst}")
        return dst_sha


def _prune_ckpt_dir(save_dir: Path, keep_names: Sequence[str]) -> float:
    """Prunes intermediate checkpoints strictly inside `checkpoints_offside_farm_s18/`."""
    if not save_dir.is_dir():
        return 0.0
    if CKPT_ROOT.resolve() not in save_dir.resolve().parents and save_dir.resolve() != CKPT_ROOT.resolve():
        raise RuntimeError(f"Refusing to prune outside {CKPT_ROOT}: {save_dir}")
    keep_set = set(keep_names)
    freed = 0
    for f in save_dir.glob("*.pt*"):
        if f.name not in keep_set:
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError:
                pass
    mb = freed / (1024.0 * 1024.0)
    if mb > 0.1:
        _log(f"[DISK PRUNE] {save_dir.name}: freed {mb:.1f} MB (kept {sorted(keep_set)}, free={_free_gb_c():.2f} GB)")
    return mb


def _run_cmd(cmd: Sequence[str], *, desc: str, log_path: Optional[Path] = None) -> float:
    cmd_list = [str(c) for c in cmd]
    _log(f"[CMD] {desc} (free={_free_gb_c():.2f} GB): {' '.join(cmd_list)}")
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== [{desc}] {' '.join(cmd_list)} ===\n")
            fh.flush()
            proc = subprocess.Popen(
                cmd_list,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                fh.write(line)
                fh.flush()
            rc = proc.wait()
    else:
        rc = subprocess.call(cmd_list, cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    _log(f"[CMD DONE] {desc} -> rc={rc} ({dt:.1f}s, free={_free_gb_c():.2f} GB)")
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {desc}")
    return dt


def _verify_log_marker(log_file: Path, marker: str, label: str, *, required: bool = True) -> bool:
    if not log_file.is_file():
        if required:
            raise FileNotFoundError(f"Training log not found for {label} verification: {log_file}")
        return False
    text = log_file.read_text(encoding="utf-8", errors="replace")
    found = marker in text
    if found:
        for ln in text.splitlines():
            if marker in ln:
                _log(f"[{label} VERIFIED] {log_file.name}: {ln.strip()}")
                break
    elif required:
        raise RuntimeError(f"Expected '{marker}' in {log_file}, but it was NOT found!")
    return found


def _verify_log_absent(log_file: Path, forbidden: str, label: str) -> None:
    if not log_file.is_file():
        raise FileNotFoundError(f"Training log not found for {label} audit: {log_file}")
    text = log_file.read_text(encoding="utf-8", errors="replace")
    if forbidden in text:
        raise RuntimeError(f"FORBIDDEN marker '{forbidden}' found in {log_file} ({label})!")
    _log(f"[{label} VERIFIED] {log_file.name}: '{forbidden}' absent.")


def _inspect_early_stop(latest_pt: Path, log_file: Path) -> Dict[str, Any]:
    ckpt_meta = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
    es_ckpt = bool(ckpt_meta.get("early_stopped", False))
    es_upd = ckpt_meta.get("early_stop_upd")
    es_wr = ckpt_meta.get("early_stop_wr_pct")
    es_streak = ckpt_meta.get("early_stop_streak")
    log_line = None
    if log_file.is_file():
        for ln in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if EARLY_STOP_LOG_MARKER in ln:
                log_line = ln.strip()
                break
    return {
        "early_stopped": bool(es_ckpt or (log_line is not None)),
        "early_stop_upd": int(es_upd) if es_upd is not None else None,
        "early_stop_wr_pct": float(es_wr) if es_wr is not None else None,
        "early_stop_streak": int(es_streak) if es_streak is not None else None,
        "log_line": log_line,
    }


def _has_wait1_false_ckpt(members: Sequence[Mapping[str, Any]]) -> bool:
    for m in members:
        p = Path(str(m.get("league_path") or m["path"]))
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        if not bool(d.get("wait1_only", False)):
            return True
    return False


def _build_exact_weights(all_names: Sequence[str], explicit: Mapping[str, float]) -> Dict[str, float]:
    name_set = set(all_names)
    unknown = [k for k in explicit if k not in name_set]
    if unknown:
        raise ValueError(f"Unknown member(s) in weight spec: {unknown}")
    rem_names = [nm for nm in all_names if nm not in explicit]
    exp_sum = sum(float(v) for v in explicit.values())
    rem_mass = 1.0 - exp_sum
    if rem_mass < -1e-9 or (rem_names and rem_mass <= 1e-12):
        raise ValueError(f"Invalid explicit weight sum {exp_sum:.6f} with {len(rem_names)} remaining members")
    out: Dict[str, float] = {}
    per_rem = rem_mass / float(len(rem_names)) if rem_names else 0.0
    for nm in all_names:
        out[nm] = float(explicit[nm]) if nm in explicit else float(per_rem)
    total = sum(out.values())
    out[all_names[-1]] += (1.0 - total)
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in out.values())
    return out


# =============================================================================
# Evaluation Helpers (Suite with M1b Farm Breakdown + DfaP30 + Shared-Seed M5d)
# =============================================================================

def eval_offside_suite(ckpt_path: Path, tier: str, out_stem: str) -> Dict[str, Any]:
    out_json = LOG_ROOT / f"{out_stem}.json"
    out_md = LOG_ROOT / f"{out_stem}.md"
    out_log = LOG_ROOT / f"{out_stem}.log"
    done_tag = f"eval_{tier}_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[EVAL CACHED] {out_stem} ({tier}) already done.")
        return _read_json(out_json)
    cmd = [
        PY_EXE,
        "scripts/eval_offside_farm_suite.py",
        "--ckpt", str(ckpt_path),
        "--tier", tier,
        "--batch-size", str(SUITE_BATCH_SIZE),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    dt = _run_cmd(cmd, desc=f"eval_offside_farm_suite ({tier}, bs={SUITE_BATCH_SIZE}) {out_stem}", log_path=out_log)
    rep = _read_json(out_json)
    _mark_done(done_tag, {"ckpt": str(ckpt_path), "tier": tier, "out_json": str(out_json), "elapsed_s": round(dt, 1)})
    return rep


def _extract_m1b(m1: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in M1B_TELEM_KEYS:
        val = m1.get(k)
        out[k] = float(val) if val is not None else None
    return out


def _extract_fast_summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    m5_rand = m5["opponents"]["v5_randlock_anchor"]
    m5_tel = m5_rand["telemetry"]
    dfa_tel = m2["dfa_ref"].get("telemetry", {})
    gates = rep["gates"]
    return {
        "fast_passed": int(gates["fast_stop_gate"]["passed_count"]),
        "fast_total": int(gates["fast_stop_gate"]["total_count"]),
        "seed_passed": int(gates["seed_gate"]["passed_count"]),
        "seed_total": int(gates["seed_gate"]["total_count"]),
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "dfa_peak_30_r18": float(dfa_tel["peak_30_plus_r18"]) if dfa_tel.get("peak_30_plus_r18") is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
        "m5_net_brf": float(m5_tel["net_new_42_brf"]),
    }


def _derive_fast_summary_from_full(rep: Mapping[str, Any]) -> Dict[str, Any]:
    """Derives exact fast-gate & seed-gate metrics directly from `--tier full` (zero duplicate eval)."""
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    m5_rand = m5["opponents"]["v5_randlock_anchor"]
    m5_tel = m5_rand["telemetry"]
    dfa_tel = m2["dfa_ref"].get("telemetry", {})

    th_f = GATE_THRESHOLDS["fast"]
    th_s = GATE_THRESHOLDS["seed"]
    m4_top4 = ("exp_r17a_self", "r17_s4_jugg_macro", "r17_s2_jugg_def", "r17_s3_tempo_jugg")
    m4_matches = m4["matches"]
    m4_top4_mean = float(np.mean([float(m4_matches[k]["score_pct"]) for k in m4_top4]))
    m4_farmed_wr = (
        float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0
    )

    fast_checks = [
        float(m1["early_farm_pct"]) >= th_f["early_farm_pct_min"],
        float(m1["max_20_plus"]) >= th_f["max_20_plus_min"],
        float(m1["conv_ratio"]) >= th_f["conv_ratio_min"],
        float(m1["upg_farm_p1"]) >= th_f["upg_farm_p1_min"],
        float(m2["dfa_ref"]["wr_pct"]) >= th_f["dfa_ref_wr_min"],
        float(m2["r13_punisher"]["wr_pct"]) >= th_f["r13_punisher_wr_min"],
        float(m3["matches"]["v4_macro_v1"]["score_pct"]) >= th_f["m3_v4_macro_v1_wr_min"],
        float(m3["matches"]["c3_t128_fork25"]["score_pct"]) >= th_f["m3_c3_t128_fork25_wr_min"],
        m4_top4_mean >= th_f["m4_top4_mean_wr_min"],
        m4_farmed_wr >= th_f["m4_top4_farmed_wr_min"],
        float(m5_rand["score_pct"]) >= th_f["m5_v5_randlock_wr_min"],
    ]
    seed_checks = [
        float(m1["early_farm_pct"]) >= th_s["early_farm_pct_min"],
        float(m1["max_20_plus"]) >= th_s["max_20_plus_min"],
        float(m1["upg_farm_p1"]) >= th_s["upg_farm_p1_min"],
        float(m2["dfa_ref"]["wr_pct"]) >= th_s["dfa_ref_wr_min"],
    ]
    return {
        "derived_from_full": True,
        "fast_passed": int(sum(1 for x in fast_checks if x)),
        "fast_total": len(fast_checks),
        "seed_passed": int(sum(1 for x in seed_checks if x)),
        "seed_total": len(seed_checks),
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "dfa_peak_30_r18": float(dfa_tel["peak_30_plus_r18"]) if dfa_tel.get("peak_30_plus_r18") is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_top4_mean_wr": round(m4_top4_mean, 2),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": m4_farmed_wr,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
        "m5_net_brf": float(m5_tel["net_new_42_brf"]),
    }


def _extract_full_summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    dfa_tel = m2["dfa_ref"].get("telemetry", {})
    gates = rep["gates"]
    m4_mean_skew = float(m4.get("mean_abs_seat_skew_pp", 0.0))
    if "mean_abs_seat_skew_pp" not in m4 and m4.get("matches"):
        m4_mean_skew = round(
            float(np.mean([abs(float(v.get("seat_skew_pp", 0.0))) for v in m4["matches"].values()])), 2
        )
    return {
        "tier1_passed": int(gates["tier1_pass"]["passed_count"]),
        "tier1_total": int(gates["tier1_pass"]["total_count"]),
        "tier2_passed": int(gates["tier2_stretch"]["passed_count"]),
        "tier2_total": int(gates["tier2_stretch"]["total_count"]),
        "tier1_checks": {str(v["name"]): bool(v["passed"]) for v in gates["tier1_pass"]["checks"]},
        "tier1_failed": [
            {"name": str(v["name"]), "actual": v.get("actual"), "threshold": v.get("threshold")}
            for v in gates["tier1_pass"]["checks"] if not bool(v["passed"])
        ],
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "dfa_peak_30_r18": float(dfa_tel["peak_30_plus_r18"]) if dfa_tel.get("peak_30_plus_r18") is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "m5_randlock_m1b": _extract_m1b(m5["opponents"]["v5_randlock_anchor"]["telemetry"]),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "dfa_ref_wdl": f"{m2['dfa_ref']['wins']}-{m2['dfa_ref']['draws']}-{m2['dfa_ref']['losses']}",
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "r13_pun_wdl": f"{m2['r13_punisher']['wins']}-{m2['r13_punisher']['draws']}-{m2['r13_punisher']['losses']}",
        "ten_bot_macro_wr": float(m2["gauntlet_10bot"]["macro_wr_pct"]),
        "ten_bot_worst_wr": float(m2["gauntlet_10bot"]["worst_bot_wr_pct"]),
        "ten_bot_worst_name": str(m2["gauntlet_10bot"]["worst_bot"]),
        "m3a_wr": float(m3["v4_farmers_mean_score_pct"]),
        "m3b_wr": float(m3["v4_rushers_mean_score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m4_max_abs_skew": float(m4["max_abs_seat_skew_pp"]),
        "m4_mean_abs_skew": m4_mean_skew,
        "m5_randlock_wr": float(m5["opponents"]["v5_randlock_anchor"]["score_pct"]),
        "m5_randlock_wdl": f"{m5['opponents']['v5_randlock_anchor']['wins']}-{m5['opponents']['v5_randlock_anchor']['draws']}-{m5['opponents']['v5_randlock_anchor']['losses']}",
        "m5_randlock_ci95": list(m5["opponents"]["v5_randlock_anchor"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_randlock_skew": float(m5["opponents"]["v5_randlock_anchor"].get("seat_skew_pp", 0.0)),
        "m5_c3_wr": float(m5["opponents"]["c3_t256_fork25"]["score_pct"]),
        "m5_c3_wdl": f"{m5['opponents']['c3_t256_fork25']['wins']}-{m5['opponents']['c3_t256_fork25']['draws']}-{m5['opponents']['c3_t256_fork25']['losses']}",
        "m5_c3_ci95": list(m5["opponents"]["c3_t256_fork25"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_c3_skew": float(m5["opponents"]["c3_t256_fork25"].get("seat_skew_pp", 0.0)),
        "m5_r16s6_wr": float(m5["opponents"]["r16_s6_counter_b"]["score_pct"]),
        "m5_r16s6_wdl": f"{m5['opponents']['r16_s6_counter_b']['wins']}-{m5['opponents']['r16_s6_counter_b']['draws']}-{m5['opponents']['r16_s6_counter_b']['losses']}",
        "m5_r16s6_ci95": list(m5["opponents"]["r16_s6_counter_b"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_r16s6_skew": float(m5["opponents"]["r16_s6_counter_b"].get("seat_skew_pp", 0.0)),
        "m5_mean_abs_skew": float(m5["mean_abs_seat_skew_pp"]),
    }


@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int,
    batch_size: int = 200,
) -> Dict[str, Any]:
    out_json = M5D_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"m5d_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[M5d CACHED] {out_stem} already done.")
        return _read_json(out_json)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    subject = load_v5_policy(
        str(ckpt_path),
        label_override=out_stem,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=False,
    )
    assert not bool(subject.meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 18 M5d: {ckpt_path}"
    place_mode = str(subject.model.spatial_arch)

    n_even = max(2, int(n_games) - (int(n_games) % 2))
    snaps, _ = select_stratified_fork_snaps(str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL), n_even, seed=seed)
    eff_games = len(snaps)
    eff_batch = max(1, min(int(batch_size), eff_games))

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 131 + 17) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, H2H_FRAME_SKIP, H2H_MAX_TICKS, int(bot_mode), 0.0, False,
        [OFFSIDE_MAP], 0, True, False, env_seed,
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    runner = V5PolicyRunner(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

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
    mids_np = np.zeros((eff_batch,), dtype=np.int64)

    store = GameTelemetryStore.allocate(eff_games)
    max_steps = (H2H_MAX_TICKS // max(H2H_FRAME_SKIP, 1)) + 16
    cursor = 0

    while cursor < eff_games:
        take = min(eff_batch, eff_games - cursor)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
        )
        for i in range(take):
            env.restore_env(i, snaps[cursor + i])
        env.extract_obs_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
        )
        aw_np.fill(1)
        for i in range(take):
            rnd_np[i] = int(getattr(snaps[cursor + i], "round", 18))
        h, z_gpu = runner.init_hidden(eff_batch)
        tracker = BatchFarmTracker(eff_batch, take)

        for step_i in range(max_steps):
            if tracker.finished.all():
                break
            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_src = cand_np if place_mode == "oracle_ptr" else cb_np
            pb_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            snap = tracker.observe_pre_action(obs_priv_g, rnd_np, step_i)
            at_np, a1_np, a2_np, h, _ = runner.act(
                env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, False,
                probe_r14_active_mask=None,
            )
            tracker.record_actions(snap, aw_bool, at_np, a1_np)

            env.step_v5_into_bf16(
                at_np, a1_np, a2_np, None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
            )
            done_mask = done_np > 0.5
            if done_mask.any():
                tracker.commit_done(done_mask, win_np, rnd_np, store, cursor, subject_is_p0=True)
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        cursor += take

    wdl = summarize_wdl_scores(store.outcomes, n_boot=5000, boot_seed=seed + int(bot_mode))
    telem = summarize_telemetry(store)
    n_pairs = eff_games // 2
    scores_all = np.where(store.outcomes > 0, 1.0, np.where(store.outcomes == 0, 0.5, 0.0))
    base_scores = scores_all[0 : 2 * n_pairs : 2]
    twin_scores = scores_all[1 : 2 * n_pairs : 2]
    mean_p = float((0.5 * (base_scores + twin_scores)).mean())
    ci_lo_p, ci_hi_p, _ = paired_bootstrap_ci(base_scores, twin_scores, n_boot=5000, seed=seed + 77)
    base_wr = 100.0 * float(base_scores.mean())
    twin_wr = 100.0 * float(twin_scores.mean())
    skew_pp = round(base_wr - twin_wr, 2)

    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": str(subject.meta.get("tower_encoder_mode", "flat")),
        "archive": FORK_ARCHIVE_V5_EVAL,
        "shared_seed": int(seed),
        "bot_label": bot_label,
        "bot_mode": int(bot_mode),
        "games": eff_games,
        "pairs": n_pairs,
        "wins": int(wdl["wins"]),
        "draws": int(wdl["draws"]),
        "losses": int(wdl["losses"]),
        "wdl": f"{wdl['wins']}-{wdl['draws']}-{wdl['losses']}",
        "wr_pct": round(100.0 * mean_p, 2),
        "paired_ci95_pct": [round(100.0 * ci_lo_p, 2), round(100.0 * ci_hi_p, 2)],
        "base_wr_pct": round(base_wr, 2),
        "twin_wr_pct": round(twin_wr, 2),
        "seat_skew_pp": skew_pp,
        "telemetry": telem,
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, res)
    _mark_done(done_tag, {"out_json": str(out_json), "wr_pct": res["wr_pct"], "gz_per_g": telem["gz_per_g"], "shared_seed": int(seed)})
    _log(
        f"[M5d {out_stem}] vs {bot_label}(m={bot_mode}, shared_seed={seed}, {eff_games}g): "
        f"{res['wdl']} ({res['wr_pct']:.2f}%, CI95=[{res['paired_ci95_pct'][0]:.1f},{res['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={skew_pp:+.2f}pp) | GZ={telem['gz_per_g']:.2f}/g SMFC={telem['smfc_per_g']:.2f}/g "
        f"Peak30={telem['peak_30_plus_r18']} Peak42={telem['peak_42_brf_r22']} NetBRF={telem['net_new_42_brf']:.3f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _run_full_audit_bundle(
    label: str,
    ckpt: Path,
    stem: str,
    tail_base_max_20_plus: Optional[float],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[float]]:
    rep = eval_offside_suite(ckpt, "full", stem)
    fs = _extract_full_summary(rep)
    fast_derived = _derive_fast_summary_from_full(rep)
    tail_drift_pct: Optional[float] = None
    if tail_base_max_20_plus is not None:
        m20_base = max(float(tail_base_max_20_plus), 1e-6)
        tail_drift_pct = round(100.0 * (float(fs["max_20_plus"]) - m20_base) / m20_base, 2)

    m1b = fs["m1b"]
    drift_s = f" (drift={tail_drift_pct:+.1f}%)" if tail_drift_pct is not None else ""
    _log(
        f"[FULL AUDIT {label}] Tier1={fs['tier1_passed']}/{fs['tier1_total']} "
        f"Tier2={fs['tier2_passed']}/{fs['tier2_total']} | "
        f"DerivedFast={fast_derived['fast_passed']}/{fast_derived['fast_total']} | "
        f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.3f}{drift_s} "
        f"Conv={fs['conv_ratio']:.3f} UpgP1={fs['upg_farm_p1']:.3f} 1st20={fs['first_20_r']:.2f}R "
        f"Peak30|R18+={fs['peak_30_r18']:.3f} DfaP30={fs['dfa_peak_30_r18']:.3f} | "
        f"M1b: w01_11={m1b['upg_f_wasted_01_11']} w21_31={m1b['upg_f_wasted_21_31']} "
        f"strand={m1b['stranded_x1_frac']} VB={m1b['upg_f_vb_x2']} Bank={m1b['upg_f_bank_x3']} "
        f"BIA={m1b['upg_f_bia_x4']} CB={m1b['collect_bank_cnt']}(fill={m1b['collect_bank_mean_fill']}) "
        f"BRF41/42={m1b['upg_f_brf_41']}/{m1b['upg_f_brf_42']} | "
        f"M4={fs['m4_mean_wr']:.2f}% (WR|F={fs['m4_farmed_wr']:.2f}%, Rate={fs['m4_farmed_rate']:.1f}%, "
        f"MaxSkew={fs['m4_max_abs_skew']:.2f}pp, MeanSkew={fs['m4_mean_abs_skew']:.2f}pp) | "
        f"M5={fs['m5_randlock_wr']:.1f}/{fs['m5_c3_wr']:.1f}% | "
        f"10Bot={fs['ten_bot_macro_wr']:.2f}% (Worst={fs['ten_bot_worst_wr']:.2f}% {fs['ten_bot_worst_name']})"
    )
    if fs["tier1_failed"]:
        _log(f"  [TIER-1 FAILED ({len(fs['tier1_failed'])})]: {fs['tier1_failed']}")

    # Shared deterministic M5d seeds across ALL Stage-18 agents!
    m5d_dfa = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem=f"{label}_m5d_dfaref_200g", seed=M5D_SEED_DFAREF,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=M5D_SEED_GRANDMASTER,
    )
    m5d_sum = {
        "dfaref_200g": {
            "shared_seed": M5D_SEED_DFAREF,
            "wdl": m5d_dfa["wdl"], "wr_pct": m5d_dfa["wr_pct"],
            "paired_ci95_pct": m5d_dfa["paired_ci95_pct"], "seat_skew_pp": m5d_dfa["seat_skew_pp"],
            "gz_per_g": m5d_dfa["telemetry"]["gz_per_g"], "smfc_per_g": m5d_dfa["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_dfa["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_dfa["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_dfa["telemetry"]["net_new_42_brf"],
            "m1b": _extract_m1b(m5d_dfa["telemetry"]),
        },
        "grandmaster_200g": {
            "shared_seed": M5D_SEED_GRANDMASTER,
            "wdl": m5d_gm["wdl"], "wr_pct": m5d_gm["wr_pct"],
            "paired_ci95_pct": m5d_gm["paired_ci95_pct"], "seat_skew_pp": m5d_gm["seat_skew_pp"],
            "gz_per_g": m5d_gm["telemetry"]["gz_per_g"], "smfc_per_g": m5d_gm["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_gm["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_gm["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_gm["telemetry"]["net_new_42_brf"],
            "m1b": _extract_m1b(m5d_gm["telemetry"]),
        },
    }
    return fs, fast_derived, m5d_sum, tail_drift_pct


# =============================================================================
# Payoff Matrix Cache, League Population & Exact LP Utilities
# =============================================================================

def _populate_league(members: Sequence[Mapping[str, Any]], dst_dir: Path, *, clean: bool = True) -> List[Dict[str, Any]]:
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pop: List[Dict[str, Any]] = []
    for m in members:
        nm = str(m["name"])
        if nm.startswith("farm_s9_") or nm in RETIRED_DEFENDER_NAMES:
            raise RuntimeError(f"Excluded agent leaked into Stage-18 league: {nm}")
        src = Path(str(m.get("src") or m["path"]))
        _assert_unmasked_ckpt(src, label=nm)
        dst = dst_dir / f"{nm}.pt"
        digest = _hardlink_or_copy(src, dst)
        exp_sha = m.get("expected_sha256")
        if exp_sha and digest != str(exp_sha):
            raise RuntimeError(f"Core SHA256 mismatch for {nm}: got {digest}, expected {exp_sha}")
        pop.append({
            "name": nm,
            "role": str(m["role"]),
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_s17_cache_for_core(
    members: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S17_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members]
    imported = 0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            sa, sb = shas[i], shas[j]
            if dst_cache.has(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            r_ab = src_cache.get(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            r_ba = src_cache.get(sb, sa, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if r_ab is not None and r_ba is not None:
                dst_cache.put_symmetric_pair(
                    sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    r_ab, r_ba, auto_save=False,
                )
                imported += 1
    dst_cache.save()
    return imported


def _ensure_league_core_14_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    specs_14 = _load_core_14_specs()
    pop_14 = _populate_league(specs_14, LEAGUE_CORE_14_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s17_cache_for_core(pop_14, cache, sim_hash)
    if n_imp > 0:
        _log(f"[Core 14] Imported {n_imp} verified 400g core pairs from Stage-17 payoff cache.")
    shas_14 = [m["sha256"] for m in pop_14]
    miss = cache.missing_pairs(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Expected 0 missing pairs in lossless 14x14 core (91/91), got {len(miss)}!")
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_14 = cache.build_cells_map(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_14, cache, M_14, cells_14


def _ensure_league_flagship_17(
    pop_14: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Dedicated 17-agent Parity-Matched Flagship training league (`checkpoints_offside_farm_s18/league_flagship_s18/`):
    14 core agents + 3 parity anchors (`farm_s13_flagship`, `exp_farm15_self`, `exp_farm15_cross`),
    verifying ALL 17 have `forbid_subbrf_farm_p2 == False`!
    """
    specs_17 = [
        {"name": m["name"], "role": m["role"], "src": m["path"], "expected_sha256": m["sha256"]}
        for m in pop_14
    ] + _parity_anchor_3_specs()
    pop_17_flag = _populate_league(specs_17, LEAGUE_FLAGSHIP_S18_DIR, clean=False)
    n_checked = _assert_league_all_unmasked(LEAGUE_FLAGSHIP_S18_DIR)
    assert n_checked == 17, f"Expected 17 checkpoints in league_flagship_s18, got {n_checked}"
    return pop_17_flag


def _export_train_meta(
    pop: Sequence[Mapping[str, Any]],
    M: np.ndarray,
    cells: Mapping[Any, Any],
    weights_by_name: Mapping[str, float],
    out_path: Path,
    phase: str,
    sim_hash: str,
) -> Path:
    names = [str(m["name"]) for m in pop]
    w_arr = np.array([float(weights_by_name[nm]) for nm in names], dtype=np.float64)
    assert abs(float(w_arr.sum()) - 1.0) < 1e-9, f"{phase} weights sum={w_arr.sum()}"
    assert np.all(w_arr > 0.0), f"{phase} has non-positive weight"
    eff_sup = float(1.0 / np.sum(np.square(w_arr)))
    export_v5_payoff_json(
        out_path,
        names,
        w_arr,
        M,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "explicit_stage18_train_meta",
            "paths": {str(m["name"]): str(m["league_path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "eff_support": round(eff_sup, 4),
        },
    )
    _log(
        f"[{phase}] N={len(names)} sum={w_arr.sum():.6f} eff_sup={eff_sup:.2f} | "
        + ", ".join(f"{nm}={100.0 * weights_by_name[nm]:.2f}%" for nm in names if weights_by_name[nm] >= 0.015)
    )
    return out_path


def _import_core_m4_from_full_eval(
    subject_sha: str,
    full_eval_json: Path,
    core_shas_by_name: Mapping[str, str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    data = _read_json(full_eval_json)
    matches = data["modules"]["m4_v5_gauntlet"]["matches"]
    imported = 0
    for opp_name, opp_sha in core_shas_by_name.items():
        if opp_name not in matches:
            continue
        m = matches[opp_name]
        w, d, l = int(m["wins"]), int(m["draws"]), int(m["losses"])
        if (w + d + l) != H2H_GAMES:
            raise ValueError(f"Expected {H2H_GAMES}g for {opp_name}, got {w + d + l}")
        tel = m.get("telemetry", {})
        ci = m.get("paired_ci95_pct") or m.get("wilson_ci95_pct") or [0.0, 100.0]
        rec_ab = {
            "w": w, "d": d, "l": l,
            "score": round(float(m["score_pct"]) / 100.0, 6),
            "ci_lo": round(float(ci[0]) / 100.0, 6),
            "ci_hi": round(float(ci[1]) / 100.0, 6),
            "avg_r": float(tel.get("avg_round", 0.0)),
            "r20_pct": float(tel.get("r20_pct", 0.0)),
            "upg_farm_p1": float(tel.get("upg_farm_p1", 0.0)),
            "net_max_20": float(tel.get("max_20_plus", 0.0)),
            "a_as_p0_wr_pct": float(m.get("as_p0_wr_pct", m["score_pct"])),
            "a_as_p1_wr_pct": float(m.get("as_p1_wr_pct", m["score_pct"])),
            "seat_skew_pp": float(m.get("seat_skew_pp", 0.0)),
            "seat_skew_z": float(m.get("seat_skew_z", 0.0)),
        }
        if "pair_scores" in m and m["pair_scores"]:
            rec_ab["seed_scores"] = list(m["pair_scores"])
        cache.put_symmetric_pair(
            subject_sha, opp_sha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=False,
        )
        imported += 1
    cache.save()
    if imported > 0:
        _log(f"[M4 IMPORT] Imported {imported} core 400g M4 pairs from {full_eval_json.name} (zero recompute).")
    return imported


def _eval_h2h_pairs_inproc(
    population: Sequence[Mapping[str, Any]],
    pairs: Sequence[Tuple[int, int]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int,
    use_cuda_graph: bool = True,
) -> int:
    if not pairs:
        return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    needed = sorted({idx for pair in pairs for idx in pair})
    loaded: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    for idx in needed:
        mem = population[idx]
        p = Path(str(mem.get("league_path") or mem["path"]))
        model, meta = _load_v5_for_eval(
            p, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
        )
        assert not bool(meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 18 H2H: {mem['name']}"
        loaded[idx] = (model, meta)

    PAIR_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    done_cnt = 0
    for k_idx, (i, j) in enumerate(pairs, 1):
        ma, mb = population[i], population[j]
        na, nb = str(ma["name"]), str(mb["name"])
        model_a, meta_a = loaded[i]
        model_b, meta_b = loaded[j]
        pair_seed = int(seed_base + i * 100 + j)
        t0 = time.perf_counter()
        common_kwargs = dict(
            z_a=str(meta_a.get("strategy_z", "")),
            z_b=str(meta_b.get("strategy_z", "")),
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=False,
            forbid_subbrf_farm_p2_b=False,
            disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
            wait1_only_a=bool(meta_a.get("wait1_only", False)),
            wait1_only_b=bool(meta_b.get("wait1_only", False)),
            seed=pair_seed,
        )
        res = evaluate_v5_h2h_pair(
            model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
            H2H_GAMES, H2H_BATCH_SIZE, H2H_FRAME_SKIP, H2H_MAX_TICKS,
            False, sim2real_mask, device, amp_dtype,
            use_cuda_graph=use_cuda_graph,
            **common_kwargs,
        )
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        rec_ab = {
            "w": int(res["a_wins"]), "d": int(res["draws"]), "l": int(res["b_wins"]),
            "score": round(float(res["wr_pct"]) / 100.0, 6),
            "ci_lo": round(float(res["paired_ci_lo_pct"]) / 100.0, 6),
            "ci_hi": round(float(res["paired_ci_hi_pct"]) / 100.0, 6),
            "avg_r": float(res["avg_round"]),
            "r20_pct": float(res["r20_pct"]),
            "upg_farm_p1": 0.0, "net_max_20": 0.0,
            "seed_scores": list(res["pair_scores"]),
            "a_as_p0_wr_pct": float(res["a_as_p0_wr_pct"]),
            "a_as_p1_wr_pct": float(res["a_as_p1_wr_pct"]),
            "seat_skew_pp": float(res["seat_skew_pp"]),
            "seat_skew_z": float(res["seat_skew_z"]),
        }
        cache.put_symmetric_pair(
            str(ma["sha256"]), str(mb["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=True,
        )
        _write_json_atomic(
            PAIR_EVAL_DIR / f"{tag_prefix}_{na}_vs_{nb}.json",
            {
                "timestamp_utc": _utc_now(),
                "a": na, "b": nb, "a_sha256": str(ma["sha256"]), "b_sha256": str(mb["sha256"]),
                "a_tower_encoder_mode": str(meta_a.get("tower_encoder_mode", "flat")),
                "b_tower_encoder_mode": str(meta_b.get("tower_encoder_mode", "flat")),
                "a_forbid_subbrf_farm_p2": False,
                "b_forbid_subbrf_farm_p2": False,
                "seed": pair_seed, "sim_hash": sim_hash, "mask_version": V5_MASK_VERSION, "result": res,
            },
        )
        _log(
            f"[H2H:{tag_prefix} {k_idx:2d}/{len(pairs)}] {na} vs {nb}: "
            f"{res['a_wins']}-{res['draws']}-{res['b_wins']} ({res['wr_pct']:.2f}%, "
            f"paired95=[{res['paired_ci_lo_pct']:.1f},{res['paired_ci_hi_pct']:.1f}]%, "
            f"skew={res['seat_skew_pp']:+.2f}pp, avgR={res['avg_round']:.2f}, {dt:.1f}s)"
        )
        done_cnt += 1

    loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return done_cnt


def _eval_missing_h2h_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int,
    max_pairs_per_worker: int = 12,
    explicit_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> int:
    shas = [str(m["sha256"]) for m in population]
    if explicit_pairs is not None:
        missing = [
            (int(i), int(j)) for i, j in explicit_pairs
            if int(i) != int(j)
            and not cache.has(
                shas[int(i)], shas[int(j)], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END
            )
        ]
    else:
        missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if not missing:
        _log(f"[H2H:{tag_prefix}] 0 missing pairs (all cached).")
        return 0

    _log(
        f"[H2H:{tag_prefix}] Evaluating {len(missing)} missing 400g paired-seed mirrored Offside pairs on GPU "
        f"(isolated CUDA Graph worker chunks of <= {max_pairs_per_worker} pairs)..."
    )
    job_path = LOG_ROOT / f"_h2h_worker_{tag_prefix}.json"
    total_target = len(missing)

    for chunk_idx in range(0, len(missing), max_pairs_per_worker):
        chunk = missing[chunk_idx : chunk_idx + max_pairs_per_worker]
        payload = {
            "population": [dict(m) for m in population],
            "pairs": [[int(i), int(j)] for i, j in chunk],
            "sim_hash": sim_hash,
            "tag_prefix": tag_prefix,
            "seed_base": int(seed_base),
            "use_cuda_graph": True,
        }
        _write_json_atomic(job_path, payload)
        cmd = [PY_EXE, "scripts/run_offside_farm_stage18.py", "--h2h-worker-json", str(job_path)]
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
        cache.load()
        if rc != 0:
            rem = [
                (i, j) for i, j in chunk
                if not cache.has(
                    shas[i], shas[j], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END
                )
            ]
            if rem:
                _log(
                    f"[H2H:{tag_prefix} WARN] CUDA Graph worker chunk exited rc={rc}; "
                    f"retrying {len(rem)} remaining pair(s) in fresh eager worker..."
                )
                payload["pairs"] = [[int(i), int(j)] for i, j in rem]
                payload["use_cuda_graph"] = False
                _write_json_atomic(job_path, payload)
                rc2 = subprocess.call(cmd, cwd=str(REPO_ROOT))
                cache.load()
                if rc2 != 0:
                    raise RuntimeError(f"H2H eager fallback worker failed (rc={rc2}) on {tag_prefix}")
    try:
        if job_path.is_file():
            job_path.unlink()
    except OSError:
        pass
    if explicit_pairs is not None:
        still_missing = [
            (int(i), int(j)) for i, j in explicit_pairs
            if int(i) != int(j)
            and not cache.has(
                shas[int(i)], shas[int(j)], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END
            )
        ]
    else:
        still_missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if still_missing:
        raise RuntimeError(f"H2H:{tag_prefix} still has {len(still_missing)} missing pairs after worker chunks!")
    return total_target


def _build_rectangular_payoff_matrix(
    row_pop: Sequence[Mapping[str, Any]],
    col_pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> np.ndarray:
    """
    Builds exact `(len(row_pop), len(col_pop))` payoff matrix `M[r, c] = WR(row_pop[r] vs col_pop[c])`.
    Diagonal (same sha256) is 0.5; raises if any off-diagonal cell is missing from cache.
    """
    nr, nc = len(row_pop), len(col_pop)
    M = np.full((nr, nc), 0.5, dtype=np.float64)
    for r in range(nr):
        r_sha = str(row_pop[r]["sha256"])
        for c in range(nc):
            c_sha = str(col_pop[c]["sha256"])
            if r_sha == c_sha:
                M[r, c] = 0.5
                continue
            rec = cache.get(r_sha, c_sha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if rec is None:
                raise RuntimeError(
                    f"Missing rectangular payoff cell: ({row_pop[r]['name']} vs {col_pop[c]['name']})"
                )
            M[r, c] = float(rec["score"])
    return M


def _read_cached_h2h_summary(
    subject_sha: str,
    pop: Sequence[Mapping[str, Any]],
    opp_names: Sequence[str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> Dict[str, Dict[str, Any]]:
    sha_by_name = {str(m["name"]): str(m["sha256"]) for m in pop}
    out: Dict[str, Dict[str, Any]] = {}
    for onm in opp_names:
        osha = sha_by_name.get(onm)
        if not osha or osha == subject_sha:
            continue
        rec = cache.get(subject_sha, osha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
        if rec is None:
            continue
        out[onm] = {
            "wdl": f"{int(rec['w'])}-{int(rec['d'])}-{int(rec['l'])}",
            "wr_pct": round(100.0 * float(rec["score"]), 2),
            "paired_ci95_pct": [round(100.0 * float(rec["ci_lo"]), 2), round(100.0 * float(rec["ci_hi"]), 2)],
            "seat_skew_pp": round(float(rec.get("seat_skew_pp", 0.0)), 2),
        }
    return out


# =============================================================================
# Unified Stage-18 Anti-Clone Selector v3
# (Explicit Lineage Guard + r_ff <= 0.85/0.88 + Non-Free-Rider Cross-Archetype
#  Dual-Defender Merit + Tightened tau_self/tau_cross + Zero Band Inversion +
#  Pass 2 Dominant-Champion Safety Net + Zero R1.5 Blind Spot!)
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations_full(
    M: np.ndarray,
    col_names: Sequence[str],
    targets: Sequence[str],
    defender_names: Sequence[str],
) -> Dict[str, Any]:
    """
    Stage-18 Full-Matrix Correlation Hygiene (supports square 17x17 AND rectangular 20x18 / 19x17!):
    Computes Pearson `r_full` over ALL rows (`1.0 - M[:, c]` = agent `c`'s win-rate profile
    against ALL `M.shape[0]` opponents).
    """
    n_opponents = int(M.shape[0])
    def_set = set(defender_names)
    pairs: Dict[str, float] = {}
    vals: List[float] = []
    ff_vals: List[float] = []
    dd_vals: List[float] = []
    fd_vals: List[float] = []
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            na, nb = targets[i], targets[j]
            ia, ib = col_names.index(na), col_names.index(nb)
            va = 1.0 - M[:, ia]
            vb = 1.0 - M[:, ib]
            r = _pearson_r(va, vb)
            pairs[f"{na}__vs__{nb}"] = round(r, 4)
            vals.append(r)
            a_def = na in def_set
            b_def = nb in def_set
            if a_def and b_def:
                dd_vals.append(r)
            elif (not a_def) and (not b_def):
                ff_vals.append(r)
            else:
                fd_vals.append(r)
    return {
        "n_baselines": n_opponents,
        "pairs": pairs,
        "mean_r": round(float(np.mean(vals)) if vals else 0.0, 4),
        "mean_abs_r": round(float(np.mean([abs(v) for v in vals])) if vals else 0.0, 4),
        "max_r": round(float(np.max(vals)) if vals else 0.0, 4),
        "min_r": round(float(np.min(vals)) if vals else 0.0, 4),
        "max_r_farm_farm": round(float(np.max(ff_vals)) if ff_vals else -1.0, 4),
        "max_r_def_def": round(float(np.max(dd_vals)) if dd_vals else -1.0, 4),
        "max_r_farm_def": round(float(np.max(fd_vals)) if fd_vals else -1.0, 4),
    }


def _solve_bounded_box_minimax_lp(
    M: np.ndarray,
    subset_indices: Sequence[int],
    col_names: Sequence[str],
    *,
    row_names: Optional[Sequence[str]] = None,
    min_w_vec: Sequence[float],
    max_w_vec: Sequence[float],
    group_bounds: Sequence[Tuple[Sequence[int], Optional[float], Optional[float]]] = (),
    max_self_dom: Optional[float] = None,
    max_self_dom_vec: Optional[Sequence[float]] = None,
    dom_champ_idx: Optional[int] = None,
    cross_row_indices: Optional[Sequence[int]] = None,
    max_cross_dom: Optional[float] = None,
    cross_eval_indices: Optional[Sequence[int]] = None,
    extra_att_cap: Optional[Tuple[Sequence[int], float]] = None,
    attacker_indices: Optional[Sequence[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Solves exact bounded minimax LP over column `subset_indices` `S` on rectangular `(n_rows, n_cols)`
    payoff matrix `M` (where rows `0..n_cols-1` match `col_names`) with explicit:
      - `M[A, S] p <= v * 1`                     (verified `2.0 + base_att` shifted sign!)
      - `M[S, S] p <= sd_cap_arr`                (uniform OR split `self_dom` rows for Pass 2!)
      - `M[C, S] p <= max_cross_dom * 1`         (cross-dominance guard)
      - `M[E, S] p <= extra_att_cap * 1`         (optional R1.5 belt-and-suspenders guard)
      - `sum(p) = 1`, `lb <= p <= ub`, `group_bounds`
    """
    S = [int(i) for i in subset_indices]
    ns = len(S)
    n_rows, n_cols = int(M.shape[0]), int(M.shape[1])
    r_names = list(col_names) if row_names is None else [str(x) for x in row_names]
    assert len(r_names) == n_rows
    assert len(col_names) == n_cols

    A_idx = list(range(n_rows)) if attacker_indices is None else [int(i) for i in attacker_indices]
    na = len(A_idx)
    if ns == 0 or na == 0:
        return None

    lb = np.array([float(x) for x in min_w_vec], dtype=np.float64)
    ub = np.array([float(x) for x in max_w_vec], dtype=np.float64)
    cap_q = ub - lb
    if np.any(cap_q < -1e-9):
        return None
    cap_q = np.maximum(cap_q, 0.0)
    rem_sum = 1.0 - float(lb.sum())
    if rem_sum < -1e-9 or rem_sum > float(cap_q.sum()) + 1e-9:
        return None

    extra_rows: List[Tuple[List[int], float, float]] = []
    for g_indices, g_lo, g_hi in group_bounds:
        g_set = set(int(i) for i in g_indices)
        g_loc = [k for k, g in enumerate(S) if g in g_set]
        lb_g = float(sum(lb[k] for k in g_loc))
        cap_g = float(sum(cap_q[k] for k in g_loc))
        if g_lo is not None:
            q_lo = float(g_lo) - lb_g
            if q_lo > cap_g + 1e-9:
                return None
            if q_lo > 1e-12:
                if not g_loc:
                    return None
                extra_rows.append((g_loc, -1.0, q_lo))
        if g_hi is not None:
            q_hi = float(g_hi) - lb_g
            if q_hi < -1e-9:
                return None
            if q_hi < min(rem_sum, cap_g) - 1e-12 and g_loc:
                extra_rows.append((g_loc, 1.0, max(0.0, q_hi)))

    M_SS = M[np.ix_(S, S)].astype(np.float64)
    sd_cap_arr: Optional[np.ndarray] = None
    if max_self_dom_vec is not None:
        assert len(max_self_dom_vec) == ns
        sd_cap_arr = np.array([float(x) for x in max_self_dom_vec], dtype=np.float64)
    elif max_self_dom is not None:
        sd_cap_arr = np.full((ns,), float(max_self_dom), dtype=np.float64)

    n_sd = 0
    sd_rhs = np.zeros((0,), dtype=np.float64)
    if sd_cap_arr is not None:
        base_sd = M_SS @ lb
        raw_sd_rhs = sd_cap_arr - base_sd
        if np.any(raw_sd_rhs < -1e-9):
            return None
        sd_rhs = np.maximum(raw_sd_rhs, 0.0)
        n_sd = ns

    C_idx = [int(i) for i in (cross_row_indices or ())]
    n_cd = 0
    M_CS = np.zeros((0, ns), dtype=np.float64)
    cd_rhs = np.zeros((0,), dtype=np.float64)
    if max_cross_dom is not None and C_idx:
        M_CS = M[np.ix_(C_idx, S)].astype(np.float64)
        base_cd = M_CS @ lb
        raw_cd_rhs = float(max_cross_dom) - base_cd
        if np.any(raw_cd_rhs < -1e-9):
            return None
        cd_rhs = np.maximum(raw_cd_rhs, 0.0)
        n_cd = len(C_idx)

    n_ec = 0
    E_idx: List[int] = []
    M_ES = np.zeros((0, ns), dtype=np.float64)
    ec_rhs = np.zeros((0,), dtype=np.float64)
    ec_cap_val: Optional[float] = None
    if extra_att_cap is not None and extra_att_cap[0]:
        E_idx = [int(i) for i in extra_att_cap[0]]
        ec_cap_val = float(extra_att_cap[1])
        M_ES = M[np.ix_(E_idx, S)].astype(np.float64)
        base_ec = M_ES @ lb
        raw_ec_rhs = ec_cap_val - base_ec
        if np.any(raw_ec_rhs < -1e-9):
            return None
        ec_rhs = np.maximum(raw_ec_rhs, 0.0)
        n_ec = len(E_idx)

    M_AS = M[np.ix_(A_idx, S)].astype(np.float64)
    base_att = M_AS @ lb
    n_extra = len(extra_rows)
    n_vars = ns + 1 + na + ns + n_extra + n_sd + n_cd + n_ec
    n_rows_lp = na + 1 + ns + n_extra + n_sd + n_cd + n_ec

    c = np.zeros((n_vars,), dtype=np.float64)
    c[ns] = 1.0
    A_eq = np.zeros((n_rows_lp, n_vars), dtype=np.float64)
    b_eq = np.zeros((n_rows_lp,), dtype=np.float64)

    A_eq[:na, :ns] = -M_AS
    A_eq[:na, ns] = 1.0
    A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
    b_eq[:na] = 2.0 + base_att

    A_eq[na, :ns] = 1.0
    b_eq[na] = max(0.0, rem_sum)

    A_eq[na + 1 : na + 1 + ns, :ns] = np.eye(ns, dtype=np.float64)
    A_eq[na + 1 : na + 1 + ns, ns + 1 + na : ns + 1 + na + ns] = np.eye(ns, dtype=np.float64)
    b_eq[na + 1 : na + 1 + ns] = cap_q

    row_cur = na + 1 + ns
    var_cur = ns + 1 + na + ns
    for g_loc, slack_sign, rhs in extra_rows:
        for k in g_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = slack_sign
        b_eq[row_cur] = rhs
        row_cur += 1
        var_cur += 1

    if n_sd > 0:
        A_eq[row_cur : row_cur + n_sd, :ns] = M_SS
        A_eq[row_cur : row_cur + n_sd, var_cur : var_cur + n_sd] = np.eye(n_sd, dtype=np.float64)
        b_eq[row_cur : row_cur + n_sd] = sd_rhs
        row_cur += n_sd
        var_cur += n_sd

    if n_cd > 0:
        A_eq[row_cur : row_cur + n_cd, :ns] = M_CS
        A_eq[row_cur : row_cur + n_cd, var_cur : var_cur + n_cd] = np.eye(n_cd, dtype=np.float64)
        b_eq[row_cur : row_cur + n_cd] = cd_rhs
        row_cur += n_cd
        var_cur += n_cd

    if n_ec > 0:
        A_eq[row_cur : row_cur + n_ec, :ns] = M_ES
        A_eq[row_cur : row_cur + n_ec, var_cur : var_cur + n_ec] = np.eye(n_ec, dtype=np.float64)
        b_eq[row_cur : row_cur + n_ec] = ec_rhs
        row_cur += n_ec
        var_cur += n_ec

    sol = _simplex_min_lp(c, A_eq, b_eq)
    if sol is None:
        return None

    q = np.clip(sol[:ns], 0.0, cap_q)
    p_sub = lb + q
    s_p = float(p_sub.sum())
    if s_p <= 1e-12:
        return None
    p_sub /= s_p
    if np.any(p_sub > ub + 1e-5) or np.any(p_sub < lb - 1e-5):
        return None
    for g_indices, g_lo, g_hi in group_bounds:
        g_set = set(int(i) for i in g_indices)
        g_share = float(sum(p_sub[k] for k, g in enumerate(S) if g in g_set))
        if g_lo is not None and g_share < float(g_lo) - 1e-5:
            return None
        if g_hi is not None and g_share > float(g_hi) + 1e-5:
            return None

    sd_wrs = M_SS @ p_sub
    sd_worst_loc = int(np.argmax(sd_wrs))
    self_dom_val = float(sd_wrs[sd_worst_loc])
    if sd_cap_arr is not None and np.any(sd_wrs > sd_cap_arr + 1e-4):
        return None

    peer_locs = [k for k, g in enumerate(S) if dom_champ_idx is None or g != int(dom_champ_idx)]
    if peer_locs:
        peer_best_loc = max(peer_locs, key=lambda k: float(sd_wrs[k]))
        peer_sd_val = float(sd_wrs[peer_best_loc])
        peer_sd_member = str(col_names[S[peer_best_loc]])
    else:
        peer_sd_val = self_dom_val
        peer_sd_member = str(col_names[S[sd_worst_loc]])

    if n_cd > 0 and max_cross_dom is not None:
        cd_chk = M_CS @ p_sub
        if float(np.max(cd_chk)) > float(max_cross_dom) + 1e-4:
            return None

    if n_ec > 0 and ec_cap_val is not None:
        ec_chk = M_ES @ p_sub
        if float(np.max(ec_chk)) > ec_cap_val + 1e-4:
            return None

    eval_c_idxs = [int(i) for i in (cross_eval_indices if cross_eval_indices is not None else C_idx)]
    if eval_c_idxs:
        eval_c_wrs = M[np.ix_(eval_c_idxs, S)].astype(np.float64) @ p_sub
        cd_loc = int(np.argmax(eval_c_wrs))
        cross_dom_val = float(eval_c_wrs[cd_loc])
        cross_dom_member = str(r_names[eval_c_idxs[cd_loc]])
    else:
        cross_dom_val = 0.0
        cross_dom_member = ""

    M_all_S = M[:, S].astype(np.float64)
    att_wrs_all = M_all_S @ p_sub
    worst_all_idx = int(np.argmax(att_wrs_all))
    att_wrs_obj = M_AS @ p_sub
    worst_obj_loc = int(np.argmax(att_wrs_obj))
    worst_obj_idx = int(A_idx[worst_obj_loc])
    v_val = float(att_wrs_obj[worst_obj_loc])
    eff_sup = float(1.0 / np.sum(np.square(p_sub)))
    w_full = np.zeros((n_cols,), dtype=np.float64)
    for k, g in enumerate(S):
        w_full[g] = float(p_sub[k])

    return {
        "minimax_attacker_wr": v_val,
        "minimax_attacker_wr_pct": round(100.0 * v_val, 4),
        "worst_attacker_idx": worst_obj_idx,
        "worst_attacker_name": str(r_names[worst_obj_idx]),
        "all_pool_worst_attacker_name": str(r_names[worst_all_idx]),
        "all_pool_worst_attacker_wr_pct": round(100.0 * float(att_wrs_all[worst_all_idx]), 4),
        "self_dom_wr": self_dom_val,
        "self_dom_wr_pct": round(100.0 * self_dom_val, 4),
        "self_dom_member": str(col_names[S[sd_worst_loc]]),
        "peer_self_dom_wr": peer_sd_val,
        "peer_self_dom_wr_pct": round(100.0 * peer_sd_val, 4),
        "peer_self_dom_member": peer_sd_member,
        "cross_dom_wr": cross_dom_val,
        "cross_dom_wr_pct": round(100.0 * cross_dom_val, 4),
        "cross_dom_member": cross_dom_member,
        "member_ev0_pct": {str(col_names[g]): round(100.0 * float(sd_wrs[k]), 4) for k, g in enumerate(S)},
        "eff_support": eff_sup,
        "max_weight": float(np.max(p_sub)),
        "min_weight": float(np.min(p_sub)),
        "weights": w_full,
        "active_weights_by_name": {str(col_names[g]): float(p_sub[k]) for k, g in enumerate(S)},
        "attacker_wr_by_name": {str(r_names[i]): float(att_wrs_all[i]) for i in range(n_rows)},
    }


def _solve_box_subset_with_eff_sup(
    M: np.ndarray,
    subset_indices: Sequence[int],
    farm_indices: Sequence[int],
    col_names: Sequence[str],
    *,
    row_names: Optional[Sequence[str]] = None,
    min_w_vec: Sequence[float],
    max_w_vec: Sequence[float],
    group_bounds: Sequence[Tuple[Sequence[int], Optional[float], Optional[float]]],
    min_eff_sup: float,
    max_self_dom: Optional[float] = None,
    max_self_dom_vec: Optional[Sequence[float]] = None,
    dom_champ_idx: Optional[int] = None,
    cross_row_indices: Optional[Sequence[int]] = None,
    max_cross_dom: Optional[float] = None,
    cross_eval_indices: Optional[Sequence[int]] = None,
    extra_att_cap: Optional[Tuple[Sequence[int], float]] = None,
    attacker_indices: Optional[Sequence[int]] = None,
) -> Optional[Dict[str, Any]]:
    sol = _solve_bounded_box_minimax_lp(
        M, subset_indices, col_names,
        row_names=row_names,
        min_w_vec=min_w_vec, max_w_vec=max_w_vec, group_bounds=group_bounds,
        max_self_dom=max_self_dom, max_self_dom_vec=max_self_dom_vec,
        dom_champ_idx=dom_champ_idx,
        cross_row_indices=cross_row_indices, max_cross_dom=max_cross_dom,
        cross_eval_indices=cross_eval_indices,
        extra_att_cap=extra_att_cap,
        attacker_indices=attacker_indices,
    )
    if sol is not None and float(sol["eff_support"]) >= min_eff_sup - 1e-6:
        sol["used_farm_max_w_cap"] = float(max(max_w_vec))
        return sol

    farm_set = set(int(i) for i in farm_indices)
    farm_maxes = [float(max_w_vec[k]) for k, g in enumerate(subset_indices) if g in farm_set]
    farm_mins = [float(min_w_vec[k]) for k, g in enumerate(subset_indices) if g in farm_set]
    if not farm_maxes:
        return None
    max_cap_hi = max(farm_maxes)
    lo_cap = max(farm_mins) + 1e-4
    if lo_cap > max_cap_hi:
        return None

    best: Optional[Dict[str, Any]] = None
    hi_cap = float(max_cap_hi)
    probe_caps = np.linspace(lo_cap, hi_cap, 12)
    feasible_lo: Optional[float] = None
    for pc in probe_caps:
        ub_p = [
            min(float(max_w_vec[k]), float(pc)) if g in farm_set else float(max_w_vec[k])
            for k, g in enumerate(subset_indices)
        ]
        s_p = _solve_bounded_box_minimax_lp(
            M, subset_indices, col_names,
            row_names=row_names,
            min_w_vec=min_w_vec, max_w_vec=ub_p, group_bounds=group_bounds,
            max_self_dom=max_self_dom, max_self_dom_vec=max_self_dom_vec,
            dom_champ_idx=dom_champ_idx,
            cross_row_indices=cross_row_indices, max_cross_dom=max_cross_dom,
            cross_eval_indices=cross_eval_indices,
            extra_att_cap=extra_att_cap,
            attacker_indices=attacker_indices,
        )
        if s_p is not None and float(s_p["eff_support"]) >= min_eff_sup - 1e-6:
            feasible_lo = float(pc)
            best = s_p
            best["used_farm_max_w_cap"] = float(pc)
            break
    if feasible_lo is None or best is None:
        return None
    lo_c = feasible_lo
    hi_c = hi_cap
    for _ in range(14):
        mid = 0.5 * (lo_c + hi_c)
        ub_m = [
            min(float(max_w_vec[k]), float(mid)) if g in farm_set else float(max_w_vec[k])
            for k, g in enumerate(subset_indices)
        ]
        s_m = _solve_bounded_box_minimax_lp(
            M, subset_indices, col_names,
            row_names=row_names,
            min_w_vec=min_w_vec, max_w_vec=ub_m, group_bounds=group_bounds,
            max_self_dom=max_self_dom, max_self_dom_vec=max_self_dom_vec,
            dom_champ_idx=dom_champ_idx,
            cross_row_indices=cross_row_indices, max_cross_dom=max_cross_dom,
            cross_eval_indices=cross_eval_indices,
            extra_att_cap=extra_att_cap,
            attacker_indices=attacker_indices,
        )
        if s_m is not None and float(s_m["eff_support"]) >= min_eff_sup - 1e-6:
            if float(s_m["minimax_attacker_wr"]) <= float(best["minimax_attacker_wr"]) + 1e-9:
                best = s_m
                best["used_farm_max_w_cap"] = float(mid)
            lo_c = mid
        else:
            hi_c = mid
    return best


def _passes_tier_b_criteria_s18(fs: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """
    Stage-18 Tier-B Supporting Farmer criteria (Hybrid + 2-Plantation; NO ConvRatio gate):
      Max20+ >= 0.85, Farm% >= 98%, EarlyFarm >= 95%, M4 >= 80%, M4 Farmed >= 98%,
      10-Bot Worst >= 90%, M4 Max|skew| <= 12.0pp AND M4 Mean|skew| <= 4.0pp
      (Pillar 1 remains strictly <= 8.0pp!).
    """
    reasons: List[str] = []
    if float(fs.get("farm_pct", 0.0)) < 98.0:
        reasons.append(f"Farm%={fs.get('farm_pct')}<98")
    if float(fs.get("early_farm_pct", 0.0)) < 95.0:
        reasons.append(f"EarlyFarm={fs.get('early_farm_pct')}<95")
    if float(fs.get("max_20_plus", 0.0)) < 0.85:
        reasons.append(f"Max20+={fs.get('max_20_plus')}<0.85")
    if float(fs.get("m4_mean_wr", 0.0)) < 80.0:
        reasons.append(f"M4={fs.get('m4_mean_wr')}<80")
    if float(fs.get("m4_farmed_rate", 0.0)) < 98.0:
        reasons.append(f"M4_Rate={fs.get('m4_farmed_rate')}<98")
    if float(fs.get("ten_bot_worst_wr", 0.0)) < 90.0:
        reasons.append(f"10BotWorst={fs.get('ten_bot_worst_wr')}<90")
    if float(fs.get("m4_max_abs_skew", 99.0)) > 12.0:
        reasons.append(f"M4_MaxSkew={fs.get('m4_max_abs_skew')}>12")
    mean_skew = fs.get("m4_mean_abs_skew")
    if mean_skew is not None and float(mean_skew) > 4.0:
        reasons.append(f"M4_MeanSkew={mean_skew}>4")
    return (len(reasons) == 0), reasons


def _count_severe_core_exploiter_losses(
    M: np.ndarray,
    col_pop: Sequence[Mapping[str, Any]],
    agent_col_idx: int,
    loss_thresh: float = 0.90,
) -> Tuple[int, List[str]]:
    """Counts active core exploiters in `col_pop` that beat `agent_col_idx` at >= `loss_thresh` (90.0%)."""
    hits: List[str] = []
    for i, m in enumerate(col_pop):
        if str(m["role"]) == "exploiter" and float(M[i, agent_col_idx]) >= loss_thresh - 1e-9:
            hits.append(f"{m['name']}({100.0 * float(M[i, agent_col_idx]):.2f}%)")
    return len(hits), hits


def _evaluate_s18_joint_defender_merit(
    M: np.ndarray,
    col_pop: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Stage-18 Permanent Defender Pool Hygiene & Non-Free-Rider Merit vs
    `KEY_4_EXPLOITERS_S18 = {exp_farm17_self, exp_farm17_cross, exp_farm16_self, exp_farm16_cross}`:
      - Pool: `{offside_s18_rush_defender, offside_s14_jugg_defender,
               offside_s16_rush_defender, offside_s17_jugg_defender}`
               (`offside_s12_rush_defender` permanently deleted!).
      - Individual Floor (kills stale corpses!):
          `max_wr_vs_newest2 ({e17s, e17c}) >= 65.0%`
          AND `n_exps_beating_ge90 <= 1`
          AND `mean_wr_vs_4exps >= 45.0%`.
      - Non-Free-Rider Joint Dual-Defender Merit:
          (a) both pass Individual Floor;
          (b) Cross-Archetype `1 Jugg + 1 Rush` (forbids same-lineage defender pairs!);
          (c) Marginal Contribution Guard: BOTH `d1` and `d2` must beat the other by `>= +15.0 pp`
              on `>= 1` of `KEY_4_EXPLOITERS_S18`;
          (d) `r_full(d1, d2) <= 0.45` (fallback `<= 0.50` ONLY for distinct-archetype `Jugg + Rush` pairs);
          (e) Joint Coverage: `min(joint_max_vs_4) >= 65.0%` AND
              (`>= 3/4 >= 72.0%` OR (`>= 2/4 >= 75.0%` AND `4/4 >= 70.0%`)).
    """
    col_names = [str(m["name"]) for m in col_pop]
    key_exps = KEY_4_EXPLOITERS_S18
    newest_2 = NEWEST_2_EXPLOITERS_S18
    exp_idxs = {e: col_names.index(e) for e in key_exps if e in col_names}

    per_def: Dict[str, Any] = {}
    present_pool_defs: List[str] = []
    single_merit_pass_names: List[str] = []

    for dnm in S18_DEPLOY_DEFENDER_POOL:
        if dnm not in col_names:
            continue
        present_pool_defs.append(dnm)
        di = col_names.index(dnm)
        _assert_canonical_s18_ckpt(
            Path(str(col_pop[di].get("league_path") or col_pop[di]["path"])),
            label=dnm,
            require_decoupled=True,
        )
        vs_exp_map = {e: round(100.0 * float(M[di, idx]), 2) for e, idx in exp_idxs.items()}
        vals_4 = [vs_exp_map[e] for e in key_exps if e in vs_exp_map]
        vals_2 = [vs_exp_map[e] for e in newest_2 if e in vs_exp_map]
        max_vs_new2 = round(float(np.max(vals_2)), 2) if vals_2 else 0.0
        mean_vs_4 = round(float(np.mean(vals_4)), 2) if vals_4 else 0.0
        min_vs_4 = round(float(np.min(vals_4)), 2) if vals_4 else 0.0
        n_beaten_ge90 = sum(
            1 for e, idx in exp_idxs.items() if float(M[idx, di]) >= 0.90 - 1e-9
        )
        c_new2_65 = (max_vs_new2 >= 65.0)
        c_le1_90 = (n_beaten_ge90 <= 1)
        c_mean_45 = (mean_vs_4 >= 45.0)
        indiv_pass = c_new2_65 and c_le1_90 and c_mean_45

        ge72_s = sum(1 for e in key_exps if vs_exp_map.get(e, 0.0) >= 72.0)
        ge75_s = sum(1 for e in key_exps if vs_exp_map.get(e, 0.0) >= 75.0)
        ge70_s = sum(1 for e in key_exps if vs_exp_map.get(e, 0.0) >= 70.0)
        c_cov_single = (min_vs_4 >= 65.0) and ((ge72_s >= 3) or (ge75_s >= 2 and ge70_s == 4))
        single_merit = indiv_pass and c_cov_single
        if single_merit:
            single_merit_pass_names.append(dnm)

        per_def[dnm] = {
            "idx": di,
            "archetype": _defender_archetype(dnm),
            "indiv_floor_pass": indiv_pass,
            "single_merit_pass": single_merit,
            "max_wr_vs_newest2_pct": max_vs_new2,
            "mean_wr_vs_4exps_pct": mean_vs_4,
            "n_exps_beating_ge90": n_beaten_ge90,
            "vs_key_exploiters_pct": vs_exp_map,
            "checks": {
                "max_wr_vs_newest2_ge_65": c_new2_65,
                "n_exps_beating_ge90_le_1": c_le1_90,
                "mean_wr_vs_4exps_ge_45": c_mean_45,
                "single_coverage_pass": c_cov_single,
            },
        }

    ordered_pairs: List[Tuple[str, str]] = [
        (d1, d2) for d1, d2 in itertools.combinations(present_pool_defs, 2)
    ]

    pair_evals: Dict[str, Any] = {}
    merit_passing_pairs: List[List[str]] = []
    merit_passing_pairs_fb50: List[List[str]] = []
    cross_arch_candidate_pairs: List[List[str]] = []
    all_candidate_pairs: List[List[str]] = []

    for d1, d2 in ordered_pairs:
        all_candidate_pairs.append([d1, d2])
        is_cross_arch = _is_cross_archetype_def_pair(d1, d2)
        if is_cross_arch:
            cross_arch_candidate_pairs.append([d1, d2])

        i1, i2 = col_names.index(d1), col_names.index(d2)
        r_full = round(_pearson_r(1.0 - M[:, i1], 1.0 - M[:, i2]), 4)

        joint_max_by_exp: Dict[str, float] = {}
        d1_over_d2: Dict[str, float] = {}
        d2_over_d1: Dict[str, float] = {}
        for e in key_exps:
            w1 = float(per_def[d1]["vs_key_exploiters_pct"].get(e, 0.0))
            w2 = float(per_def[d2]["vs_key_exploiters_pct"].get(e, 0.0))
            joint_max_by_exp[e] = round(max(w1, w2), 2)
            d1_over_d2[e] = round(w1 - w2, 2)
            d2_over_d1[e] = round(w2 - w1, 2)

        max_m1 = max(d1_over_d2.values()) if d1_over_d2 else 0.0
        max_m2 = max(d2_over_d1.values()) if d2_over_d1 else 0.0
        c_indiv = bool(per_def[d1]["indiv_floor_pass"]) and bool(per_def[d2]["indiv_floor_pass"])
        c_cross_arch = is_cross_arch
        c_marginal = (max_m1 >= 15.0 - 1e-9) and (max_m2 >= 15.0 - 1e-9)
        c_ortho_45 = (r_full <= 0.45 + 1e-9)
        c_ortho_50 = is_cross_arch and (r_full <= 0.50 + 1e-9)
        min_joint = min(joint_max_by_exp.values()) if joint_max_by_exp else 0.0
        ge72_cnt = sum(1 for e in key_exps if joint_max_by_exp[e] >= 72.0 - 1e-9)
        ge75_cnt = sum(1 for e in key_exps if joint_max_by_exp[e] >= 75.0 - 1e-9)
        ge70_cnt = sum(1 for e in key_exps if joint_max_by_exp[e] >= 70.0 - 1e-9)
        c_min65 = (min_joint >= 65.0 - 1e-9)
        c_hi_cov = (ge72_cnt >= 3) or (ge75_cnt >= 2 and ge70_cnt == 4)
        c_cov = c_min65 and c_hi_cov

        pair_pass_45 = c_indiv and c_cross_arch and c_marginal and c_ortho_45 and c_cov
        pair_pass_50 = c_indiv and c_cross_arch and c_marginal and c_ortho_50 and c_cov
        if pair_pass_45:
            merit_passing_pairs.append([d1, d2])
        if pair_pass_50:
            merit_passing_pairs_fb50.append([d1, d2])

        pkey = f"{d1}__{d2}"
        pair_evals[pkey] = {
            "pair": [d1, d2],
            "archetypes": [_defender_archetype(d1), _defender_archetype(d2)],
            "r_full": r_full,
            "n_baselines": int(M.shape[0]),
            "joint_max_vs_4exps_pct": joint_max_by_exp,
            "min_joint_vs_4exps_pct": round(min_joint, 2),
            "joint_ge72_count": ge72_cnt,
            "joint_ge75_count": ge75_cnt,
            "joint_ge70_count": ge70_cnt,
            "max_margin_d1_over_d2_pp": round(max_m1, 2),
            "max_margin_d2_over_d1_pp": round(max_m2, 2),
            "checks": {
                "both_indiv_floor_pass": c_indiv,
                "cross_archetype_jugg_plus_rush": c_cross_arch,
                "marginal_contrib_ge_15pp_both": c_marginal,
                "r_full_le_0.45": c_ortho_45,
                "r_full_le_0.50_cross_arch_fb": c_ortho_50,
                "joint_min_ge_65": c_min65,
                "joint_cov_3of4_72_or_2of4_75_and_4of4_70": c_hi_cov,
            },
            "joint_dual_merit_pass": pair_pass_45,
            "joint_dual_merit_pass_fb50": pair_pass_50,
        }

    return {
        "key_4_exploiters": list(key_exps),
        "newest_2_exploiters": list(newest_2),
        "candidate_defender_pool": present_pool_defs,
        "per_defender": per_def,
        "single_merit_pass_names": single_merit_pass_names,
        "pair_evals": pair_evals,
        "merit_passing_pairs": merit_passing_pairs,
        "merit_passing_pairs_fb50": merit_passing_pairs_fb50,
        "cross_arch_candidate_pairs": cross_arch_candidate_pairs,
        "all_candidate_pairs": all_candidate_pairs,
        "any_joint_dual_merit_pass": len(merit_passing_pairs) > 0,
        "any_joint_dual_merit_pass_fb50": len(merit_passing_pairs_fb50) > 0,
    }


def _get_canonical_tier_pools_s18(
    M: np.ndarray,
    col_pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    pillar1_pass_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    col_names = [str(m["name"]) for m in col_pop]
    p1_set = set(pillar1_pass_names or ())

    tier_a_fb_all: List[int] = []
    tier_a_fb_guarded: List[int] = []
    tier_b_eligible: List[int] = []
    tier_b_disqualified: Dict[str, Any] = {}
    all_canon_farmers: List[int] = []

    for i, m in enumerate(col_pop):
        nm = str(m["name"])
        if nm not in set(CANONICAL_FARM_CANDIDATES):
            continue
        p = Path(str(m.get("league_path") or m["path"]))
        _assert_canonical_s18_ckpt(p, label=nm, require_decoupled=True)
        all_canon_farmers.append(i)
        n_sev, sev_list = _count_severe_core_exploiter_losses(M, col_pop, i, loss_thresh=0.90)
        fs = full_summaries.get(nm)

        if nm in TIER_A_FALLBACK_NAMES:
            tier_a_fb_all.append(i)
            if n_sev < 2:
                tier_a_fb_guarded.append(i)

        if nm in TIER_B_FARM_CANDIDATES:
            if fs is None:
                tier_b_disqualified[nm] = ["missing_full_summary"]
            else:
                ok_b, reasons = _passes_tier_b_criteria_s18(fs)
                if n_sev >= 2:
                    ok_b = False
                    reasons.append(f"anti_weak_agent_guard({n_sev}>=2 core exp>=90%: {', '.join(sev_list)})")
                if ok_b:
                    tier_b_eligible.append(i)
                else:
                    tier_b_disqualified[nm] = reasons

    # Tier-A Flagship: farm_s18_flagship if Pillar-1 PASS;
    # else fallback {farm_s18_flagship, farm_s17_counter, farm_s16_flagship, farm_s17_wB}
    # with single-candidate guard so Tier-A NEVER empties!
    if "farm_s18_flagship" in p1_set and "farm_s18_flagship" in col_names:
        tier_a_primary = [col_names.index("farm_s18_flagship")]
        tier_a_mode = "pillar1_pass_s18_flagship"
    else:
        if tier_a_fb_guarded:
            tier_a_primary = list(tier_a_fb_guarded)
            tier_a_mode = "s18_flag_s17_cnt_s16_flag_s17_wB_fallback_guarded"
        elif tier_a_fb_all:
            tier_a_primary = list(tier_a_fb_all)
            tier_a_mode = "s18_flag_s17_cnt_s16_flag_s17_wB_single_cand_guard"
        else:
            tier_a_primary = list(all_canon_farmers[:1])
            tier_a_mode = "canonical_farmer_emergency_fallback"

    def_merit = _evaluate_s18_joint_defender_merit(M, col_pop)
    deploy_def_indices = [col_names.index(dnm) for dnm in def_merit["candidate_defender_pool"]]
    all_canon_def_indices = [col_names.index(dnm) for dnm in ALL_CANONICAL_DEFENDER_NAMES if dnm in col_names]

    return {
        "tier_a_primary": tier_a_primary,
        "tier_a_mode": tier_a_mode,
        "tier_a_names": [col_names[i] for i in tier_a_primary],
        "tier_b_eligible": tier_b_eligible,
        "tier_b_names": [col_names[i] for i in tier_b_eligible],
        "tier_b_disqualified": tier_b_disqualified,
        "all_canon_farmers": all_canon_farmers,
        "deploy_defender_indices": deploy_def_indices,
        "all_canon_defender_indices": all_canon_def_indices,
        "defender_merit": def_merit,
    }


def _detect_dominant_champion(
    M: np.ndarray,
    col_names: Sequence[str],
    eligible_farm_indices: Sequence[int],
) -> Tuple[Optional[int], Dict[str, Any]]:
    """
    Detects Dominant Champion `d*` among eligible Tier-A/B farmers:
      `min_{r != f} (1 - M[r, f]) >= 0.60`  OR  (`solo_minimax_lp(f) <= 0.51` AND `mean_wr(f) >= 0.75`).
    Works identically on square `(N, N)` and rectangular `(N+2, N)` matrices!
    """
    n_rows = int(M.shape[0])
    audit: Dict[str, Any] = {}
    qualifying: List[Tuple[Tuple[float, float, float], int]] = []
    for f in eligible_farm_indices:
        nm = str(col_names[f])
        wrs_vs_other = [1.0 - float(M[r, f]) for r in range(n_rows) if r != f]
        min_wr = float(min(wrs_vs_other)) if wrs_vs_other else 0.5
        mean_wr = float(np.mean(wrs_vs_other)) if wrs_vs_other else 0.5
        solo_minimax = float(np.max(M[:, f]))
        cond_a = min_wr >= 0.60 - 1e-9
        cond_b = (solo_minimax <= 0.51 + 1e-9) and (mean_wr >= 0.75 - 1e-9)
        is_dom = cond_a or cond_b
        audit[nm] = {
            "min_wr_pct": round(100.0 * min_wr, 2),
            "mean_wr_pct": round(100.0 * mean_wr, 2),
            "solo_minimax_wr_pct": round(100.0 * solo_minimax, 2),
            "cond_min60": cond_a,
            "cond_solo51_mean75": cond_b,
            "is_dominant_champion": is_dom,
        }
        if is_dom:
            qualifying.append(((min_wr, -solo_minimax, mean_wr), int(f)))

    if not qualifying:
        return None, {"detected": None, "candidates": audit}
    qualifying.sort(key=lambda x: x[0], reverse=True)
    best_f = qualifying[0][1]
    return best_f, {"detected": str(col_names[best_f]), "detected_idx": best_f, "candidates": audit}


def _solve_s18_anticlone_dual_def_deploy_portfolio(
    M: np.ndarray,
    col_pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    *,
    row_pop: Optional[Sequence[Mapping[str, Any]]] = None,
    pillar1_pass_names: Optional[Sequence[str]] = None,
    wb_init_name: Optional[str] = None,
    tau_self_primary: float = 0.580,
    tau_cross_primary: float = 0.450,
    tau_self_relax: float = 0.600,
    tau_cross_relax: float = 0.480,
    tau_self_lock_cap: float = 0.620,
    tau_cross_lock_cap: float = 0.500,
    tau_self_dom_primary: float = 0.650,
    tau_self_dom_relax: float = 0.680,
    tau_self_dom_lock_cap: float = 0.700,
    dom_pass2_margin_pp: float = 5.00,
    tie_band_pp: float = 1.50,
    tier_a_floor: float = 0.15,
    tier_a_ceil: float = 0.30,
    passive_flagship_ceil: float = 0.30,
    max_w_cap: float = 0.35,
    max_w_dom_champ: float = 0.45,
    min_w_farm: float = 0.10,
    min_eff_sup_n5: float = 4.00,
    min_eff_sup_n4: float = 3.80,
    min_eff_sup_pass2: float = 3.35,
    max_r_farm_farm: float = 0.85,
    max_r_farm_farm_fb: float = 0.88,
    max_r_def_def: float = 0.45,
    max_r_def_def_fb_cross_arch: float = 0.50,
    require_s18_farm: bool = True,
    r15_att_names: Sequence[str] = (),
    r15_cap_ladder: Sequence[Optional[float]] = (None,),
    force_include_names: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Unified Stage-18 Anti-Clone Selector v3 (used IDENTICALLY in Step 18.4 [17x17] AND
    Step 18.6 [20x18 / 19x17 rectangular!]):
      - EXPLICIT ANTI-LINEAGE-CLONE GUARD (MANDATORY): rejects any subset violating
        `LINEAGE_CONFLICT_GROUPS` (Lineage A max 1 + parent-child/sibling edges + dynamic
        `(wb_init_name, "farm_s18_wB")`!) OR `r_ff > 0.85` (fb `0.88`, NEVER `0.95/0.98`!).
      - PERMANENT DEFENDER POOL HYGIENE & NON-FREE-RIDER MERIT:
        Cross-Archetype `1 Jugg + 1 Rush`, Individual Floor, `>= +15pp` Marginal Contribution Guard,
        `r_dd <= 0.45` (fb `<= 0.50` ONLY for distinct-archetype `Jugg + Rush`), Joint Coverage.
      - ZERO BAND INVERSION: `r15cap` strictly INSIDE each defender band (`dual_merit_20_25` before
        `dual_all_20_25`).
      - TIGHTENED `tau_self` (`0.58 / 0.60 / lock 0.62`) & `tau_cross` (`0.45 / 0.48 / lock 0.50`) +
        Pass 2 Dominant-Champion Box safety net (`max_w(d*)=0.45, eff_sup>=3.35, d*<=0.65/0.68/0.70`).
    """
    col_names = [str(m["name"]) for m in col_pop]
    r_pop = col_pop if row_pop is None else row_pop
    row_names = [str(m["name"]) for m in r_pop]
    assert row_names[: len(col_names)] == col_names, "row_pop must start with col_pop!"
    assert M.shape == (len(row_names), len(col_names)), f"Matrix shape mismatch: {M.shape} vs ({len(row_names)}, {len(col_names)})"

    active_lineage_a, active_conflict_edges = _build_lineage_conflict_rules(wb_init_name)
    _log(
        f"[SELECTOR v3 ANTI-CLONE RULES] wb_init={wb_init_name} | "
        f"lineage_A(max1)={sorted(active_lineage_a)} | conflict_edges={active_conflict_edges} | "
        f"r_ff_cap={max_r_farm_farm:.2f} (fb={max_r_farm_farm_fb:.2f})"
    )

    pools = _get_canonical_tier_pools_s18(M, col_pop, full_summaries, pillar1_pass_names=pillar1_pass_names)
    tier_a_cands: List[int] = pools["tier_a_primary"]
    tier_b_cands: List[int] = pools["tier_b_eligible"]
    def_merit: Dict[str, Any] = pools["defender_merit"]
    deploy_def_idxs: List[int] = pools["deploy_defender_indices"]
    all_canon_def_idxs: List[int] = pools["all_canon_defender_indices"]
    single_merit_def_idxs: List[int] = [col_names.index(nm) for nm in def_merit["single_merit_pass_names"]]
    passive_global = [i for i, nm in enumerate(col_names) if nm in PASSIVE_FLAGSHIP_NAMES]

    r15_row_idxs = [row_names.index(nm) for nm in r15_att_names if nm in row_names]

    if not tier_a_cands:
        raise RuntimeError("No Tier-A canonical flagship candidate available!")
    if len(tier_b_cands) < 2:
        raise RuntimeError(
            f"Need >= 2 Tier-B supporting canonical farmers, got {pools['tier_b_names']} "
            f"(disqualified={pools['tier_b_disqualified']})"
        )

    force_set = set(force_include_names)
    all_farm_pool = sorted(set(tier_a_cands) | set(tier_b_cands))
    dom_champ_idx, dom_champ_audit = _detect_dominant_champion(M, col_names, all_farm_pool)
    dom_champ_name: Optional[str] = str(col_names[dom_champ_idx]) if dom_champ_idx is not None else None
    _log(
        f"[SELECTOR v3 DOMINANT CHAMPION CHECK] detected={dom_champ_name} | "
        + ", ".join(
            f"{k}:min={v['min_wr_pct']:.1f}%/mean={v['mean_wr_pct']:.1f}%/soloLP={v['solo_minimax_wr_pct']:.1f}%"
            for k, v in dom_champ_audit["candidates"].items()
        )
    )

    uncon_sub = sorted(set(all_farm_pool) | set(deploy_def_idxs))
    uncon_sol = (
        _solve_bounded_box_minimax_lp(
            M, uncon_sub, col_names,
            row_names=row_names,
            min_w_vec=[0.0 for _ in uncon_sub],
            max_w_vec=[1.0 for _ in uncon_sub],
            group_bounds=[(all_farm_pool, 0.75, 0.80), (deploy_def_idxs, 0.20, 0.25)],
            dom_champ_idx=dom_champ_idx,
            cross_eval_indices=all_canon_def_idxs,
        )
        if deploy_def_idxs else None
    )

    def _s18_weight(sol: Mapping[str, Any]) -> float:
        return sum(
            float(w) for k, w in sol["active_weights_by_name"].items()
            if k in S18_FARM_NAMES or k == DEFENDER_S18_RUSH_NAME
        )

    def _max_r15_wr_pct(sol: Mapping[str, Any]) -> float:
        if not r15_att_names:
            return 0.0
        vals = [100.0 * float(sol["attacker_wr_by_name"][nm]) for nm in r15_att_names if nm in sol["attacker_wr_by_name"]]
        return max(vals) if vals else 0.0

    def _pick_best_candidate(
        cands: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
        *,
        is_pass2: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        sorted_c = sorted(cands, key=lambda c: float(c[0]["minimax_attacker_wr_pct"]))
        best_wr = float(sorted_c[0][0]["minimax_attacker_wr_pct"])
        near = [c for c in sorted_c if float(c[0]["minimax_attacker_wr_pct"]) <= best_wr + float(tie_band_pp)]
        sd_bonus_thresh = 0.65 if is_pass2 else 0.55
        return max(
            near,
            key=lambda c: (
                1 if float(c[0]["cross_dom_wr"]) <= 0.42 + 1e-6 else 0,
                1 if (float(c[0]["peer_self_dom_wr"]) <= 0.55 + 1e-6 and float(c[0]["self_dom_wr"]) <= sd_bonus_thresh + 1e-6) else 0,
                -round(float(c[0]["minimax_attacker_wr_pct"]) / 0.50),
                -round(_max_r15_wr_pct(c[0]), 4) if r15_att_names else 0.0,
                round(_s18_weight(c[0]), 6),
                -float(c[1]["mean_r"]),
            ),
        )

    def _build_band_specs(
        band_name: str,
        def_lo_dual: float = 0.10,
        def_hi_dual: float = 0.15,
        r_dd_cap: float = 0.45,
    ) -> List[Tuple[str, List[int], List[float], List[float], float, float, float, float]]:
        specs: List[Tuple[str, List[int], List[float], List[float], float, float, float, float]] = []
        d_tag = f"{int(round(100 * def_lo_dual))}_{int(round(100 * def_hi_dual))}"
        if band_name == "dual_merit_20_25":
            use_pairs = (
                def_merit["merit_passing_pairs"]
                if r_dd_cap <= 0.45 + 1e-6
                else def_merit["merit_passing_pairs_fb50"]
            )
            for d1, d2 in use_pairs:
                specs.append((
                    f"dual_merit_{d1}+{d2}_di_{d_tag}_sum_20_25",
                    [col_names.index(d1), col_names.index(d2)],
                    [def_lo_dual, def_lo_dual],
                    [def_hi_dual, def_hi_dual],
                    0.20, 0.25, 0.75, 0.80,
                ))
        elif band_name == "dual_all_20_25":
            # Prefer cross-archetype Jugg+Rush pairs ONLY (never same-lineage defender pairs!)
            for d1, d2 in def_merit["cross_arch_candidate_pairs"]:
                specs.append((
                    f"dual_all_{d1}+{d2}_di_{d_tag}_sum_20_25",
                    [col_names.index(d1), col_names.index(d2)],
                    [def_lo_dual, def_lo_dual],
                    [def_hi_dual, def_hi_dual],
                    0.20, 0.25, 0.75, 0.80,
                ))
        elif band_name == "single_merit_15_25":
            for di in single_merit_def_idxs:
                specs.append((
                    f"single_merit_{col_names[di]}_15_25",
                    [di], [0.15], [0.25], 0.15, 0.25, 0.75, 0.85,
                ))
        elif band_name == "stepdown_10_15":
            indiv_pass_defs = [
                col_names.index(nm) for nm, info in def_merit["per_defender"].items()
                if bool(info["indiv_floor_pass"])
            ]
            use_defs = single_merit_def_idxs or indiv_pass_defs or deploy_def_idxs
            for di in use_defs:
                specs.append((
                    f"stepdown_{col_names[di]}_10_15",
                    [di], [0.10], [0.15], 0.10, 0.15, 0.85, 0.90,
                ))
        elif band_name == "degrade_0_10":
            specs.append(("pure_farm_0_def", [], [], [], 0.0, 0.0, 1.00, 1.00))
        return specs

    def _enumerate_subset_problems(
        band_specs: Sequence[Tuple[str, List[int], List[float], List[float], float, float, float, float]],
        *,
        r_ff_cap: float,
        r_dd_cap: float,
        eff5_floor: float,
        eff4_floor: float,
        is_pass2: bool = False,
    ) -> List[Dict[str, Any]]:
        problems: List[Dict[str, Any]] = []
        for spec_label, def_sub, def_lo, def_hi, dsum_lo, dsum_hi, farm_lo, farm_hi in band_specs:
            n_def = len(def_sub)
            target_ns = (5,) if n_def == 2 else (4, 5)
            for ta in tier_a_cands:
                tb_pool = [i for i in tier_b_cands if i != ta]
                for n_total_target in target_ns:
                    n_b = n_total_target - 1 - n_def
                    if n_b < 1 or len(tb_pool) < n_b:
                        continue
                    for tb_comb in itertools.combinations(tb_pool, n_b):
                        sub = [ta] + list(tb_comb) + list(def_sub)
                        if is_pass2:
                            if dom_champ_idx is None or dom_champ_idx not in sub:
                                continue
                        sub_names = [col_names[i] for i in sub]
                        if force_set and not force_set.issubset(set(sub_names)):
                            continue
                        if require_s18_farm and not any(nm in S18_FARM_NAMES for nm in sub_names):
                            continue
                        # MANDATORY EXPLICIT ANTI-LINEAGE-CLONE GUARD!
                        if _violates_lineage_conflicts(sub_names, active_lineage_a, active_conflict_edges) is not None:
                            continue
                        ortho = _compute_pairwise_correlations_full(
                            M, col_names, sub_names, ALL_CANONICAL_DEFENDER_NAMES
                        )
                        if float(ortho["max_r_farm_farm"]) > r_ff_cap + 1e-6:
                            continue
                        if n_def >= 2:
                            d1_nm, d2_nm = col_names[def_sub[0]], col_names[def_sub[1]]
                            eff_dd_cap = r_dd_cap if _is_cross_archetype_def_pair(d1_nm, d2_nm) else max_r_def_def
                            if float(ortho["max_r_def_def"]) > eff_dd_cap + 1e-6:
                                continue

                        min_w_vec: List[float] = []
                        max_w_vec: List[float] = []
                        for g in sub:
                            gnm = str(col_names[g])
                            is_dstar = is_pass2 and (dom_champ_idx is not None) and (g == dom_champ_idx)
                            if g == ta:
                                min_w_vec.append(max(min_w_farm, tier_a_floor))
                                if is_dstar and (gnm not in PASSIVE_FLAGSHIP_NAMES):
                                    max_w_vec.append(max_w_dom_champ)
                                else:
                                    max_w_vec.append(min(max_w_cap, tier_a_ceil))
                            elif g in tb_comb:
                                min_w_vec.append(min_w_farm)
                                if is_dstar and (gnm not in PASSIVE_FLAGSHIP_NAMES):
                                    max_w_vec.append(max_w_dom_champ)
                                elif gnm in PASSIVE_FLAGSHIP_NAMES:
                                    max_w_vec.append(min(max_w_cap, passive_flagship_ceil))
                                else:
                                    max_w_vec.append(max_w_cap)
                            else:
                                d_loc = def_sub.index(g)
                                min_w_vec.append(float(def_lo[d_loc]))
                                max_w_vec.append(float(def_hi[d_loc]))

                        farm_in_sub = [ta] + list(tb_comb)
                        gb: List[Tuple[Sequence[int], Optional[float], Optional[float]]] = [
                            (farm_in_sub, farm_lo, farm_hi),
                            (passive_global, None, passive_flagship_ceil),
                        ]
                        if def_sub:
                            gb.append((list(def_sub), dsum_lo, dsum_hi))
                        eff_req = eff5_floor if len(sub) >= 5 else eff4_floor
                        problems.append({
                            "spec_label": spec_label,
                            "sub": sub,
                            "farm_in_sub": farm_in_sub,
                            "def_sub": list(def_sub),
                            "min_w_vec": min_w_vec,
                            "max_w_vec": max_w_vec,
                            "group_bounds": gb,
                            "ortho": ortho,
                            "eff_req": eff_req,
                            "is_pass2": is_pass2,
                        })
        return problems

    def _make_sd_vec(
        sub: Sequence[int],
        tau_peer: Optional[float],
        tau_dom: Optional[float],
        is_pass2: bool,
    ) -> Optional[List[float]]:
        if tau_peer is None and tau_dom is None:
            return None
        tp = float(tau_peer) if tau_peer is not None else 1.0
        td = float(tau_dom) if (is_pass2 and tau_dom is not None) else tp
        return [
            td if (is_pass2 and dom_champ_idx is not None and g == dom_champ_idx) else tp
            for g in sub
        ]

    def _solve_band_with_params(
        band_name: str,
        *,
        tau_self_peer_cap: Optional[float],
        tau_self_dom_cap: Optional[float],
        tau_cross_cap: Optional[float],
        cross_mode: str,
        r_ff_cap: float,
        r_dd_cap: float,
        eff5_floor: float,
        eff4_floor: float,
        def_lo_dual: float = 0.10,
        def_hi_dual: float = 0.15,
        extra_cap_arg: Optional[Tuple[Sequence[int], float]] = None,
        is_pass2: bool = False,
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        specs = _build_band_specs(
            band_name, def_lo_dual=def_lo_dual, def_hi_dual=def_hi_dual, r_dd_cap=r_dd_cap
        )
        if not specs:
            return []
        probs = _enumerate_subset_problems(
            specs,
            r_ff_cap=r_ff_cap,
            r_dd_cap=r_dd_cap,
            eff5_floor=eff5_floor,
            eff4_floor=eff4_floor,
            is_pass2=is_pass2,
        )
        out: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for pr in probs:
            c_rows = all_canon_def_idxs if cross_mode == "all_canon_defs" else list(pr["def_sub"])
            sd_vec = _make_sd_vec(pr["sub"], tau_self_peer_cap, tau_self_dom_cap, is_pass2)
            sol = _solve_box_subset_with_eff_sup(
                M, pr["sub"], pr["farm_in_sub"], col_names,
                row_names=row_names,
                min_w_vec=pr["min_w_vec"],
                max_w_vec=pr["max_w_vec"],
                group_bounds=pr["group_bounds"],
                min_eff_sup=float(pr["eff_req"]),
                max_self_dom_vec=sd_vec,
                dom_champ_idx=dom_champ_idx,
                cross_row_indices=c_rows,
                max_cross_dom=tau_cross_cap,
                cross_eval_indices=all_canon_def_idxs,
                extra_att_cap=extra_cap_arg,
            )
            if sol is not None:
                if pr["def_sub"]:
                    p_vec = np.array([sol["active_weights_by_name"][col_names[g]] for g in pr["sub"]], dtype=np.float64)
                    ds_wrs = M[np.ix_(pr["def_sub"], pr["sub"])] @ p_vec
                    ds_loc = int(np.argmax(ds_wrs))
                    sol["cross_dom_def_sub_wr"] = float(ds_wrs[ds_loc])
                    sol["cross_dom_def_sub_wr_pct"] = round(100.0 * float(ds_wrs[ds_loc]), 4)
                    sol["cross_dom_def_sub_member"] = str(col_names[pr["def_sub"][ds_loc]])
                else:
                    sol["cross_dom_def_sub_wr"] = 0.0
                    sol["cross_dom_def_sub_wr_pct"] = 0.0
                    sol["cross_dom_def_sub_member"] = ""
                out.append((sol, pr["ortho"], pr))
        return out

    def _find_min_feasible_lockin_for_band(
        band_name: str,
        *,
        cross_mode: str,
        r_ff_cap: float,
        r_dd_cap: float,
        eff5_floor: float,
        eff4_floor: float,
        def_lo_dual: float = 0.10,
        def_hi_dual: float = 0.15,
        extra_cap_arg: Optional[Tuple[Sequence[int], float]] = None,
        is_pass2: bool = False,
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        specs = _build_band_specs(
            band_name, def_lo_dual=def_lo_dual, def_hi_dual=def_hi_dual, r_dd_cap=r_dd_cap
        )
        if not specs:
            return None, None, None
        probs = _enumerate_subset_problems(
            specs, r_ff_cap=r_ff_cap, r_dd_cap=r_dd_cap,
            eff5_floor=eff5_floor, eff4_floor=eff4_floor, is_pass2=is_pass2,
        )
        min_cd: Optional[float] = None
        for pr in probs:
            c_rows = all_canon_def_idxs if cross_mode == "all_canon_defs" else list(pr["def_sub"])
            if not c_rows:
                min_cd = 0.0
                break
            sd_lock_vec = _make_sd_vec(pr["sub"], tau_self_lock_cap, tau_self_dom_lock_cap, is_pass2)
            cd_sol = _solve_box_subset_with_eff_sup(
                M, pr["sub"], pr["farm_in_sub"], col_names,
                row_names=row_names,
                min_w_vec=pr["min_w_vec"], max_w_vec=pr["max_w_vec"], group_bounds=pr["group_bounds"],
                min_eff_sup=float(pr["eff_req"]),
                max_self_dom_vec=sd_lock_vec,
                dom_champ_idx=dom_champ_idx,
                cross_eval_indices=c_rows,
                extra_att_cap=extra_cap_arg,
                attacker_indices=c_rows,
            )
            if cd_sol is not None:
                v = float(cd_sol["minimax_attacker_wr"])
                if min_cd is None or v < min_cd:
                    min_cd = v
        if min_cd is None:
            return None, None, None
        cd_lock = min(float(min_cd) + 0.005, float(tau_cross_lock_cap))

        if not is_pass2:
            min_sd: Optional[float] = None
            for pr in probs:
                c_rows = all_canon_def_idxs if cross_mode == "all_canon_defs" else list(pr["def_sub"])
                sd_sol = _solve_box_subset_with_eff_sup(
                    M, pr["sub"], pr["farm_in_sub"], col_names,
                    row_names=row_names,
                    min_w_vec=pr["min_w_vec"], max_w_vec=pr["max_w_vec"], group_bounds=pr["group_bounds"],
                    min_eff_sup=float(pr["eff_req"]),
                    max_self_dom=None,
                    dom_champ_idx=dom_champ_idx,
                    cross_row_indices=c_rows,
                    max_cross_dom=cd_lock,
                    cross_eval_indices=all_canon_def_idxs,
                    extra_att_cap=extra_cap_arg,
                    attacker_indices=pr["sub"],
                )
                if sd_sol is not None:
                    v = float(sd_sol["self_dom_wr"])
                    if min_sd is None or v < min_sd:
                        min_sd = v
            return min_cd, min_sd, min_sd

        min_peer_sd: Optional[float] = None
        for pr in probs:
            c_rows = all_canon_def_idxs if cross_mode == "all_canon_defs" else list(pr["def_sub"])
            peer_att = [g for g in pr["sub"] if dom_champ_idx is None or g != dom_champ_idx]
            sd_vec_d = _make_sd_vec(pr["sub"], 1.0, tau_self_dom_lock_cap, True)
            p_sol = _solve_box_subset_with_eff_sup(
                M, pr["sub"], pr["farm_in_sub"], col_names,
                row_names=row_names,
                min_w_vec=pr["min_w_vec"], max_w_vec=pr["max_w_vec"], group_bounds=pr["group_bounds"],
                min_eff_sup=float(pr["eff_req"]),
                max_self_dom_vec=sd_vec_d,
                dom_champ_idx=dom_champ_idx,
                cross_row_indices=c_rows,
                max_cross_dom=cd_lock,
                cross_eval_indices=all_canon_def_idxs,
                extra_att_cap=extra_cap_arg,
                attacker_indices=peer_att,
            )
            if p_sol is not None:
                v = float(p_sol["peer_self_dom_wr"])
                if min_peer_sd is None or v < min_peer_sd:
                    min_peer_sd = v
        if min_peer_sd is None or min_peer_sd > tau_self_lock_cap + 1e-6:
            return None, None, None
        peer_lock = min(float(min_peer_sd) + 0.005, float(tau_self_lock_cap))

        min_dom_sd: Optional[float] = None
        for pr in probs:
            c_rows = all_canon_def_idxs if cross_mode == "all_canon_defs" else list(pr["def_sub"])
            sd_vec_p = _make_sd_vec(pr["sub"], peer_lock, 1.0, True)
            d_sol = _solve_box_subset_with_eff_sup(
                M, pr["sub"], pr["farm_in_sub"], col_names,
                row_names=row_names,
                min_w_vec=pr["min_w_vec"], max_w_vec=pr["max_w_vec"], group_bounds=pr["group_bounds"],
                min_eff_sup=float(pr["eff_req"]),
                max_self_dom_vec=sd_vec_p,
                dom_champ_idx=dom_champ_idx,
                cross_row_indices=c_rows,
                max_cross_dom=cd_lock,
                cross_eval_indices=all_canon_def_idxs,
                extra_att_cap=extra_cap_arg,
                attacker_indices=[dom_champ_idx],
            )
            if d_sol is not None:
                v = float(d_sol["minimax_attacker_wr"])
                if min_dom_sd is None or v < min_dom_sd:
                    min_dom_sd = v
        return min_cd, min_peer_sd, min_dom_sd

    def _run_single_band_pass(
        bname: str,
        *,
        extra_cap_arg: Optional[Tuple[Sequence[int], float]],
        cap_tag: str,
        is_pass2: bool,
    ) -> Optional[Dict[str, Any]]:
        # r_dd <= 0.45 primary; fallback <= 0.50 ONLY for distinct-archetype Jugg+Rush pairs!
        r_dd_schedule = (
            (max_r_def_def, "rdd45"),
            (max_r_def_def_fb_cross_arch, "rdd50"),
        )
        r_ff_schedule = (
            (max_r_farm_farm, f"rff{int(round(100 * max_r_farm_farm))}"),
            (max_r_farm_farm_fb, f"rff{int(round(100 * max_r_farm_farm_fb))}"),
        )
        eff5 = min_eff_sup_pass2 if is_pass2 else min_eff_sup_n5
        eff4 = min_eff_sup_pass2 if is_pass2 else min_eff_sup_n4
        pass_tag = "pass2_dom_" if is_pass2 else "pass1_peer_"

        guard_tiers = (
            ("primary_ts58_tc45_alldef", tau_self_primary, tau_self_dom_primary, tau_cross_primary, "all_canon_defs"),
            ("fb_a_ts58_tc45_defsub",    tau_self_primary, tau_self_dom_primary, tau_cross_primary, "def_sub"),
            ("fb_b1_ts60_tc48_alldef",   tau_self_relax,   tau_self_dom_relax,   tau_cross_relax,   "all_canon_defs"),
            ("fb_b2_ts60_tc48_defsub",   tau_self_relax,   tau_self_dom_relax,   tau_cross_relax,   "def_sub"),
        )
        for g_tag, ts_peer, ts_dom, tc_try, cm_try in guard_tiers:
            for r_dd_try, rdd_tag in r_dd_schedule:
                for d_lo, d_hi, d_tag in ((0.10, 0.15, "di10_15"), (0.09, 0.16, "di9_16")):
                    for r_ff_try, r_tag in r_ff_schedule:
                        cands = _solve_band_with_params(
                            bname,
                            tau_self_peer_cap=ts_peer,
                            tau_self_dom_cap=(ts_dom if is_pass2 else ts_peer),
                            tau_cross_cap=tc_try,
                            cross_mode=cm_try,
                            r_ff_cap=r_ff_try,
                            r_dd_cap=r_dd_try,
                            eff5_floor=eff5,
                            eff4_floor=eff4,
                            def_lo_dual=d_lo,
                            def_hi_dual=d_hi,
                            extra_cap_arg=extra_cap_arg,
                            is_pass2=is_pass2,
                        )
                        if cands:
                            return {
                                "candidates": cands,
                                "band": bname,
                                "is_pass2": is_pass2,
                                "tau_self_peer": float(ts_peer),
                                "tau_self_dom": float(ts_dom if is_pass2 else ts_peer),
                                "tau_cross": float(tc_try),
                                "relax_note": f"{cap_tag}{pass_tag}{bname}_{g_tag}_{d_tag}_{r_tag}_{rdd_tag}",
                                "used_def_lo_dual": d_lo,
                                "cross_mode": cm_try,
                                "lock_audit": None,
                            }

        # Fallback (c) Lock-In inside this Dual-Defender band!
        best_lock = None
        for cm_try in ("all_canon_defs", "def_sub"):
            for r_dd_try, rdd_tag in r_dd_schedule:
                for d_lo, d_hi, d_tag in ((0.10, 0.15, "di10_15"), (0.09, 0.16, "di9_16")):
                    for r_ff_try, r_tag in r_ff_schedule:
                        mcd, msd_p, msd_d = _find_min_feasible_lockin_for_band(
                            bname,
                            cross_mode=cm_try,
                            r_ff_cap=r_ff_try,
                            r_dd_cap=r_dd_try,
                            eff5_floor=eff5,
                            eff4_floor=eff4,
                            def_lo_dual=d_lo,
                            def_hi_dual=d_hi,
                            extra_cap_arg=extra_cap_arg,
                            is_pass2=is_pass2,
                        )
                        dom_cap_lim = tau_self_dom_lock_cap if is_pass2 else tau_self_lock_cap
                        if mcd is not None and msd_p is not None and msd_d is not None:
                            if (
                                (mcd <= tau_cross_lock_cap + 1e-6)
                                and (msd_p <= tau_self_lock_cap + 1e-6)
                                and (msd_d <= dom_cap_lim + 1e-6)
                            ):
                                best_lock = (mcd, msd_p, msd_d, cm_try, d_lo, d_hi, d_tag, r_ff_try, r_tag, r_dd_try, rdd_tag)
                                break
                    if best_lock is not None:
                        break
                if best_lock is not None:
                    break
            if best_lock is not None:
                break

        if best_lock is not None:
            mcd, msd_p, msd_d, cm_try, d_lo, d_hi, d_tag, r_ff_try, r_tag, r_dd_try, rdd_tag = best_lock
            tc_lock = min(float(mcd) + 0.005, float(tau_cross_lock_cap))
            ts_peer_lock = min(float(msd_p) + 0.005, float(tau_self_lock_cap))
            ts_dom_lock = min(float(msd_d) + 0.005, float(tau_self_dom_lock_cap if is_pass2 else tau_self_lock_cap))
            _log(
                f"[NON-STEPPING-DOWN LOCK-IN (fb_c, {pass_tag.rstrip('_')})] {bname} ({cm_try}, {d_tag}, {r_tag}, {rdd_tag}): "
                f"min_cd={100.0 * mcd:.2f}% -> tc={100.0 * tc_lock:.2f}%, "
                f"min_sd_peer={100.0 * msd_p:.2f}% -> ts_peer={100.0 * ts_peer_lock:.2f}%, "
                f"min_sd_dom={100.0 * msd_d:.2f}% -> ts_dom={100.0 * ts_dom_lock:.2f}%!"
            )
            cands = _solve_band_with_params(
                bname,
                tau_self_peer_cap=ts_peer_lock,
                tau_self_dom_cap=ts_dom_lock,
                tau_cross_cap=tc_lock,
                cross_mode=cm_try,
                r_ff_cap=r_ff_try,
                r_dd_cap=r_dd_try,
                eff5_floor=eff5,
                eff4_floor=eff4,
                def_lo_dual=d_lo,
                def_hi_dual=d_hi,
                extra_cap_arg=extra_cap_arg,
                is_pass2=is_pass2,
            )
            if cands:
                return {
                    "candidates": cands,
                    "band": bname,
                    "is_pass2": is_pass2,
                    "tau_self_peer": ts_peer_lock,
                    "tau_self_dom": ts_dom_lock,
                    "tau_cross": tc_lock,
                    "relax_note": (
                        f"{cap_tag}{pass_tag}lockin_{bname}_{cm_try}_{d_tag}_{r_tag}_{rdd_tag}"
                        f"_tsp{100.0 * ts_peer_lock:.2f}_tsd{100.0 * ts_dom_lock:.2f}_tc{100.0 * tc_lock:.2f}"
                    ),
                    "used_def_lo_dual": d_lo,
                    "cross_mode": cm_try,
                    "lock_audit": {
                        "min_feasible_cross_dom_pct": round(100.0 * mcd, 4),
                        "min_feasible_peer_self_dom_pct": round(100.0 * msd_p, 4),
                        "min_feasible_dom_self_dom_pct": round(100.0 * msd_d, 4),
                        "cross_mode": cm_try,
                    },
                }
        return None

    # =========================================================================
    # Band-Order + Tightened tau_self/tau_cross + Pass 2 Dominant-Champion Box:
    #   for bname in ("dual_merit_20_25", "dual_all_20_25"):
    #       for r15_cap_try in r15_cap_ladder:
    #           run Pass 1 (peer box) + Pass 2 (dominant-champion box if triggered)
    # =========================================================================
    chosen_pack: Optional[Dict[str, Any]] = None
    chosen_r15_cap: Optional[float] = None
    r15_cap_enforced = False
    pass_decision_log: List[Dict[str, Any]] = []

    effective_ladder: List[Optional[float]] = list(r15_cap_ladder) if r15_cap_ladder else [None]
    if not r15_row_idxs:
        effective_ladder = [None]

    for bname in ("dual_merit_20_25", "dual_all_20_25"):
        for r15_cap_try in effective_ladder:
            extra_cap_arg = (r15_row_idxs, float(r15_cap_try)) if (r15_cap_try is not None and r15_row_idxs) else None
            cap_tag = f"r15cap{int(round(100.0 * float(r15_cap_try)))}_" if r15_cap_try is not None else ""

            p1_pack = _run_single_band_pass(bname, extra_cap_arg=extra_cap_arg, cap_tag=cap_tag, is_pass2=False)
            p2_pack: Optional[Dict[str, Any]] = None
            selected_here: Optional[Dict[str, Any]] = None
            reason_here = ""

            if p1_pack is not None:
                best_p1 = _pick_best_candidate(p1_pack["candidates"], is_pass2=False)
                p1_has_dom = (dom_champ_name is not None) and (dom_champ_name in best_p1[0]["active_weights_by_name"])
                p1_wr = float(best_p1[0]["minimax_attacker_wr_pct"])
                if dom_champ_idx is not None and not p1_has_dom:
                    p2_pack = _run_single_band_pass(bname, extra_cap_arg=extra_cap_arg, cap_tag=cap_tag, is_pass2=True)
                    if p2_pack is not None:
                        best_p2 = _pick_best_candidate(p2_pack["candidates"], is_pass2=True)
                        p2_wr = float(best_p2[0]["minimax_attacker_wr_pct"])
                        if p1_wr > p2_wr + float(dom_pass2_margin_pp):
                            selected_here = p2_pack
                            reason_here = (
                                f"pass2_triggered_dom_excluded_gain_{p1_wr - p2_wr:.2f}pp_gt_{dom_pass2_margin_pp:.1f}pp"
                            )
                        else:
                            selected_here = p1_pack
                            reason_here = (
                                f"pass1_kept_dom_excluded_gain_{p1_wr - p2_wr:.2f}pp_le_{dom_pass2_margin_pp:.1f}pp"
                            )
                    else:
                        selected_here = p1_pack
                        reason_here = "pass1_kept_pass2_infeasible"
                else:
                    selected_here = p1_pack
                    reason_here = "pass1_ok_with_dom" if p1_has_dom else "pass1_ok_no_dom"
            else:
                if dom_champ_idx is not None:
                    p2_pack = _run_single_band_pass(bname, extra_cap_arg=extra_cap_arg, cap_tag=cap_tag, is_pass2=True)
                    if p2_pack is not None:
                        selected_here = p2_pack
                        reason_here = "pass2_triggered_pass1_infeasible"
                    else:
                        reason_here = "both_pass1_and_pass2_infeasible"
                else:
                    reason_here = "pass1_infeasible_no_dom"

            pass_decision_log.append({
                "band": bname,
                "r15_cap_pct": round(100.0 * float(r15_cap_try), 2) if r15_cap_try is not None else None,
                "p1_feasible": p1_pack is not None,
                "p2_feasible": p2_pack is not None,
                "selected_pass": ("pass2_dom" if selected_here["is_pass2"] else "pass1_peer") if selected_here else None,
                "reason": reason_here,
            })
            _log(
                f"[SELECTOR v3 STEP] band={bname} r15_cap={f'{100.0 * float(r15_cap_try):.2f}%' if r15_cap_try is not None else 'None'} "
                f"-> p1={p1_pack is not None} p2={p2_pack is not None} -> {reason_here}"
            )
            if selected_here is not None:
                chosen_pack = selected_here
                chosen_r15_cap = r15_cap_try
                r15_cap_enforced = r15_cap_try is not None
                break
        if chosen_pack is not None:
            break

    # Absolute last-resort emergency fallback (NEVER relaxes LINEAGE_CONFLICT_GROUPS or r_ff > 0.88!)
    if chosen_pack is None:
        _log(
            f"[EMERGENCY FALLBACK] Dual-defender bands infeasible across full ladder ({pass_decision_log}); "
            f"trying relaxed unconstrained dual-defender then emergency single-defender (anti-clone & r_ff<=0.88 strictly preserved)..."
        )
        for bname in ("dual_merit_20_25", "dual_all_20_25", "single_merit_15_25", "stepdown_10_15", "degrade_0_10"):
            for is_p2_try in ((True, False) if dom_champ_idx is not None else (False,)):
                for r_ff_try, r_dd_try, e5_try, e4_try in (
                    (max_r_farm_farm, max_r_def_def_fb_cross_arch, min_eff_sup_pass2 if is_p2_try else min_eff_sup_n5, min_eff_sup_pass2 if is_p2_try else min_eff_sup_n4),
                    (max_r_farm_farm_fb, max_r_def_def_fb_cross_arch, 3.20, 3.00),
                ):
                    cands = _solve_band_with_params(
                        bname,
                        tau_self_peer_cap=None,
                        tau_self_dom_cap=None,
                        tau_cross_cap=None,
                        cross_mode="def_sub",
                        r_ff_cap=r_ff_try,
                        r_dd_cap=r_dd_try,
                        eff5_floor=e5_try,
                        eff4_floor=e4_try,
                        def_lo_dual=0.09,
                        def_hi_dual=0.16,
                        extra_cap_arg=None,
                        is_pass2=is_p2_try,
                    )
                    if cands:
                        chosen_pack = {
                            "candidates": cands,
                            "band": bname,
                            "is_pass2": is_p2_try,
                            "tau_self_peer": 1.0,
                            "tau_self_dom": 1.0,
                            "tau_cross": 1.0,
                            "relax_note": f"emergency_{'p2_' if is_p2_try else ''}{bname}_rff{int(100 * r_ff_try)}",
                            "used_def_lo_dual": 0.09,
                            "cross_mode": "unconstrained_emergency",
                            "lock_audit": None,
                        }
                        break
                if chosen_pack is not None:
                    break
            if chosen_pack is not None:
                break

    if chosen_pack is None:
        raise RuntimeError("No feasible Stage-18 Anti-Clone Selector v3 Canonical Deploy Portfolio found!")

    candidates = chosen_pack["candidates"]
    used_pass2 = bool(chosen_pack["is_pass2"])
    chosen_band = str(chosen_pack["band"])
    effective_tau_self_peer = float(chosen_pack["tau_self_peer"])
    effective_tau_self_dom = float(chosen_pack["tau_self_dom"])
    effective_tau_cross = float(chosen_pack["tau_cross"])
    relax_note = str(chosen_pack["relax_note"])
    used_def_lo_dual = float(chosen_pack["used_def_lo_dual"])
    cross_mode_used = str(chosen_pack["cross_mode"])

    best_sol, best_ortho, best_pr = _pick_best_candidate(candidates, is_pass2=used_pass2)

    active_map = {str(k): float(v) for k, v in best_sol["active_weights_by_name"].items()}
    s_act = sum(active_map.values())
    active_map = {k: v / s_act for k, v in active_map.items()}
    eff_sup = float(1.0 / sum(v * v for v in active_map.values()))
    max_w_actual = max(active_map.values())
    min_w_actual = min(active_map.values())
    farm_share_actual = sum(v for k, v in active_map.items() if k not in ALL_CANONICAL_DEFENDER_NAMES)
    def_share_actual = sum(v for k, v in active_map.items() if k in ALL_CANONICAL_DEFENDER_NAMES)
    passive_share_actual = sum(v for k, v in active_map.items() if k in PASSIVE_FLAGSHIP_NAMES)
    s18_share_actual = sum(
        v for k, v in active_map.items() if k in S18_FARM_NAMES or k == DEFENDER_S18_RUSH_NAME
    )

    # Hard post-selection assertions (Anti-Clone + r_ff <= 0.88 + canonical pool!)
    selected_names = [col_names[i] for i in best_pr["sub"]]
    viol = _violates_lineage_conflicts(selected_names, active_lineage_a, active_conflict_edges)
    assert viol is None, f"ANTI-CLONE VIOLATION leaked into final selection: {viol} ({selected_names})"
    assert float(best_ortho["max_r_farm_farm"]) <= max_r_farm_farm_fb + 1e-6, (
        f"r_ff={best_ortho['max_r_farm_farm']} > {max_r_farm_farm_fb}"
    )

    is_dual_def = len(best_pr["def_sub"]) >= 2
    min_w_expected = used_def_lo_dual if is_dual_def else min_w_farm
    max_w_allowed = max_w_dom_champ if used_pass2 else max_w_cap
    assert passive_share_actual <= passive_flagship_ceil + 1e-5
    assert max_w_actual <= max_w_allowed + 1e-5
    assert min_w_actual >= min_w_expected - 1e-5
    for k, v in active_map.items():
        assert k in set(CANONICAL_FARM_CANDIDATES) | set(S18_DEPLOY_DEFENDER_POOL), f"Non-canonical member leaked: {k}"
        if (not used_pass2) or (k != dom_champ_name):
            if k not in ALL_CANONICAL_DEFENDER_NAMES:
                assert v <= max_w_cap + 1e-5, f"Non-d* farmer {k} exceeded max_w_cap: {v}"

    r15_att_wrs = {
        nm: round(100.0 * float(best_sol["attacker_wr_by_name"][nm]), 4)
        for nm in r15_att_names if nm in best_sol["attacker_wr_by_name"]
    }

    return {
        "portfolio_type": "CANONICAL_ANTICLONE_SELECTOR_V3_DUAL_DEF_S18_UNRESTRICTED",
        "matrix_shape": [int(M.shape[0]), int(M.shape[1])],
        "selection_regime": relax_note,
        "selection_pass": "pass2_dominant_champion_box" if used_pass2 else "pass1_standard_peer_box",
        "anticlone_guard": {
            "wb_init_name": wb_init_name,
            "lineage_a_clones": sorted(active_lineage_a),
            "conflict_edges": [list(e) for e in active_conflict_edges],
            "r_ff_cap_primary": max_r_farm_farm,
            "r_ff_cap_fb": max_r_farm_farm_fb,
            "verified_zero_lineage_conflicts": True,
        },
        "dominant_champion_audit": dom_champ_audit,
        "dominant_champion_name": dom_champ_name,
        "dominant_champion_included": bool(dom_champ_name and dom_champ_name in active_map),
        "pass_decision_log": pass_decision_log,
        "chosen_defender_band": chosen_band,
        "chosen_spec_label": best_pr["spec_label"],
        "dual_defender_present": is_dual_def,
        "cross_rows_mode": cross_mode_used,
        "r15_cap_ladder_pct": [round(100.0 * float(x), 2) if x is not None else None for x in effective_ladder],
        "r15_att_cap_used_pct": round(100.0 * float(chosen_r15_cap), 4) if chosen_r15_cap is not None else None,
        "r15_att_cap_enforced": r15_cap_enforced,
        "r15_att_wrs_pct": r15_att_wrs,
        "tau_self_primary_pct": round(100.0 * float(tau_self_primary), 3),
        "tau_self_dom_primary_pct": round(100.0 * float(tau_self_dom_primary), 3),
        "tau_cross_primary_pct": round(100.0 * float(tau_cross_primary), 3),
        "effective_tau_self_peer_pct": round(100.0 * float(effective_tau_self_peer), 3),
        "effective_tau_self_dom_pct": round(100.0 * float(effective_tau_self_dom), 3),
        "effective_tau_cross_pct": round(100.0 * float(effective_tau_cross), 3),
        "tie_band_pp": round(float(tie_band_pp), 3),
        "lockin_audit": chosen_pack["lock_audit"],
        "tier_pools": {
            "tier_a_mode": pools["tier_a_mode"],
            "tier_a_names": pools["tier_a_names"],
            "tier_b_names": pools["tier_b_names"],
            "tier_b_disqualified": pools["tier_b_disqualified"],
            "defender_merit": def_merit,
        },
        "unconstrained_canonical_deploy_lp_pct": (
            round(float(uncon_sol["minimax_attacker_wr_pct"]), 4) if uncon_sol is not None else None
        ),
        "unconstrained_canonical_worst_attacker": (
            str(uncon_sol["worst_attacker_name"]) if uncon_sol is not None else None
        ),
        "selected_names": selected_names,
        "active_weights_by_name": active_map,
        "eff_support": round(eff_sup, 6),
        "max_weight": round(max_w_actual, 6),
        "min_weight": round(min_w_actual, 6),
        "farm_share_pct": round(100.0 * farm_share_actual, 4),
        "defender_share_pct": round(100.0 * def_share_actual, 4),
        "passive_flagship_share_pct": round(100.0 * passive_share_actual, 4),
        "s18_share_pct": round(100.0 * s18_share_actual, 4),
        "self_dom_wr_pct": float(best_sol["self_dom_wr_pct"]),
        "self_dom_member": str(best_sol["self_dom_member"]),
        "peer_self_dom_wr_pct": float(best_sol["peer_self_dom_wr_pct"]),
        "peer_self_dom_member": str(best_sol["peer_self_dom_member"]),
        "cross_dom_wr_pct": float(best_sol["cross_dom_wr_pct"]),
        "cross_dom_member": str(best_sol["cross_dom_member"]),
        "cross_dom_def_sub_wr_pct": float(best_sol.get("cross_dom_def_sub_wr_pct", 0.0)),
        "cross_dom_def_sub_member": str(best_sol.get("cross_dom_def_sub_member", "")),
        "member_ev0_pct": dict(best_sol["member_ev0_pct"]),
        "minimax_attacker_wr": float(best_sol["minimax_attacker_wr"]),
        "minimax_attacker_wr_pct": round(100.0 * float(best_sol["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(best_sol["worst_attacker_name"]),
        "used_farm_max_w_cap": float(best_sol.get("used_farm_max_w_cap", max_w_allowed)),
        "attacker_wr_by_name": dict(best_sol["attacker_wr_by_name"]),
        "orthogonality_full": best_ortho,
        "num_feasible_candidates": len(candidates),
    }


def _solve_and_export_lp(
    pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    full_summaries: Mapping[str, Mapping[str, Any]],
    out_json: Path,
    phase: str,
) -> Dict[str, Any]:
    names = [str(m["name"]) for m in pop]
    shas = [str(m["sha256"]) for m in pop]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"{phase}: {len(missing)} missing pairs in matrix!")
    M, _, _ = cache.build_matrix(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells = cache.build_cells_map(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_all_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main"]
    elig_farm_mains = [i for i, m in enumerate(pop) if _is_farming_main(m)]
    pools = _get_canonical_tier_pools_s18(M, pop, full_summaries)
    canon_farm_cands = sorted(set(pools["tier_a_primary"]) | set(pools["tier_b_eligible"]))
    if not canon_farm_cands:
        canon_farm_cands = pools["all_canon_farmers"]
    canon_def_indices = pools["all_canon_defender_indices"]
    deploy_def_indices = pools["deploy_defender_indices"]
    elig_canonical_deploy = sorted(set(canon_farm_cands) | set(canon_def_indices))
    elig_canonical_deploy_pool = sorted(set(canon_farm_cands) | set(deploy_def_indices))

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm_all = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_farm_canon = solve_restricted_minimax_deploy(M, eligible_indices=canon_farm_cands, names=names)

    def _pack_box_lp(
        sub_idx: Sequence[int],
        f_idx: Sequence[int],
        d_idx: Sequence[int],
        f_lo: float,
        f_hi: float,
        sd_cap: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not f_idx or not sub_idx:
            return None
        gb: List[Tuple[Sequence[int], Optional[float], Optional[float]]] = [(f_idx, f_lo, f_hi)]
        if d_idx and f_hi < 1.0 - 1e-6:
            gb.append((d_idx, 1.0 - f_hi, 1.0 - f_lo))
        sol = _solve_bounded_box_minimax_lp(
            M, sub_idx, names,
            min_w_vec=[0.0 for _ in sub_idx],
            max_w_vec=[1.0 for _ in sub_idx],
            group_bounds=gb,
            max_self_dom=sd_cap,
            cross_eval_indices=canon_def_indices,
        )
        if sol is None:
            return None
        f_sh = 100.0 * sum(
            float(v) for k, v in sol["active_weights_by_name"].items() if k not in ALL_CANONICAL_DEFENDER_NAMES
        )
        d_sh = 100.0 * sum(
            float(v) for k, v in sol["active_weights_by_name"].items() if k in ALL_CANONICAL_DEFENDER_NAMES
        )
        return {
            "minimax_attacker_wr_pct": round(float(sol["minimax_attacker_wr_pct"]), 4),
            "worst_attacker_name": str(sol["worst_attacker_name"]),
            "self_dom_wr_pct": round(float(sol["self_dom_wr_pct"]), 4),
            "self_dom_member": str(sol["self_dom_member"]),
            "cross_dom_wr_pct": round(float(sol["cross_dom_wr_pct"]), 4),
            "cross_dom_member": str(sol["cross_dom_member"]),
            "eff_support": round(float(sol["eff_support"]), 4),
            "farm_share_pct": round(f_sh, 4),
            "defender_share_pct": round(d_sh, 4),
            "weights_pct": {k: round(100.0 * float(v), 4) for k, v in sol["active_weights_by_name"].items() if v > 1e-4},
        }

    canon_deploy_75_80 = _pack_box_lp(
        elig_canonical_deploy_pool if deploy_def_indices else elig_canonical_deploy,
        canon_farm_cands,
        deploy_def_indices if deploy_def_indices else canon_def_indices,
        0.75, 0.80,
    )
    canon_deploy_75_85 = _pack_box_lp(
        elig_canonical_deploy_pool if deploy_def_indices else elig_canonical_deploy,
        canon_farm_cands,
        deploy_def_indices if deploy_def_indices else canon_def_indices,
        0.75, 0.85,
    )
    canon_deploy_80_85 = _pack_box_lp(
        elig_canonical_deploy_pool if deploy_def_indices else elig_canonical_deploy,
        canon_farm_cands,
        deploy_def_indices if deploy_def_indices else canon_def_indices,
        0.80, 0.85,
    )

    dm_ge75_all = solve_basin_floored_deploy_minimax(
        M,
        eligible_indices=elig_all_mains,
        basin_groups={"farming": elig_farm_mains},
        min_basin_weight=0.75,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=list(range(len(pop))),
        names=names,
    )
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    farm_share_all_pct = 100.0 * sum(float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_"))
    s18_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items()
        if str(nm) in S18_FARM_NAMES or str(nm) == DEFENDER_S18_RUSH_NAME
    )

    ge75_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_ge75_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_ge75_all["worst_attacker_name"]),
        "eff_support": round(float(dm_ge75_all["eff_support"]), 4),
        "farming_share_pct": round(
            100.0 * sum(float(w) for nm, w in dm_ge75_all["weights_by_name"].items() if str(nm).startswith("farm_")), 4
        ),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_ge75_all["weights_by_name"].items() if v > 1e-4},
    }
    farm_only_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_all["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_all["eff_support"]), 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_all["weights_by_name"].items() if v > 1e-4},
    }
    farm_only_canon_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_canon["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_canon["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_canon["eff_support"]), 4),
        "canonical_farm_pool": [names[i] for i in canon_farm_cands],
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_canon["weights_by_name"].items() if v > 1e-4},
    }
    dual_all_weights = {k: round(float(v), 8) for k, v in dm["attacker_weights_by_name"].items()}

    export_v5_payoff_json(
        out_json,
        names,
        dm["weights"],
        M,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "restricted_minimax_deploy_exact_lp",
            "paths": {str(m["name"]): str(m.get("league_path") or m["path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "symmetric_nash": sym_nash.to_dict(names),
            "farming_deploy_share_pct": round(farm_share_all_pct, 4),
            "s18_deploy_share_pct": round(s18_share_all_pct, 4),
            "canonical_deploy_75_80_lp": canon_deploy_75_80,
            "canonical_deploy_75_85_lp": canon_deploy_75_85,
            "canonical_deploy_80_85_lp": canon_deploy_80_85,
            "constrained_ge75_farm_all_lp": ge75_all_summary,
            "farming_only_all_lp": farm_only_all_summary,
            "farming_only_canonical_lp": farm_only_canon_summary,
            "dual_attacker_weights": dual_all_weights,
        },
        deploy_minimax=dm,
    )

    def _fmt_cd(cd: Optional[Dict[str, Any]]) -> str:
        if cd is None:
            return "N/A"
        return (
            f"{cd['minimax_attacker_wr_pct']:.2f}% (worst={cd['worst_attacker_name']}, "
            f"self_dom={cd['self_dom_wr_pct']:.2f}%[{cd['self_dom_member']}], "
            f"cross_dom={cd['cross_dom_wr_pct']:.2f}%[{cd['cross_dom_member']}], eff_sup={cd['eff_support']:.2f}, "
            f"Farm={cd['farm_share_pct']:.1f}%, Def={cd['defender_share_pct']:.1f}%)"
        )

    _log(
        f"[{phase}] Exact Core LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains):\n"
        f"  1) All-Main Core LP           : {100.0 * dm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f}, Farm={farm_share_all_pct:.1f}%, S18={s18_share_all_pct:.1f}%)\n"
        f"     Weights                    : " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4) + "\n"
        f"  2a) Canonical Deploy [75-80%]F: {_fmt_cd(canon_deploy_75_80)}\n"
        f"  2b) Canonical Deploy [75-85%]F: {_fmt_cd(canon_deploy_75_85)}\n"
        f"  2c) Canonical Deploy [80-85%]F: {_fmt_cd(canon_deploy_80_85)}\n"
        f"  3) All-Mains >=75%-Farm LP    : {ge75_all_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={ge75_all_summary['worst_attacker_name']}, eff_sup={ge75_all_summary['eff_support']:.2f})\n"
        f"  4a) 100% Farm-Only (All)      : {farm_only_all_summary['minimax_attacker_wr_pct']:.2f}% (worst={farm_only_all_summary['worst_attacker_name']})\n"
        f"  4b) 100% Farm-Only (Canonical): {farm_only_canon_summary['minimax_attacker_wr_pct']:.2f}% (worst={farm_only_canon_summary['worst_attacker_name']})"
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_all_pct, 4),
        "s18_deploy_share_pct": round(s18_share_all_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "dual_attacker_weights": dual_all_weights,
        "canonical_deploy_75_80_lp": canon_deploy_75_80,
        "canonical_deploy_75_85_lp": canon_deploy_75_85,
        "canonical_deploy_80_85_lp": canon_deploy_80_85,
        "constrained_ge75_farm_all_lp": ge75_all_summary,
        "farming_only_all_lp": farm_only_all_summary,
        "farming_only_canonical_lp": farm_only_canon_summary,
        "symmetric_nash": sym_nash.to_dict(names),
        "payoff_json": str(out_json),
    }


# =============================================================================
# Step 18.0 — Lossless 14-Core Import, Dedicated 17-Agent Flagship Parity League & 4 Fork JSONs
# =============================================================================

def run_step_18_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_18_0_init"
    _log("=== STEP 18.0: Import Lossless 14-Core (91/91 Pairs), Dedicated 17-Agent Flagship Parity League & 4 Fork JSONs ===")
    t0 = time.perf_counter()
    pop_14, _, M_14, _ = _ensure_league_core_14_and_cache(sim_hash)
    n_checked_14 = _assert_league_all_unmasked(LEAGUE_CORE_14_DIR)
    assert n_checked_14 == 14

    pop_17_flag = _ensure_league_flagship_17(pop_14)
    assert len(pop_17_flag) == 17

    fork_flagship = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-18.1 Parity-Matched Flagship Pillar-1 >=19/20 Lock-In fork curriculum: "
            "50% v2026_4 R16-R28 + 45% v2026_5 R18-R28 BRF/GZ + 5% v2026_13 R11-R20 Anti-Cross, "
            "prob 0.42 -> 0.36 (u0..u200), held 0.36."
        ),
        "stages": [
            {
                "name": "s18_flagship_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.42, "prob_end": 0.36,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.45},
                    {"path": FORK_ARCHIVE_V13_ANTICROSS_TRAIN, "weight": 0.05},
                ],
            },
            {
                "name": "s18_flagship_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.36, "prob_end": 0.36,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.45},
                    {"path": FORK_ARCHIVE_V13_ANTICROSS_TRAIN, "weight": 0.05},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_FLAGSHIP_JSON, fork_flagship)

    fork_counter = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-18.2 Orthogonal Lineage-B2 Counter fork curriculum: "
            "35% v2026_18 + 25% v2026_16 + 20% v2026_5 + 10% v2026_4 + 10% v2026_14, "
            "prob 0.40 -> 0.34 (u0..u200), held 0.34."
        ),
        "stages": [
            {
                "name": "s18_counter_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.40, "prob_end": 0.34,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.10},
                    {"path": FORK_ARCHIVE_V14_S13EXP_TRAIN, "weight": 0.10},
                ],
            },
            {
                "name": "s18_counter_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.34, "prob_end": 0.34,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.10},
                    {"path": FORK_ARCHIVE_V14_S13EXP_TRAIN, "weight": 0.10},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_COUNTER_JSON, fork_counter)

    fork_rush_def = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-18.3 Light-Anchored Patched Rush Defender fork curriculum: "
            "45% v2026_18 + 35% v2026_16 + 20% v2026_15, "
            "prob 0.28 -> 0.18 (u0..u150), held 0.18."
        ),
        "stages": [
            {
                "name": "s18_rush_def_anneal",
                "start_upd": 0, "end_upd": 150, "schedule": "linear",
                "prob_start": 0.28, "prob_end": 0.18,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.45},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V15_ANTICROSS14_TRAIN, "weight": 0.20},
                ],
            },
            {
                "name": "s18_rush_def_hold",
                "start_upd": 150, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.18, "prob_end": 0.18,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.45},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V15_ANTICROSS14_TRAIN, "weight": 0.20},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_RUSH_DEF_JSON, fork_rush_def)

    fork_wb = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-18.5 Adaptive Lineage-Diverse Wave-B Closer (650u = 150u anchor + 500u pure-RL tail) fork curriculum: "
            "30% v2026_18 + 25% v2026_16 + 20% v2026_5 + 15% v2026_4 + 10% v2026_14, "
            "prob 0.38 -> 0.32 (u0..u150), held 0.32."
        ),
        "stages": [
            {
                "name": "s18_wb_anneal",
                "start_upd": 0, "end_upd": 150, "schedule": "linear",
                "prob_start": 0.38, "prob_end": 0.32,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.15},
                    {"path": FORK_ARCHIVE_V14_S13EXP_TRAIN, "weight": 0.10},
                ],
            },
            {
                "name": "s18_wb_hold",
                "start_upd": 150, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.32, "prob_end": 0.32,
                "archives": [
                    {"path": FORK_ARCHIVE_V18_S17EXP_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V16_S15EXP_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.15},
                    {"path": FORK_ARCHIVE_V14_S13EXP_TRAIN, "weight": 0.10},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_WB_JSON, fork_wb)

    for fp, exp_u0, u_mid, exp_mid in (
        (FORK_STAGES_FLAGSHIP_JSON, 0.42, 200, 0.36),
        (FORK_STAGES_COUNTER_JSON, 0.40, 200, 0.34),
        (FORK_STAGES_RUSH_DEF_JSON, 0.28, 150, 0.18),
        (FORK_STAGES_WB_JSON, 0.38, 150, 0.32),
    ):
        sched = ForkStageScheduler.from_json(fp)
        assert abs(sched.resolve(0)["fork_prob"] - exp_u0) < 1e-6
        assert abs(sched.resolve(u_mid)["fork_prob"] - exp_mid) < 1e-6
        assert abs(sched.resolve(649)["fork_prob"] - exp_mid) < 1e-6

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "cached_core_14x14_pairs": 91,
        "league_core_14_count": len(pop_14),
        "league_flagship_17_count": len(pop_17_flag),
        "all_14_unmasked_verified": True,
        "all_17_flagship_unmasked_verified": True,
        "matrix_shape": list(M_14.shape),
        "core_names": [m["name"] for m in pop_14],
        "flagship_league_names": [m["name"] for m in pop_17_flag],
        "shared_m5d_seeds": {"dfaref": M5D_SEED_DFAREF, "grandmaster": M5D_SEED_GRANDMASTER},
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    _log(
        f"[Step 18.0 OK] 91/91 verified 14x14 lossless unrestricted core pairs ready (0 missing, "
        f"offside_s12_rush_defender permanently retired, 0 masked Stage-9 mains) | "
        f"league_core_14={len(pop_14)} | league_flagship_s18={len(pop_17_flag)} (17/17 unmasked) | "
        f"4 Stage-18 fork stage JSONs validated (incl. v2026_18) | shared M5d seeds=({M5D_SEED_DFAREF}, {M5D_SEED_GRANDMASTER}) ({dt:.1f}s)."
    )
    return info


# =============================================================================
# Pillar-1 Evaluation & Deterministic 2-Endpoint Lexicographic Key
# =============================================================================

def _evaluate_pillar1_s18_main(
    name: str,
    fs: Mapping[str, Any],
    m5d: Mapping[str, Any],
    tail_drift: float,
) -> Dict[str, Any]:
    t1_pass = int(fs["tier1_passed"]) >= 19
    m4_pass = (
        float(fs["m4_mean_wr"]) >= 68.0
        and float(fs["m4_farmed_rate"]) >= 98.0
        and float(fs["m4_max_abs_skew"]) <= 8.0
    )
    m5_pass = (float(fs["m5_randlock_wr"]) >= 68.0) and (float(fs["m5_c3_wr"]) >= 88.0)
    m5d_pass = (float(m5d["dfaref_200g"]["wr_pct"]) >= 80.0) and (float(m5d["grandmaster_200g"]["wr_pct"]) >= 78.0)
    drift_pass = float(tail_drift) >= -15.0
    all_pass = t1_pass and m4_pass and m5_pass and m5d_pass and drift_pass
    return {
        "name": name,
        "forbid_subbrf_farm_p2": False,
        "pillar1_pass": all_pass,
        "tier1_passed": int(fs["tier1_passed"]),
        "t1_ge19": t1_pass,
        "m4_mean_wr": float(fs["m4_mean_wr"]),
        "m4_farmed_wr": float(fs["m4_farmed_wr"]),
        "m4_farmed_rate": float(fs["m4_farmed_rate"]),
        "m4_max_abs_skew": float(fs["m4_max_abs_skew"]),
        "m4_mean_abs_skew": float(fs.get("m4_mean_abs_skew", 0.0)),
        "m4_pass": m4_pass,
        "m5_randlock_wr": float(fs["m5_randlock_wr"]),
        "m5_c3_wr": float(fs["m5_c3_wr"]),
        "m5_pass": m5_pass,
        "m5d_dfaref_wr": float(m5d["dfaref_200g"]["wr_pct"]),
        "m5d_gm_wr": float(m5d["grandmaster_200g"]["wr_pct"]),
        "m5d_pass": m5d_pass,
        "tail_max20_drift_pct": float(tail_drift),
        "drift_pass": drift_pass,
    }


def _flagship_endpoint_rank_key(
    p1: Mapping[str, Any],
    fs: Mapping[str, Any],
) -> Tuple[int, int, int, int, int, float]:
    """
    Deterministic Stage-18 2-Endpoint Lexicographic Key:
      `(pillar1_pass, tier1_passed, int(m5d_pass), int(m5_pass), int(m4_pass), peak_30_r18)`
    """
    return (
        int(bool(p1["pillar1_pass"])),
        int(p1["tier1_passed"]),
        int(bool(p1["m5d_pass"])),
        int(bool(p1["m5_pass"])),
        int(bool(p1["m4_pass"])),
        round(float(fs.get("peak_30_r18", 0.0)), 6),
    )


# =============================================================================
# Shared Stage-18 Unrestricted Decoupled Main / Defender Trainer Helper
# =============================================================================

def _run_s18_agent(
    *,
    sim_hash: str,
    run_name: str,
    tag: str,
    save_dir: Path,
    league_dir: Path,
    meta_json: Path,
    fork_stages_json: Path,
    init_ckpt: Path,
    expand_from_flat: bool,
    reset_critic_farm_residuals: bool,
    league_frac: str,
    updates: int,
    save_every: int,
    tail_start_upd: Optional[int],
    critic_warmup_updates: int,
    critic_lr: str,
    lr: str,
    lr_end: str,
    ent_coef: str,
    ent_coef_end: str,
    sub_ent_mult: str,
    type_explore_eps: Optional[str],
    type_explore_anneal_start: int,
    type_explore_anneal_end: int,
    kl_anchor_ckpt: Optional[Path],
    kl_coef: str,
    kl_anneal_end: int,
    kl_max_round: int,
    kl_nonwait_mult: float,
    kl_ptr_coef: float,
    kl_farm_p1_bonus: float,
    kl_farm_conv_steer: float,
    kl_conv_steer_cash_gate: bool,
    kl_dead_ll_only: bool,
    kl_subbrf_p2_beta: float,
    kl_subbrf_p2_hold_frac: float,
    seed: int,
    expect_wait1_split: bool,
    extra_keep_pts: Sequence[str] = (),
    enable_u700_lexicographic_retention: bool = False,
) -> Dict[str, Any]:
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    log_file = LOG_ROOT / f"{run_name}.log"
    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[{run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _assert_unmasked_ckpt(init_ckpt, label=f"init:{init_ckpt.name}")
    n_lg = _assert_league_all_unmasked(league_dir)
    _log(
        f"=== TRAIN {run_name}: {updates}u, T=256, mode=31, league_frac={league_frac}, K_sim=6, v4_frac=0, "
        f"forbid_subbrf_farm_p2=False (100% UNRESTRICTED), tower_encoder=decoupled_v1 "
        f"(expand_from_flat={expand_from_flat}, reset_critic_farm_res={reset_critic_farm_residuals}), "
        f"league={league_dir.name}({n_lg} unmasked), init={init_ckpt.parent.name}/{init_ckpt.name}, "
        f"lr={lr}->{lr_end}, ent={ent_coef}->{ent_coef_end}, critic_warmup={critic_warmup_updates} (clr={critic_lr}), "
        f"eps={type_explore_eps}, KLA={kl_coef}@U{kl_anneal_end}(anchor={'NONE' if kl_anchor_ckpt is None else kl_anchor_ckpt.parent.name + '/' + kl_anchor_ckpt.name}, "
        f"maxR={kl_max_round}, ptr={kl_ptr_coef}, p1_bonus={kl_farm_p1_bonus}, conv_steer={kl_farm_conv_steer}, "
        f"cash_gate={kl_conv_steer_cash_gate}, dead_ll={kl_dead_ll_only}, beta={kl_subbrf_p2_beta}, hold={kl_subbrf_p2_hold_frac}) ==="
    )

    if not final_ckpt.is_file():
        cmd = [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--tower-encoder-mode", "decoupled_v1",
            "--zero-critic-farm-p2-init" if expand_from_flat else "--no-zero-critic-farm-p2-init",
            "--init-ckpt", str(init_ckpt),
            "--save-dir", str(save_dir),
            "--run-name", run_name,
            "--league-dir", str(league_dir),
            "--league-frac", str(league_frac),
            "--pfsp-mode", "nash",
            "--payoff-json", str(meta_json),
            "--pfsp-k-sim", "6",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-frac", "0",
            "--mode", "31",
            "--shaping", "0.0",
            "--sim2real",
            "--search-every", "0",
            "--wait1-only",
            "--disable-reserve",
            "--allow-hash-mismatch",
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(updates),
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", str(critic_warmup_updates),
            "--lr", lr,
            "--lr-end", lr_end,
            "--critic-lr", critic_lr,
            "--ent-coef", ent_coef,
            "--ent-coef-end", ent_coef_end,
            "--sub-ent-mult", sub_ent_mult,
            "--clip-coef", "0.15",
            "--target-kl", "0.015",
            "--gamma", "1.0",
            "--gae-lambda", "0.998",
            "--fork-stages-json", str(fork_stages_json),
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", str(save_every),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        if reset_critic_farm_residuals:
            cmd.append("--reset-critic-farm-residuals-init")
        if type_explore_eps is not None:
            cmd.extend([
                "--type-explore-eps", str(type_explore_eps),
                "--type-explore-eps-end", "0.0",
                "--type-explore-eps-anneal-start", str(type_explore_anneal_start),
                "--type-explore-eps-anneal-end", str(type_explore_anneal_end),
            ])
        if kl_anchor_ckpt is not None and float(kl_coef) > 0.0:
            cmd.extend([
                "--kl-anchor-ckpt", str(kl_anchor_ckpt),
                "--kl-anchor-coef", str(kl_coef),
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", str(kl_anneal_end),
                "--kl-anchor-max-round", str(kl_max_round),
                "--kl-anchor-nonwait-mult", str(kl_nonwait_mult),
                "--kl-anchor-ptr-coef", str(kl_ptr_coef),
            ])
            if kl_farm_p1_bonus > 0.0:
                cmd.extend(["--kl-anchor-farm-p1-bonus", str(kl_farm_p1_bonus)])
            if kl_farm_conv_steer > 0.0:
                cmd.extend(["--kl-anchor-farm-conv-steer", str(kl_farm_conv_steer)])
            if kl_conv_steer_cash_gate:
                cmd.append("--kl-anchor-conv-steer-cash-gate")
            if kl_dead_ll_only:
                cmd.extend([
                    "--kl-anchor-mask-subbrf-farm-p2",
                    "--kl-anchor-dead-ll-only",
                    "--kl-anchor-subbrf-p2-beta", str(kl_subbrf_p2_beta),
                    "--kl-anchor-subbrf-p2-hold-frac", str(kl_subbrf_p2_hold_frac),
                ])
            else:
                cmd.extend(["--kl-anchor-subbrf-p2-beta", "0.0"])

        dt = _run_cmd(cmd, desc=f"Train {run_name} ({updates}u, decoupled_v1, UNRESTRICTED)")
        keep_pts = [f"ckpt_u{updates}.pt", "latest.pt"] + list(extra_keep_pts)
        if tail_start_upd is not None:
            keep_pts.append(f"ckpt_u{tail_start_upd}.pt")
        _prune_ckpt_dir(save_dir, keep_pts)
    else:
        dt = 0.0
        _log(f"[{run_name}] {final_ckpt.name} already exists; running evaluations if needed.")

    wait1_split_verified = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=expect_wait1_split)
    _verify_log_absent(log_file, FORBID_SUBBRF_TRUE_MARKER, "UNRESTRICTED_PURE_RL")
    if kl_conv_steer_cash_gate:
        _verify_log_marker(log_file, CONV_CASH_GATE_MARKER, "CONV_STEER_CASH_GATE", required=True)
    if expand_from_flat:
        _verify_log_marker(log_file, TOWER_ENC_EXPAND_MARKER, "DECOUPLED_EXPAND", required=True)
    if reset_critic_farm_residuals:
        _verify_log_marker(log_file, CRITIC_RESID_RESET_MARKER, "CRITIC_RESID_RESET", required=True)
    else:
        _verify_log_absent(log_file, CRITIC_RESID_RESET_MARKER, "CRITIC_PRESERVED_NO_RESET")
    ckpt_audit = _assert_canonical_s18_ckpt(final_ckpt, label=run_name, require_decoupled=True)

    # Run --tier fast ONLY at u200/u150 pure-RL tail start (logging Peak30|R18+, DfaP30, UpgFarmP1, w01_11!)
    tail_probe: Optional[Dict[str, Any]] = None
    tail_base_m20: Optional[float] = None
    if tail_start_upd is not None:
        tail_ckpt = save_dir / f"ckpt_u{tail_start_upd}.pt"
        if not tail_ckpt.is_file():
            raise FileNotFoundError(f"Expected tail-start checkpoint missing: {tail_ckpt}")
        rep_tail = eval_offside_suite(tail_ckpt, "fast", f"{run_name}_u{tail_start_upd:04d}_fast")
        tail_probe = _extract_fast_summary(rep_tail)
        tail_base_m20 = float(tail_probe["max_20_plus"])
        tm1b = tail_probe["m1b"]
        _log(
            f"[{run_name} U{tail_start_upd} TAIL BASELINE] Fast={tail_probe['fast_passed']}/{tail_probe['fast_total']} | "
            f"EF={tail_probe['early_farm_pct']:.1f}% Max20={tail_probe['max_20_plus']:.3f} Conv={tail_probe['conv_ratio']:.3f} "
            f"UpgFarmP1={tail_probe['upg_farm_p1']:.3f} 1st20={tail_probe['first_20_r']:.2f}R "
            f"Peak30|R18+={tail_probe['peak_30_r18']:.3f} DfaP30={tail_probe['dfa_peak_30_r18']:.3f} | "
            f"w01_11={tm1b['upg_f_wasted_01_11']} w21_31={tm1b['upg_f_wasted_21_31']} strand={tm1b['stranded_x1_frac']} "
            f"VB={tm1b['upg_f_vb_x2']} Bank={tm1b['upg_f_bank_x3']} BIA={tm1b['upg_f_bia_x4']} | "
            f"DfaRef={tail_probe['dfa_ref_wr']:.1f}% R13={tail_probe['r13_pun_wr']:.1f}% "
            f"M4={tail_probe['m4_mean_wr']:.1f}% M5={tail_probe['m5_randlock_wr']:.1f}%"
        )

    # Full audit + shared-seed M5d at primary final update (zero duplicate fast eval!)
    full_stem = f"{run_name}_u{updates:04d}_full"
    fs, fd, m5d_s, tail_drift = _run_full_audit_bundle(
        run_name, final_ckpt, full_stem, tail_base_m20
    )

    active_ckpt = final_ckpt
    active_update = int(updates)
    active_full_json = LOG_ROOT / f"{full_stem}.json"
    active_fs = fs
    active_fd = fd
    active_m5d = m5d_s
    active_tail_drift = tail_drift
    active_ckpt_audit = ckpt_audit
    endpoint_retention_info: Optional[Dict[str, Any]] = None

    # Pre-Registered 2-Endpoint Lexicographic Retention (`{ckpt_u750.pt, ckpt_u700.pt}`, BOTH >= 500u tail!):
    if enable_u700_lexicographic_retention and updates == 750 and tail_drift is not None:
        p1_750 = _evaluate_pillar1_s18_main(run_name, fs, m5d_s, float(tail_drift))
        rank_750 = _flagship_endpoint_rank_key(p1_750, fs)
        ckpt_u700 = save_dir / "ckpt_u700.pt"
        ep_u750_rec = {
            "ckpt": str(final_ckpt.resolve()),
            "update": 750,
            "pure_rl_tail_u": 550,
            "pillar1_check": p1_750,
            "rank_key": list(rank_750),
            "full_json": str(active_full_json.resolve()),
        }
        ep_u700_rec: Optional[Dict[str, Any]] = None
        selected_ep = "ckpt_u750.pt"
        sel_reason = "u750_passed_all_pillar1_gates" if p1_750["pillar1_pass"] else "u700_missing"

        if (not p1_750["pillar1_pass"]) and ckpt_u700.is_file():
            _log(
                f"[PRE-REGISTERED 2-ENDPOINT RETENTION] {run_name} ckpt_u750.pt missed Pillar-1 "
                f"(rank_750={rank_750}, T1={p1_750['tier1_passed']}/20, M4={p1_750['m4_mean_wr']:.2f}%, "
                f"M5={p1_750['m5_randlock_wr']:.1f}/{p1_750['m5_c3_wr']:.1f}%, "
                f"M5d={p1_750['m5d_dfaref_wr']:.1f}/{p1_750['m5d_gm_wr']:.1f}%, drift={tail_drift:+.1f}%) -> "
                f"evaluating pre-registered ckpt_u700.pt (500u pure-RL tail) on identical full suite + shared-seed M5d!"
            )
            u700_audit = _assert_canonical_s18_ckpt(ckpt_u700, label=f"{run_name}_u700", require_decoupled=True)
            u700_stem = f"{run_name}_u0700_full"
            fs700, fd700, m5d700, drift700 = _run_full_audit_bundle(
                f"{run_name}_u700", ckpt_u700, u700_stem, tail_base_m20
            )
            p1_700 = _evaluate_pillar1_s18_main(run_name, fs700, m5d700, float(drift700 or 0.0))
            rank_700 = _flagship_endpoint_rank_key(p1_700, fs700)
            ep_u700_rec = {
                "ckpt": str(ckpt_u700.resolve()),
                "update": 700,
                "pure_rl_tail_u": 500,
                "pillar1_check": p1_700,
                "rank_key": list(rank_700),
                "full_json": str((LOG_ROOT / f"{u700_stem}.json").resolve()),
                "full_summary": fs700,
                "fast_derived_final": fd700,
                "m5d_summary": m5d700,
                "tail_max20_drift_pct": drift700,
            }
            if rank_700 > rank_750:
                active_ckpt = ckpt_u700
                active_update = 700
                active_full_json = LOG_ROOT / f"{u700_stem}.json"
                active_fs = fs700
                active_fd = fd700
                active_m5d = m5d700
                active_tail_drift = drift700
                active_ckpt_audit = u700_audit
                selected_ep = "ckpt_u700.pt"
                sel_reason = f"u700_promoted_lexicographic_rank_{rank_700}_gt_{rank_750}"
                _log(
                    f"[2-ENDPOINT PROMOTION] PROMOTED ckpt_u700.pt (500u pure-RL tail) as active {run_name} checkpoint! "
                    f"(rank_700={rank_700} > rank_750={rank_750} | T1={p1_700['tier1_passed']}/20, "
                    f"M4={p1_700['m4_mean_wr']:.2f}%, M5={p1_700['m5_randlock_wr']:.1f}/{p1_700['m5_c3_wr']:.1f}%, "
                    f"M5d={p1_700['m5d_dfaref_wr']:.1f}/{p1_700['m5d_gm_wr']:.1f}%, peak30={fs700['peak_30_r18']:.3f})"
                )
            else:
                sel_reason = f"u750_retained_lexicographic_rank_{rank_750}_ge_{rank_700}"
                _log(
                    f"[2-ENDPOINT RETENTION] Kept ckpt_u750.pt active "
                    f"(rank_750={rank_750} >= rank_700={rank_700})."
                )
        else:
            _log(
                f"[2-ENDPOINT RETENTION] {run_name} selected ckpt_u750.pt directly "
                f"(reason={sel_reason}, pillar1_pass={p1_750['pillar1_pass']}, T1={p1_750['tier1_passed']}/20)."
            )

        endpoint_retention_info = {
            "enabled": True,
            "selected_endpoint": selected_ep,
            "selection_reason": sel_reason,
            "u750": ep_u750_rec,
            "u700": ep_u700_rec,
        }

    info = {
        "sim_hash": sim_hash,
        "run_name": run_name,
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": "decoupled_v1",
        "expand_from_flat": expand_from_flat,
        "reset_critic_farm_residuals": reset_critic_farm_residuals,
        "kl_dead_ll_only": kl_dead_ll_only,
        "kl_conv_steer_cash_gate": kl_conv_steer_cash_gate,
        "ckpt_audit": active_ckpt_audit,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kl_anchor_ckpt) if kl_anchor_ckpt is not None else None,
        "train_meta_json": str(meta_json),
        "fork_stages_json": str(fork_stages_json),
        "wait1_split_verified": wait1_split_verified,
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(active_ckpt.resolve()),
        "final_sha256": sha256_file(active_ckpt),
        "tail_start_update": tail_start_upd,
        "final_update": active_update,
        "trained_updates": int(updates),
        "tail_probe": tail_probe,
        "tail_max20_drift_pct": active_tail_drift,
        "full_json": str(active_full_json.resolve()),
        "full_summary": active_fs,
        "fast_derived_final": active_fd,
        "m5d_summary": active_m5d,
        "endpoint_retention": endpoint_retention_info,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 18.1 — Wave-A Main #1: farm_s18_flagship (750u, 550u Strict Pure-RL Tail)
#             Dedicated 17-Agent Parity-Matched League + Self-Anchored s13_flagship
# =============================================================================

def run_step_18_1_flagship(sim_hash: str) -> Dict[str, Any]:
    pop_14, _, M_14, cells_14 = _ensure_league_core_14_and_cache(sim_hash)
    pop_17_flag = _ensure_league_flagship_17(pop_14)
    names_17 = [m["name"] for m in pop_17_flag]
    M_17_flag = np.full((17, 17), 0.5, dtype=np.float64)
    M_17_flag[:14, :14] = M_14

    # Exact 17-Agent Parity League Weights (sum = 1.00):
    #   Parity Macro (0.72): s13_flag 0.36 + e15_self 0.16 + s15_wB 0.08 + s14_flag 0.06 + s17_flag 0.06
    #   Anti-Rush/Cross (0.23): s16_rush 0.07 + e16_cross 0.06 + e17_cross 0.06 + e15_cross 0.04
    #   Remaining 8 agents: 0.05 / 8 = 0.00625 each!
    w17 = _build_exact_weights(
        names_17,
        {
            # Parity Macro (0.72)
            "farm_s13_flagship": 0.36,
            "exp_farm15_self": 0.16,
            "farm_s15_wB": 0.08,
            "farm_s14_flagship": 0.06,
            "farm_s17_flagship": 0.06,
            # Anti-Rush/Cross (0.23)
            "offside_s16_rush_defender": 0.07,
            "exp_farm16_cross": 0.06,
            "exp_farm17_cross": 0.06,
            "exp_farm15_cross": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_17_flag, M_17_flag, cells_14, w17,
        LOG_ROOT / "meta_s18_flagship.json",
        "offside_farm_s18_flagship_train_meta",
        sim_hash,
    )
    init_and_anchor_ck = S13_CKPT_ROOT / "farm_s13_flagship" / "ckpt_u750.pt"
    return _run_s18_agent(
        sim_hash=sim_hash,
        run_name="farm_s18_flagship",
        tag="step_18_1_farm_s18_flagship",
        save_dir=FLAGSHIP_SAVE_DIR,
        league_dir=LEAGUE_FLAGSHIP_S18_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FLAGSHIP_JSON,
        init_ckpt=init_and_anchor_ck,
        expand_from_flat=False,
        reset_critic_farm_residuals=False,  # PRESERVE farm_s13_flagship's 9/10 calibrated critic!
        league_frac="0.50",  # 160 SelfPlay envs = +67% Republic reinforcement!
        updates=750,
        save_every=50,
        tail_start_upd=200,
        critic_warmup_updates=35,
        critic_lr="3.5e-4",
        lr="3.0e-5",
        lr_end="1.0e-5",
        ent_coef="0.0008",
        ent_coef_end="0.00012",
        sub_ent_mult="0.12",
        type_explore_eps="0.0015",
        type_explore_anneal_start=35,
        type_explore_anneal_end=130,
        kl_anchor_ckpt=init_and_anchor_ck,
        kl_coef="0.018",
        kl_anneal_end=200,
        kl_max_round=20,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=3.5,
        kl_farm_conv_steer=0.40,
        kl_conv_steer_cash_gate=True,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.14,
        kl_subbrf_p2_hold_frac=0.65,
        seed=18101,
        expect_wait1_split=_has_wait1_false_ckpt(pop_17_flag),
        extra_keep_pts=("ckpt_u700.pt",),
        enable_u700_lexicographic_retention=True,
    )


# =============================================================================
# Step 18.2 — Wave-A Main #2: farm_s18_counter (750u, Orthogonal Lineage-B2 Peer)
# =============================================================================

def run_step_18_2_counter(sim_hash: str) -> Dict[str, Any]:
    pop_14, _, M_14, cells_14 = _ensure_league_core_14_and_cache(sim_hash)
    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    flag_ck = Path(s181["final_ckpt"])
    if not flag_ck.is_file():
        raise FileNotFoundError(f"Missing farm_s18_flagship active ckpt for league_core_15: {flag_ck}")

    members_15_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_14] + [
        {"name": "farm_s18_flagship", "role": "main", "src": str(flag_ck.resolve())},
    ]
    pop_15 = _populate_league(members_15_spec, LEAGUE_CORE_15_DIR, clean=True)
    names_15 = [m["name"] for m in pop_15]
    M_15 = np.full((15, 15), 0.5, dtype=np.float64)
    M_15[:14, :14] = M_14

    # Exact 15-agent mix: explicit sum = 0.96 across 8 agents; remaining 7 core agents = 0.04/7 uniform
    w15 = _build_exact_weights(
        names_15,
        {
            "exp_farm17_self": 0.28,
            "farm_s17_wB": 0.18,
            "exp_farm17_cross": 0.14,
            "exp_farm16_cross": 0.14,
            "exp_farm16_self": 0.08,
            "offside_s14_jugg_defender": 0.05,
            "offside_s16_rush_defender": 0.05,
            "farm_s18_flagship": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_15, M_15, cells_14, w15,
        LOG_ROOT / "meta_s18_counter.json",
        "offside_farm_s18_counter_train_meta",
        sim_hash,
    )
    # ZERO s16_wB ancestry! Init & anchor from farm_s16_flagship/ckpt_u750.pt preserving its 8/10 critic!
    init_and_anchor_ck = S16_CKPT_ROOT / "farm_s16_flagship" / "ckpt_u750.pt"
    return _run_s18_agent(
        sim_hash=sim_hash,
        run_name="farm_s18_counter",
        tag="step_18_2_farm_s18_counter",
        save_dir=COUNTER_SAVE_DIR,
        league_dir=LEAGUE_CORE_15_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_COUNTER_JSON,
        init_ckpt=init_and_anchor_ck,
        expand_from_flat=False,
        reset_critic_farm_residuals=False,  # PRESERVE farm_s16_flagship's 8/10 critic!
        league_frac="0.80",
        updates=750,
        save_every=50,
        tail_start_upd=200,
        critic_warmup_updates=35,
        critic_lr="4.0e-4",
        lr="5.0e-5",
        lr_end="1.4e-5",
        ent_coef="0.0014",
        ent_coef_end="0.00020",
        sub_ent_mult="0.16",
        type_explore_eps="0.0022",
        type_explore_anneal_start=35,
        type_explore_anneal_end=140,
        kl_anchor_ckpt=init_and_anchor_ck,
        kl_coef="0.010",
        kl_anneal_end=200,
        kl_max_round=10,  # Frees ALL of R11-R45!
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=3.0,
        kl_farm_conv_steer=1.15,
        kl_conv_steer_cash_gate=True,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.28,
        kl_subbrf_p2_hold_frac=0.78,
        seed=18201,
        expect_wait1_split=_has_wait1_false_ckpt(pop_15),
    )


# =============================================================================
# Step 18.3 — Patched Rush Partner: offside_s18_rush_defender (500u, 400u Pure-RL Tail)
# =============================================================================

def run_step_18_3_rush_defender(sim_hash: str) -> Dict[str, Any]:
    pop_14, _, M_14, cells_14 = _ensure_league_core_14_and_cache(sim_hash)
    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    s182 = _read_json(_done_path("step_18_2_farm_s18_counter"))
    flag_ck = Path(s181["final_ckpt"])
    cnt_ck = Path(s182["final_ckpt"])
    if not flag_ck.is_file() or not cnt_ck.is_file():
        raise FileNotFoundError("Missing Wave-A farmer ckpt(s) required for league_core_16.")

    members_16_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_14] + [
        {"name": "farm_s18_flagship", "role": "main", "src": str(flag_ck.resolve())},
        {"name": "farm_s18_counter", "role": "main", "src": str(cnt_ck.resolve())},
    ]
    pop_16 = _populate_league(members_16_spec, LEAGUE_CORE_16_DIR, clean=True)
    names_16 = [m["name"] for m in pop_16]
    M_16 = np.full((16, 16), 0.5, dtype=np.float64)
    M_16[:14, :14] = M_14

    # Exact 16-agent mix: explicit sum = 0.96 across 7 agents; remaining 9 agents = 0.04/9 uniform
    w16 = _build_exact_weights(
        names_16,
        {
            "exp_farm17_self": 0.28,
            "exp_farm16_self": 0.22,
            "exp_farm17_cross": 0.18,
            "exp_farm16_cross": 0.12,
            "farm_s17_wB": 0.06,
            "farm_s18_counter": 0.05,
            "offside_s14_jugg_defender": 0.05,
        },
    )
    meta_json = _export_train_meta(
        pop_16, M_16, cells_14, w16,
        LOG_ROOT / "meta_s18_rush_defender.json",
        "offside_s18_rush_defender_train_meta",
        sim_hash,
    )
    init_ck = LEAGUE_CORE_14_DIR / "offside_s16_rush_defender.pt"
    return _run_s18_agent(
        sim_hash=sim_hash,
        run_name=DEFENDER_S18_RUSH_NAME,
        tag="step_18_3_offside_s18_rush_defender",
        save_dir=RUSH_DEF_SAVE_DIR,
        league_dir=LEAGUE_CORE_16_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_RUSH_DEF_JSON,
        init_ckpt=init_ck,
        expand_from_flat=False,  # Already canonical decoupled_v1, wait1_only=True!
        reset_critic_farm_residuals=False,  # Preserved critic!
        league_frac="0.80",
        updates=500,
        save_every=50,
        tail_start_upd=None,
        critic_warmup_updates=35,
        critic_lr="6.0e-4",
        lr="6.0e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.00035",
        sub_ent_mult="0.22",
        type_explore_eps=None,
        type_explore_anneal_start=0,
        type_explore_anneal_end=0,
        # Light R1-R10 Rush-Identity Anchor (u0..u100, exact 0.0 in u101..u500), NO farm steering/dead-LL!
        kl_anchor_ckpt=init_ck,
        kl_coef="0.008",
        kl_anneal_end=100,
        kl_max_round=10,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=0.0,
        kl_farm_p1_bonus=0.0,
        kl_farm_conv_steer=0.0,
        kl_conv_steer_cash_gate=False,
        kl_dead_ll_only=False,
        kl_subbrf_p2_beta=0.0,
        kl_subbrf_p2_hold_frac=0.0,
        seed=18301,
        expect_wait1_split=_has_wait1_false_ckpt(pop_16),
    )


# =============================================================================
# Exploiter Trainer & Mixture Eval Helpers (100% UNRESTRICTED + decoupled_v1)
# =============================================================================

def _train_s18_exploiter(
    *,
    ename: str,
    init_ckpt: str,
    init_from: str,
    league_dir: Path,
    port_json: Path,
    updates: int,
    seed: int,
    e_tag: str,
    expect_wait1_split: bool,
) -> Dict[str, Any]:
    save_dir = CKPT_ROOT / ename
    latest_pt = save_dir / "latest.pt"
    log_file = LOG_ROOT / f"{ename}.log"
    if _is_done(e_tag) and latest_pt.is_file():
        _log(f"[EXPLOITER CACHED] {ename} already trained; skipping.")
        return _read_json(_done_path(e_tag))

    init_meta = _assert_unmasked_ckpt(Path(init_ckpt), label=f"exp_init:{init_from}")
    expand_from_flat = str(init_meta.get("tower_encoder_mode") or "flat") == "flat"
    _assert_league_all_unmasked(league_dir)

    dt = _run_cmd(
        [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--tower-encoder-mode", "decoupled_v1",
            "--zero-critic-farm-p2-init" if expand_from_flat else "--no-zero-critic-farm-p2-init",
            "--init-ckpt", init_ckpt,
            "--save-dir", str(save_dir),
            "--run-name", ename,
            "--league-dir", str(league_dir),
            "--league-frac", "1.0",
            "--pfsp-mode", "nash",
            "--payoff-json", str(port_json),
            "--pfsp-k-sim", "5",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-frac", "0",
            "--mode", "28",
            "--shaping", "0.0",
            "--kl-anchor-coef", "0.0",
            "--sim2real",
            "--search-every", "0",
            "--wait1-only",
            "--disable-reserve",
            "--allow-hash-mismatch",
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(updates),
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", "15",
            "--lr", "2.0e-4",
            "--lr-end", "3.0e-5",
            "--critic-lr", "5e-4",
            "--actor-adam-eps", "1e-7",
            "--ent-coef", "0.004",
            "--ent-coef-end", "0.0005",
            "--sub-ent-mult", "0.10",
            "--clip-coef", "0.15",
            "--target-kl", "0.02",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--exploiter-early-stop-wr", "0.94",
            "--exploiter-early-stop-min-upd", "250",
            "--exploiter-early-stop-streak", "50",
            "--log-every", "10",
            "--save-every", str(updates),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ],
        desc=f"Train {updates}u Exploiter {ename} (mode=28, K_sim=5, decoupled_v1, init={init_from}, UNRESTRICTED)",
    )
    _prune_ckpt_dir(save_dir, ("latest.pt",))
    split_active = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=expect_wait1_split)
    _verify_log_absent(log_file, FORBID_SUBBRF_TRUE_MARKER, f"UNRESTRICTED_{ename}")
    ckpt_audit = _assert_canonical_s18_ckpt(latest_pt, label=ename, require_decoupled=True)

    hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
    es_info = _inspect_early_stop(latest_pt, log_file)
    ei = {
        "name": ename,
        "init_from": init_from,
        "updates_budget": int(updates),
        "seed": int(seed),
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": "decoupled_v1",
        "ckpt_audit": ckpt_audit,
        "wait1_split_active": split_active,
        "early_stop_config": {"wr": 0.94, "min_upd": 250, "streak": 50},
        "early_stop": es_info,
        "train_elapsed_s": round(dt, 1),
        "latest_pt": str(latest_pt.resolve()),
        "sha256": sha256_file(latest_pt),
        "hygiene": hyg,
    }
    _mark_done(e_tag, ei)
    _log(
        f"[EXPLOITER DONE] {ename}: healthy={hyg['healthy']} early_stopped={es_info['early_stopped']} "
        f"(u={es_info['early_stop_upd']}) u100={hyg['u100_wr_pct']}% peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} "
        f"final={hyg['final_wr_pct']}%@U{hyg['final_upd']} avgR={hyg['final_avg_r']}"
    )
    return ei


def _eval_exploiter_mixture(
    exp_name: str,
    exp_ckpt: Path,
    targets: Sequence[Mapping[str, Any]],
    port_w_map: Mapping[str, float],
    cache: PayoffMatrixCache,
    sim_hash: str,
    boot_seed: int,
) -> Dict[str, Any]:
    e_sha = sha256_file(exp_ckpt)
    ps_d: Dict[str, float] = {}
    wdl_d: Dict[str, Tuple[int, int, int]] = {}
    ss_d: Dict[str, List[float]] = {}
    skew_d: Dict[str, float] = {}
    ci_d: Dict[str, List[float]] = {}
    all_ss = True
    for tm in targets:
        tnm = str(tm["name"])
        rec = cache.get(e_sha, str(tm["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
        assert rec is not None
        ps_d[tnm] = float(rec["score"])
        wdl_d[tnm] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
        skew_d[tnm] = float(rec.get("seat_skew_pp", 0.0))
        ci_d[tnm] = [round(100.0 * float(rec["ci_lo"]), 2), round(100.0 * float(rec["ci_hi"]), 2)]
        if rec.get("seed_scores"):
            ss_d[tnm] = [float(x) for x in rec["seed_scores"]]
        else:
            all_ss = False
    ev = evaluate_exploiter_vs_nash_mixture(
        ps_d, dict(port_w_map),
        seed_scores_by_member=(ss_d if all_ss else None),
        member_wdl=wdl_d,
        n_boot=5000, seed=boot_seed, gate_threshold=0.75, stretch_threshold=0.68,
    )
    ev["per_member_seat_skew_pp"] = skew_d
    ev["per_member_wdl"] = {k: f"{v[0]}-{v[1]}-{v[2]}" for k, v in wdl_d.items()}
    ev["per_member_ci95_pct"] = ci_d
    _log(
        f"[M6 Mixture] {exp_name}: mix_wr={ev['mixture_wr_pct']:.2f}% "
        f"CI95=[{ev['ci_lo_pct']:.1f},{ev['ci_hi_pct']:.1f}]% | "
        f"per_member=" + ", ".join(
            f"{k}:{wdl_d[k][0]}-{wdl_d[k][1]}-{wdl_d[k][2]}({v['wr_pct']:.2f}%, skew={skew_d[k]:+.2f}pp)"
            for k, v in ev["per_member"].items()
        )
    )
    return ev


def _export_portfolio_payoff_json(
    pop: Sequence[Mapping[str, Any]],
    active_w: Mapping[str, float],
    cache: PayoffMatrixCache,
    sim_hash: str,
    league_dir: Path,
    out_json: Path,
    phase: str,
    extra_meta: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    targets_raw = [dict(m) for m in pop if str(m["name"]) in active_w]
    targets = _populate_league(targets_raw, league_dir, clean=True)
    t_names = [m["name"] for m in targets]
    t_shas = [m["sha256"] for m in targets]
    M_sub, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_sub = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_arr = np.array([float(active_w[nm]) for nm in t_names], dtype=np.float64)
    w_arr /= float(w_arr.sum())
    w_map = {nm: float(w) for nm, w in zip(t_names, w_arr.tolist())}
    meta = {
        "phase": phase,
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "games_per_pair": H2H_GAMES,
        "paths": {m["name"]: m["league_path"] for m in targets},
        "roles": {m["name"]: str(m["role"]) for m in targets},
        "forbid_subbrf_farm_p2_by_member": {m["name"]: False for m in targets},
        "cells": cells_sub,
        **dict(extra_meta),
    }
    export_v5_payoff_json(out_json, t_names, w_arr, M_sub, meta=meta)
    return targets, w_map


def _pick_s18_exploiter_inits(
    port_w_map: Mapping[str, float],
    member_ev0_pct: Mapping[str, float],
    pop: Sequence[Mapping[str, Any]],
) -> Tuple[str, str, str, str]:
    """
    Adversarial Honest Stage-18 Exploiter Inits (NEVER dodge the dominant champion!):
      - `self_init`: highest-weight farming main in the selected deploy portfolio OVERALL
                     (tie-break: highest `EV_0` vs portfolio, then S18 farming main).
      - `cross_init`: highest-weight Defender in the selected deploy portfolio OVERALL
                      (tie-break: highest `EV_0` vs portfolio, then `offside_s18_rush_defender`,
                      then `offside_s14_jugg_defender`; fallback if DefShare==0%: `offside_s18_rush_defender`).
    """
    farm_in_port = [nm for nm in port_w_map if nm in CANONICAL_FARM_CANDIDATES or nm.startswith("farm_")]
    if not farm_in_port:
        raise RuntimeError(f"No farming main found in deploy portfolio: {port_w_map}")
    self_init_name = max(
        farm_in_port,
        key=lambda nm: (
            round(float(port_w_map[nm]), 6),
            round(float(member_ev0_pct.get(nm, 0.0)), 4),
            1 if nm in S18_FARM_NAMES else 0,
        ),
    )
    self_init_path = next(str(m["path"]) for m in pop if str(m["name"]) == self_init_name)

    def_in_port = [nm for nm in port_w_map if nm in ALL_CANONICAL_DEFENDER_NAMES]
    if def_in_port:
        cross_init_name = max(
            def_in_port,
            key=lambda nm: (
                round(float(port_w_map[nm]), 6),
                round(float(member_ev0_pct.get(nm, 0.0)), 4),
                2 if nm == DEFENDER_S18_RUSH_NAME else (1 if nm == DEFENDER_S14_JUGG_NAME else 0),
            ),
        )
    else:
        cross_init_name = DEFENDER_S18_RUSH_NAME
    cross_init_path = next(str(m["path"]) for m in pop if str(m["name"]) == cross_init_name)
    return self_init_name, self_init_path, cross_init_name, cross_init_path


# =============================================================================
# Step 18.4 — Wave-A 14 -> 17 Exact H2H (45 pairs) & Anti-Clone Selector v3 + 2x300u R1.5
# =============================================================================

def run_step_18_4_wave_a_lp_and_r15(sim_hash: str) -> Dict[str, Any]:
    tag = "step_18_4_wave_a_17x17_r15"
    if _is_done(tag):
        _log("[Step 18.4 Wave-A 17x17 & R1.5] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 18.4: Wave-A 14->17 Exact Core LP (45 pairs) + Anti-Clone Selector v3 + 2x300u R1.5 ===")
    t0 = time.perf_counter()
    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    s182 = _read_json(_done_path("step_18_2_farm_s18_counter"))
    s183 = _read_json(_done_path("step_18_3_offside_s18_rush_defender"))
    pop_14, cache, _, _ = _ensure_league_core_14_and_cache(sim_hash)
    core_shas = {m["name"]: m["sha256"] for m in pop_14}

    wave_a_items = [
        ("farm_s18_flagship", Path(s181["final_ckpt"]), Path(s181["full_json"]), s181["full_summary"]),
        ("farm_s18_counter", Path(s182["final_ckpt"]), Path(s182["full_json"]), s182["full_summary"]),
        (DEFENDER_S18_RUSH_NAME, Path(s183["final_ckpt"]), Path(s183["full_json"]), s183["full_summary"]),
    ]

    pop_17: List[Dict[str, Any]] = [dict(m) for m in pop_14]
    wave_a_fs: Dict[str, Dict[str, Any]] = {}
    for nm, ck, fj, fs in wave_a_items:
        ck_sha = sha256_file(ck)
        _import_core_m4_from_full_eval(ck_sha, fj, core_shas, cache, sim_hash)
        pop_17.append({"name": nm, "role": "main", "path": str(ck.resolve()), "sha256": ck_sha})
        wave_a_fs[nm] = fs

    n_eval = _eval_missing_h2h_pairs_gpu(pop_17, cache, sim_hash, tag_prefix="wave_a_17x17", seed_base=1830000)

    merged_fs = {**_load_prior_full_summaries(), **wave_a_fs}
    lp17 = _solve_and_export_lp(
        pop_17, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_17x17_lp.json", "offside_farm_s18_17x17_lp"
    )

    shas_17 = [str(m["sha256"]) for m in pop_17]
    names_17 = [str(m["name"]) for m in pop_17]
    M_17, _, _ = cache.build_matrix(shas_17, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    i_cnt = names_17.index("farm_s18_counter")
    i_flg = names_17.index("farm_s18_flagship")
    i_s17wb = names_17.index("farm_s17_wB")
    i_rdef = names_17.index(DEFENDER_S18_RUSH_NAME)
    rfull_cnt_s17wb = round(_pearson_r(1.0 - M_17[:, i_cnt], 1.0 - M_17[:, i_s17wb]), 4)
    rfull_cnt_flg = round(_pearson_r(1.0 - M_17[:, i_cnt], 1.0 - M_17[:, i_flg]), 4)
    _log(
        f"[LINEAGE-B2 & ORTHOGONAL AUDIT (FULL 17x17)] r_full(s18_counter, s17_wB) = {rfull_cnt_s17wb:+.4f}, "
        f"r_full(s18_counter, s18_flagship) = {rfull_cnt_flg:+.4f} "
        f"| H2H s18_counter vs s17_wB = {100.0 * float(M_17[i_cnt, i_s17wb]):.2f}% "
        f"| s18_counter vs s18_flagship = {100.0 * float(M_17[i_cnt, i_flg]):.2f}% "
        f"| s18_rush_def vs exp_farm17_self = {100.0 * float(M_17[i_rdef, names_17.index('exp_farm17_self')]):.2f}% "
        f"| s18_rush_def vs exp_farm17_cross = {100.0 * float(M_17[i_rdef, names_17.index('exp_farm17_cross')]):.2f}% "
        f"| s18_rush_def vs exp_farm16_self = {100.0 * float(M_17[i_rdef, names_17.index('exp_farm16_self')]):.2f}% "
        f"| s18_rush_def vs exp_farm16_cross = {100.0 * float(M_17[i_rdef, names_17.index('exp_farm16_cross')]):.2f}%"
    )

    def_merit = _evaluate_s18_joint_defender_merit(M_17, pop_17)
    _log(
        f"[S18 NON-FREE-RIDER JOINT DUAL-DEFENDER MERIT] key_4={def_merit['key_4_exploiters']} | "
        f"pool={def_merit['candidate_defender_pool']} | "
        f"merit_45={def_merit['merit_passing_pairs']} | merit_fb50={def_merit['merit_passing_pairs_fb50']}"
    )
    for dnm, dm_info in def_merit["per_defender"].items():
        _log(
            f"  [{dnm} ({dm_info['archetype']})] indiv_pass={dm_info['indiv_floor_pass']} "
            f"max_new2={dm_info['max_wr_vs_newest2_pct']:.2f}% mean4={dm_info['mean_wr_vs_4exps_pct']:.2f}% "
            f"beaten>=90={dm_info['n_exps_beating_ge90']}/4 | vs_4exps={dm_info['vs_key_exploiters_pct']}"
        )
    for pkey, pe in def_merit["pair_evals"].items():
        _log(
            f"  [PAIR {pkey}] pass45={pe['joint_dual_merit_pass']} pass50={pe['joint_dual_merit_pass_fb50']} "
            f"r_full={pe['r_full']:+.4f} margins=({pe['max_margin_d1_over_d2_pp']:+.1f}/{pe['max_margin_d2_over_d1_pp']:+.1f}pp) "
            f"checks={pe['checks']} | max4={pe['joint_max_vs_4exps_pct']}"
        )

    p1_flag = _evaluate_pillar1_s18_main(
        "farm_s18_flagship", s181["full_summary"], s181["m5d_summary"], float(s181["tail_max20_drift_pct"])
    )
    p1_cnt = _evaluate_pillar1_s18_main(
        "farm_s18_counter", s182["full_summary"], s182["m5d_summary"], float(s182["tail_max20_drift_pct"])
    )
    p1_pass_names = [r["name"] for r in (p1_flag, p1_cnt) if r["pillar1_pass"]]
    _log(
        f"[WAVE-A PILLAR-1 CHECK] farm_s18_flagship (u{s181['final_update']}): pass={p1_flag['pillar1_pass']} (T1={p1_flag['tier1_passed']}/20, "
        f"M4={p1_flag['m4_mean_wr']:.2f}%, M5={p1_flag['m5_randlock_wr']:.1f}/{p1_flag['m5_c3_wr']:.1f}%, "
        f"M5d={p1_flag['m5d_dfaref_wr']:.1f}/{p1_flag['m5d_gm_wr']:.1f}%, drift={p1_flag['tail_max20_drift_pct']:+.1f}%) | "
        f"farm_s18_counter: pass={p1_cnt['pillar1_pass']} (T1={p1_cnt['tier1_passed']}/20, "
        f"M4={p1_cnt['m4_mean_wr']:.2f}%, M5={p1_cnt['m5_randlock_wr']:.1f}/{p1_cnt['m5_c3_wr']:.1f}%, "
        f"M5d={p1_cnt['m5d_dfaref_wr']:.1f}/{p1_cnt['m5d_gm_wr']:.1f}%, drift={p1_cnt['tail_max20_drift_pct']:+.1f}%)"
    )

    r15_port_res = _solve_s18_anticlone_dual_def_deploy_portfolio(
        M_17, pop_17, merged_fs,
        row_pop=pop_17,
        pillar1_pass_names=p1_pass_names,
        wb_init_name=None,
        require_s18_farm=True,
        r15_cap_ladder=(None,),
    )

    r15_w = dict(r15_port_res["active_weights_by_name"])
    r15_ortho = r15_port_res["orthogonality_full"]
    r15_port_json = LOG_ROOT / "r15_deploy_portfolio_s18.json"
    r15_targets, r15_w_map = _export_portfolio_payoff_json(
        pop_17, r15_w, cache, sim_hash, M6_R15_LEAGUE_DIR, r15_port_json,
        "offside_farm_s18_r15_deploy_portfolio",
        extra_meta={
            "portfolio_type": r15_port_res["portfolio_type"],
            "solver": "s18_anticlone_selector_v3_dual_def_minimax_lp",
            "anticlone_guard": r15_port_res["anticlone_guard"],
            "selection_pass": r15_port_res["selection_pass"],
            "dominant_champion_name": r15_port_res["dominant_champion_name"],
            "dominant_champion_included": r15_port_res["dominant_champion_included"],
            "selection_regime": r15_port_res["selection_regime"],
            "chosen_defender_band": r15_port_res["chosen_defender_band"],
            "chosen_spec_label": r15_port_res["chosen_spec_label"],
            "dual_defender_present": r15_port_res["dual_defender_present"],
            "eff_support": r15_port_res["eff_support"],
            "self_dom_wr_pct": r15_port_res["self_dom_wr_pct"],
            "self_dom_member": r15_port_res["self_dom_member"],
            "peer_self_dom_wr_pct": r15_port_res["peer_self_dom_wr_pct"],
            "peer_self_dom_member": r15_port_res["peer_self_dom_member"],
            "cross_dom_wr_pct": r15_port_res["cross_dom_wr_pct"],
            "cross_dom_member": r15_port_res["cross_dom_member"],
            "cross_dom_def_sub_wr_pct": r15_port_res["cross_dom_def_sub_wr_pct"],
            "cross_dom_def_sub_member": r15_port_res["cross_dom_def_sub_member"],
            "member_ev0_pct": r15_port_res["member_ev0_pct"],
            "core_17x17_worst_attacker": r15_port_res["worst_attacker_name"],
            "core_17x17_worst_wr_pct": r15_port_res["minimax_attacker_wr_pct"],
            "orthogonality_full": r15_ortho,
        },
    )
    _log(
        f"[R1.5 ANTI-CLONE SELECTOR v3 PORTFOLIO (17x17)] N={len(r15_targets)} | pass={r15_port_res['selection_pass']} | "
        f"band={r15_port_res['chosen_defender_band']} ({r15_port_res['selection_regime']}) | "
        f"dom={r15_port_res['dominant_champion_name']}(in={r15_port_res['dominant_champion_included']}) | "
        f"dual_def={r15_port_res['dual_defender_present']} | "
        f"Farm={r15_port_res['farm_share_pct']:.1f}% Def={r15_port_res['defender_share_pct']:.1f}% | "
        f"self_dom={r15_port_res['self_dom_wr_pct']:.2f}% ({r15_port_res['self_dom_member']}) | "
        f"peer_sd={r15_port_res['peer_self_dom_wr_pct']:.2f}% ({r15_port_res['peer_self_dom_member']}) | "
        f"cross_dom={r15_port_res['cross_dom_wr_pct']:.2f}% ({r15_port_res['cross_dom_member']}, def_sub={r15_port_res['cross_dom_def_sub_wr_pct']:.2f}%) | "
        f"eff_sup={r15_port_res['eff_support']:.3f} | 17x17 worst={r15_port_res['worst_attacker_name']} "
        f"({r15_port_res['minimax_attacker_wr_pct']:.2f}%) | r_full(n={r15_ortho['n_baselines']}): "
        f"mean_r={r15_ortho['mean_r']:+.3f} max_ff={r15_ortho['max_r_farm_farm']:+.3f} "
        f"max_dd={r15_ortho['max_r_def_def']:+.3f} max_fd={r15_ortho['max_r_farm_def']:+.3f}\n"
        f"  Members: " + ", ".join(f"{k}={100.0 * v:.2f}%(EV0={r15_port_res['member_ev0_pct'][k]:.2f}%)" for k, v in r15_w_map.items())
    )

    expect_split = _has_wait1_false_ckpt(r15_targets)
    assert not expect_split, "All R1.5 canonical deploy targets MUST have wait1_only=True!"

    r15_self_name, r15_self_path, r15_cross_name, r15_cross_path = _pick_s18_exploiter_inits(
        r15_w_map, r15_port_res["member_ev0_pct"], pop_17
    )
    _log(f"[R1.5 ADVERSARIAL HONEST INITS] exp_farm18a_self <- {r15_self_name} | exp_farm18a_cross <- {r15_cross_name}")

    exp_specs = [
        {"name": "exp_farm18a_self",  "init_ckpt": r15_self_path,  "init_from": r15_self_name,  "seed": 18411},
        {"name": "exp_farm18a_cross", "init_ckpt": r15_cross_path, "init_from": r15_cross_name, "seed": 18412},
    ]
    exp_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_info[es["name"]] = _train_s18_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_R15_LEAGUE_DIR,
            port_json=r15_port_json,
            updates=300,
            seed=es["seed"],
            e_tag=f"r15_train_{es['name']}",
            expect_wait1_split=False,
        )

    # Guarantee {farm_s18_flagship, farm_s18_counter, farm_s17_wB} + all r15_targets get exact 400g survival audit
    diag_members_by_name: Dict[str, Dict[str, Any]] = {str(m["name"]): dict(m) for m in r15_targets}
    for extra_nm in ("farm_s18_flagship", "farm_s18_counter", "farm_s17_wB"):
        if extra_nm not in diag_members_by_name:
            found = next((m for m in pop_17 if str(m["name"]) == extra_nm), None)
            if found is not None:
                diag_members_by_name[extra_nm] = dict(found)
    diag_base = list(diag_members_by_name.values())
    diag_exps = [
        {
            "name": es["name"], "role": "exploiter",
            "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
            "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt"),
        }
        for es in exp_specs
    ]
    diag_pop = diag_base + diag_exps
    n_db = len(diag_base)
    r15_diag_pairs = [(n_db + ei, bi) for ei in range(len(diag_exps)) for bi in range(n_db)]
    _eval_missing_h2h_pairs_gpu(
        diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_r15port", seed_base=1835000,
        explicit_pairs=r15_diag_pairs,
    )

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        mix_diag[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", r15_targets, r15_w_map, cache, sim_hash, boot_seed=183599,
        )

    farmer_vs_r15_exps: Dict[str, Dict[str, Any]] = {}
    for fnm in ("farm_s18_flagship", "farm_s18_counter", "farm_s17_wB"):
        f_sha = str(diag_members_by_name[fnm]["sha256"])
        f_h2h = _read_cached_h2h_summary(f_sha, diag_pop, ("exp_farm18a_self", "exp_farm18a_cross"), cache, sim_hash)
        s_self = float(f_h2h["exp_farm18a_self"]["wr_pct"])
        s_cross = float(f_h2h["exp_farm18a_cross"]["wr_pct"])
        farmer_vs_r15_exps[fnm] = {
            "vs_exp_farm18a_self": f_h2h["exp_farm18a_self"],
            "vs_exp_farm18a_cross": f_h2h["exp_farm18a_cross"],
            "min_surv_pct": round(min(s_self, s_cross), 2),
            "mean_surv_pct": round(0.5 * (s_self + s_cross), 2),
            "max_surv_pct": round(max(s_self, s_cross), 2),
        }
    _log(f"[R1.5 FARMER SURVIVAL AUDIT (EXACT 400g)] {json.dumps(farmer_vs_r15_exps)}")

    key_opps = tuple(m["name"] for m in pop_17)
    wave_a_h2h_cached = {
        nm: _read_cached_h2h_summary(sha256_file(ck), pop_17, key_opps, cache, sim_hash)
        for nm, ck, _, _ in wave_a_items
    }

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_17": pop_17,
        "h2h_pairs_evaluated": n_eval,
        "lp_17x17": lp17,
        "counter_vs_peers_ortho": {
            "r_full_vs_s17_wB": rfull_cnt_s17wb,
            "r_full_vs_s18_flagship": rfull_cnt_flg,
            "h2h_counter_vs_s17_wB_wr_pct": round(100.0 * float(M_17[i_cnt, i_s17wb]), 2),
            "h2h_counter_vs_s18_flagship_wr_pct": round(100.0 * float(M_17[i_cnt, i_flg]), 2),
        },
        "defender_merit": def_merit,
        "wave_a_h2h_cached_400g": wave_a_h2h_cached,
        "wave_a_pillar1_checks": {"farm_s18_flagship": p1_flag, "farm_s18_counter": p1_cnt},
        "r15_portfolio_res": r15_port_res,
        "r15_portfolio_json": str(r15_port_json),
        "r15_weights": r15_w_map,
        "r15_eff_support": r15_port_res["eff_support"],
        "r15_self_dom_wr_pct": r15_port_res["self_dom_wr_pct"],
        "r15_self_dom_member": r15_port_res["self_dom_member"],
        "r15_peer_self_dom_wr_pct": r15_port_res["peer_self_dom_wr_pct"],
        "r15_peer_self_dom_member": r15_port_res["peer_self_dom_member"],
        "r15_cross_dom_wr_pct": r15_port_res["cross_dom_wr_pct"],
        "r15_cross_dom_member": r15_port_res["cross_dom_member"],
        "r15_core_17x17_worst_attacker": r15_port_res["worst_attacker_name"],
        "r15_core_17x17_worst_wr_pct": r15_port_res["minimax_attacker_wr_pct"],
        "r15_orthogonality_full": r15_ortho,
        "r15_self_init_name": r15_self_name,
        "r15_cross_init_name": r15_cross_name,
        "exp_train_info": exp_info,
        "r15_exploiters_meta": diag_exps,
        "mini_mix_vs_r15_portfolio": mix_diag,
        "farmer_vs_r15_exps_exact_400g": farmer_vs_r15_exps,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 18.5 — Tightened Adaptive Fast-Path OR Lineage-Diverse Wave-B (farm_s18_wB, 650u)
#             + ALWAYS Complete Zero-Blind-Spot R1.5 Attacker Rows (20x18 / 19x17!)
# =============================================================================

def _complete_r15_attacker_rows(
    pop_pre: Sequence[Mapping[str, Any]],
    r15_exploiters_meta: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> Dict[str, Any]:
    """
    CRITICAL ZERO-BLIND-SPOT STEP (`r15_att_rows_20x18` / `19x17`):
    Evaluates ALL missing 400g pairs between `{exp_farm18a_self, exp_farm18a_cross}` and ALL
    `len(pop_pre)` pre-M6 agents so Step 18.6 builds an exact `(N_pre + 2) x N_pre` rectangular
    payoff matrix with zero blind spots!
    """
    n_pre = len(pop_pre)
    n_rows = n_pre + len(r15_exploiters_meta)
    combined_pop = [dict(m) for m in pop_pre] + [dict(e) for e in r15_exploiters_meta]
    bipartite_pairs = [
        (n_pre + ei, col_j)
        for ei in range(len(r15_exploiters_meta))
        for col_j in range(n_pre)
    ]
    tag_prefix = f"r15_att_rows_{n_rows}x{n_pre}"
    _log(
        f"=== ZERO-BLIND-SPOT STEP ({tag_prefix}): Completing all missing 400g pairs between "
        f"{[e['name'] for e in r15_exploiters_meta]} and ALL {n_pre} pre-M6 agents ==="
    )
    n_eval = _eval_missing_h2h_pairs_gpu(
        combined_pop, cache, sim_hash, tag_prefix=tag_prefix, seed_base=1845000,
        explicit_pairs=bipartite_pairs,
    )
    M_rect = _build_rectangular_payoff_matrix(combined_pop, pop_pre, cache, sim_hash)
    summary_by_exp: Dict[str, Dict[str, float]] = {}
    for ei, em in enumerate(r15_exploiters_meta):
        enm = str(em["name"])
        summary_by_exp[enm] = {
            str(pop_pre[j]["name"]): round(100.0 * float(M_rect[n_pre + ei, j]), 2)
            for j in range(n_pre)
        }
        _log(
            f"[{tag_prefix}] {enm} vs all {n_pre} pre-M6: "
            + ", ".join(f"{k}={v:.1f}%" for k, v in summary_by_exp[enm].items())
        )
    return {
        "matrix_shape": [int(M_rect.shape[0]), int(M_rect.shape[1])],
        "pairs_evaluated": n_eval,
        "r15_vs_pre_m6_wr_pct": summary_by_exp,
    }


def run_step_18_5_wave_b_18x18(sim_hash: str) -> Dict[str, Any]:
    tag = "step_18_5_wave_b_18x18"
    if _is_done(tag):
        _log("[Step 18.5 Wave-B & R1.5 Attacker Rows] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    t0 = time.perf_counter()
    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    s182 = _read_json(_done_path("step_18_2_farm_s18_counter"))
    s183 = _read_json(_done_path("step_18_3_offside_s18_rush_defender"))
    s184 = _read_json(_done_path("step_18_4_wave_a_17x17_r15"))

    pop_17: List[Dict[str, Any]] = list(s184["pop_17"])
    r15_exploiters_meta: List[Dict[str, Any]] = list(s184["r15_exploiters_meta"])
    mix_r15 = s184["mini_mix_vs_r15_portfolio"]
    max_r15_wr = max(float(v["mixture_wr_pct"]) for v in mix_r15.values())
    r15_sd = float(s184["r15_self_dom_wr_pct"])
    r15_peer_sd = float(s184["r15_peer_self_dom_wr_pct"])
    r15_cd_all = float(s184["r15_cross_dom_wr_pct"])
    wa_p1 = s184["wave_a_pillar1_checks"]
    any_wa_p1 = any(bool(v["pillar1_pass"]) for v in wa_p1.values())

    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # Tightened Stage-18 Adaptive Fast-Path skips Wave-B ONLY if:
    #   any_wa_p1 AND max_r15 <= 64.0% AND r15_peer_sd <= 58.0% AND r15_self_dom <= 60.0% AND r15_cross_dom_all <= 42.0%
    fast_path_skip = (
        any_wa_p1
        and (max_r15_wr <= 64.0)
        and (r15_peer_sd <= 58.0)
        and (r15_sd <= 60.0)
        and (r15_cd_all <= 42.0)
    )
    if fast_path_skip:
        _log(
            f"=== STEP 18.5 TIGHTENED ADAPTIVE FAST-PATH TRIGGERED! ===\n"
            f"  any_wa_p1=True AND max_r15={max_r15_wr:.2f}%<=64.0% AND r15_peer_sd={r15_peer_sd:.2f}%<=58.0% "
            f"AND r15_self_dom={r15_sd:.2f}%<=60.0% AND r15_cross_dom_all={r15_cd_all:.2f}%<=42.0% "
            f"-> skipping Wave-B, completing 19x17 R1.5 attacker rows, then straight to Step 18.6!"
        )
        r15_rows_info = _complete_r15_attacker_rows(pop_17, r15_exploiters_meta, cache, sim_hash)
        s18_full_summaries = {
            "farm_s18_flagship": s181["full_summary"],
            "farm_s18_counter": s182["full_summary"],
            DEFENDER_S18_RUSH_NAME: s183["full_summary"],
        }
        info = {
            "sim_hash": sim_hash,
            "skipped_fast_path": True,
            "wb_init_name": None,
            "fast_path_reason": (
                f"any_wa_p1=True & max_r15={max_r15_wr:.2f}%<=64.0% & r15_peer_sd={r15_peer_sd:.2f}%<=58.0% "
                f"& r15_sd={r15_sd:.2f}%<=60.0% & r15_cd_all={r15_cd_all:.2f}%<=42.0%"
            ),
            "pop_pre_m6": pop_17,
            "r15_exploiters_meta": r15_exploiters_meta,
            "r15_att_rows_info": r15_rows_info,
            "s18_full_summaries": s18_full_summaries,
            "lp_pre_m6": s184["lp_17x17"],
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        _mark_done(tag, info)
        return info

    _log(
        f"=== STEP 18.5: Lineage-Diverse Wave-B Closer farm_s18_wB (650u = 150u anchor + 500u pure-RL tail) + 18x18 LP + 20x18 R1.5 Rows ===\n"
        f"  (Tightened Fast-Path NOT taken: any_wa_p1={any_wa_p1}, max_r15={max_r15_wr:.2f}%, "
        f"r15_peer_sd={r15_peer_sd:.2f}%, r15_sd={r15_sd:.2f}%, r15_cd_all={r15_cd_all:.2f}%)"
    )
    prior_fs = _load_prior_full_summaries()

    # Lineage-Diversity Smart-Init among {farm_s18_counter, farm_s17_wB, farm_s18_flagship}:
    # Scores (M4 + min_R1.5_surv + T1_bonus + non_lineage_A_bonus) so orthogonal Lineage-B2 / Flagship
    # parents are preferred when competitive with Lineage-A farm_s17_wB (whose descendants conflict
    # with Lineage A under Anti-Clone Selector v3!). Always registers (wb_init, farm_s18_wB) in
    # LINEAGE_CONFLICT_GROUPS!
    f_surv = s184["farmer_vs_r15_exps_exact_400g"]
    cand_defs = (
        ("farm_s18_counter", s182["full_summary"], Path(s182["final_ckpt"])),
        ("farm_s17_wB", prior_fs["farm_s17_wB"], S17_CKPT_ROOT / "farm_s17_wB" / "ckpt_u650.pt"),
        ("farm_s18_flagship", s181["full_summary"], Path(s181["final_ckpt"])),
    )
    cand_rows: List[Tuple[float, str, Path, Dict[str, Any]]] = []
    for cnm, fs, ck_path in cand_defs:
        m4_wr = float(fs["m4_mean_wr"])
        surv_min = float(f_surv[cnm]["min_surv_pct"])
        surv_mean = float(f_surv[cnm]["mean_surv_pct"])
        surv_max = float(f_surv[cnm]["max_surv_pct"])
        t1_cnt = int(fs["tier1_passed"])
        t1_bonus = 8.0 if t1_cnt >= 19 else (4.0 if t1_cnt >= 18 else 0.0)
        lin_div_bonus = 0.0 if cnm in LINEAGE_A_CLONES_BASE else 4.0
        combined = m4_wr + surv_min + t1_bonus + lin_div_bonus
        cand_rows.append((
            combined, cnm, ck_path,
            {
                "tier1": t1_cnt,
                "t1_bonus": t1_bonus,
                "lineage_div_bonus": lin_div_bonus,
                "m4": round(m4_wr, 2),
                "r15_min_surv": round(surv_min, 2),
                "r15_mean_surv": round(surv_mean, 2),
                "r15_max_surv": round(surv_max, 2),
                "score": round(combined, 2),
            },
        ))

    _, wb_init_name, wb_init_ckpt, wb_init_stats = max(cand_rows, key=lambda x: x[0])
    _log(
        f"[Wave-B Lineage-Diversity Smart-Init] Selected {wb_init_name} ({wb_init_stats}) | "
        f"Dynamic conflict edge registered: ({wb_init_name}, farm_s18_wB) | "
        f"All 3 cands={[(r[1], r[3]) for r in cand_rows]}"
    )

    # Exact 8-agent Stage-18 Wave-B League (sum = 1.00, all >= 0.06, 8 >= K_sim=6):
    #   e18a_s 0.25 + e18a_c 0.25 + e17_s 0.14 + e17_c 0.10 +
    #   s17_wB 0.08 + s18_cnt 0.06 + s18_rush 0.06 + s14_jugg 0.06
    pop_17_by_name = {str(m["name"]): m for m in pop_17}
    wb_league_specs = [
        {"name": "exp_farm18a_self", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm18a_self" / "latest.pt").resolve())},
        {"name": "exp_farm18a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm18a_cross" / "latest.pt").resolve())},
        {"name": "exp_farm17_self", "role": "exploiter", "src": str(pop_17_by_name["exp_farm17_self"]["path"])},
        {"name": "exp_farm17_cross", "role": "exploiter", "src": str(pop_17_by_name["exp_farm17_cross"]["path"])},
        {"name": "farm_s17_wB", "role": "main", "src": str(pop_17_by_name["farm_s17_wB"]["path"])},
        {"name": "farm_s18_counter", "role": "main", "src": str(pop_17_by_name["farm_s18_counter"]["path"])},
        {"name": DEFENDER_S18_RUSH_NAME, "role": "main", "src": str(pop_17_by_name[DEFENDER_S18_RUSH_NAME]["path"])},
        {"name": DEFENDER_S14_JUGG_NAME, "role": "main", "src": str(pop_17_by_name[DEFENDER_S14_JUGG_NAME]["path"])},
    ]
    pop_wb_8 = _populate_league(wb_league_specs, LEAGUE_WB_8_DIR, clean=True)
    names_wb_8 = [m["name"] for m in pop_wb_8]
    w8 = _build_exact_weights(
        names_wb_8,
        {
            "exp_farm18a_self": 0.25,
            "exp_farm18a_cross": 0.25,
            "exp_farm17_self": 0.14,
            "exp_farm17_cross": 0.10,
            "farm_s17_wB": 0.08,
            "farm_s18_counter": 0.06,
            DEFENDER_S18_RUSH_NAME: 0.06,
            DEFENDER_S14_JUGG_NAME: 0.06,
        },
    )
    M_8 = np.full((8, 8), 0.5, dtype=np.float64)
    meta_json = _export_train_meta(
        pop_wb_8, M_8, {}, w8,
        LOG_ROOT / "meta_s18_wB.json",
        "offside_farm_s18_wB_train_meta",
        sim_hash,
    )

    kl_max_r_wb = 16 if wb_init_name == "farm_s18_flagship" else 10
    wb_res = _run_s18_agent(
        sim_hash=sim_hash,
        run_name="farm_s18_wB",
        tag="step_18_5_farm_s18_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_WB_8_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_WB_JSON,
        init_ckpt=wb_init_ckpt,
        expand_from_flat=False,
        reset_critic_farm_residuals=False,  # Preserve critic!
        league_frac="0.80",
        updates=650,
        save_every=50,
        tail_start_upd=150,  # 150u anchor + 500u strict pure-RL tail (u151..u650)!
        critic_warmup_updates=35,
        critic_lr="4.0e-4",
        lr="4.5e-5",
        lr_end="1.4e-5",
        ent_coef="0.0014",
        ent_coef_end="0.00020",
        sub_ent_mult="0.16",
        type_explore_eps="0.0020",
        type_explore_anneal_start=35,
        type_explore_anneal_end=120,  # Exact 0.0 before u150 tail starts!
        kl_anchor_ckpt=wb_init_ckpt,
        kl_coef="0.012",
        kl_anneal_end=150,
        kl_max_round=kl_max_r_wb,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=2.8,
        kl_farm_conv_steer=1.0,
        kl_conv_steer_cash_gate=True,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.26,
        kl_subbrf_p2_hold_frac=0.75,
        seed=18505,
        expect_wait1_split=_has_wait1_false_ckpt(pop_wb_8),
    )

    wb_ckpt = Path(wb_res["final_ckpt"])
    wb_sha = sha256_file(wb_ckpt)
    core_shas = {m["name"]: m["sha256"] for m in pop_17[:14]}
    _import_core_m4_from_full_eval(wb_sha, Path(wb_res["full_json"]), core_shas, cache, sim_hash)

    pop_18: List[Dict[str, Any]] = [dict(m) for m in pop_17]
    pop_18.append({"name": "farm_s18_wB", "role": "main", "path": str(wb_ckpt.resolve()), "sha256": wb_sha})
    n_eval = _eval_missing_h2h_pairs_gpu(pop_18, cache, sim_hash, tag_prefix="wave_b_18x18", seed_base=1840000)

    s18_full_summaries = {
        "farm_s18_flagship": s181["full_summary"],
        "farm_s18_counter": s182["full_summary"],
        DEFENDER_S18_RUSH_NAME: s183["full_summary"],
        "farm_s18_wB": wb_res["full_summary"],
    }
    merged_fs = {**prior_fs, **s18_full_summaries}
    lp18 = _solve_and_export_lp(
        pop_18, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_18x18_lp.json", "offside_farm_s18_18x18_lp"
    )

    # ALWAYS complete ALL missing 400g pairs between {exp_farm18a_self, exp_farm18a_cross} and ALL 18 pre-M6 agents!
    r15_rows_info = _complete_r15_attacker_rows(pop_18, r15_exploiters_meta, cache, sim_hash)

    key_opps = tuple(m["name"] for m in pop_18)
    wb_h2h_cached = _read_cached_h2h_summary(wb_sha, pop_18, key_opps, cache, sim_hash)

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "skipped_fast_path": False,
        "wb_init_name": wb_init_name,
        "wb_init_stats": wb_init_stats,
        "wb_kl_max_round": kl_max_r_wb,
        "wb_reset_critic_residuals": False,
        "wb_train": wb_res,
        "pop_pre_m6": pop_18,
        "r15_exploiters_meta": r15_exploiters_meta,
        "r15_att_rows_info": r15_rows_info,
        "h2h_pairs_evaluated": n_eval,
        "s18_full_summaries": s18_full_summaries,
        "wb_h2h_cached_400g": wb_h2h_cached,
        "lp_pre_m6": lp18,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 18.6 — Final Anti-Clone Selector v3 (20x18 / 19x17)
#             + Final 85.2M (2x650u) M6 + Exact 20x20 / 19x19 LP + Critic dV + Verdict
# =============================================================================

@torch.no_grad()
def _run_post_train_critic_dv_check(sim_hash: str, include_wb: bool) -> Dict[str, Any]:
    out_json = LOG_ROOT / "post_train_critic_dv.json"
    done_tag = "step_18_6_post_train_critic_dv"
    if _is_done(done_tag) and out_json.is_file():
        _log("[Critic dV] Already completed; loading cached report.")
        return _read_json(out_json)

    _log("=== Upgraded Post-Training Counterfactual Critic dV Probe (dV_net / dV_gross / dV_cash_only + R20-R26 BRF) ===")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    s182 = _read_json(_done_path("step_18_2_farm_s18_counter"))
    s183 = _read_json(_done_path("step_18_3_offside_s18_rush_defender"))

    flat_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    s13_flag_ck = S13_CKPT_ROOT / "farm_s13_flagship" / "ckpt_u750.pt"
    s16_flag_ck = S16_CKPT_ROOT / "farm_s16_flagship" / "ckpt_u750.pt"
    s17_wb_ck = S17_CKPT_ROOT / "farm_s17_wB" / "ckpt_u650.pt"
    s18_flag_ck = Path(s181["final_ckpt"])
    s18_cnt_ck = Path(s182["final_ckpt"])
    s18_rdef_ck = Path(s183["final_ckpt"])

    flat_m, _ = load_v5_model(str(flat_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s13_flag_m, _ = load_v5_model(str(s13_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s16_flag_m, _ = load_v5_model(str(s16_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s17_wb_m, _ = load_v5_model(str(s17_wb_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s18_flag_m, _ = load_v5_model(str(s18_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s18_cnt_m, _ = load_v5_model(str(s18_cnt_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s18_rdef_m, _ = load_v5_model(str(s18_rdef_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    for m in (flat_m, s13_flag_m, s16_flag_m, s17_wb_m, s18_flag_m, s18_cnt_m, s18_rdef_m):
        m.eval()

    flag_label = f"farm_s18_flagship_u{int(s181['final_update'])}"
    critic_map: Dict[str, Any] = {
        "flat_s8": flat_m,
        "farm_s13_flagship_u750": s13_flag_m,
        "farm_s16_flagship_u750": s16_flag_m,
        "farm_s17_wB_u650": s17_wb_m,
        "dec_u100": s18_flag_m,
        "farm_s18_counter_u750": s18_cnt_m,
        "offside_s18_rush_defender_u500": s18_rdef_m,
    }
    if include_wb and (WB_SAVE_DIR / "ckpt_u650.pt").is_file():
        s18_wb_m, _ = load_v5_model(
            str(WB_SAVE_DIR / "ckpt_u650.pt"), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False
        )
        s18_wb_m.eval()
        critic_map["farm_s18_wB_u650"] = s18_wb_m

    harvested = harvest_real_offside_states(flat_m, critic_map, target_n=400, device=device, seed=20261818)
    lategame_harvested = harvest_lategame_brf_states(
        str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL),
        min_round=20,
        max_round=26,
        device=device,
        expected_sim_hash=sim_hash,
    )
    dv_res = run_gate4_counterfactual_dv_probe(
        critic_map,
        harvested,
        device=device,
        n_boot=5000,
        lategame_harvested=lategame_harvested,
        lategame_archive=str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL),
        lategame_min_round=20,
        lategame_max_round=26,
    )

    models_out = dict(dv_res["models"])
    models_out[flag_label] = models_out.pop("dec_u100")

    def _eval_strict_checks(mr: Mapping[str, Any]) -> Dict[str, bool]:
        return {
            "dv_00_01_net_lt_0": float(mr["farm_00_to_01"]["mean"]) < 0.0,
            "dv_10_11_net_lt_0": float(mr["farm_10_to_11"]["mean"]) < 0.0,
            "dv_00_10_gross_gt_0": float(mr["farm_00_to_10"]["dV_gross"]["mean"]) > 0.0,
            "dv_10_20_gross_gt_0": float(mr["farm_10_to_20"]["dV_gross"]["mean"]) > 0.0,
            "dv_20_30_gross_gt_0": float(mr["farm_20_to_30"]["dV_gross"]["mean"]) > 0.0,
            "dv_bank_gross_gt_0": float(mr["farm_02_to_03_bank"]["dV_gross"]["mean"]) > 0.0,
            "dv_bia_gross_gt_0": float(mr["farm_03_to_04_bia"]["dV_gross"]["mean"]) > 0.0,
            "dv_brf_40_42_lg_gross_gt_0": float(mr["brf_40_to_42_lategame"]["dV_gross"]["mean"]) > 0.0,
            "dv_brf_41_42_lg_gross_gt_0": float(mr["brf_41_to_42_lategame"]["dV_gross"]["mean"]) > 0.0,
            "dv_trip_dart_gross_gt_0": float(mr["dart_02_to_03_trip"]["dV_gross"]["mean"]) > 0.0,
        }

    strict_by_model = {
        k: _eval_strict_checks(v)
        for k, v in models_out.items()
        if k.startswith("farm_s18_") or k.startswith("offside_s18_")
        or k in ("farm_s17_wB_u650", "farm_s16_flagship_u750", "farm_s13_flagship_u750")
    }
    strict_checks = strict_by_model[flag_label]

    dt = time.perf_counter() - t0
    payload = {
        "timestamp_utc": _utc_now(),
        "sim_hash": sim_hash,
        "flagship_label": flag_label,
        "n_states": int(dv_res["n_states"]),
        "lategame_brf_meta": dv_res.get("lategame_brf_meta"),
        "models": models_out,
        "gate4_compat_checks": dv_res["checks"],
        "strict_sign_checks_by_model": strict_by_model,
        "strict_sign_checks_flagship": strict_checks,
        "all_strict_signs_hold": all(strict_checks.values()),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, payload)
    _mark_done(done_tag, payload)

    _log(
        f"[POST-TRAIN UPGRADED CRITIC dV] n_states={payload['n_states']} "
        f"lg_meta={payload['lategame_brf_meta']} ({dt:.1f}s) | "
        f"counts=" + ", ".join(f"{k}={sum(v.values())}/{len(v)}" for k, v in strict_by_model.items())
    )
    for pname in models_out[flag_label].keys():
        f17 = models_out["farm_s17_wB_u650"][pname]
        f18 = models_out[flag_label][pname]
        _log(
            f"  dV[{pname:22s}]: s17wB_net={f17['mean']:+.5f}/gross={f17['dV_gross']['mean']:+.5f} | "
            f"{flag_label} net={f18['mean']:+.5f}({f18['pct_pos']:5.1f}%>0) "
            f"gross={f18['dV_gross']['mean']:+.5f}({f18['dV_gross']['pct_pos']:5.1f}%>0) "
            f"cash={f18['dV_cash_only']['mean']:+.5f}"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_step_18_6_final_m6_and_verdict(sim_hash: str) -> Dict[str, Any]:
    tag = "step_18_6_final_m6"
    if _is_done(tag):
        _log("[Step 18.6 Final M6] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 18.6: Final Anti-Clone Selector v3 (20x18 / 19x17) + Final 85.2M (2x650u) M6 + LP + Critic dV + Verdict ===")
    t0 = time.perf_counter()
    s181 = _read_json(_done_path("step_18_1_farm_s18_flagship"))
    s182 = _read_json(_done_path("step_18_2_farm_s18_counter"))
    s184 = _read_json(_done_path("step_18_4_wave_a_17x17_r15"))
    s185 = _read_json(_done_path("step_18_5_wave_b_18x18"))

    skipped_wb = bool(s185.get("skipped_fast_path", False))
    wb_init_name: Optional[str] = s185.get("wb_init_name")
    pop_pre: List[Dict[str, Any]] = list(s185["pop_pre_m6"])
    r15_exps_meta: List[Dict[str, Any]] = list(s185["r15_exploiters_meta"])
    r15_att_names = [str(e["name"]) for e in r15_exps_meta]
    n_pre = len(pop_pre)
    n_post = n_pre + 2
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # Exact rectangular (n_pre + 2) x n_pre payoff matrix: e18a_s/c are ACTIVE ATTACKER ROWS ONLY!
    row_pop_rect = [dict(m) for m in pop_pre] + [dict(e) for e in r15_exps_meta]
    M_rect = _build_rectangular_payoff_matrix(row_pop_rect, pop_pre, cache, sim_hash)
    M_pre_sq = M_rect[:n_pre, :n_pre]
    merged_fs = {**_load_prior_full_summaries(), **s185["s18_full_summaries"]}

    # Pillar-1 evaluation across all trained Stage-18 unrestricted Farming mains
    p1_checks: Dict[str, Any] = {
        "farm_s18_flagship": _evaluate_pillar1_s18_main(
            "farm_s18_flagship", s181["full_summary"], s181["m5d_summary"], float(s181["tail_max20_drift_pct"])
        ),
        "farm_s18_counter": _evaluate_pillar1_s18_main(
            "farm_s18_counter", s182["full_summary"], s182["m5d_summary"], float(s182["tail_max20_drift_pct"])
        ),
    }
    if not skipped_wb:
        p1_checks["farm_s18_wB"] = _evaluate_pillar1_s18_main(
            "farm_s18_wB",
            s185["wb_train"]["full_summary"],
            s185["wb_train"]["m5d_summary"],
            float(s185["wb_train"]["tail_max20_drift_pct"]),
        )
    p1_pass_names = [nm for nm, v in p1_checks.items() if v["pillar1_pass"]]

    # R1.5 cap ladder STRICTLY INSIDE each defender band when Wave-B ran; (None,) if Fast-Path!
    v_r15 = max(float(v["mixture_wr_pct"]) for v in s184["mini_mix_vs_r15_portfolio"].values()) / 100.0
    if not skipped_wb:
        cap1 = min(v_r15 - 0.03, 0.72)
        r15_cap_ladder: Tuple[Optional[float], ...] = (cap1, 0.76, None)
    else:
        r15_cap_ladder = (None,)

    port_res = _solve_s18_anticlone_dual_def_deploy_portfolio(
        M_rect, pop_pre, merged_fs,
        row_pop=row_pop_rect,
        pillar1_pass_names=p1_pass_names,
        wb_init_name=wb_init_name,
        require_s18_farm=True,
        r15_att_names=r15_att_names,
        r15_cap_ladder=r15_cap_ladder,
    )
    final_port_json = LOG_ROOT / "final_deploy_portfolio_s18.json"
    final_targets, port_w_map = _export_portfolio_payoff_json(
        pop_pre, port_res["active_weights_by_name"], cache, sim_hash, M6_FINAL_LEAGUE_DIR, final_port_json,
        "offside_farm_s18_final_deploy_portfolio",
        extra_meta={
            "portfolio_type": port_res["portfolio_type"],
            "selector_matrix_shape": port_res["matrix_shape"],
            "solver": "s18_anticlone_selector_v3_rectangular_minimax_lp",
            "anticlone_guard": port_res["anticlone_guard"],
            "selection_pass": port_res["selection_pass"],
            "dominant_champion_name": port_res["dominant_champion_name"],
            "dominant_champion_included": port_res["dominant_champion_included"],
            "selection_regime": port_res["selection_regime"],
            "chosen_defender_band": port_res["chosen_defender_band"],
            "chosen_spec_label": port_res["chosen_spec_label"],
            "dual_defender_present": port_res["dual_defender_present"],
            "cross_rows_mode": port_res["cross_rows_mode"],
            "r15_cap_ladder_pct": port_res["r15_cap_ladder_pct"],
            "r15_att_cap_used_pct": port_res["r15_att_cap_used_pct"],
            "r15_att_cap_enforced": port_res["r15_att_cap_enforced"],
            "r15_att_wrs_pct": port_res["r15_att_wrs_pct"],
            "tier_pools": port_res["tier_pools"],
            "eff_support": port_res["eff_support"],
            "max_weight": port_res["max_weight"],
            "min_weight": port_res["min_weight"],
            "farm_share_pct": port_res["farm_share_pct"],
            "defender_share_pct": port_res["defender_share_pct"],
            "passive_flagship_share_pct": port_res["passive_flagship_share_pct"],
            "s18_share_pct": port_res["s18_share_pct"],
            "self_dom_wr_pct": port_res["self_dom_wr_pct"],
            "self_dom_member": port_res["self_dom_member"],
            "peer_self_dom_wr_pct": port_res["peer_self_dom_wr_pct"],
            "peer_self_dom_member": port_res["peer_self_dom_member"],
            "cross_dom_wr_pct": port_res["cross_dom_wr_pct"],
            "cross_dom_member": port_res["cross_dom_member"],
            "cross_dom_def_sub_wr_pct": port_res["cross_dom_def_sub_wr_pct"],
            "cross_dom_def_sub_member": port_res["cross_dom_def_sub_member"],
            "member_ev0_pct": port_res["member_ev0_pct"],
            "core_pre_m6_minimax_wr_pct": port_res["minimax_attacker_wr_pct"],
            "core_pre_m6_worst_attacker": port_res["worst_attacker_name"],
            "unconstrained_canonical_deploy_lp_pct": port_res["unconstrained_canonical_deploy_lp_pct"],
            "orthogonality_full": port_res["orthogonality_full"],
        },
    )
    ortho = port_res["orthogonality_full"]
    _log(
        f"[FINAL ANTI-CLONE SELECTOR v3 PORTFOLIO ({M_rect.shape[0]}x{M_rect.shape[1]})] N={len(final_targets)} | "
        f"pass={port_res['selection_pass']} | dom={port_res['dominant_champion_name']}(in={port_res['dominant_champion_included']}) | "
        f"band={port_res['chosen_defender_band']} ({port_res['selection_regime']}) | dual_def={port_res['dual_defender_present']} | "
        f"FarmShare={port_res['farm_share_pct']:.2f}% (PassiveFlag={port_res['passive_flagship_share_pct']:.2f}%<=30%) | "
        f"DefShare={port_res['defender_share_pct']:.2f}% | S18={port_res['s18_share_pct']:.2f}% | "
        f"self_dom={port_res['self_dom_wr_pct']:.2f}% ({port_res['self_dom_member']}, tau_dom={port_res['effective_tau_self_dom_pct']:.2f}%) | "
        f"peer_sd={port_res['peer_self_dom_wr_pct']:.2f}% ({port_res['peer_self_dom_member']}, tau_peer={port_res['effective_tau_self_peer_pct']:.2f}%) | "
        f"cross_dom={port_res['cross_dom_wr_pct']:.2f}% ({port_res['cross_dom_member']}, def_sub={port_res['cross_dom_def_sub_wr_pct']:.2f}%, tau={port_res['effective_tau_cross_pct']:.2f}%) | "
        f"r15_att={port_res['r15_att_wrs_pct']} (cap_used={port_res['r15_att_cap_used_pct']}) | "
        f"eff_sup={port_res['eff_support']:.3f} | max_w={100.0 * port_res['max_weight']:.2f}% | "
        f"{M_rect.shape[0]}x{M_rect.shape[1]} Deploy LP={port_res['minimax_attacker_wr_pct']:.2f}% (worst={port_res['worst_attacker_name']}) | "
        f"r_full(n={ortho['n_baselines']}): mean_r={ortho['mean_r']:+.3f} "
        f"(max_ff={ortho['max_r_farm_farm']:+.3f}, max_dd={ortho['max_r_def_def']:+.3f}, max_fd={ortho['max_r_farm_def']:+.3f})\n"
        f"  Members (100% canonical sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False, ZERO lineage clones): "
        + ", ".join(f"{k}={100.0 * v:.2f}%(EV0={port_res['member_ev0_pct'][k]:.2f}%)" for k, v in port_w_map.items())
    )

    self_init_name, self_init_path, cross_init_name, cross_init_path = _pick_s18_exploiter_inits(
        port_w_map, port_res["member_ev0_pct"], pop_pre
    )
    names_pre = [str(m["name"]) for m in pop_pre]
    w_pre_vec = np.array([float(port_w_map.get(nm, 0.0)) for nm in names_pre], dtype=np.float64)
    self_init_ev0_pct = round(100.0 * float(M_pre_sq[names_pre.index(self_init_name)] @ w_pre_vec), 2)
    cross_init_ev0_pct = round(100.0 * float(M_pre_sq[names_pre.index(cross_init_name)] @ w_pre_vec), 2)
    _log(
        f"[FINAL M6 ADVERSARIAL HONEST INITS] exp_farm18_self <- {self_init_name} "
        f"(w={100.0 * port_w_map.get(self_init_name, 0.0):.2f}%, EV0={self_init_ev0_pct:.2f}%) | "
        f"exp_farm18_cross <- {cross_init_name} "
        f"(w={100.0 * port_w_map.get(cross_init_name, 0.0):.2f}%, EV0={cross_init_ev0_pct:.2f}%)"
    )

    expect_split = _has_wait1_false_ckpt(final_targets)
    assert not expect_split, "All final canonical deploy targets MUST have wait1_only=True!"

    exp_specs = [
        {"name": "exp_farm18_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 18601},
        {"name": "exp_farm18_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 18602},
    ]
    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_train_info[es["name"]] = _train_s18_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_FINAL_LEAGUE_DIR,
            port_json=final_port_json,
            updates=650,
            seed=es["seed"],
            e_tag=f"final_m6_train_{es['name']}",
            expect_wait1_split=False,
        )

    # Canonical post-M6 population: ONLY pre-M6 agents + exp_farm18_self + exp_farm18_cross
    pop_post: List[Dict[str, Any]] = [dict(m) for m in pop_pre]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_post.append({
            "name": ename, "role": "exploiter",
            "path": str(e_pt.resolve()), "sha256": sha256_file(e_pt),
        })

    n_eval = _eval_missing_h2h_pairs_gpu(
        pop_post, cache, sim_hash, tag_prefix=f"final_m6_{n_post}x{n_post}", seed_base=1850000
    )

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        m6_mix_results[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", final_targets, port_w_map, cache, sim_hash, boot_seed=185099,
        )

    self_rl_gain_pp = round(float(m6_mix_results["exp_farm18_self"]["mixture_wr_pct"]) - self_init_ev0_pct, 2)
    cross_rl_gain_pp = round(float(m6_mix_results["exp_farm18_cross"]["mixture_wr_pct"]) - cross_init_ev0_pct, 2)
    _log(
        f"[FINAL M6 EV0 vs RL GAIN] exp_farm18_self: EV0={self_init_ev0_pct:.2f}% -> Final={m6_mix_results['exp_farm18_self']['mixture_wr_pct']:.2f}% "
        f"(RL gain={self_rl_gain_pp:+.2f}pp) | "
        f"exp_farm18_cross: EV0={cross_init_ev0_pct:.2f}% -> Final={m6_mix_results['exp_farm18_cross']['mixture_wr_pct']:.2f}% "
        f"(RL gain={cross_rl_gain_pp:+.2f}pp)"
    )

    lp_post = _solve_and_export_lp(
        pop_post, cache, sim_hash, merged_fs,
        LOG_ROOT / f"payoff_{n_post}x{n_post}_lp.json",
        f"offside_farm_s18_{n_post}x{n_post}_lp",
    )

    post_dv = _run_post_train_critic_dv_check(sim_hash, include_wb=(not skipped_wb))

    pillar1_pass = any(v["pillar1_pass"] for v in p1_checks.values())
    best_s18_name = max(
        p1_checks.keys(),
        key=lambda nm: (
            int(p1_checks[nm]["pillar1_pass"]),
            int(p1_checks[nm]["tier1_passed"]),
            float(p1_checks[nm]["m4_mean_wr"]),
        ),
    )

    # Pillar 2 evaluation
    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all_post_lp = float(lp_post["minimax_attacker_wr_pct"])
    cd_lp_node = (
        lp_post.get("canonical_deploy_75_80_lp")
        or lp_post.get("canonical_deploy_75_85_lp")
        or lp_post.get("canonical_deploy_80_85_lp")
        or lp_post["farming_only_canonical_lp"]
    )
    deploy_post_lp = float(cd_lp_node["minimax_attacker_wr_pct"])
    all_healthy = all(bool(v["hygiene"]["healthy"]) for v in exp_train_info.values())
    any_early_stopped = any(bool(v["early_stop"]["early_stopped"]) for v in exp_train_info.values())
    full_650u_verified = not any_early_stopped

    if pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL_GRADUATION"
    elif pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif (
        pillar1_pass and all_healthy and full_650u_verified
        and max_m6_mix <= 80.0 and all_post_lp <= 55.0 and deploy_post_lp <= 60.0
    ):
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "skipped_wave_b": skipped_wb,
        "wb_init_name": wb_init_name,
        "selector_matrix_shape": list(M_rect.shape),
        "matrix_dim_pre_m6": n_pre,
        "matrix_dim_post_m6": n_post,
        "pop_post_m6": pop_post,
        "h2h_pairs_evaluated": n_eval,
        "final_deploy_portfolio_json": str(final_port_json),
        "final_deploy_portfolio": port_res,
        "final_deploy_weights": port_w_map,
        "final_deploy_orthogonality": ortho,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "self_init_ev0_pct": self_init_ev0_pct,
        "cross_init_ev0_pct": cross_init_ev0_pct,
        "self_rl_gain_pp": self_rl_gain_pp,
        "cross_rl_gain_pp": cross_rl_gain_pp,
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_post_m6": lp_post,
        "post_train_critic_dv_summary": {
            "flagship_label": post_dv["flagship_label"],
            "strict_sign_checks_by_model": post_dv["strict_sign_checks_by_model"],
            "strict_sign_checks_flagship": post_dv["strict_sign_checks_flagship"],
            "all_strict_signs_hold": post_dv["all_strict_signs_hold"],
        },
        "pillar1_checks": p1_checks,
        "pillar1_pass": pillar1_pass,
        "best_s18_main": best_s18_name,
        "all_m6_healthy": all_healthy,
        "any_m6_early_stopped": any_early_stopped,
        "full_650u_verified": full_650u_verified,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all_core_lp_wr_pct": all_post_lp,
        "deploy_core_lp_wr_pct": deploy_post_lp,
        "verdict_tier": verdict_tier,
        "elapsed_s": round(dt, 1),
    }
    _log(
        f"[STAGE-18 FINAL VERDICT] tier={verdict_tier} | Pillar1={pillar1_pass} (best={best_s18_name} "
        f"T1={p1_checks[best_s18_name]['tier1_passed']}/20) | M6_healthy={all_healthy} full650u={full_650u_verified} | "
        f"MaxM6={max_m6_mix:.2f}% (self_EV0={self_init_ev0_pct:.2f}%+{self_rl_gain_pp:+.2f}pp, "
        f"cross_EV0={cross_init_ev0_pct:.2f}%+{cross_rl_gain_pp:+.2f}pp) | "
        f"All{n_post}_LP={all_post_lp:.2f}% | Deploy{n_post}_LP={deploy_post_lp:.2f}% | "
        f"Post_dV_all_strict={post_dv['all_strict_signs_hold']}"
    )
    _mark_done(tag, info)
    return info


def run_step_18_6_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_18_6_deploy_bundle"
    m6_done = _read_json(_done_path("step_18_6_final_m6"))
    verdict = str(m6_done["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 18.6 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port_json = LOG_ROOT / "final_deploy_portfolio_s18.json"
    log_path = LOG_ROOT / "deploy_bundle_verify.log"
    _log(f"[Step 18.6 Bundle] Verdict={verdict} -> exporting & CPU-verifying {bundle_out} (--strict-sim-hash --verify-load-cpu)")
    cmd = [
        PY_EXE, "scripts/export_deploy_bundle.py",
        "--payoff-json", str(port_json),
        "--weights-key", "nash_weights",
        "--out", str(bundle_out),
        "--map-slug", "offside",
        "--strict-sim-hash",
        "--verify-load-cpu",
    ]
    dt = _run_cmd(cmd, desc="Export & CPU-verify deploy_bundle_offside_farm.json (strict-sim-hash)", log_path=log_path)
    b_data = _read_json(bundle_out)
    n_warn = len(b_data.get("warnings", []))
    info = {
        "emitted": True,
        "verdict_tier": verdict,
        "strict_sim_hash": True,
        "warnings_count": n_warn,
        "warnings": b_data.get("warnings", []),
        "bundle_path": str(bundle_out.resolve()),
        "verification": b_data.get("verification"),
        "elapsed_s": round(dt, 1),
    }
    _log(f"[Step 18.6 Bundle DONE] strict_sim_hash=True | warnings={n_warn} | bundle={bundle_out}")
    if n_warn != 0:
        raise RuntimeError(f"Expected 0 warnings in deploy_bundle_offside_farm.json, got {n_warn}: {b_data.get('warnings')}")
    _mark_done(tag, info)
    return info


def run_step_18_6_prune_all() -> None:
    _prune_ckpt_dir(FLAGSHIP_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u700.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(COUNTER_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(RUSH_DEF_SAVE_DIR, ("ckpt_u500.pt", "latest.pt"))
    if WB_SAVE_DIR.is_dir():
        _prune_ckpt_dir(WB_SAVE_DIR, ("ckpt_u150.pt", "ckpt_u650.pt", "latest.pt"))
    for nm in ("exp_farm18a_self", "exp_farm18a_cross", "exp_farm18_self", "exp_farm18_cross"):
        if (CKPT_ROOT / nm).is_dir():
            _prune_ckpt_dir(CKPT_ROOT / nm, ("latest.pt",))


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-18 Unrestricted Pure-RL GOLD Unconditional Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "18.0", "18.1", "18.2", "18.3",
            "18.4", "18.5", "18.6", "18.6_bundle", "prune",
        ),
        default="all",
    )
    p.add_argument("--h2h-worker-json", default=None, help="Internal isolated CUDA-Graph H2H worker job JSON.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.h2h_worker_json:
        job = _read_json(Path(args.h2h_worker_json))
        cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
        _eval_h2h_pairs_inproc(
            job["population"],
            [(int(i), int(j)) for i, j in job["pairs"]],
            cache,
            str(job["sim_hash"]),
            tag_prefix=str(job["tag_prefix"]),
            seed_base=int(job["seed_base"]),
            use_cuda_graph=bool(job.get("use_cuda_graph", True)),
        )
        return 0
    t_start = time.perf_counter()
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "18.0"):
        run_step_18_0(sim_hash)
    if args.stage in ("all", "18.1"):
        run_step_18_1_flagship(sim_hash)
    if args.stage in ("all", "18.2"):
        run_step_18_2_counter(sim_hash)
    if args.stage in ("all", "18.3"):
        run_step_18_3_rush_defender(sim_hash)
    if args.stage in ("all", "18.4"):
        run_step_18_4_wave_a_lp_and_r15(sim_hash)
    if args.stage in ("all", "18.5"):
        run_step_18_5_wave_b_18x18(sim_hash)
    if args.stage in ("all", "18.6"):
        run_step_18_6_final_m6_and_verdict(sim_hash)
    if args.stage in ("all", "18.6_bundle"):
        run_step_18_6_bundle(sim_hash)
    if args.stage in ("all", "prune"):
        run_step_18_6_prune_all()

    total_s = time.perf_counter() - t_start
    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] elapsed={total_s:.1f}s ({total_s/3600.0:.2f}h) | free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
