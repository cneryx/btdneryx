"""
Official Offside-Only Farming Capability Acceptance Suite (`scripts/eval_offside_farm_suite.py`).

100% Offside-only (`data/maps/offside.toml`) evaluation with ZERO multi-map / OOD9 / OOD25 overhead:
  - Native T=1.0 stochastic sampling (optional `--greedy`), `--sim2real` default True
  - Per-game GRU hidden state reset
  - Paired-by-seed / paired-by-snapshot bootstrap 95% CIs (5,000 resamples) + exact `seat_skew_pp`
  - Exact `base+twin` mirror-balanced R16-R28 late-game fork selection
  - Full M1 anti-fake-farming telemetry across EVERY match + dedicated Self-Play

Tiers (`--tier {seed, fast, full}`):
  - `seed` : Fast DAgger seed gate (~15-20s GPU):
             M1+M2 (100g DfaRef mode=26 + 100g R13Punisher mode=32 + 100g Self-Play)
  - `fast` : Fast training-loop stop-gate for U100/U250/U500 A/B probes (~45-60s GPU):
             M1+M2 (100g DfaRef + 100g R13Punisher + 100g Self-Play),
             M3 (100g mirrored each vs `v4_macro_v1`, `c3_t128_fork25`),
             M4 Top-4 (100g mirrored each vs `exp_r17a_self`, `r17_s4_jugg_macro`,
                       `r17_s2_jugg_def`, `r17_s3_tempo_jugg`),
             M5 Quick (100g mirrored R16-R28 forks vs `v5_randlock_anchor`)
  - `full` : Official Tier-1 PASS / Tier-2 STRETCH acceptance audit:
             M1 Authentic Farming Telemetry (pooled across M2/M3/M4 + 200g Self-Play + per-module),
             M2 Bot Combat (400g DfaRef mode=26, 400g R13Punisher mode=32, 10-Bot Gauntlet 200g/bot),
             M3 Split V4 Suite (400g paired-seed mirrored each: 3a True Farmers + 3b 0-Farm Rushers),
             M4 Curated 10-Member 0-Farm V5 Gauntlet (400g paired-seed mirrored each = 4,000g,
                with separate `WR | Farmed (Max 2-0+ >= 1)` vs `WR | 0-Farm`),
             M5 Offside R16-R28 Mirror-Balanced Forks (400g paired-snapshot mirrored each vs
                `v5_randlock_anchor`, `c3_t256_fork25`, and `r16_s6_counter_b` reference).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as _dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
    u64_to_i64_view,
    unpack_u64_bits_64,
    unpack_u64_bits_1200,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    SPATIAL_WORDS,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _masked_sample_only,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    make_strategy_z_tensor,
    v5_obs_to_v4_obs,
)
from scripts.eval_r11_farm_gate import inspect_place_farm_bias
from scripts.eval_r14_multimap_suite import (
    bootstrap_ci_1d,
    paired_bootstrap_ci,
    select_stratified_fork_snaps,
    summarize_wdl_scores,
)
from scripts.eval_v5_scoreboard import (
    BOT_MODE_REGISTRY,
    DEFAULT_BOT_POOL,
    _V5OracleDualGraphRunner,
    _V5OracleSingleGraphRunner,
    _capture_cuda_graph,
    _compute_live_oracle_bits_from_obs,
    _decode_bf16_u16_to_f32,
    _load_v5_for_eval,
    _oracle_actions_to_resunet_coords,
    _pin_np,
    _v5_oracle_eval_step_static,
    parse_ckpt_z_spec,
    two_proportion_z,
    wilson_ci,
)

OPP_TOWERS_START = OWN_TOWERS_END
OPP_TOWERS_END = OWN_TOWERS_END + (OWN_TOWERS_END - OWN_TOWERS_START)


# =============================================================================
# Canonical Offside-Only Benchmark Definitions
# =============================================================================

SCHEMA_VERSION = "v5_offside_farm_acceptance_v1"
OFFSIDE_MAP_REL = "data/maps/offside.toml"
DEFAULT_FORK_ARCHIVE_REL = "data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch"

BOT_MODE_DFA_REF = 26
BOT_MODE_R13_PUNISHER = 32

# Exact V5 action indices (verified against btdb_env.V5_ACTION_NAMES)
ACT_PLACE_DART = 3
ACT_PLACE_FARM = 4
ACT_PLACE_ACE = 5
ACT_UPGRADE_P1 = 6
ACT_UPGRADE_P2 = 7
ACT_SELL = 8
ACT_ABILITY = 16
ACT_COLLECT_BANK = 17

# M3: Split Offside V4 Suite
M3A_V4_FARMERS: Tuple[Dict[str, str], ...] = (
    {"label": "v4_macro_v1", "path": "checkpoints_v5_nash_psro_r8/v4_sparring_pool/v4_macro_v1.pt", "group": "v4_farmers"},
    {"label": "v4_champ_v3", "path": "checkpoints_round3/exp_v3_target_league/v4_champ_v3.pt", "group": "v4_farmers"},
    {"label": "baked_W", "path": "checkpoints_step0/v4_bc_weighted_baked.pt", "group": "v4_farmers"},
)

M3B_V4_RUSHERS: Tuple[Dict[str, str], ...] = (
    {"label": "c3_t128_fork25", "path": "checkpoints_phase2_c3/c3_t128_fork25/spatial_latest.pt", "group": "v4_rushers"},
    {"label": "c3_post_e2_cross_t128", "path": "checkpoints_phase2_c3/c3_post_e2_cross_t128/spatial_latest.pt", "group": "v4_rushers"},
    {"label": "s1_stage2_unlocked", "path": "checkpoints_v4_rushlock/s1_stage2_unlocked/spatial_latest.pt", "group": "v4_rushers"},
    {"label": "c3_t256_fork25", "path": "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt", "group": "v4_rushers"},
)

M3_FAST_LABELS: Tuple[str, ...] = ("v4_macro_v1", "c3_t128_fork25")

# M4: Curated 10-Member Offside 0-Farm V5 Gauntlet
M4_V5_GAUNTLET_FULL: Tuple[Dict[str, str], ...] = (
    {"label": "exp_r17a_self", "path": "checkpoints_r17_gen8/wave_b_league/exp_r17a_self.pt"},
    {"label": "exp_r17a_cross", "path": "checkpoints_r17_gen8/wave_b_league/exp_r17a_cross.pt"},
    {"label": "r17_s4_jugg_macro", "path": "checkpoints_r17_gen8/wave_b_league/r17_s4_jugg_macro.pt"},
    {"label": "r17_s2_jugg_def", "path": "checkpoints_r17_gen8/wave_b_league/r17_s2_jugg_def.pt"},
    {"label": "r17_s1_gen", "path": "checkpoints_r17_gen8/wave_b_league/r17_s1_gen.pt"},
    {"label": "r17_s3_tempo_jugg", "path": "checkpoints_r17_gen8/wave_b_league/r17_s3_tempo_jugg.pt"},
    {"label": "exp_r16_self", "path": "checkpoints_r17_gen8/wave_b_league/exp_r16_self.pt"},
    {"label": "r16_s6_counter_b", "path": "checkpoints_r17_gen8/wave_b_league/r16_s6_counter_b.pt"},
    {"label": "r16_s1_gen", "path": "checkpoints_r17_gen8/wave_b_league/r16_s1_gen.pt"},
    {"label": "r14_s2_jugg", "path": "checkpoints_r17_gen8/wave_b_league/r14_s2_jugg.pt"},
)

M4_V5_TOP4_LABELS: Tuple[str, ...] = (
    "exp_r17a_self",
    "r17_s4_jugg_macro",
    "r17_s2_jugg_def",
    "r17_s3_tempo_jugg",
)

# M5: Offside R16-R28 Late-Game Fork Opponents
M5_FORK_OPPONENTS_FULL: Tuple[Dict[str, str], ...] = (
    {
        "label": "v5_randlock_anchor",
        "arch": "v5",
        "path": "checkpoints_v5_nash_psro_r8/v5_randlock_anchor/latest.pt",
        "role": "primary",
    },
    {
        "label": "c3_t256_fork25",
        "arch": "v4",
        "path": "checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt",
        "role": "primary",
    },
    {
        "label": "r16_s6_counter_b",
        "arch": "v5",
        "path": "checkpoints_r17_gen8/wave_b_league/r16_s6_counter_b.pt",
        "role": "reference",
    },
)

M5_FORK_FAST_LABELS: Tuple[str, ...] = ("v5_randlock_anchor",)

# Canonical `--tier fast` opponent subset (used to emit `pooled_fast_subset` inside `--tier full`
# JSON outputs so fast-vs-full tail-drift comparisons are strictly apples-to-apples).
FAST_SUBSET_OPPONENTS: Dict[str, Tuple[str, ...]] = {
    "m1_self_play": ("self_play",),
    "m2_bots": ("dfa_ref", "r13_punisher"),
    "m3_v4": M3_FAST_LABELS,
    "m4_v5": M4_V5_TOP4_LABELS,
    "m5_forks": M5_FORK_FAST_LABELS,
}


# =============================================================================
# Single-Source-of-Truth Acceptance Gate Thresholds & Specifications
# =============================================================================
# External Council Audit Defect #4 reconciliation:
#   Both `evaluate_all_gates(...)` AND Markdown/JSON report table renderers consume
#   these EXACT canonical dicts (`SEED_THRESHOLDS`, `FAST_THRESHOLDS`, `TIER1_THRESHOLDS`,
#   `TIER2_THRESHOLDS`) via `GATE_SPECS`. Prior hand-written Markdown tables drifted on
#   4 Tier-1 cells (`85/70` vs canonical `90/75` 10-Bot Gauntlet, `75` vs canonical `60`
#   M5 `c3_t256_fork25`, and `8pp` vs canonical `6pp` M5 mean |seat_skew_pp|). The frozen
#   evaluator values below are the single authoritative source of truth.

SEED_THRESHOLDS: Dict[str, float] = {
    "early_farm_pct_min": 85.0,
    "max_20_plus_min": 1.70,
    "upg_farm_p1_min": 3.00,
    "dfa_ref_wr_min": 35.0,
}

FAST_THRESHOLDS: Dict[str, float] = {
    "early_farm_pct_min": 60.0,
    "max_20_plus_min": 1.50,
    "conv_ratio_min": 0.65,
    "upg_farm_p1_min": 2.50,
    "dfa_ref_wr_min": 60.0,
    "r13_punisher_wr_min": 65.0,
    "m3_v4_macro_v1_wr_min": 55.0,
    "m3_c3_t128_fork25_wr_min": 50.0,
    "m4_top4_mean_wr_min": 45.0,
    "m4_top4_farmed_wr_min": 45.0,
    "m5_v5_randlock_wr_min": 50.0,
}

TIER1_THRESHOLDS: Dict[str, float] = {
    "early_farm_pct_min": 75.0,
    "farm_pct_min": 85.0,
    "max_20_plus_min": 1.80,
    "conv_ratio_min": 0.70,
    "upg_farm_p1_min": 3.50,
    "mean_first_20_round_r8_max": 8.50,
    "peak_30_plus_r18_min": 0.80,
    "dfa_ref_wr_min": 75.0,
    "r13_punisher_wr_min": 75.0,
    "gauntlet_macro_wr_min": 90.0,
    "gauntlet_worst_bot_wr_min": 75.0,
    "m3a_farmers_mean_wr_min": 65.0,
    "m3b_rushers_mean_wr_min": 60.0,
    "m4_mean_wr_min": 50.0,
    "m4_farmed_wr_min": 50.0,
    "m4_farmed_rate_min": 65.0,
    "m4_max_abs_seat_skew_max": 8.0,
    "m5_v5_randlock_wr_min": 55.0,
    "m5_c3_t256_wr_min": 60.0,
    "m5_mean_abs_seat_skew_max": 6.0,
}

TIER2_THRESHOLDS: Dict[str, float] = {
    "early_farm_pct_min": 85.0,
    "max_20_plus_min": 2.20,
    "conv_ratio_min": 0.80,
    "upg_farm_p1_min": 4.50,
    "mean_first_20_round_r8_max": 7.50,
    "peak_30_plus_r18_min": 1.50,
    "peak_42_brf_r22_min": 0.50,
    "farm_sell_to_defend_pct_min": 40.0,
    "dfa_ref_wr_min": 85.0,
    "r13_punisher_wr_min": 85.0,
    "gauntlet_macro_wr_min": 95.0,
    "m3a_farmers_mean_wr_min": 80.0,
    "m3b_rushers_mean_wr_min": 75.0,
    "m4_mean_wr_min": 60.0,
    "m4_farmed_wr_min": 60.0,
    "m4_farmed_rate_min": 80.0,
    "m4_worst_member_wr_min": 45.0,
    "m5_v5_randlock_wr_min": 65.0,
    "m5_c3_t256_wr_min": 75.0,
    "m5_r16_s6_ref_wr_min": 55.0,
}

# Backward-compatible unified mapping referencing the exact canonical dicts above
GATE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "seed": SEED_THRESHOLDS,
    "fast": FAST_THRESHOLDS,
    "tier1_pass": TIER1_THRESHOLDS,
    "tier2_stretch": TIER2_THRESHOLDS,
}

# Gate block key (in report["gates"]) -> threshold dict key (in GATE_THRESHOLDS)
GATE_BLOCK_TO_THRESHOLD_KEY: Dict[str, str] = {
    "seed_gate": "seed",
    "fast_stop_gate": "fast",
    "tier1_pass": "tier1_pass",
    "tier2_stretch": "tier2_stretch",
}


@dataclasses.dataclass(frozen=True)
class GateSpec:
    key: str
    name: str
    op: str
    unit: str = ""
    allow_na_pass: bool = False


GATE_SPECS: Dict[str, Tuple[GateSpec, ...]] = {
    "seed": (
        GateSpec("early_farm_pct_min", "M1 EarlyFarm% (<=R5)", ">=", "%"),
        GateSpec("max_20_plus_min", "M1 Max 2-0+ Plantations/g", ">=", "/g"),
        GateSpec("upg_farm_p1_min", "M1 UpgFarmP1/g", ">=", "/g"),
        GateSpec("dfa_ref_wr_min", "M2 DfaRef (mode=26) WR%", ">=", "%"),
    ),
    "fast": (
        GateSpec("early_farm_pct_min", "M1 EarlyFarm% (<=R5)", ">=", "%"),
        GateSpec("max_20_plus_min", "M1 Max 2-0+ Plantations/g", ">=", "/g"),
        GateSpec("conv_ratio_min", "M1 ConvRatio (anti-dummy)", ">=", ""),
        GateSpec("upg_farm_p1_min", "M1 UpgFarmP1/g", ">=", "/g"),
        GateSpec("dfa_ref_wr_min", "M2 DfaRef (mode=26) WR%", ">=", "%"),
        GateSpec("r13_punisher_wr_min", "M2 R13Punisher (mode=32) WR%", ">=", "%"),
        GateSpec("m3_v4_macro_v1_wr_min", "M3 vs v4_macro_v1 WR%", ">=", "%"),
        GateSpec("m3_c3_t128_fork25_wr_min", "M3 vs c3_t128_fork25 WR%", ">=", "%"),
        GateSpec("m4_top4_mean_wr_min", "M4 V5 Gauntlet Mean WR%", ">=", "%"),
        GateSpec("m4_top4_farmed_wr_min", "M4 WR% | Farmed (2-0+ >= 1)", ">=", "%"),
        GateSpec("m5_v5_randlock_wr_min", "M5 Fork vs v5_randlock WR%", ">=", "%"),
    ),
    "tier1_pass": (
        GateSpec("early_farm_pct_min", "M1 EarlyFarm% (<=R5)", ">=", "%"),
        GateSpec("farm_pct_min", "M1 Farm%", ">=", "%"),
        GateSpec("max_20_plus_min", "M1 Max 2-0+ Plantations/g", ">=", "/g"),
        GateSpec("conv_ratio_min", "M1 ConvRatio (anti-dummy)", ">=", ""),
        GateSpec("upg_farm_p1_min", "M1 UpgFarmP1/g", ">=", "/g"),
        GateSpec("mean_first_20_round_r8_max", "M1 Mean 1st 2-0 Round (R8+)", "<=", "R"),
        GateSpec("peak_30_plus_r18_min", "M1 Peak 3-0+ Republics/g | R18+", ">=", "/g"),
        GateSpec("dfa_ref_wr_min", "M2 DfaRef (mode=26) WR%", ">=", "%"),
        GateSpec("r13_punisher_wr_min", "M2 R13Punisher (mode=32) WR%", ">=", "%"),
        GateSpec("gauntlet_macro_wr_min", "M2 10-Bot Gauntlet Macro WR%", ">=", "%"),
        GateSpec("gauntlet_worst_bot_wr_min", "M2 10-Bot Gauntlet Worst Bot WR%", ">=", "%"),
        GateSpec("m3a_farmers_mean_wr_min", "M3a True V4 Farmers Mean WR%", ">=", "%"),
        GateSpec("m3b_rushers_mean_wr_min", "M3b 0-Farm V4 Rushers Mean WR%", ">=", "%"),
        GateSpec("m4_mean_wr_min", "M4 10-V5 Gauntlet Mean WR%", ">=", "%"),
        GateSpec("m4_farmed_wr_min", "M4 WR% | Farmed (Max 2-0+ >= 1)", ">=", "%"),
        GateSpec("m4_farmed_rate_min", "M4 Farmed Rate (Max 2-0+ >= 1)", ">=", "%"),
        GateSpec("m4_max_abs_seat_skew_max", "M4 Max |seat_skew_pp|", "<=", "pp"),
        GateSpec("m5_v5_randlock_wr_min", "M5 Fork vs v5_randlock_anchor WR%", ">=", "%"),
        GateSpec("m5_c3_t256_wr_min", "M5 Fork vs c3_t256_fork25 WR%", ">=", "%"),
        GateSpec("m5_mean_abs_seat_skew_max", "M5 Mean |seat_skew_pp|", "<=", "pp"),
    ),
    "tier2_stretch": (
        GateSpec("early_farm_pct_min", "M1 EarlyFarm% (<=R5)", ">=", "%"),
        GateSpec("max_20_plus_min", "M1 Max 2-0+ Plantations/g", ">=", "/g"),
        GateSpec("conv_ratio_min", "M1 ConvRatio (anti-dummy)", ">=", ""),
        GateSpec("upg_farm_p1_min", "M1 UpgFarmP1/g", ">=", "/g"),
        GateSpec("mean_first_20_round_r8_max", "M1 Mean 1st 2-0 Round (R8+)", "<=", "R"),
        GateSpec("peak_30_plus_r18_min", "M1 Peak 3-0+ Republics/g | R18+", ">=", "/g"),
        GateSpec("peak_42_brf_r22_min", "M1 Peak 4-2 BRFs/g | R22+", ">=", "/g"),
        GateSpec("farm_sell_to_defend_pct_min", "M1 Farm-Sell-to-Defend%", ">=", "%", allow_na_pass=False),
        GateSpec("dfa_ref_wr_min", "M2 DfaRef (mode=26) WR%", ">=", "%"),
        GateSpec("r13_punisher_wr_min", "M2 R13Punisher (mode=32) WR%", ">=", "%"),
        GateSpec("gauntlet_macro_wr_min", "M2 10-Bot Gauntlet Macro WR%", ">=", "%"),
        GateSpec("m3a_farmers_mean_wr_min", "M3a True V4 Farmers Mean WR%", ">=", "%"),
        GateSpec("m3b_rushers_mean_wr_min", "M3b 0-Farm V4 Rushers Mean WR%", ">=", "%"),
        GateSpec("m4_mean_wr_min", "M4 10-V5 Gauntlet Mean WR%", ">=", "%"),
        GateSpec("m4_farmed_wr_min", "M4 WR% | Farmed (Max 2-0+ >= 1)", ">=", "%"),
        GateSpec("m4_farmed_rate_min", "M4 Farmed Rate (Max 2-0+ >= 1)", ">=", "%"),
        GateSpec("m4_worst_member_wr_min", "M4 Worst Member WR%", ">=", "%"),
        GateSpec("m5_v5_randlock_wr_min", "M5 Fork vs v5_randlock_anchor WR%", ">=", "%"),
        GateSpec("m5_c3_t256_wr_min", "M5 Fork vs c3_t256_fork25 WR%", ">=", "%"),
        GateSpec("m5_r16_s6_ref_wr_min", "M5 Fork vs r16_s6_counter_b (ref) WR%", ">=", "%"),
    ),
}


def format_gate_target(op: str, threshold: float, unit: str = "") -> str:
    """Single canonical formatter for gate target strings in Markdown/JSON reports."""
    return f"{op} {round(float(threshold), 3)}{unit}"


def render_gate_thresholds_table_md(tier_key: str) -> str:
    """Renders the canonical Markdown threshold table directly from `GATE_SPECS` + `GATE_THRESHOLDS`."""
    if tier_key not in GATE_SPECS or tier_key not in GATE_THRESHOLDS:
        raise KeyError(f"Unknown gate tier_key={tier_key!r}")
    th = GATE_THRESHOLDS[tier_key]
    lines = [
        "| # | Gate | Key | Target |",
        "| ---: | :--- | :--- | ---: |",
    ]
    for idx, spec in enumerate(GATE_SPECS[tier_key], start=1):
        tgt = format_gate_target(spec.op, th[spec.key], spec.unit)
        gname_md = spec.name.replace("|", "\\|")
        lines.append(f"| {idx} | {gname_md} | `{spec.key}` | `{tgt}` |")
    return "\n".join(lines) + "\n"


def build_pooled_fast_subset_summary(
    *,
    st_sp: GameTelemetryStore,
    st_dfa: GameTelemetryStore,
    st_r13: GameTelemetryStore,
    m3_stores_by_label: Mapping[str, GameTelemetryStore],
    m4_stores_by_label: Mapping[str, GameTelemetryStore],
    res_dfa: Mapping[str, Any],
    res_r13: Mapping[str, Any],
    m3_matches: Mapping[str, Mapping[str, Any]],
    m4_matches: Mapping[str, Mapping[str, Any]],
    m5_opponents: Mapping[str, Mapping[str, Any]],
    bias_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes the exact `--tier fast` opponent-subset summary block inside a `--tier full` run:
      - Full-game telemetry strictly over:
          M1 Self-Play + M2 (DfaRef, R13Punisher) + M3 (`v4_macro_v1`, `c3_t128_fork25`) +
          M4 top-4 (`exp_r17a_self`, `r17_s4_jugg_macro`, `r17_s2_jugg_def`, `r17_s3_tempo_jugg`)
      - Late-game fork subset strictly over M5 (`v5_randlock_anchor`).
    """
    fast_full_stores: List[GameTelemetryStore] = [st_dfa, st_r13, st_sp]
    per_matchup_telems: List[Dict[str, Any]] = [
        summarize_telemetry(st_dfa),
        summarize_telemetry(st_r13),
        summarize_telemetry(st_sp),
    ]

    for lbl in M3_FAST_LABELS:
        if lbl in m3_stores_by_label:
            fast_full_stores.append(m3_stores_by_label[lbl])
            per_matchup_telems.append(summarize_telemetry(m3_stores_by_label[lbl]))

    m4_fast_stores: List[GameTelemetryStore] = []
    m4_fast_scores: Dict[str, float] = {}
    for lbl in M4_V5_TOP4_LABELS:
        if lbl in m4_stores_by_label:
            m4_fast_stores.append(m4_stores_by_label[lbl])
            fast_full_stores.append(m4_stores_by_label[lbl])
            per_matchup_telems.append(summarize_telemetry(m4_stores_by_label[lbl]))
        if lbl in m4_matches and m4_matches[lbl].get("score_pct") is not None:
            m4_fast_scores[lbl] = float(m4_matches[lbl]["score_pct"])

    cat_fast = GameTelemetryStore.concat(fast_full_stores)
    fast_telem = summarize_telemetry(cat_fast, bias_info=bias_info)

    # Equal-weight (1/9 per matchup) diagnostic means matching `--tier fast`'s uniform 100g/matchup weighting
    valid_mt = [t for t in per_matchup_telems if int(t.get("games", 0)) > 0]
    equal_means: Dict[str, Optional[float]] = {}
    for fld in ("early_farm_pct", "farm_pct", "max_20_plus", "conv_ratio", "upg_farm_p1", "avg_round"):
        vals = [float(t[fld]) for t in valid_mt if t.get(fld) is not None]
        equal_means[fld] = round(float(np.mean(vals)), 3) if vals else None

    cat_m4_fast = GameTelemetryStore.concat(m4_fast_stores)
    worst_m4_lbl = min(m4_fast_scores.keys(), key=lambda k: m4_fast_scores[k]) if m4_fast_scores else None

    m5_fast_block: Dict[str, Any] = {}
    for lbl in M5_FORK_FAST_LABELS:
        if lbl in m5_opponents:
            rec = m5_opponents[lbl]
            m5_fast_block[lbl] = {
                "score_pct": rec.get("score_pct"),
                "wdl": rec.get("wdl"),
                "games": rec.get("games"),
                "seat_skew_pp": rec.get("seat_skew_pp"),
                "telemetry": rec.get("telemetry"),
            }

    return {
        "subset_tier": "fast",
        "opponent_subset": {k: list(v) for k, v in FAST_SUBSET_OPPONENTS.items()},
        "full_game_matchups": len(valid_mt),
        "games": int(fast_telem.get("games", 0)),
        "telemetry": fast_telem,
        "equal_matchup_weighted_means": equal_means,
        "m2_bot_combat": {
            "dfa_ref_wr_pct": res_dfa.get("wr_pct"),
            "r13_punisher_wr_pct": res_r13.get("wr_pct"),
        },
        "m3_v4_suite": {
            lbl: m3_matches[lbl].get("score_pct")
            for lbl in M3_FAST_LABELS
            if lbl in m3_matches
        },
        "m4_v5_top4": {
            "num_members": len(m4_fast_scores),
            "members": list(m4_fast_scores.keys()),
            "mean_score_pct": round(float(np.mean(list(m4_fast_scores.values()))), 2) if m4_fast_scores else None,
            "worst_member": worst_m4_lbl,
            "worst_member_score_pct": m4_fast_scores[worst_m4_lbl] if worst_m4_lbl is not None else None,
            "pooled_telemetry": summarize_telemetry(cat_m4_fast),
            "pooled_farmed_vs_zero_farm": summarize_farmed_vs_zero_farm(cat_m4_fast),
        },
        "m5_late_forks": m5_fast_block,
    }


# =============================================================================
# Logging & Path Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}][OffsideFarmEval] {msg}", file=sys.stderr, flush=True)


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    cand_cwd = Path.cwd() / p
    if cand_cwd.exists():
        return cand_cwd
    cand_repo = REPO_ROOT / p
    if cand_repo.exists():
        return cand_repo
    return cand_repo


def _resolve_device(choice: str) -> Tuple[torch.device, torch.dtype]:
    c = choice.strip().lower()
    if c == "cpu":
        return torch.device("cpu"), torch.float32
    if c == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        return torch.device("cuda"), torch.bfloat16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    return torch.device("cpu"), torch.float32


# =============================================================================
# Loaded Policy & Batched Inference Helper (Single-Map Offside)
# =============================================================================

@dataclasses.dataclass
class LoadedV5Policy:
    label: str
    model: Any
    meta: Dict[str, Any]


def load_v5_policy(
    raw_spec: str,
    *,
    label_override: Optional[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    expected_sim_hash: str,
    allow_hash_mismatch: bool = True,
) -> LoadedV5Policy:
    p_raw, z_role = parse_ckpt_z_spec(raw_spec)
    p = _resolve_repo_path(str(p_raw))
    if not p.exists():
        raise FileNotFoundError(f"V5 checkpoint not found: {p}")
    model, meta = _load_v5_for_eval(
        p,
        device=device,
        amp_dtype=amp_dtype,
        strategy_z=z_role,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    meta = dict(meta)
    meta["tower_encoder_mode"] = str(getattr(model, "tower_encoder_mode", meta.get("tower_encoder_mode", "flat")))
    meta["decoupled_ptr_query"] = bool(getattr(model, "decoupled_ptr_query", meta.get("decoupled_ptr_query", False)))
    meta["legal_target_cond"] = bool(getattr(model, "legal_target_cond", meta.get("legal_target_cond", False)))
    meta["map_summary_dim"] = int(getattr(model, "map_summary_dim", 0))
    meta["has_ep_locked_feature"] = bool(getattr(model, "has_ep_locked_feature", meta.get("has_ep_locked_feature", False)))
    meta["wait1_only"] = bool(meta.get("wait1_only", False))
    meta["disable_reserve"] = bool(meta.get("disable_reserve", False))
    meta["forbid_farm"] = bool(meta.get("forbid_farm", False))
    meta["forbid_subbrf_farm_p2"] = bool(meta.get("forbid_subbrf_farm_p2", False))
    if label_override:
        meta["label"] = label_override
    else:
        base = p.stem if p.stem not in ("latest", "spatial_latest") else p.parent.name
        meta["label"] = f"{base}:{z_role}" if z_role else base
    return LoadedV5Policy(label=str(meta["label"]), model=model, meta=meta)


class V5PolicyRunner:
    """
    Pre-encodes Offside static oracle / spatial / map-summary tables for a single `LoadedV5Policy`
    and executes batched Semi-MDP inference with optional exact `P(PlaceFarm | legal, R1-4)` probe.
    Supports both `oracle_ptr` and `resunet_micro`, `map_summary_dim=0` or `48`,
    `has_ep_locked_feature=False` or `True`, `wait1_only`, `disable_reserve`, `forbid_farm`, and `strategy_z`.
    """

    def __init__(
        self,
        policy: LoadedV5Policy,
        env: btdb_env.VecOffsideEnv,
        env_place_mode: str,
        device: torch.device,
        amp_dtype: torch.dtype,
        bit_masks_64: torch.Tensor,
        bit_masks_24: torch.Tensor,
        bit_masks_16: torch.Tensor,
        use_cuda_graph: bool = True,
    ) -> None:
        self.policy = policy
        self.model = policy.model
        self.meta = policy.meta
        self.arch = str(self.model.spatial_arch)
        self.env_place_mode = str(env_place_mode)
        self.device = device
        self.amp_dtype = amp_dtype
        self.bit_masks_64 = bit_masks_64
        self.bit_masks_24 = bit_masks_24
        self.bit_masks_16 = bit_masks_16
        self.use_cuda_graph = (
            bool(use_cuda_graph)
            and device.type == "cuda"
            and self.arch == "oracle_ptr"
            and self.env_place_mode == "oracle_ptr"
        )
        self._cg_cache: Dict[Tuple[int, bool, bool, bool, bool], _V5OracleSingleGraphRunner] = {}

        self.forbid_farm = bool(self.meta.get("forbid_farm", False))
        self.forbid_subbrf_farm_p2 = bool(self.meta.get("forbid_subbrf_farm_p2", False))
        self.disable_reserve = bool(self.meta.get("disable_reserve", False))
        self.wait1_only = bool(self.meta.get("wait1_only", False))
        self.map_summary_dim = int(getattr(self.model, "map_summary_dim", 0))
        self.strategy_z = str(self.meta.get("strategy_z", ""))

        self.cand_feats_g: Optional[torch.Tensor] = None
        self.cand_xy_g: Optional[torch.Tensor] = None
        self.cand_xy_np: Optional[np.ndarray] = None
        self.map_summaries_g: Optional[torch.Tensor] = None
        self.oracle_keys: Optional[torch.Tensor] = None
        self.static_grid: Optional[torch.Tensor] = None

        with torch.no_grad():
            if self.arch == "oracle_ptr" or self.map_summary_dim > 0:
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                self.cand_xy_np = cxy_np
                self.cand_feats_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
                self.cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
                self.map_summaries_g = build_cand_map_summary(self.cand_feats_g).to(
                    device=device, dtype=amp_dtype
                )
            if self.arch == "oracle_ptr":
                self.oracle_keys = self.model.encode_oracle_static_keys(self.cand_feats_g)
            else:
                sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
                self.static_grid = self.model.build_static_map_grid(sp_tab)

    def init_hidden(self, batch_size: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.model.init_hidden(batch_size, self.device, dtype=self.amp_dtype)
        z_gpu = (
            make_strategy_z_tensor(
                self.strategy_z,
                batch_size,
                int(getattr(self.model, "z_dim", 0)),
                self.device,
                self.amp_dtype,
            )
            if self.strategy_z
            else None
        )
        return h, z_gpu

    def get_or_create_cuda_graph(
        self,
        *,
        batch_size: int,
        sim2real_mask: Optional[torch.Tensor],
        greedy: bool,
        track_r14_pf_prob: bool = True,
        capture_logits: bool = False,
    ) -> Optional[_V5OracleSingleGraphRunner]:
        """Returns a cached static CUDA Graph runner for `oracle_ptr` on CUDA, or None for eager fallback."""
        if not self.use_cuda_graph:
            return None
        key = (int(batch_size), sim2real_mask is not None, bool(greedy), bool(track_r14_pf_prob), bool(capture_logits))
        cg = self._cg_cache.get(key)
        if cg is None:
            _, z_gpu = self.init_hidden(int(batch_size))
            cg = _V5OracleSingleGraphRunner(
                self.model,
                batch_size=int(batch_size),
                device=self.device,
                amp_dtype=self.amp_dtype,
                sim2real_mask=sim2real_mask,
                oracle_static_keys=self.oracle_keys,
                oracle_cand_xy=self.cand_xy_g,
                map_summaries=self.map_summaries_g,
                bit_masks_64=self.bit_masks_64,
                bit_masks_24=self.bit_masks_24,
                z_gpu=z_gpu,
                greedy=bool(greedy),
                forbid_farm=self.forbid_farm,
                disable_reserve=self.disable_reserve,
                wait1_only=self.wait1_only,
                track_r14_pf_prob=bool(track_r14_pf_prob),
                capture_logits=bool(capture_logits),
            )
            self._cg_cache[key] = cg
        return cg

    def _prepare_masks(
        self,
        obs_priv_g: torch.Tensor,
        tm_g: torch.Tensor,
        pb_g: torch.Tensor,
        mi_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        need_clone = (
            self.forbid_farm
            or self.disable_reserve
            or self.wait1_only
            or (self.env_place_mode == "resunet_micro" and self.arch == "oracle_ptr")
        )
        tm_use = tm_g.clone() if need_clone else tm_g
        if self.forbid_farm:
            tm_use[:, 4] = False
            tm_use[:, 21] = False
        if self.disable_reserve:
            tm_use[:, 18:24] = False
        if self.wait1_only:
            tm_use[:, 1:3] = False

        pb_use = pb_g
        convert_oracle = False
        if self.env_place_mode == "resunet_micro" and self.arch == "oracle_ptr":
            pb_use, has_any = _compute_live_oracle_bits_from_obs(
                obs_priv_g, mi_g, self.cand_feats_g, self.cand_xy_g, pb_g, self.bit_masks_64
            )
            tm_use[:, 3:6] = tm_use[:, 3:6] & has_any
            convert_oracle = True
        return tm_use, pb_use, convert_oracle

    @torch.no_grad()
    def act(
        self,
        env: btdb_env.VecOffsideEnv,
        player_idx: int,
        obs_priv_g: torch.Tensor,
        obs_act_g: torch.Tensor,
        tm_g: torch.Tensor,
        pm_g: torch.Tensor,
        pb_g: torch.Tensor,
        mi_g: torch.Tensor,
        mids_np: np.ndarray,
        aw_bool_np: np.ndarray,
        aw_g: torch.Tensor,
        h: torch.Tensor,
        z_gpu: Optional[torch.Tensor],
        greedy: bool,
        *,
        probe_r14_active_mask: Optional[np.ndarray] = None,
        tm_cpu_np: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Tuple[float, int, int]]:
        """
        Executes one batched Semi-MDP step (eager path; reuses `out["t_logits"]` for zero-redundancy
        `P(PlaceFarm | legal, R1-4)` computation when `probe_r14_active_mask` is provided).
        """
        tm_use, pb_use, convert_oracle = self._prepare_masks(obs_priv_g, tm_g, pb_g, mi_g)

        out = act_v5_batch(
            model=self.model,
            env=env,
            player_idx=player_idx,
            env_indices_np=None,
            obs_actor_gpu=obs_act_g,
            obs_priv_gpu=None,
            tmask_gpu=tm_use,
            pmask_gpu=pm_g,
            place_bits_gpu=pb_use,
            map_ids_gpu=mi_g,
            awake_mask_gpu=aw_g,
            awake_mask_cpu=aw_bool_np,
            h=h,
            hc=None,
            bit_masks_64=self.bit_masks_64,
            bit_masks_24=self.bit_masks_24,
            bit_masks_16=self.bit_masks_16,
            oracle_static_keys=self.oracle_keys,
            oracle_cand_xy=self.cand_xy_g,
            static_map_grid=self.static_grid,
            z_gpu=z_gpu,
            greedy=greedy,
            compute_logp=False,
            amp_dtype=self.amp_dtype,
            map_summaries=self.map_summaries_g,
        )
        h_new = out["h"]
        at_np = out["at_np"]
        a1_np = out["arg1_np"]
        a2_np = out["arg2_np"]

        pf_prob_sum = 0.0
        pf_legal_cnt = 0
        pf_chosen_cnt = 0
        if probe_r14_active_mask is not None and probe_r14_active_mask.any():
            if tm_cpu_np is not None and not convert_oracle:
                pf_legal_cpu = (
                    np.zeros_like(probe_r14_active_mask)
                    if self.forbid_farm
                    else tm_cpu_np[:, ACT_PLACE_FARM]
                )
            else:
                pf_legal_cpu = tm_use[:, ACT_PLACE_FARM].detach().cpu().numpy()
            r14_legal_mask = probe_r14_active_mask & pf_legal_cpu
            if r14_legal_mask.any():
                idx_np = np.flatnonzero(r14_legal_mask)
                idx_g = torch.from_numpy(idx_np).to(self.device)
                tl_f = out["t_logits"].index_select(0, idx_g).float().masked_fill(
                    ~tm_use.index_select(0, idx_g), -1e9
                )
                probs_pf = torch.softmax(tl_f, dim=-1)[:, ACT_PLACE_FARM]
                pf_prob_sum = float(probs_pf.sum().item())
                pf_legal_cnt = int(idx_np.size)
                pf_chosen_cnt = int(np.sum(r14_legal_mask & (at_np == ACT_PLACE_FARM)))

        if convert_oracle and self.cand_xy_np is not None:
            a1_np, a2_np = _oracle_actions_to_resunet_coords(at_np, a1_np, a2_np, mids_np, self.cand_xy_np)

        return at_np, a1_np, a2_np, h_new, (pf_prob_sum, pf_legal_cnt, pf_chosen_cnt)


class _V5OraclePlusV4GraphRunner:
    """
    Combined static CUDA Graph for V5 `oracle_ptr` vs V4 `SpatialDFAGruPolicy`:
      - Runs V5 static oracle step + V4 actor-only trunk & type sampling in ONE graph replay
      - Packs `[at5, a15, at4]` into ONE `(3*B,)` D2H sync per step
      - Runs V4 coarse + fine placement ONLY on the rare steps where V4 chooses a placement (`1..=3`)
      - Reused cleanly across BOTH seat halves (`subj_is_p0=True` and `subj_is_p0=False`)
    """

    def __init__(
        self,
        v5_runner: V5PolicyRunner,
        v4_model: Any,
        v4_k_table: torch.Tensor,
        *,
        batch_size: int,
        v5_s2r_mask: Optional[torch.Tensor],
        v4_s2r_mask: Optional[torch.Tensor],
        greedy: bool,
        track_r14_pf_prob: bool,
    ) -> None:
        B = int(batch_size)
        dev = v5_runner.device
        amp_dtype = v5_runner.amp_dtype
        self.B = B
        self.device = dev
        self.amp_dtype = amp_dtype
        self.v4_model = v4_model
        self.v4_k_table = v4_k_table
        self.bit_masks_64 = v5_runner.bit_masks_64
        self.greedy = bool(greedy)
        self.track_r14_pf_prob = bool(track_r14_pf_prob)

        _, z_v5 = v5_runner.init_hidden(B)
        self.h_v5 = v5_runner.model.init_hidden(B, dev, dtype=amp_dtype)
        self.h_v4 = v4_model.init_hidden(B, dev, dtype=amp_dtype)
        self.g_v4_h_out = torch.zeros((B, int(v4_model.gru_dim)), dtype=amp_dtype, device=dev)

        self.g_obs_v5 = torch.zeros((B, V5_OBS_DIM), dtype=amp_dtype, device=dev)
        self.g_obs_v4 = torch.zeros((B, V5_OBS_DIM), dtype=amp_dtype, device=dev)
        self.g_tm_v5 = torch.ones((B, V5_NUM_TYPES), dtype=torch.bool, device=dev)
        self.g_pm_v5 = torch.ones((B, V5_NUM_PTR_TYPES), dtype=torch.int32, device=dev)
        self.g_pb_v5 = torch.ones((B, 3, 2), dtype=torch.int64, device=dev)
        self.g_aw_v5_u8 = torch.ones((B,), dtype=torch.uint8, device=dev)
        self.g_tm_v4 = torch.ones((B, SPATIAL_NUM_TYPES), dtype=torch.bool, device=dev)
        self.g_mi = torch.zeros((B,), dtype=torch.int64, device=dev)
        self.g_rst = torch.zeros((B,), dtype=torch.bool, device=dev)

        self.g_probe_r14 = (
            torch.zeros((B,), dtype=torch.bool, device=dev) if self.track_r14_pf_prob else None
        )
        self.g_pf_prob_sum = (
            torch.zeros((), dtype=torch.float64, device=dev) if self.track_r14_pf_prob else None
        )

        self.g_act_pack = torch.zeros((3 * B,), dtype=torch.int64, device=dev)
        self.act_d2h_pin, self.act_d2h_np = _pin_np((3 * B,), torch.int64, pin_memory=True)
        self.d2h_event = torch.cuda.Event()
        self.arg2_zeros = np.zeros((B,), dtype=np.int64)
        self._pool = torch.cuda.graph_pool_handle()

        @torch.no_grad()
        def _step_fn() -> None:
            at5, a15, tl5, tm5_u = _v5_oracle_eval_step_static(
                v5_runner.model,
                self.g_obs_v5,
                v5_s2r_mask,
                self.g_tm_v5,
                self.g_pm_v5,
                self.g_pb_v5,
                self.g_mi,
                self.g_aw_v5_u8 > 0,
                self.g_rst,
                self.h_v5,
                z_v5,
                v5_runner.oracle_keys,
                v5_runner.cand_xy_g,
                v5_runner.map_summaries_g,
                v5_runner.bit_masks_64,
                v5_runner.bit_masks_24,
                greedy=self.greedy,
                forbid_farm=v5_runner.forbid_farm,
                disable_reserve=v5_runner.disable_reserve,
                wait1_only=v5_runner.wait1_only,
                amp_dtype=amp_dtype,
            )
            if self.g_probe_r14 is not None and self.g_pf_prob_sum is not None:
                tl_f = tl5.float().masked_fill(~tm5_u, -1e9)
                p_pf = torch.softmax(tl_f, dim=-1)[:, ACT_PLACE_FARM]
                self.g_pf_prob_sum.add_((p_pf * self.g_probe_r14.to(torch.float32)).sum().to(torch.float64))

            o4_priv = v5_obs_to_v4_obs(self.g_obs_v4)
            o4_act = apply_v4_sim2real(o4_priv, v4_s2r_mask) if v4_s2r_mask is not None else o4_priv
            h4_in = torch.where(self.g_rst.view(1, B, 1), torch.zeros_like(self.h_v4), self.h_v4)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                tl4, h4_out, h4_new = v4_model.forward_trunk_step_actor_only(o4_act, h4_in)
            self.h_v4.copy_(h4_new)
            self.g_v4_h_out.copy_(h4_out)
            tm4_eff = v4_model.mask_legacy_action_types(self.g_tm_v4)
            at4 = _masked_sample_only(tl4, tm4_eff, greedy=self.greedy)

            self.g_act_pack[0:B].copy_(at5)
            self.g_act_pack[B : 2 * B].copy_(a15)
            self.g_act_pack[2 * B : 3 * B].copy_(at4)

        save_list = [self.h_v5, self.h_v4]
        if self.g_pf_prob_sum is not None:
            save_list.append(self.g_pf_prob_sum)
        # Keep every tensor referenced inside the captured CUDA Graph alive for the runner's lifetime!
        self._keepalive = (
            v5_runner,
            v4_model,
            v4_k_table,
            v5_s2r_mask,
            v4_s2r_mask,
            z_v5,
            _step_fn,
        )
        self.graph = _capture_cuda_graph(_step_fn, save_list, pool=self._pool)

    def reset_state(self) -> None:
        self.h_v5.zero_()
        self.h_v4.zero_()
        self.g_rst.zero_()
        if self.g_pf_prob_sum is not None:
            self.g_pf_prob_sum.zero_()

    def read_pf_prob_sum(self) -> float:
        if self.g_pf_prob_sum is None:
            return 0.0
        return float(self.g_pf_prob_sum.item())

    @torch.no_grad()
    def step(
        self,
        env: btdb_env.VecOffsideEnv,
        v4_pi: int,
        obs_v5_pin: torch.Tensor,
        tm_v5_pin: torch.Tensor,
        pm_v5_pin: torch.Tensor,
        pb_v5_pin: torch.Tensor,
        aw_v5_pin: torch.Tensor,
        obs_v4_pin: torch.Tensor,
        tm_v4_pin: torch.Tensor,
        mi_pin: torch.Tensor,
        rst_pin: torch.Tensor,
        probe_r14_pin: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.g_obs_v5.copy_(obs_v5_pin, non_blocking=True)
        self.g_obs_v4.copy_(obs_v4_pin, non_blocking=True)
        self.g_tm_v5.copy_(tm_v5_pin, non_blocking=True)
        self.g_pm_v5.copy_(pm_v5_pin, non_blocking=True)
        self.g_pb_v5.copy_(pb_v5_pin, non_blocking=True)
        self.g_aw_v5_u8.copy_(aw_v5_pin, non_blocking=True)
        self.g_tm_v4.copy_(tm_v4_pin, non_blocking=True)
        self.g_mi.copy_(mi_pin, non_blocking=True)
        self.g_rst.copy_(rst_pin, non_blocking=True)
        if self.g_probe_r14 is not None and probe_r14_pin is not None:
            self.g_probe_r14.copy_(probe_r14_pin, non_blocking=True)

        self.graph.replay()
        self.act_d2h_pin.copy_(self.g_act_pack, non_blocking=True)
        self.d2h_event.record()
        self.d2h_event.synchronize()

        B = self.B
        at5 = self.act_d2h_np[0:B]
        a15 = self.act_d2h_np[B : 2 * B]
        at4 = self.act_d2h_np[2 * B : 3 * B]
        ac4 = self.arg2_zeros
        af4 = self.arg2_zeros

        local_idx_np = np.flatnonzero((at4 >= 1) & (at4 <= 3))
        if local_idx_np.size > 0:
            ac4 = np.zeros((B,), dtype=np.int64)
            af4 = np.zeros((B,), dtype=np.int64)
            slots_np = at4[local_idx_np] - 1
            place_idx = torch.from_numpy(local_idx_np).to(self.device, non_blocking=True)
            slots = torch.from_numpy(slots_np).to(self.device, non_blocking=True)
            mids = self.g_mi.index_select(0, place_idx)
            h_p = self.g_v4_h_out.index_select(0, place_idx)

            c_bits_sel_np = np.empty((local_idx_np.size, SPATIAL_WORDS), dtype=np.int64)
            env.get_spatial_coarse_bits_into(v4_pi, local_idx_np, slots_np, c_bits_sel_np)
            c_bits_sel = torch.from_numpy(c_bits_sel_np).to(self.device, non_blocking=True)
            c_mask = unpack_u64_bits_1200(c_bits_sel, self.bit_masks_64)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True):
                c_logits = self.v4_model.coarse_logits_for_placements(h_p, slots, mids, self.v4_k_table)
            c_act = _masked_sample_only(c_logits, c_mask, greedy=self.greedy)
            c_act_np = c_act.cpu().numpy()

            f_bits_u64 = env.get_spatial_fine_bits(v4_pi, local_idx_np, slots_np, c_act_np)
            f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(self.device, non_blocking=True)
            f_mask = unpack_u64_bits_64(f_bits_gpu, self.bit_masks_64)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True):
                f_logits = self.v4_model.fine_logits_for_placements(h_p, slots, mids, c_act, self.v4_k_table)
            f_act = _masked_sample_only(f_logits, f_mask, greedy=self.greedy)
            f_act_np = f_act.cpu().numpy()

            ac4[local_idx_np] = c_act_np
            af4[local_idx_np] = f_act_np

        return at5, a15, self.arg2_zeros, at4, ac4, af4


# =============================================================================
# Unified Anti-Fake-Farming Telemetry Store & Batch Tracker
# =============================================================================

@dataclasses.dataclass
class GameTelemetryStore:
    """Exact per-game telemetry arrays + step-level R1-4 PlaceFarm probability accumulators."""

    outcomes: np.ndarray            # int32 (+1 win, 0 draw, -1 loss)
    rounds: np.ndarray              # int32 terminal round
    early_farm: np.ndarray          # bool (>=1 farm placed/present by end of R5)
    max_farms: np.ndarray           # int32 peak simultaneous farms
    farm_places: np.ndarray         # int32 total PlaceFarm actions taken
    max_20: np.ndarray              # int32 peak simultaneous 2-0+ Plantations
    max_30: np.ndarray              # int32 peak simultaneous 3-0+ Republics
    max_42_brf: np.ndarray          # int32 peak simultaneous 4-2 BRFs
    init_42_brf: np.ndarray         # int32 initial 4-2 BRFs at episode start (for forks)
    upg_farm_p1: np.ndarray         # int32 total P1 upgrades applied to Farms
    first_20_round: np.ndarray      # int32 first round with >=1 2-0+ (-1 if never)
    second_20_round: np.ndarray     # int32 first round with >=2 2-0+ (-1 if never)
    smfc_uses: np.ndarray           # int32 SMFC ability activations
    gz_uses: np.ndarray             # int32 GZ ability activations
    farm_sell_events: np.ndarray    # int32 R13/R18 defense Sell(Farm) events
    farm_sell_to_defend: np.ndarray # int32 Sell(Farm) events followed <=3s by defense buy/upg
    # Full Farm Upgrade Breakdown (Stage-10.0)
    upg_f_00_10: np.ndarray
    upg_f_10_20: np.ndarray
    upg_f_20_30: np.ndarray
    upg_f_30_40: np.ndarray
    upg_f_wasted_01_11: np.ndarray
    upg_f_wasted_21_31: np.ndarray
    upg_f_vb_02_12: np.ndarray
    upg_f_vb_22_32: np.ndarray
    upg_f_bank_x3: np.ndarray
    upg_f_bia_x4: np.ndarray
    collect_bank_cnt: np.ndarray
    collect_bank_fill_sum: np.ndarray
    upg_f_brf_41: np.ndarray
    upg_f_brf_42: np.ndarray
    peak_bank_x3: np.ndarray
    peak_bia_x4: np.ndarray
    peak_dead_ll: np.ndarray
    pf_prob_sum: float = 0.0
    pf_legal_cnt: int = 0
    pf_chosen_cnt: int = 0

    @classmethod
    def allocate(cls, n_games: int) -> "GameTelemetryStore":
        n = int(n_games)
        return cls(
            outcomes=np.zeros((n,), dtype=np.int32),
            rounds=np.zeros((n,), dtype=np.int32),
            early_farm=np.zeros((n,), dtype=np.bool_),
            max_farms=np.zeros((n,), dtype=np.int32),
            farm_places=np.zeros((n,), dtype=np.int32),
            max_20=np.zeros((n,), dtype=np.int32),
            max_30=np.zeros((n,), dtype=np.int32),
            max_42_brf=np.zeros((n,), dtype=np.int32),
            init_42_brf=np.zeros((n,), dtype=np.int32),
            upg_farm_p1=np.zeros((n,), dtype=np.int32),
            first_20_round=np.full((n,), -1, dtype=np.int32),
            second_20_round=np.full((n,), -1, dtype=np.int32),
            smfc_uses=np.zeros((n,), dtype=np.int32),
            gz_uses=np.zeros((n,), dtype=np.int32),
            farm_sell_events=np.zeros((n,), dtype=np.int32),
            farm_sell_to_defend=np.zeros((n,), dtype=np.int32),
            upg_f_00_10=np.zeros((n,), dtype=np.int32),
            upg_f_10_20=np.zeros((n,), dtype=np.int32),
            upg_f_20_30=np.zeros((n,), dtype=np.int32),
            upg_f_30_40=np.zeros((n,), dtype=np.int32),
            upg_f_wasted_01_11=np.zeros((n,), dtype=np.int32),
            upg_f_wasted_21_31=np.zeros((n,), dtype=np.int32),
            upg_f_vb_02_12=np.zeros((n,), dtype=np.int32),
            upg_f_vb_22_32=np.zeros((n,), dtype=np.int32),
            upg_f_bank_x3=np.zeros((n,), dtype=np.int32),
            upg_f_bia_x4=np.zeros((n,), dtype=np.int32),
            collect_bank_cnt=np.zeros((n,), dtype=np.int32),
            collect_bank_fill_sum=np.zeros((n,), dtype=np.float32),
            upg_f_brf_41=np.zeros((n,), dtype=np.int32),
            upg_f_brf_42=np.zeros((n,), dtype=np.int32),
            peak_bank_x3=np.zeros((n,), dtype=np.int32),
            peak_bia_x4=np.zeros((n,), dtype=np.int32),
            peak_dead_ll=np.zeros((n,), dtype=np.int32),
        )

    @classmethod
    def concat(cls, stores: Sequence["GameTelemetryStore"]) -> "GameTelemetryStore":
        valid = [s for s in stores if s.outcomes.size > 0]
        if not valid:
            return cls.allocate(0)
        return cls(
            outcomes=np.concatenate([s.outcomes for s in valid]),
            rounds=np.concatenate([s.rounds for s in valid]),
            early_farm=np.concatenate([s.early_farm for s in valid]),
            max_farms=np.concatenate([s.max_farms for s in valid]),
            farm_places=np.concatenate([s.farm_places for s in valid]),
            max_20=np.concatenate([s.max_20 for s in valid]),
            max_30=np.concatenate([s.max_30 for s in valid]),
            max_42_brf=np.concatenate([s.max_42_brf for s in valid]),
            init_42_brf=np.concatenate([s.init_42_brf for s in valid]),
            upg_farm_p1=np.concatenate([s.upg_farm_p1 for s in valid]),
            first_20_round=np.concatenate([s.first_20_round for s in valid]),
            second_20_round=np.concatenate([s.second_20_round for s in valid]),
            smfc_uses=np.concatenate([s.smfc_uses for s in valid]),
            gz_uses=np.concatenate([s.gz_uses for s in valid]),
            farm_sell_events=np.concatenate([s.farm_sell_events for s in valid]),
            farm_sell_to_defend=np.concatenate([s.farm_sell_to_defend for s in valid]),
            upg_f_00_10=np.concatenate([s.upg_f_00_10 for s in valid]),
            upg_f_10_20=np.concatenate([s.upg_f_10_20 for s in valid]),
            upg_f_20_30=np.concatenate([s.upg_f_20_30 for s in valid]),
            upg_f_30_40=np.concatenate([s.upg_f_30_40 for s in valid]),
            upg_f_wasted_01_11=np.concatenate([s.upg_f_wasted_01_11 for s in valid]),
            upg_f_wasted_21_31=np.concatenate([s.upg_f_wasted_21_31 for s in valid]),
            upg_f_vb_02_12=np.concatenate([s.upg_f_vb_02_12 for s in valid]),
            upg_f_vb_22_32=np.concatenate([s.upg_f_vb_22_32 for s in valid]),
            upg_f_bank_x3=np.concatenate([s.upg_f_bank_x3 for s in valid]),
            upg_f_bia_x4=np.concatenate([s.upg_f_bia_x4 for s in valid]),
            collect_bank_cnt=np.concatenate([s.collect_bank_cnt for s in valid]),
            collect_bank_fill_sum=np.concatenate([s.collect_bank_fill_sum for s in valid]),
            upg_f_brf_41=np.concatenate([s.upg_f_brf_41 for s in valid]),
            upg_f_brf_42=np.concatenate([s.upg_f_brf_42 for s in valid]),
            peak_bank_x3=np.concatenate([s.peak_bank_x3 for s in valid]),
            peak_bia_x4=np.concatenate([s.peak_bia_x4 for s in valid]),
            peak_dead_ll=np.concatenate([s.peak_dead_ll for s in valid]),
            pf_prob_sum=float(sum(s.pf_prob_sum for s in valid)),
            pf_legal_cnt=int(sum(s.pf_legal_cnt for s in valid)),
            pf_chosen_cnt=int(sum(s.pf_chosen_cnt for s in valid)),
        )


class BatchFarmTracker:
    """
    Tracks exact live per-slot farm timeline directly from raw `obs_priv_g`:
      - `obs[:, 0] * 40.0` -> round
      - `obs[:, 6] * 600.0` -> elapsed match seconds (`time_s`)
      - `obs[:, 220:508]` -> `(B, 24, 12)` own towers (`obs.rs` verified):
          `tw[..., 0]` present, `tw[..., 1]` Dart, `tw[..., 2]` Farm, `tw[..., 3]` Ace,
          `tw[..., 6]*4` path1, `tw[..., 7]*4` path2.
    """

    def __init__(self, batch_size: int, take: int) -> None:
        B = int(batch_size)
        self.B = B
        self.finished = np.zeros((B,), dtype=np.bool_)
        if take < B:
            self.finished[take:] = True
        self.has_prev = np.zeros((B,), dtype=np.bool_)
        self.prev_is_farm = np.zeros((B, NUM_TOWER_SLOTS), dtype=np.bool_)
        self.prev_p1 = np.zeros((B, NUM_TOWER_SLOTS), dtype=np.int32)

        self.early_farm = np.zeros((B,), dtype=np.bool_)
        self.max_farms = np.zeros((B,), dtype=np.int32)
        self.farm_places = np.zeros((B,), dtype=np.int32)
        self.max_20 = np.zeros((B,), dtype=np.int32)
        self.max_30 = np.zeros((B,), dtype=np.int32)
        self.max_42_brf = np.zeros((B,), dtype=np.int32)
        self.init_42_brf = np.zeros((B,), dtype=np.int32)
        self.upg_farm_p1 = np.zeros((B,), dtype=np.int32)
        self.first_20_round = np.full((B,), -1, dtype=np.int32)
        self.second_20_round = np.full((B,), -1, dtype=np.int32)
        self.smfc_uses = np.zeros((B,), dtype=np.int32)
        self.gz_uses = np.zeros((B,), dtype=np.int32)
        self.farm_sell_events = np.zeros((B,), dtype=np.int32)
        self.farm_sell_to_defend = np.zeros((B,), dtype=np.int32)
        self.upg_f_00_10 = np.zeros((B,), dtype=np.int32)
        self.upg_f_10_20 = np.zeros((B,), dtype=np.int32)
        self.upg_f_20_30 = np.zeros((B,), dtype=np.int32)
        self.upg_f_30_40 = np.zeros((B,), dtype=np.int32)
        self.upg_f_wasted_01_11 = np.zeros((B,), dtype=np.int32)
        self.upg_f_wasted_21_31 = np.zeros((B,), dtype=np.int32)
        self.upg_f_vb_02_12 = np.zeros((B,), dtype=np.int32)
        self.upg_f_vb_22_32 = np.zeros((B,), dtype=np.int32)
        self.upg_f_bank_x3 = np.zeros((B,), dtype=np.int32)
        self.upg_f_bia_x4 = np.zeros((B,), dtype=np.int32)
        self.collect_bank_cnt = np.zeros((B,), dtype=np.int32)
        self.collect_bank_fill_sum = np.zeros((B,), dtype=np.float32)
        self.upg_f_brf_41 = np.zeros((B,), dtype=np.int32)
        self.upg_f_brf_42 = np.zeros((B,), dtype=np.int32)
        self.peak_bank_x3 = np.zeros((B,), dtype=np.int32)
        self.peak_bia_x4 = np.zeros((B,), dtype=np.int32)
        self.peak_dead_ll = np.zeros((B,), dtype=np.int32)
        self.pending_sell_times: List[List[float]] = [[] for _ in range(B)]
        self.any_pending_sell: bool = False
        self.direct_ufp1_step = np.zeros((B,), dtype=np.int32)

    def observe_pre_action(
        self,
        obs_priv: Any,
        rnd_np: np.ndarray,
        step_i: int,
        *,
        tower_slice_start: int = OWN_TOWERS_START,
        tower_slice_end: int = OWN_TOWERS_END,
        time_round_np: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Decodes live tower & clock state directly from CPU `obs_priv` (`np.uint16` bfloat16 buffer)
        with ZERO GPU->CPU syncs (bit-exact with legacy `.float().cpu().numpy()` tensor path, which
        remains supported as a fallback when a `torch.Tensor` is passed).
        """
        B = self.B
        if isinstance(obs_priv, np.ndarray):
            tw_raw = obs_priv[:, tower_slice_start:tower_slice_end].reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            tr_src = time_round_np if time_round_np is not None else obs_priv
            if obs_priv.dtype == np.uint16:
                f_pres = _decode_bf16_u16_to_f32(tw_raw[..., 0])
                f_dart = _decode_bf16_u16_to_f32(tw_raw[..., 1])
                f_farm = _decode_bf16_u16_to_f32(tw_raw[..., 2])
                f_ace = _decode_bf16_u16_to_f32(tw_raw[..., 3])
                f_p1 = _decode_bf16_u16_to_f32(tw_raw[..., 6])
                f_p2 = _decode_bf16_u16_to_f32(tw_raw[..., 7])
                f_bank = _decode_bf16_u16_to_f32(tw_raw[..., 10])
            else:
                tw_f = tw_raw.astype(np.float32, copy=False)
                f_pres = tw_f[..., 0]
                f_dart = tw_f[..., 1]
                f_farm = tw_f[..., 2]
                f_ace = tw_f[..., 3]
                f_p1 = tw_f[..., 6]
                f_p2 = tw_f[..., 7]
                f_bank = tw_f[..., 10]
            if tr_src.dtype == np.uint16:
                time_s = (_decode_bf16_u16_to_f32(tr_src[:, 6]) * 600.0).astype(np.float64)
                if step_i == 0:
                    r_vec = np.rint(_decode_bf16_u16_to_f32(tr_src[:, 0]) * 40.0).astype(np.int32)
                else:
                    r_vec = rnd_np.astype(np.int32, copy=False)
            else:
                time_s = (tr_src[:, 6].astype(np.float32, copy=False) * 600.0).astype(np.float64)
                if step_i == 0:
                    r_vec = np.rint(tr_src[:, 0].astype(np.float32, copy=False) * 40.0).astype(np.int32)
                else:
                    r_vec = rnd_np.astype(np.int32, copy=False)
            present = f_pres > 0.5
            is_dart = present & (f_dart > 0.5)
            is_farm = present & (f_farm > 0.5)
            is_ace = present & (f_ace > 0.5)
            p1 = np.rint(f_p1 * 4.0).astype(np.int32)
            p2 = np.rint(f_p2 * 4.0).astype(np.int32)
        else:
            tw = (
                obs_priv[:, tower_slice_start:tower_slice_end]
                .view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                .float()
                .cpu()
                .numpy()
            )
            time_s = (obs_priv[:, 6].float().cpu().numpy() * 600.0).astype(np.float64)
            if step_i == 0:
                r_vec = np.rint(obs_priv[:, 0].float().cpu().numpy() * 40.0).astype(np.int32)
            else:
                r_vec = rnd_np.astype(np.int32, copy=False)
            present = tw[..., 0] > 0.5
            is_dart = present & (tw[..., 1] > 0.5)
            is_farm = present & (tw[..., 2] > 0.5)
            is_ace = present & (tw[..., 3] > 0.5)
            p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)
            p2 = np.rint(tw[..., 7] * 4.0).astype(np.int32)
            f_bank = tw[..., 10]

        n_farms = is_farm.sum(axis=1).astype(np.int32)
        n_20 = (is_farm & (p1 >= 2)).sum(axis=1).astype(np.int32)
        n_30 = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)
        n_42 = (is_farm & (p1 >= 4) & (p2 >= 2)).sum(axis=1).astype(np.int32)
        n_bk3 = (is_farm & (p2 == 3)).sum(axis=1).astype(np.int32)
        n_bia4 = (is_farm & (p2 == 4)).sum(axis=1).astype(np.int32)
        n_dll = (is_farm & (p2 == 1) & (p1 < 4)).sum(axis=1).astype(np.int32)

        active = ~self.finished
        first_seen = active & (~self.has_prev)
        if first_seen.any():
            self.init_42_brf[first_seen] = n_42[first_seen]

        self.early_farm |= active & (r_vec <= 5) & (n_farms >= 1)
        np.maximum(self.max_farms, n_farms * active, out=self.max_farms)
        np.maximum(self.max_20, n_20 * active, out=self.max_20)
        np.maximum(self.max_30, n_30 * active, out=self.max_30)
        np.maximum(self.max_42_brf, n_42 * active, out=self.max_42_brf)
        np.maximum(self.peak_bank_x3, n_bk3 * active, out=self.peak_bank_x3)
        np.maximum(self.peak_bia_x4, n_bia4 * active, out=self.peak_bia_x4)
        np.maximum(self.peak_dead_ll, n_dll * active, out=self.peak_dead_ll)

        got_first_20 = active & (self.first_20_round < 0) & (n_20 >= 1)
        if got_first_20.any():
            self.first_20_round[got_first_20] = r_vec[got_first_20]
        got_second_20 = active & (self.second_20_round < 0) & (n_20 >= 2)
        if got_second_20.any():
            self.second_20_round[got_second_20] = r_vec[got_second_20]

        same_live = active & self.has_prev
        if same_live.any():
            s_idx = np.flatnonzero(same_live)
            delta_fp1 = np.maximum(0, p1[s_idx] - self.prev_p1[s_idx]) * (
                self.prev_is_farm[s_idx] & is_farm[s_idx]
            )
            self.upg_farm_p1[s_idx] += delta_fp1.sum(axis=1).astype(np.int32)

        self.prev_is_farm = is_farm
        self.prev_p1 = p1
        self.has_prev |= active

        return {
            "r_vec": r_vec,
            "time_s": time_s,
            "is_dart": is_dart,
            "is_farm": is_farm,
            "is_ace": is_ace,
            "p1": p1,
            "p2": p2,
            "bank_norm": f_bank,
        }

    def record_actions(
        self,
        snap: Dict[str, np.ndarray],
        aw_bool: np.ndarray,
        at_np: np.ndarray,
        arg1_np: np.ndarray,
    ) -> None:
        self.direct_ufp1_step.fill(0)
        active_aw = (~self.finished) & aw_bool
        if not active_aw.any():
            return

        r_vec = snap["r_vec"]
        time_s = snap["time_s"]
        is_dart = snap["is_dart"]
        is_farm = snap["is_farm"]
        is_ace = snap["is_ace"]
        p1 = snap["p1"]
        p2 = snap["p2"]

        is_pf = active_aw & (at_np == ACT_PLACE_FARM)
        if is_pf.any():
            self.farm_places += is_pf.astype(np.int32)
            self.early_farm |= is_pf & (r_vec <= 5)

        u1_idx = np.flatnonzero(active_aw & (at_np == ACT_UPGRADE_P1))
        if u1_idx.size > 0:
            sl_u1 = np.clip(arg1_np[u1_idx], 0, NUM_TOWER_SLOTS - 1)
            f_u1 = is_farm[u1_idx, sl_u1]
            if f_u1.any():
                u1_f_env = u1_idx[f_u1]
                sl_f = sl_u1[f_u1]
                self.direct_ufp1_step[u1_f_env] = 1
                p1_f = p1[u1_f_env, sl_f]
                self.upg_f_00_10[u1_f_env[p1_f == 0]] += 1
                self.upg_f_10_20[u1_f_env[p1_f == 1]] += 1
                self.upg_f_20_30[u1_f_env[p1_f == 2]] += 1
                self.upg_f_30_40[u1_f_env[p1_f == 3]] += 1

        u2_idx = np.flatnonzero(active_aw & (at_np == ACT_UPGRADE_P2))
        if u2_idx.size > 0:
            sl_u2 = np.clip(arg1_np[u2_idx], 0, NUM_TOWER_SLOTS - 1)
            f_u2 = is_farm[u2_idx, sl_u2]
            if f_u2.any():
                u2_f_env = u2_idx[f_u2]
                sl_f2 = sl_u2[f_u2]
                p1_f2 = p1[u2_f_env, sl_f2]
                p2_f2 = p2[u2_f_env, sl_f2]
                self.upg_f_wasted_01_11[u2_f_env[(p2_f2 == 0) & (p1_f2 <= 1)]] += 1
                self.upg_f_wasted_21_31[u2_f_env[(p2_f2 == 0) & ((p1_f2 == 2) | (p1_f2 == 3))]] += 1
                self.upg_f_brf_41[u2_f_env[(p2_f2 == 0) & (p1_f2 == 4)]] += 1
                self.upg_f_vb_02_12[u2_f_env[(p2_f2 == 1) & (p1_f2 <= 1)]] += 1
                self.upg_f_vb_22_32[u2_f_env[(p2_f2 == 1) & ((p1_f2 == 2) | (p1_f2 == 3))]] += 1
                self.upg_f_brf_42[u2_f_env[(p2_f2 == 1) & (p1_f2 == 4)]] += 1
                self.upg_f_bank_x3[u2_f_env[(p2_f2 == 2) & (p1_f2 <= 2)]] += 1
                self.upg_f_bia_x4[u2_f_env[(p2_f2 == 3) & (p1_f2 <= 2)]] += 1

        cb_idx = np.flatnonzero(active_aw & (at_np == ACT_COLLECT_BANK))
        if cb_idx.size > 0:
            sl_cb = np.clip(arg1_np[cb_idx], 0, NUM_TOWER_SLOTS - 1)
            f_cb = is_farm[cb_idx, sl_cb] & (p2[cb_idx, sl_cb] >= 3)
            if f_cb.any():
                cb_env = cb_idx[f_cb]
                sl_cbf = sl_cb[f_cb]
                self.collect_bank_cnt[cb_env] += 1
                bank_norm = snap["bank_norm"]
                self.collect_bank_fill_sum[cb_env] += np.clip(bank_norm[cb_env, sl_cbf], 0.0, 1.0)

        ab_idx = np.flatnonzero(active_aw & (at_np == ACT_ABILITY))
        if ab_idx.size > 0:
            for i in ab_idx:
                sl = int(arg1_np[i])
                if 0 <= sl < NUM_TOWER_SLOTS:
                    if is_dart[i, sl]:
                        self.smfc_uses[i] += 1
                    elif is_ace[i, sl]:
                        self.gz_uses[i] += 1

        # Farm-Sell-to-Defend% tracker:
        # Sell(Farm) during R13 (R13-14) or R18 (R18-19) defense windows followed within <=3.0s
        # by Upgrade(Jugg / SMFC / GZ) or Place(Ace / Dart).
        # Fast O(1) skip when no env has a pending sell and no env executes ACT_SELL on this step.
        has_sell_now = bool((active_aw & (at_np == ACT_SELL)).any())
        if self.any_pending_sell or has_sell_now:
            for i in np.flatnonzero(active_aw):
                t_now = float(time_s[i])
                pend = self.pending_sell_times[i]
                if pend:
                    pend[:] = [ts for ts in pend if (t_now - ts) <= 3.0 + 1e-6]

                a = int(at_np[i])
                sl = int(arg1_np[i])
                if pend:
                    is_def_act = (a == ACT_PLACE_DART) or (a == ACT_PLACE_ACE)
                    if not is_def_act and 0 <= sl < NUM_TOWER_SLOTS:
                        if a == ACT_UPGRADE_P1 and is_dart[i, sl] and p1[i, sl] == 3:
                            is_def_act = True  # Upgrading 3-x -> 4-x Juggernaut
                        elif a == ACT_UPGRADE_P2 and is_dart[i, sl] and p2[i, sl] == 3:
                            is_def_act = True  # Upgrading x-3 -> x-4 SMFC
                        elif a == ACT_UPGRADE_P2 and is_ace[i, sl] and p2[i, sl] == 3:
                            is_def_act = True  # Upgrading x-3 -> x-4 GZ
                    if is_def_act:
                        self.farm_sell_to_defend[i] += len(pend)
                        pend.clear()

                r_i = int(r_vec[i])
                if (
                    a == ACT_SELL
                    and 0 <= sl < NUM_TOWER_SLOTS
                    and is_farm[i, sl]
                    and ((13 <= r_i <= 14) or (18 <= r_i <= 19))
                ):
                    self.farm_sell_events[i] += 1
                    pend.append(t_now)
            self.any_pending_sell = any(bool(p) for p in self.pending_sell_times)

    def commit_done(
        self,
        done_mask: np.ndarray,
        win_np: np.ndarray,
        rnd_np: np.ndarray,
        store: GameTelemetryStore,
        cursor: int,
        subject_is_p0: bool,
    ) -> None:
        just_done = done_mask & (~self.finished)
        if not just_done.any():
            return
        for i in np.flatnonzero(just_done):
            self.finished[i] = True
            self.has_prev[i] = False
            self.pending_sell_times[i].clear()
            if self.direct_ufp1_step[i] > 0:
                self.upg_farm_p1[i] += self.direct_ufp1_step[i]
            g_idx = cursor + int(i)
            wc = int(win_np[i])
            store.outcomes[g_idx] = wc if subject_is_p0 else -wc
            store.rounds[g_idx] = int(rnd_np[i])
            store.early_farm[g_idx] = bool(self.early_farm[i])
            store.max_farms[g_idx] = int(self.max_farms[i])
            store.farm_places[g_idx] = int(self.farm_places[i])
            store.max_20[g_idx] = int(self.max_20[i])
            store.max_30[g_idx] = int(self.max_30[i])
            store.max_42_brf[g_idx] = int(self.max_42_brf[i])
            store.init_42_brf[g_idx] = int(self.init_42_brf[i])
            store.upg_farm_p1[g_idx] = int(self.upg_farm_p1[i])
            store.first_20_round[g_idx] = int(self.first_20_round[i])
            store.second_20_round[g_idx] = int(self.second_20_round[i])
            store.smfc_uses[g_idx] = int(self.smfc_uses[i])
            store.gz_uses[g_idx] = int(self.gz_uses[i])
            store.farm_sell_events[g_idx] = int(self.farm_sell_events[i])
            store.farm_sell_to_defend[g_idx] = int(self.farm_sell_to_defend[i])
            store.upg_f_00_10[g_idx] = int(self.upg_f_00_10[i])
            store.upg_f_10_20[g_idx] = int(self.upg_f_10_20[i])
            store.upg_f_20_30[g_idx] = int(self.upg_f_20_30[i])
            store.upg_f_30_40[g_idx] = int(self.upg_f_30_40[i])
            store.upg_f_wasted_01_11[g_idx] = int(self.upg_f_wasted_01_11[i])
            store.upg_f_wasted_21_31[g_idx] = int(self.upg_f_wasted_21_31[i])
            store.upg_f_vb_02_12[g_idx] = int(self.upg_f_vb_02_12[i])
            store.upg_f_vb_22_32[g_idx] = int(self.upg_f_vb_22_32[i])
            store.upg_f_bank_x3[g_idx] = int(self.upg_f_bank_x3[i])
            store.upg_f_bia_x4[g_idx] = int(self.upg_f_bia_x4[i])
            store.collect_bank_cnt[g_idx] = int(self.collect_bank_cnt[i])
            store.collect_bank_fill_sum[g_idx] = float(self.collect_bank_fill_sum[i])
            store.upg_f_brf_41[g_idx] = int(self.upg_f_brf_41[i])
            store.upg_f_brf_42[g_idx] = int(self.upg_f_brf_42[i])
            store.peak_bank_x3[g_idx] = int(self.peak_bank_x3[i])
            store.peak_bia_x4[g_idx] = int(self.peak_bia_x4[i])
            store.peak_dead_ll[g_idx] = int(self.peak_dead_ll[i])
        if self.any_pending_sell:
            self.any_pending_sell = any(bool(p) for p in self.pending_sell_times)


def summarize_telemetry(
    store: GameTelemetryStore,
    *,
    bias_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    n = int(store.outcomes.size)
    if n == 0:
        out: Dict[str, Any] = {"games": 0}
        if bias_info is not None:
            out["actor_place_farm_bias"] = bias_info
        return out

    r_f = store.rounds.astype(np.float64)
    m_f = store.max_farms.astype(np.float64)
    fp_f = store.farm_places.astype(np.float64)
    m20_f = store.max_20.astype(np.float64)
    m30_f = store.max_30.astype(np.float64)
    m42_f = store.max_42_brf.astype(np.float64)
    net42_f = np.maximum(0, store.max_42_brf - store.init_42_brf).astype(np.float64)
    ufp1_f = store.upg_farm_p1.astype(np.float64)
    smfc_f = store.smfc_uses.astype(np.float64)
    gz_f = store.gz_uses.astype(np.float64)

    farm_any = (store.max_farms >= 1) | (store.farm_places >= 1)
    per_game_conv = m20_f / np.maximum(fp_f, 1.0)
    pooled_conv = float(m20_f.sum()) / max(float(fp_f.sum()), 1.0)

    r8_mask = store.rounds >= 8
    r8_with_20 = r8_mask & (store.first_20_round > 0)
    mean_first_20 = (
        round(float(store.first_20_round[r8_with_20].mean()), 2)
        if r8_with_20.any()
        else None
    )

    r12_mask = store.rounds >= 12
    r12_with_2nd20 = r12_mask & (store.second_20_round > 0)
    mean_second_20 = (
        round(float(store.second_20_round[r12_with_2nd20].mean()), 2)
        if r12_with_2nd20.any()
        else None
    )

    r18_mask = store.rounds >= 18
    peak_30_r18 = round(float(m30_f[r18_mask].mean()), 3) if r18_mask.any() else None

    r22_mask = store.rounds >= 22
    peak_42_r22 = round(float(m42_f[r22_mask].mean()), 3) if r22_mask.any() else None

    tot_sell_ev = int(store.farm_sell_events.sum())
    tot_sell_def = int(store.farm_sell_to_defend.sum())
    sell_def_pct = round(100.0 * tot_sell_def / tot_sell_ev, 2) if tot_sell_ev > 0 else None

    p_pf_r14 = (store.pf_prob_sum / store.pf_legal_cnt) if store.pf_legal_cnt > 0 else None
    emp_pf_r14 = (store.pf_chosen_cnt / store.pf_legal_cnt) if store.pf_legal_cnt > 0 else None

    tot_x1_subbrf = int(store.upg_f_wasted_01_11.sum() + store.upg_f_wasted_21_31.sum())
    tot_vb_x2 = int(store.upg_f_vb_02_12.sum() + store.upg_f_vb_22_32.sum())
    stranded_x1_frac = (
        round(max(0.0, 1.0 - float(tot_vb_x2) / float(tot_x1_subbrf)), 4)
        if tot_x1_subbrf > 0
        else 0.0
    )
    tot_cb_cnt = int(store.collect_bank_cnt.sum())
    tot_cb_fill = float(store.collect_bank_fill_sum.sum())
    cb_mean_fill = round(tot_cb_fill / float(tot_cb_cnt), 4) if tot_cb_cnt > 0 else None

    out = {
        "games": n,
        "early_farm_pct": round(100.0 * float(store.early_farm.mean()), 2),
        "farm_pct": round(100.0 * float(farm_any.mean()), 2),
        "max_farms": round(float(m_f.mean()), 3),
        "farm_places": round(float(fp_f.mean()), 3),
        "max_20_plus": round(float(m20_f.mean()), 3),
        "conv_ratio": round(float(per_game_conv.mean()), 3),
        "conv_ratio_pooled": round(pooled_conv, 3),
        "upg_farm_p1": round(float(ufp1_f.mean()), 3),
        "upg_f_00_10": round(float(store.upg_f_00_10.mean()), 3),
        "upg_f_10_20": round(float(store.upg_f_10_20.mean()), 3),
        "upg_f_20_30": round(float(store.upg_f_20_30.mean()), 3),
        "upg_f_30_40": round(float(store.upg_f_30_40.mean()), 3),
        "upg_f_wasted_01_11": round(float(store.upg_f_wasted_01_11.mean()), 3),
        "upg_f_wasted_21_31": round(float(store.upg_f_wasted_21_31.mean()), 3),
        "stranded_x1_frac": stranded_x1_frac,
        "upg_f_vb_x2": round(float(tot_vb_x2) / float(n), 3),
        "upg_f_vb_02_12": round(float(store.upg_f_vb_02_12.mean()), 3),
        "upg_f_vb_22_32": round(float(store.upg_f_vb_22_32.mean()), 3),
        "upg_f_bank_x3": round(float(store.upg_f_bank_x3.mean()), 3),
        "upg_f_bia_x4": round(float(store.upg_f_bia_x4.mean()), 3),
        "peak_bank_x3": round(float(store.peak_bank_x3.mean()), 3),
        "peak_bia_x4": round(float(store.peak_bia_x4.mean()), 3),
        "peak_dead_ll": round(float(store.peak_dead_ll.mean()), 3),
        "collect_bank_cnt": round(float(store.collect_bank_cnt.mean()), 3),
        "collect_bank_mean_fill": cb_mean_fill,
        "upg_f_brf_41": round(float(store.upg_f_brf_41.mean()), 3),
        "upg_f_brf_42": round(float(store.upg_f_brf_42.mean()), 3),
        "mean_first_20_round_r8": mean_first_20,
        "r8_games": int(r8_mask.sum()),
        "r8_with_first_20_games": int(r8_with_20.sum()),
        "mean_second_20_round_r12": mean_second_20,
        "r12_games": int(r12_mask.sum()),
        "r12_with_second_20_games": int(r12_with_2nd20.sum()),
        "peak_30_plus_r18": peak_30_r18,
        "r18_games": int(r18_mask.sum()),
        "peak_42_brf_r22": peak_42_r22,
        "r22_games": int(r22_mask.sum()),
        "net_new_42_brf": round(float(net42_f.mean()), 3),
        "farm_sell_to_defend_pct": sell_def_pct,
        "farm_sell_to_defend_converted": tot_sell_def,
        "farm_sell_to_defend_events": tot_sell_ev,
        "p_place_farm_r1_4": round(p_pf_r14, 5) if p_pf_r14 is not None else None,
        "p_place_farm_r1_4_pct": round(100.0 * p_pf_r14, 2) if p_pf_r14 is not None else None,
        "emp_place_farm_r1_4_pct": round(100.0 * emp_pf_r14, 2) if emp_pf_r14 is not None else None,
        "pf_legal_steps_r1_4": int(store.pf_legal_cnt),
        "smfc_per_g": round(float(smfc_f.mean()), 3),
        "gz_per_g": round(float(gz_f.mean()), 3),
        "avg_round": round(float(r_f.mean()), 2),
        "r18_pct": round(100.0 * float((r_f >= 18.0).mean()), 2),
        "r20_pct": round(100.0 * float((r_f >= 20.0).mean()), 2),
        "r22_pct": round(100.0 * float((r_f >= 22.0).mean()), 2),
        "r25_pct": round(100.0 * float((r_f >= 25.0).mean()), 2),
    }
    if bias_info is not None:
        out["actor_place_farm_bias"] = bias_info
    return out


def summarize_farmed_vs_zero_farm(store: GameTelemetryStore) -> Dict[str, Any]:
    """
    Splits match win rate cleanly into:
      - `farmed` (`Max 2-0+ >= 1`)
      - `zero_farm` (`Max 2-0+ == 0`)
    """
    n_tot = int(store.outcomes.size)
    farmed_mask = store.max_20 >= 1
    zero_mask = ~farmed_mask

    def _sub(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {
                "games": 0,
                "share_pct": 0.0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "wdl": "0-0-0",
                "wr_pct": None,
                "wilson_ci95_pct": None,
                "avg_round": None,
            }
        sub_o = store.outcomes[mask]
        w = int((sub_o > 0).sum())
        d = int((sub_o == 0).sum())
        l = int((sub_o < 0).sum())
        wr, lo, hi = wilson_ci(w + 0.5 * d, cnt)
        return {
            "games": cnt,
            "share_pct": round(100.0 * cnt / max(n_tot, 1), 2),
            "wins": w,
            "draws": d,
            "losses": l,
            "wdl": f"{w}-{d}-{l}",
            "wr_pct": round(100.0 * wr, 2),
            "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "avg_round": round(float(store.rounds[mask].mean()), 2),
        }

    return {
        "farmed": _sub(farmed_mask),
        "zero_farm": _sub(zero_mask),
    }


# =============================================================================
# Core Offside Evaluation Engines (Bot, Self-Play, Paired V4, Paired V5)
# =============================================================================

@torch.no_grad()
def eval_vs_bot(
    subject: LoadedV5Policy,
    *,
    bot_mode: int,
    offside_map_path: str,
    data_dir: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> Tuple[Dict[str, Any], GameTelemetryStore]:
    """Evaluates subject as P0 vs native Rust scripted bot (`bot_mode`) on Offside."""
    n_games = max(1, int(n_games))
    eff_batch = max(1, min(int(batch_size), n_games))
    place_mode = str(subject.model.spatial_arch)
    use_cuda = device.type == "cuda"

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, int(bot_mode), 0.0, False, [offside_map_path], 0, True, False, env_seed
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(fsb_sub, False)
    elif fsb_sub and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    runner = V5PolicyRunner(
        subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=use_cuda_graph
    )
    cg_runner = runner.get_or_create_cuda_graph(
        batch_size=eff_batch,
        sim2real_mask=sim2real_mask,
        greedy=bool(greedy),
        track_r14_pf_prob=True,
    )

    obs_pin, obs_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm_pin, tm_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm_pin, pm_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb_pin, cand_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb_np = None
    else:
        pb_pin, cb_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand_np = None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_pin, aw_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw_np.fill(1)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    mids_np.fill(0)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)
    probe_pin, probe_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    probe_np.fill(False)

    store = GameTelemetryStore.allocate(n_games)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    cursor = 0

    while cursor < n_games:
        take = min(eff_batch, n_games - cursor)
        env.reset_v5_into_bf16(
            obs_np,
            tm_np,
            pm_np,
            place_mode=place_mode,
            cand_bits_p0=cand_np,
            coarse_bits_p0=cb_np,
            map_ids=mids_np,
        )
        aw_np.fill(1)
        rnd_np.fill(1)
        rst_np.fill(False)
        probe_np.fill(False)
        if cg_runner is not None:
            cg_runner.reset_state()
            h = z_gpu = None
        else:
            h, z_gpu = runner.init_hidden(eff_batch)
        tracker = BatchFarmTracker(eff_batch, take)

        for step_i in range(max_steps):
            if tracker.finished.all():
                break
            aw_bool = aw_np > 0
            snap = tracker.observe_pre_action(obs_np, rnd_np, step_i)
            r_vec = snap["r_vec"]
            probe_mask = (~tracker.finished) & aw_bool & (r_vec >= 1) & (r_vec <= 4)

            if cg_runner is not None:
                if probe_mask.any():
                    r14_legal = (
                        np.zeros((eff_batch,), dtype=np.bool_)
                        if runner.forbid_farm
                        else (probe_mask & tm_np[:, ACT_PLACE_FARM])
                    )
                    probe_np[:] = r14_legal
                    has_r14 = bool(r14_legal.any())
                else:
                    probe_np.fill(False)
                    r14_legal = None
                    has_r14 = False

                at_np, a1_np, a2_np = cg_runner.step(
                    obs_pin, tm_pin, pm_pin, pb_pin, mids_pin, aw_pin, rst_pin, probe_pin
                )
                if has_r14 and r14_legal is not None:
                    store.pf_legal_cnt += int(r14_legal.sum())
                    store.pf_chosen_cnt += int(np.sum(r14_legal & (at_np == ACT_PLACE_FARM)))
            else:
                obs_priv_g = obs_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
                tm_g = tm_pin.to(device, non_blocking=use_cuda)
                pm_g = pm_pin.to(device, non_blocking=use_cuda)
                pb_g = pb_pin.to(device, non_blocking=use_cuda)
                mi_g = mids_pin.to(device, non_blocking=use_cuda)
                aw_g = aw_pin.to(device, non_blocking=use_cuda) > 0

                at_np, a1_np, a2_np, h, (pf_ps, pf_lc, pf_cc) = runner.act(
                    env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, greedy,
                    probe_r14_active_mask=probe_mask, tm_cpu_np=tm_np,
                )
                store.pf_prob_sum += pf_ps
                store.pf_legal_cnt += pf_lc
                store.pf_chosen_cnt += pf_cc

            tracker.record_actions(snap, aw_bool, at_np, a1_np)

            env.step_v5_into_bf16(
                at_np,
                a1_np,
                a2_np,
                None,
                None,
                None,
                obs_np,
                tm_np,
                pm_np,
                rew_np,
                done_np,
                rnd_np,
                win_np,
                aw_np,
                dt_np,
                place_mode=place_mode,
                cand_bits_p0=cand_np,
                coarse_bits_p0=cb_np,
                map_ids=mids_np,
            )

            done_mask = done_np > 0.5
            if cg_runner is not None:
                rst_np[:] = done_mask
            if done_mask.any():
                tracker.commit_done(done_mask, win_np, rnd_np, store, cursor, subject_is_p0=True)
                if cg_runner is None:
                    h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        if cg_runner is not None:
            store.pf_prob_sum += cg_runner.read_pf_prob_sum()
        cursor += take

    del cg_runner, runner

    wdl = summarize_wdl_scores(store.outcomes, n_boot=n_boot, boot_seed=int(seed) + int(bot_mode) * 31)
    telem = summarize_telemetry(store)
    split = summarize_farmed_vs_zero_farm(store)
    res: Dict[str, Any] = {
        "seat": "P0",
        "bot_mode": int(bot_mode),
        **wdl,
        "telemetry": telem,
        "farmed_vs_zero_farm": split,
    }
    return res, store


@torch.no_grad()
def eval_self_play(
    subject: LoadedV5Policy,
    *,
    offside_map_path: str,
    data_dir: str,
    n_games: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    use_cuda_graph: bool = True,
) -> Tuple[Dict[str, Any], GameTelemetryStore]:
    """
    Runs Offside Self-Play (subject as both P0 & P1, independent GRU hidden states reset per game).
    Tracks full M1 farming telemetry on P0 across `n_games` independent games and reports P0 vs P1
    seat skew as an exact symmetry sanity canary.
    """
    n_games = max(1, int(n_games))
    eff_batch = max(1, min(int(batch_size), n_games))
    place_mode = str(subject.model.spatial_arch)
    use_cuda = device.type == "cuda"
    use_cg = bool(use_cuda_graph) and use_cuda and (place_mode == "oracle_ptr")

    env_seed = (int(seed) * 1000003 + 701) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [offside_map_path], 0, True, False, env_seed
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(fsb_sub, fsb_sub)
    elif fsb_sub and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    runner = V5PolicyRunner(
        subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=use_cuda_graph
    )

    obs0_pin, obs0_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    obs1_cols = V5_P1_COMPACT_DIM if use_cg else V5_OBS_DIM
    obs1_pin, obs1_np = _pin_np((eff_batch, obs1_cols), torch.bfloat16, use_cuda, np.uint16)
    tm1_pin, tm1_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm1_pin, pm1_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb0_pin, cand0_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        pb1_pin, cand1_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb0_np = cb1_np = None
    else:
        pb0_pin, cb0_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        pb1_pin, cb1_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand0_np = cand1_np = None

    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_pin, aw0_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw0_np.fill(1)
    dt0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_pin, aw1_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw1_np.fill(1)
    dt1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    mids_np.fill(0)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    rst_np.fill(False)
    probe_pin, probe_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    probe_np.fill(False)

    cg_dual: Optional[_V5OracleDualGraphRunner] = None
    if use_cg:
        _, z_sub = runner.init_hidden(eff_batch)
        cg_dual = _V5OracleDualGraphRunner(
            runner.model,
            runner.model,
            batch_size=eff_batch,
            device=device,
            amp_dtype=amp_dtype,
            sim2real_mask=sim2real_mask,
            oracle_keys_p0=runner.oracle_keys,
            oracle_keys_p1=runner.oracle_keys,
            oracle_cand_xy=runner.cand_xy_g,
            map_summaries=runner.map_summaries_g,
            bit_masks_64=bm64,
            bit_masks_24=bm24,
            z0_gpu=z_sub,
            z1_gpu=z_sub,
            greedy=bool(greedy),
            forbid_farm_p0=runner.forbid_farm,
            forbid_farm_p1=runner.forbid_farm,
            disable_reserve_p0=runner.disable_reserve,
            disable_reserve_p1=runner.disable_reserve,
            wait1_only_p0=runner.wait1_only,
            wait1_only_p1=runner.wait1_only,
            use_compact_p1=True,
            track_r14_pf_prob_seat=0,
        )

    store = GameTelemetryStore.allocate(n_games)
    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    cursor = 0

    while cursor < n_games:
        take = min(eff_batch, n_games - cursor)
        env.reset_v5_into_bf16(
            obs0_np,
            tm0_np,
            pm0_np,
            place_mode=place_mode,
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
        rnd_np.fill(1)
        rst_np.fill(False)
        probe_np.fill(False)
        if cg_dual is not None:
            cg_dual.reset_state()
            h0 = z0 = h1 = z1 = None
        else:
            h0, z0 = runner.init_hidden(eff_batch)
            h1, z1 = runner.init_hidden(eff_batch)
        tracker = BatchFarmTracker(eff_batch, take)

        for step_i in range(max_steps):
            if tracker.finished.all():
                break
            aw0_bool = aw0_np > 0
            aw1_bool = aw1_np > 0
            snap = tracker.observe_pre_action(obs0_np, rnd_np, step_i)
            r_vec = snap["r_vec"]
            probe_mask = (~tracker.finished) & aw0_bool & (r_vec >= 1) & (r_vec <= 4)

            if cg_dual is not None:
                if probe_mask.any():
                    r14_legal = (
                        np.zeros((eff_batch,), dtype=np.bool_)
                        if runner.forbid_farm
                        else (probe_mask & tm0_np[:, ACT_PLACE_FARM])
                    )
                    probe_np[:] = r14_legal
                    has_r14 = bool(r14_legal.any())
                else:
                    probe_np.fill(False)
                    r14_legal = None
                    has_r14 = False

                at0, a10, a20, at1, a11, a21 = cg_dual.step(
                    obs0_pin, tm0_pin, pm0_pin, pb0_pin, aw0_pin,
                    obs1_pin, tm1_pin, pm1_pin, pb1_pin, aw1_pin,
                    mids_pin, rst_pin, probe_pin,
                )
                if has_r14 and r14_legal is not None:
                    store.pf_legal_cnt += int(r14_legal.sum())
                    store.pf_chosen_cnt += int(np.sum(r14_legal & (at0 == ACT_PLACE_FARM)))
            else:
                o0_priv = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                o1_priv = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                o0_act = apply_v5_sim2real(o0_priv, sim2real_mask)
                o1_act = apply_v5_sim2real(o1_priv, sim2real_mask)
                tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                tm1_g = tm1_pin.to(device, non_blocking=use_cuda)
                pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                pm1_g = pm1_pin.to(device, non_blocking=use_cuda)
                pb0_g = pb0_pin.to(device, non_blocking=use_cuda)
                pb1_g = pb1_pin.to(device, non_blocking=use_cuda)
                mi_g = mids_pin.to(device, non_blocking=use_cuda)
                aw0_g = aw0_pin.to(device, non_blocking=use_cuda) > 0
                aw1_g = aw1_pin.to(device, non_blocking=use_cuda) > 0

                at0, a10, a20, h0, (pf_ps, pf_lc, pf_cc) = runner.act(
                    env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, h0, z0, greedy,
                    probe_r14_active_mask=probe_mask, tm_cpu_np=tm0_np,
                )
                at1, a11, a21, h1, _ = runner.act(
                    env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, h1, z1, greedy,
                    probe_r14_active_mask=None, tm_cpu_np=tm1_np,
                )
                store.pf_prob_sum += pf_ps
                store.pf_legal_cnt += pf_lc
                store.pf_chosen_cnt += pf_cc

            tracker.record_actions(snap, aw0_bool, at0, a10)

            env.step_v5_into_bf16(
                at0,
                a10,
                a20,
                at1,
                a11,
                a21,
                obs0_np,
                tm0_np,
                pm0_np,
                rew_np,
                done_np,
                rnd_np,
                win_np,
                aw0_np,
                dt0_np,
                place_mode=place_mode,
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
            if cg_dual is not None:
                rst_np[:] = done_mask
            if done_mask.any():
                tracker.commit_done(done_mask, win_np, rnd_np, store, cursor, subject_is_p0=True)
                if cg_dual is None:
                    d_g = torch.from_numpy(done_mask).to(device)
                    h0[:, d_g, :] = 0.0
                    h1[:, d_g, :] = 0.0

        if cg_dual is not None:
            store.pf_prob_sum += cg_dual.read_pf_prob_sum()
        cursor += take

    del cg_dual, runner

    wdl = summarize_wdl_scores(store.outcomes, n_boot=n_boot, boot_seed=int(seed) + 709)
    p0_wr = float(wdl["wr_pct"])
    p1_wr = round(100.0 - p0_wr, 2)
    telem = summarize_telemetry(store)
    res: Dict[str, Any] = {
        "seat": "self_play_p0_tracked",
        **wdl,
        "p0_wr_pct": p0_wr,
        "p1_wr_pct": p1_wr,
        "seat_skew_pp": round(p0_wr - p1_wr, 2),
        "telemetry": telem,
    }
    return res, store


def _summarize_paired_match(
    store_p0: GameTelemetryStore,
    store_p1: GameTelemetryStore,
    opp_farm_p0: Optional[np.ndarray],
    opp_farm_p1: Optional[np.ndarray],
    *,
    n_boot: int,
    boot_seed: int,
) -> Tuple[Dict[str, Any], GameTelemetryStore]:
    s0 = np.where(store_p0.outcomes > 0, 1.0, np.where(store_p0.outcomes < 0, 0.0, 0.5))
    s1 = np.where(store_p1.outcomes > 0, 1.0, np.where(store_p1.outcomes < 0, 0.0, 0.5))
    comb = GameTelemetryStore.concat([store_p0, store_p1])

    wins = int((comb.outcomes > 0).sum())
    draws = int((comb.outcomes == 0).sum())
    losses = int((comb.outcomes < 0).sum())
    comp = wins + draws + losses

    wr, w_lo, w_hi = wilson_ci(wins + 0.5 * draws, comp)
    p_lo, p_hi, n_pairs = paired_bootstrap_ci(s0, s1, n_boot=n_boot, seed=boot_seed)

    e0 = float(s0.sum())
    e1 = float(s1.sum())
    n0 = int(s0.size)
    n1 = int(s1.size)
    wr0 = e0 / max(n0, 1)
    wr1 = e1 / max(n1, 1)
    skew_pp = 100.0 * (wr0 - wr1)
    skew_z = two_proportion_z(e0, n0, e1, n1)

    res: Dict[str, Any] = {
        "seat": "mirrored_paired",
        "games": int(comp),
        "n_pairs": int(n_pairs),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(100.0 * wr, 2),
        "paired_ci95_pct": [round(100.0 * p_lo, 2), round(100.0 * p_hi, 2)],
        "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "as_p0_wr_pct": round(100.0 * wr0, 2),
        "as_p1_wr_pct": round(100.0 * wr1, 2),
        "seat_skew_pp": round(float(skew_pp), 2),
        "seat_skew_z": round(float(skew_z), 3),
        "telemetry": summarize_telemetry(comb),
        "farmed_vs_zero_farm": summarize_farmed_vs_zero_farm(comb),
    }
    if opp_farm_p0 is not None and opp_farm_p1 is not None:
        all_opp_f = np.concatenate((opp_farm_p0, opp_farm_p1))
        res["opp_farm_pct"] = round(100.0 * float(all_opp_f.mean()) if comp > 0 else 0.0, 2)
    return res, comb


@torch.no_grad()
def eval_vs_v4_paired(
    subject: LoadedV5Policy,
    v4_model: Any,
    *,
    offside_map_path: str,
    data_dir: str,
    n_pairs: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    v5_s2r_mask: Optional[torch.Tensor],
    v4_s2r_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    fork_snaps: Optional[List[Any]] = None,
    use_cuda_graph: bool = True,
) -> Tuple[Dict[str, Any], GameTelemetryStore]:
    """
    True `seed_ab == seed_ba` paired-seed (or paired-snapshot) mirror-balanced V5-vs-V4 evaluator
    via `step_mixed_v4_v5_into_bf16`.
    """
    eff_pairs = len(fork_snaps) if fork_snaps is not None else max(1, int(n_pairs))
    eff_batch = max(1, min(int(batch_size), eff_pairs))
    place_mode = str(subject.model.spatial_arch)
    use_cuda = device.type == "cuda"
    use_cg = bool(use_cuda_graph) and use_cuda and (place_mode == "oracle_ptr")

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    store_p0 = GameTelemetryStore.allocate(eff_pairs)
    store_p1 = GameTelemetryStore.allocate(eff_pairs)
    opp_farm_p0 = np.zeros((eff_pairs,), dtype=np.bool_)
    opp_farm_p1 = np.zeros((eff_pairs,), dtype=np.bool_)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    pair_env_seed = (int(seed) * 1000003 + 17) & 0xFFFFFFFFFFFFFFFF

    # Allocate pinned host buffers once and reuse across BOTH seat halves
    obs0_pin, obs0_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    obs1_pin, obs1_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm1_pin, tm1_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm1_pin, pm1_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb0_pin, cand0_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        pb1_pin, cand1_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb0_np = cb1_np = None
    else:
        pb0_pin, cb0_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        pb1_pin, cb1_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand0_np = cand1_np = None

    v4_tm_pin, v4_tm_np = _pin_np((eff_batch, SPATIAL_NUM_TYPES), torch.bool, use_cuda)
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_pin, aw0_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    aw1_pin, aw1_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    mids_np.fill(0)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    probe_pin, probe_np = _pin_np((eff_batch,), torch.bool, use_cuda)

    runner: Optional[V5PolicyRunner] = None
    v4_k_table: Optional[torch.Tensor] = None
    cg_v5v4: Optional[_V5OraclePlusV4GraphRunner] = None

    for subj_is_p0 in (True, False):
        v5_pi = 0 if subj_is_p0 else 1
        v4_pi = 1 if subj_is_p0 else 0
        st_half = store_p0 if subj_is_p0 else store_p1
        of_half = opp_farm_p0 if subj_is_p0 else opp_farm_p1

        # Exact same seed for BOTH seat halves (`seed_ab == seed_ba`)!
        env = btdb_env.VecOffsideEnv(
            data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [offside_map_path], 0, True, False, pair_env_seed
        )
        if subject.meta.get("disable_reserve", False):
            env.set_disable_reserve(True)
        w1_sub = bool(subject.meta.get("wait1_only", False))
        if hasattr(env, "set_wait1_only_split"):
            env.set_wait1_only_split(w1_sub if subj_is_p0 else False, False if subj_is_p0 else w1_sub)
        elif w1_sub:
            env.set_wait1_only(True)
        fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
        if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
            env.set_forbid_subbrf_farm_p2_split(fsb_sub if subj_is_p0 else False, False if subj_is_p0 else fsb_sub)
        elif fsb_sub and hasattr(env, "set_forbid_subbrf_farm_p2"):
            env.set_forbid_subbrf_farm_p2(True)

        if runner is None:
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_table = v4_model.encode_coarse_table(sp_tab)
            runner = V5PolicyRunner(
                subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=use_cuda_graph
            )
            if use_cg:
                cg_v5v4 = _V5OraclePlusV4GraphRunner(
                    runner,
                    v4_model,
                    v4_k_table,
                    batch_size=eff_batch,
                    v5_s2r_mask=v5_s2r_mask,
                    v4_s2r_mask=v4_s2r_mask,
                    greedy=bool(greedy),
                    track_r14_pf_prob=(fork_snaps is None),
                )

        cursor = 0
        while cursor < eff_pairs:
            take = min(eff_batch, eff_pairs - cursor)
            env.reset_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            if fork_snaps is not None:
                for i in range(take):
                    env.restore_env(i, fork_snaps[cursor + i])
                env.extract_obs_v5_into_bf16(
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    place_mode=place_mode,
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
            rnd_np.fill(1)
            rst_np.fill(False)
            probe_np.fill(False)
            if cg_v5v4 is not None:
                cg_v5v4.reset_state()
                h_v5 = z_v5 = h_v4 = None
            else:
                h_v5, z_v5 = runner.init_hidden(eff_batch)
                h_v4 = v4_model.init_hidden(eff_batch, device, dtype=amp_dtype)
            tracker = BatchFarmTracker(eff_batch, take)
            opp_farm_b = np.zeros((eff_batch,), dtype=np.bool_)

            obs_v5_np = obs0_np if subj_is_p0 else obs1_np
            obs_v4_np = obs1_np if subj_is_p0 else obs0_np
            tm_v5_np = tm0_np if subj_is_p0 else tm1_np
            aw_v5_np = aw0_np if subj_is_p0 else aw1_np
            obs_v5_pin = obs0_pin if subj_is_p0 else obs1_pin
            obs_v4_pin = obs1_pin if subj_is_p0 else obs0_pin
            tm_v5_pin = tm0_pin if subj_is_p0 else tm1_pin
            pm_v5_pin = pm0_pin if subj_is_p0 else pm1_pin
            pb_v5_pin = pb0_pin if subj_is_p0 else pb1_pin
            aw_v5_pin = aw0_pin if subj_is_p0 else aw1_pin

            for step_i in range(max_steps):
                if tracker.finished.all():
                    break
                active = ~tracker.finished
                tw4_u16 = obs_v4_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                opp_farm_b |= active & (
                    (_decode_bf16_u16_to_f32(tw4_u16[..., 0]) > 0.5)
                    & (_decode_bf16_u16_to_f32(tw4_u16[..., 2]) > 0.5)
                ).any(axis=1)

                aw_v5_bool = aw_v5_np > 0
                snap = tracker.observe_pre_action(obs_v5_np, rnd_np, step_i)
                r_vec = snap["r_vec"]
                probe_mask = (
                    (active & aw_v5_bool & (r_vec >= 1) & (r_vec <= 4))
                    if fork_snaps is None
                    else None
                )

                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)

                if cg_v5v4 is not None:
                    if probe_mask is not None and probe_mask.any():
                        r14_legal = (
                            np.zeros((eff_batch,), dtype=np.bool_)
                            if runner.forbid_farm
                            else (probe_mask & tm_v5_np[:, ACT_PLACE_FARM])
                        )
                        probe_np[:] = r14_legal
                        has_r14 = bool(r14_legal.any())
                    else:
                        probe_np.fill(False)
                        r14_legal = None
                        has_r14 = False

                    at5, a15, a25, at4, ac4, af4 = cg_v5v4.step(
                        env,
                        v4_pi,
                        obs_v5_pin,
                        tm_v5_pin,
                        pm_v5_pin,
                        pb_v5_pin,
                        aw_v5_pin,
                        obs_v4_pin,
                        v4_tm_pin,
                        mids_pin,
                        rst_pin,
                        probe_pin if fork_snaps is None else None,
                    )
                    if has_r14 and r14_legal is not None:
                        st_half.pf_legal_cnt += int(r14_legal.sum())
                        st_half.pf_chosen_cnt += int(np.sum(r14_legal & (at5 == ACT_PLACE_FARM)))
                else:
                    o_v5_priv = obs_v5_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    o_v4_priv = obs_v4_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    mi_g = mids_pin.to(device, non_blocking=use_cuda)
                    o_v5_act = apply_v5_sim2real(o_v5_priv, v5_s2r_mask)
                    tm_v5_g = tm_v5_pin.to(device, non_blocking=use_cuda)
                    pm_v5_g = pm_v5_pin.to(device, non_blocking=use_cuda)
                    pb_v5_g = pb_v5_pin.to(device, non_blocking=use_cuda)
                    aw_v5_g = aw_v5_pin.to(device, non_blocking=use_cuda) > 0

                    at5, a15, a25, h_v5, (pf_ps, pf_lc, pf_cc) = runner.act(
                        env,
                        v5_pi,
                        o_v5_priv,
                        o_v5_act,
                        tm_v5_g,
                        pm_v5_g,
                        pb_v5_g,
                        mi_g,
                        mids_np,
                        aw_v5_bool,
                        aw_v5_g,
                        h_v5,
                        z_v5,
                        greedy,
                        probe_r14_active_mask=probe_mask,
                        tm_cpu_np=tm_v5_np,
                    )
                    st_half.pf_prob_sum += pf_ps
                    st_half.pf_legal_cnt += pf_lc
                    st_half.pf_chosen_cnt += pf_cc

                    o_v4_v4 = v5_obs_to_v4_obs(o_v4_priv)
                    o_v4_act = apply_v4_sim2real(o_v4_v4, v4_s2r_mask) if v4_s2r_mask is not None else o_v4_v4
                    v4_tm_g = v4_tm_pin.to(device, non_blocking=use_cuda)
                    at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                        v4_model,
                        env,
                        v4_pi,
                        None,
                        o_v4_act,
                        v4_tm_g,
                        None,
                        mi_g,
                        v4_k_table,
                        h_v4,
                        bm64,
                        greedy=greedy,
                        amp_dtype=amp_dtype,
                    )

                tracker.record_actions(snap, aw_v5_bool, at5, a15)

                if subj_is_p0:
                    at0, a10, a20 = at5, a15, a25
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = at5, a15, a25

                env.step_mixed_v4_v5_into_bf16(
                    subj_is_p0,
                    (not subj_is_p0),
                    at0,
                    a10,
                    a20,
                    at1,
                    a11,
                    a21,
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    obs1_np,
                    tm1_np,
                    pm1_np,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    aw0_np,
                    aw1_np,
                    place_mode=place_mode,
                    cand_bits_p0=cand0_np,
                    cand_bits_p1=cand1_np,
                    coarse_bits_p0=cb0_np,
                    coarse_bits_p1=cb1_np,
                    map_ids=mids_np,
                )

                done_mask = done_np > 0.5
                if cg_v5v4 is not None:
                    rst_np[:] = done_mask
                if done_mask.any():
                    just_done = done_mask & (~tracker.finished)
                    for i in np.flatnonzero(just_done):
                        of_half[cursor + int(i)] = bool(opp_farm_b[i])
                    tracker.commit_done(done_mask, win_np, rnd_np, st_half, cursor, subject_is_p0=subj_is_p0)
                    if cg_v5v4 is None:
                        d_g = torch.from_numpy(done_mask).to(device)
                        h_v5[:, d_g, :] = 0.0
                        h_v4[:, d_g, :] = 0.0

            if cg_v5v4 is not None:
                st_half.pf_prob_sum += cg_v5v4.read_pf_prob_sum()
            cursor += take

    del cg_v5v4, runner

    return _summarize_paired_match(
        store_p0, store_p1, opp_farm_p0, opp_farm_p1, n_boot=n_boot, boot_seed=int(seed) + 777
    )


@torch.no_grad()
def eval_vs_v5_paired(
    subject: LoadedV5Policy,
    opponent: LoadedV5Policy,
    *,
    offside_map_path: str,
    data_dir: str,
    n_pairs: int,
    batch_size: int,
    frame_skip: int,
    max_ticks: int,
    greedy: bool,
    sim2real_mask: Optional[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    n_boot: int,
    fork_snaps: Optional[List[Any]] = None,
    use_cuda_graph: bool = True,
) -> Tuple[Dict[str, Any], GameTelemetryStore]:
    """
    True `seed_ab == seed_ba` paired-seed (or paired-snapshot) mirror-balanced V5-vs-V5 evaluator
    via `step_v5_into_bf16` (handles same-arch and mixed `oracle_ptr` / `resunet_micro`).
    """
    eff_pairs = len(fork_snaps) if fork_snaps is not None else max(1, int(n_pairs))
    eff_batch = max(1, min(int(batch_size), eff_pairs))
    arches = {str(subject.model.spatial_arch), str(opponent.model.spatial_arch)}
    place_mode = "oracle_ptr" if arches == {"oracle_ptr"} else "resunet_micro"
    use_cuda = device.type == "cuda"
    use_cg = bool(use_cuda_graph) and use_cuda and (arches == {"oracle_ptr"})

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    store_p0 = GameTelemetryStore.allocate(eff_pairs)
    store_p1 = GameTelemetryStore.allocate(eff_pairs)
    opp_farm_p0 = np.zeros((eff_pairs,), dtype=np.bool_)
    opp_farm_p1 = np.zeros((eff_pairs,), dtype=np.bool_)

    max_steps = (max_ticks // max(frame_skip, 1)) + 16
    pair_env_seed = (int(seed) * 1000003 + 29) & 0xFFFFFFFFFFFFFFFF

    both_dis_res = bool(subject.meta.get("disable_reserve", False)) and bool(opponent.meta.get("disable_reserve", False))
    w1_sub = bool(subject.meta.get("wait1_only", False))
    w1_opp = bool(opponent.meta.get("wait1_only", False))
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    fsb_opp = bool(opponent.meta.get("forbid_subbrf_farm_p2", False))

    # Pre-allocate pinned host buffers once and reuse across BOTH seat halves
    obs0_pin, obs0_np = _pin_np((eff_batch, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    obs1_cols = V5_P1_COMPACT_DIM if use_cg else V5_OBS_DIM
    obs1_pin, obs1_np = _pin_np((eff_batch, obs1_cols), torch.bfloat16, use_cuda, np.uint16)
    tm1_pin, tm1_np = _pin_np((eff_batch, V5_NUM_TYPES), torch.bool, use_cuda)
    pm1_pin, pm1_np = _pin_np((eff_batch, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    if place_mode == "oracle_ptr":
        pb0_pin, cand0_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        pb1_pin, cand1_np = _pin_np((eff_batch, 3, 2), torch.int64, use_cuda, np.uint64)
        cb0_np = cb1_np = None
    else:
        pb0_pin, cb0_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        pb1_pin, cb1_np = _pin_np((eff_batch, 3, SPATIAL_WORDS), torch.int64, use_cuda, np.uint64)
        cand0_np = cand1_np = None

    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw0_pin, aw0_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    dt0_np = np.ones((eff_batch,), dtype=np.uint8)
    aw1_pin, aw1_np = _pin_np((eff_batch,), torch.uint8, use_cuda)
    dt1_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((eff_batch,), torch.int64, use_cuda)
    mids_np.fill(0)
    rst_pin, rst_np = _pin_np((eff_batch,), torch.bool, use_cuda)
    probe_pin, probe_np = _pin_np((eff_batch,), torch.bool, use_cuda)

    run_sub: Optional[V5PolicyRunner] = None
    run_opp: Optional[V5PolicyRunner] = None
    z_sub_cg: Optional[torch.Tensor] = None
    z_opp_cg: Optional[torch.Tensor] = None

    for subj_is_p0 in (True, False):
        st_half = store_p0 if subj_is_p0 else store_p1
        of_half = opp_farm_p0 if subj_is_p0 else opp_farm_p1

        env = btdb_env.VecOffsideEnv(
            data_dir, eff_batch, frame_skip, max_ticks, 0, 0.0, False, [offside_map_path], 0, True, False, pair_env_seed
        )
        if both_dis_res:
            env.set_disable_reserve(True)
        w1_p0 = w1_sub if subj_is_p0 else w1_opp
        w1_p1 = w1_opp if subj_is_p0 else w1_sub
        if hasattr(env, "set_wait1_only_split"):
            env.set_wait1_only_split(w1_p0, w1_p1)
        elif w1_p0 and w1_p1:
            env.set_wait1_only(True)
        fsb_p0 = fsb_sub if subj_is_p0 else fsb_opp
        fsb_p1 = fsb_opp if subj_is_p0 else fsb_sub
        if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
            env.set_forbid_subbrf_farm_p2_split(fsb_p0, fsb_p1)
        elif fsb_p0 and fsb_p1 and hasattr(env, "set_forbid_subbrf_farm_p2"):
            env.set_forbid_subbrf_farm_p2(True)

        if run_sub is None or run_opp is None:
            run_sub = V5PolicyRunner(
                subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=use_cuda_graph
            )
            run_opp = V5PolicyRunner(
                opponent, env, place_mode, device, amp_dtype, bm64, bm24, bm16, use_cuda_graph=use_cuda_graph
            )
            if use_cg:
                _, z_sub_cg = run_sub.init_hidden(eff_batch)
                _, z_opp_cg = run_opp.init_hidden(eff_batch)

        cg_dual: Optional[_V5OracleDualGraphRunner] = None
        if use_cg:
            r_p0 = run_sub if subj_is_p0 else run_opp
            r_p1 = run_opp if subj_is_p0 else run_sub
            z_p0 = z_sub_cg if subj_is_p0 else z_opp_cg
            z_p1 = z_opp_cg if subj_is_p0 else z_sub_cg
            cg_dual = _V5OracleDualGraphRunner(
                r_p0.model,
                r_p1.model,
                batch_size=eff_batch,
                device=device,
                amp_dtype=amp_dtype,
                sim2real_mask=sim2real_mask,
                oracle_keys_p0=r_p0.oracle_keys,
                oracle_keys_p1=r_p1.oracle_keys,
                oracle_cand_xy=r_p0.cand_xy_g,
                map_summaries=r_p0.map_summaries_g,
                bit_masks_64=bm64,
                bit_masks_24=bm24,
                z0_gpu=z_p0,
                z1_gpu=z_p1,
                greedy=bool(greedy),
                forbid_farm_p0=r_p0.forbid_farm,
                forbid_farm_p1=r_p1.forbid_farm,
                disable_reserve_p0=r_p0.disable_reserve,
                disable_reserve_p1=r_p1.disable_reserve,
                wait1_only_p0=r_p0.wait1_only,
                wait1_only_p1=r_p1.wait1_only,
                use_compact_p1=True,
                track_r14_pf_prob_seat=(0 if subj_is_p0 else 1) if fork_snaps is None else None,
            )

        cursor = 0
        while cursor < eff_pairs:
            take = min(eff_batch, eff_pairs - cursor)
            env.reset_v5_into_bf16(
                obs0_np,
                tm0_np,
                pm0_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np,
                coarse_bits_p0=cb0_np,
                obs_p1=obs1_np,
                type_mask_p1=tm1_np,
                ptr_mask_p1=pm1_np,
                cand_bits_p1=cand1_np,
                coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            if fork_snaps is not None:
                for i in range(take):
                    env.restore_env(i, fork_snaps[cursor + i])
                env.extract_obs_v5_into_bf16(
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    place_mode=place_mode,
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
            rnd_np.fill(1)
            rst_np.fill(False)
            probe_np.fill(False)
            if cg_dual is not None:
                cg_dual.reset_state()
                h_sub = z_sub = h_opp = z_opp = None
            else:
                h_sub, z_sub = run_sub.init_hidden(eff_batch)
                h_opp, z_opp = run_opp.init_hidden(eff_batch)
            tracker = BatchFarmTracker(eff_batch, take)
            opp_farm_b = np.zeros((eff_batch,), dtype=np.bool_)

            tm_sub_np = tm0_np if subj_is_p0 else tm1_np

            for step_i in range(max_steps):
                if tracker.finished.all():
                    break
                active = ~tracker.finished
                aw0_bool = aw0_np > 0
                aw1_bool = aw1_np > 0
                aw_sub_bool = aw0_bool if subj_is_p0 else aw1_bool

                # Zero GPU->CPU sync telemetry: decode directly from CPU obs0_np (compact P1 uses OPP_TOWERS_START:END!)
                if subj_is_p0:
                    tw_opp_u16 = obs0_np[:, OPP_TOWERS_START:OPP_TOWERS_END].reshape(
                        eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
                    )
                    snap = tracker.observe_pre_action(obs0_np, rnd_np, step_i)
                else:
                    tw_opp_u16 = obs0_np[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(
                        eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
                    )
                    if use_cg:
                        snap = tracker.observe_pre_action(
                            obs0_np,
                            rnd_np,
                            step_i,
                            tower_slice_start=OPP_TOWERS_START,
                            tower_slice_end=OPP_TOWERS_END,
                            time_round_np=obs1_np,
                        )
                    else:
                        snap = tracker.observe_pre_action(obs1_np, rnd_np, step_i)

                opp_farm_b |= active & (
                    (_decode_bf16_u16_to_f32(tw_opp_u16[..., 0]) > 0.5)
                    & (_decode_bf16_u16_to_f32(tw_opp_u16[..., 2]) > 0.5)
                ).any(axis=1)

                r_vec = snap["r_vec"]
                probe_mask = (
                    (active & aw_sub_bool & (r_vec >= 1) & (r_vec <= 4))
                    if fork_snaps is None
                    else None
                )

                if cg_dual is not None:
                    if probe_mask is not None and probe_mask.any():
                        r14_legal = (
                            np.zeros((eff_batch,), dtype=np.bool_)
                            if run_sub.forbid_farm
                            else (probe_mask & tm_sub_np[:, ACT_PLACE_FARM])
                        )
                        probe_np[:] = r14_legal
                        has_r14 = bool(r14_legal.any())
                    else:
                        probe_np.fill(False)
                        r14_legal = None
                        has_r14 = False

                    at0, a10, a20, at1, a11, a21 = cg_dual.step(
                        obs0_pin, tm0_pin, pm0_pin, pb0_pin, aw0_pin,
                        obs1_pin, tm1_pin, pm1_pin, pb1_pin, aw1_pin,
                        mids_pin, rst_pin, probe_pin if fork_snaps is None else None,
                    )
                    at_sub, a1_sub = (at0, a10) if subj_is_p0 else (at1, a11)
                    if has_r14 and r14_legal is not None:
                        st_half.pf_legal_cnt += int(r14_legal.sum())
                        st_half.pf_chosen_cnt += int(np.sum(r14_legal & (at_sub == ACT_PLACE_FARM)))
                else:
                    o0_priv = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    o1_priv = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    o0_act = apply_v5_sim2real(o0_priv, sim2real_mask)
                    o1_act = apply_v5_sim2real(o1_priv, sim2real_mask)
                    tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                    tm1_g = tm1_pin.to(device, non_blocking=use_cuda)
                    pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                    pm1_g = pm1_pin.to(device, non_blocking=use_cuda)
                    pb0_g = pb0_pin.to(device, non_blocking=use_cuda)
                    pb1_g = pb1_pin.to(device, non_blocking=use_cuda)
                    mi_g = mids_pin.to(device, non_blocking=use_cuda)
                    aw0_g = aw0_pin.to(device, non_blocking=use_cuda) > 0
                    aw1_g = aw1_pin.to(device, non_blocking=use_cuda) > 0

                    if subj_is_p0:
                        at0, a10, a20, h_sub, (pf_ps, pf_lc, pf_cc) = run_sub.act(
                            env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, h_sub, z_sub, greedy,
                            probe_r14_active_mask=probe_mask, tm_cpu_np=tm0_np,
                        )
                        at1, a11, a21, h_opp, _ = run_opp.act(
                            env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, h_opp, z_opp, greedy,
                            probe_r14_active_mask=None, tm_cpu_np=tm1_np,
                        )
                        at_sub, a1_sub = at0, a10
                    else:
                        at0, a10, a20, h_opp, _ = run_opp.act(
                            env, 0, o0_priv, o0_act, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, h_opp, z_opp, greedy,
                            probe_r14_active_mask=None, tm_cpu_np=tm0_np,
                        )
                        at1, a11, a21, h_sub, (pf_ps, pf_lc, pf_cc) = run_sub.act(
                            env, 1, o1_priv, o1_act, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, h_sub, z_sub, greedy,
                            probe_r14_active_mask=probe_mask, tm_cpu_np=tm1_np,
                        )
                        at_sub, a1_sub = at1, a11

                    st_half.pf_prob_sum += pf_ps
                    st_half.pf_legal_cnt += pf_lc
                    st_half.pf_chosen_cnt += pf_cc

                tracker.record_actions(snap, aw_sub_bool, at_sub, a1_sub)

                env.step_v5_into_bf16(
                    at0,
                    a10,
                    a20,
                    at1,
                    a11,
                    a21,
                    obs0_np,
                    tm0_np,
                    pm0_np,
                    rew_np,
                    done_np,
                    rnd_np,
                    win_np,
                    aw0_np,
                    dt0_np,
                    place_mode=place_mode,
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
                if cg_dual is not None:
                    rst_np[:] = done_mask
                if done_mask.any():
                    just_done = done_mask & (~tracker.finished)
                    for i in np.flatnonzero(just_done):
                        of_half[cursor + int(i)] = bool(opp_farm_b[i])
                    tracker.commit_done(done_mask, win_np, rnd_np, st_half, cursor, subject_is_p0=subj_is_p0)
                    if cg_dual is None:
                        d_g = torch.from_numpy(done_mask).to(device)
                        h_sub[:, d_g, :] = 0.0
                        h_opp[:, d_g, :] = 0.0

            if cg_dual is not None:
                st_half.pf_prob_sum += cg_dual.read_pf_prob_sum()
            cursor += take

        del cg_dual

    del run_sub, run_opp

    return _summarize_paired_match(
        store_p0, store_p1, opp_farm_p0, opp_farm_p1, n_boot=n_boot, boot_seed=int(seed) + 888
    )


# =============================================================================
# Automatic Tier Gate Evaluation
# =============================================================================

def _check_gate(
    name: str,
    actual: Optional[float],
    threshold: float,
    op: str,
    unit: str = "",
    note: str = "",
    allow_na_pass: bool = False,
    key: str = "",
) -> Dict[str, Any]:
    if actual is None:
        return {
            "key": key,
            "name": name,
            "actual": None,
            "threshold": round(float(threshold), 3),
            "op": op,
            "unit": unit,
            "target_str": format_gate_target(op, threshold, unit),
            "status": "N/A",
            "passed": bool(allow_na_pass),
            "note": note or "metric unavailable (0 qualifying games/events)",
        }
    if op == ">=":
        ok = float(actual) >= float(threshold)
    elif op == "<=":
        ok = float(actual) <= float(threshold)
    else:
        raise ValueError(f"Unsupported gate op: {op}")
    return {
        "key": key,
        "name": name,
        "actual": round(float(actual), 3),
        "threshold": round(float(threshold), 3),
        "op": op,
        "unit": unit,
        "target_str": format_gate_target(op, threshold, unit),
        "status": "PASS" if ok else "FAIL",
        "passed": bool(ok),
        "note": note,
    }


def _evaluate_gate_specs(
    tier_key: str,
    actuals: Mapping[str, Optional[float]],
) -> Dict[str, Any]:
    """Evaluates every `GateSpec` for `tier_key` strictly from `GATE_THRESHOLDS[tier_key]`."""
    th = GATE_THRESHOLDS[tier_key]
    checks = [
        _check_gate(
            spec.name,
            actuals.get(spec.key),
            th[spec.key],
            spec.op,
            spec.unit,
            allow_na_pass=spec.allow_na_pass,
            key=spec.key,
        )
        for spec in GATE_SPECS[tier_key]
    ]
    return _pack_gate_block(checks)


def _pack_gate_block(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_pass = sum(1 for c in checks if c["passed"])
    n_fail = sum(1 for c in checks if not c["passed"])
    return {
        "passed": bool(n_fail == 0 and len(checks) > 0),
        "passed_count": n_pass,
        "failed_count": n_fail,
        "total_count": len(checks),
        "checks": checks,
    }


def evaluate_all_gates(
    tier: str,
    modules: Dict[str, Any],
) -> Dict[str, Any]:
    m1 = modules["m1_farming_telemetry"]["pooled_full_games"]
    m2 = modules["m2_bot_combat"]
    m3 = modules.get("m3_v4_suite") or {}
    m4 = modules.get("m4_v5_gauntlet") or {}
    m5 = modules.get("m5_late_forks") or {}

    dfa_wr = m2["dfa_ref"]["wr_pct"]
    r13_wr = m2["r13_punisher"]["wr_pct"]
    gaunt = m2.get("gauntlet_10bot")

    gates_out: Dict[str, Any] = {}
    active_thresholds: Dict[str, Dict[str, float]] = {}

    # 1. Seed Gate (always evaluated as baseline sanity)
    seed_actuals: Dict[str, Optional[float]] = {
        "early_farm_pct_min": m1.get("early_farm_pct"),
        "max_20_plus_min": m1.get("max_20_plus"),
        "upg_farm_p1_min": m1.get("upg_farm_p1"),
        "dfa_ref_wr_min": dfa_wr,
    }
    gates_out["seed_gate"] = _evaluate_gate_specs("seed", seed_actuals)
    active_thresholds["seed"] = dict(SEED_THRESHOLDS)

    # 2. Fast Stop-Gate (evaluated on fast & full)
    if tier in ("fast", "full"):
        m3_matches = m3.get("matches") or {}
        fast_actuals: Dict[str, Optional[float]] = {
            "early_farm_pct_min": m1.get("early_farm_pct"),
            "max_20_plus_min": m1.get("max_20_plus"),
            "conv_ratio_min": m1.get("conv_ratio"),
            "upg_farm_p1_min": m1.get("upg_farm_p1"),
            "dfa_ref_wr_min": dfa_wr,
            "r13_punisher_wr_min": r13_wr,
            "m3_v4_macro_v1_wr_min": m3_matches.get("v4_macro_v1", {}).get("score_pct"),
            "m3_c3_t128_fork25_wr_min": m3_matches.get("c3_t128_fork25", {}).get("score_pct"),
            "m4_top4_mean_wr_min": m4.get("mean_score_pct"),
            "m4_top4_farmed_wr_min": (m4.get("pooled_farmed_vs_zero_farm") or {}).get("farmed", {}).get("wr_pct"),
            "m5_v5_randlock_wr_min": (m5.get("opponents") or {}).get("v5_randlock_anchor", {}).get("score_pct"),
        }
        gates_out["fast_stop_gate"] = _evaluate_gate_specs("fast", fast_actuals)
        active_thresholds["fast"] = dict(FAST_THRESHOLDS)

    # 3. Official Tier-1 PASS & Tier-2 STRETCH Gates (full audit)
    if tier == "full":
        m4_farmed_block = (m4.get("pooled_farmed_vs_zero_farm") or {}).get("farmed", {})
        m5_ops = m5.get("opponents") or {}
        g_macro = gaunt.get("macro_wr_pct") if gaunt else None
        g_worst = gaunt.get("worst_bot_wr_pct") if gaunt else None

        t1_actuals: Dict[str, Optional[float]] = {
            "early_farm_pct_min": m1.get("early_farm_pct"),
            "farm_pct_min": m1.get("farm_pct"),
            "max_20_plus_min": m1.get("max_20_plus"),
            "conv_ratio_min": m1.get("conv_ratio"),
            "upg_farm_p1_min": m1.get("upg_farm_p1"),
            "mean_first_20_round_r8_max": m1.get("mean_first_20_round_r8"),
            "peak_30_plus_r18_min": m1.get("peak_30_plus_r18"),
            "dfa_ref_wr_min": dfa_wr,
            "r13_punisher_wr_min": r13_wr,
            "gauntlet_macro_wr_min": g_macro,
            "gauntlet_worst_bot_wr_min": g_worst,
            "m3a_farmers_mean_wr_min": m3.get("v4_farmers_mean_score_pct"),
            "m3b_rushers_mean_wr_min": m3.get("v4_rushers_mean_score_pct"),
            "m4_mean_wr_min": m4.get("mean_score_pct"),
            "m4_farmed_wr_min": m4_farmed_block.get("wr_pct"),
            "m4_farmed_rate_min": m4_farmed_block.get("share_pct"),
            "m4_max_abs_seat_skew_max": m4.get("max_abs_seat_skew_pp"),
            "m5_v5_randlock_wr_min": m5_ops.get("v5_randlock_anchor", {}).get("score_pct"),
            "m5_c3_t256_wr_min": m5_ops.get("c3_t256_fork25", {}).get("score_pct"),
            "m5_mean_abs_seat_skew_max": m5.get("mean_abs_seat_skew_pp"),
        }
        gates_out["tier1_pass"] = _evaluate_gate_specs("tier1_pass", t1_actuals)
        active_thresholds["tier1_pass"] = dict(TIER1_THRESHOLDS)

        t2_actuals: Dict[str, Optional[float]] = {
            "early_farm_pct_min": m1.get("early_farm_pct"),
            "max_20_plus_min": m1.get("max_20_plus"),
            "conv_ratio_min": m1.get("conv_ratio"),
            "upg_farm_p1_min": m1.get("upg_farm_p1"),
            "mean_first_20_round_r8_max": m1.get("mean_first_20_round_r8"),
            "peak_30_plus_r18_min": m1.get("peak_30_plus_r18"),
            "peak_42_brf_r22_min": m1.get("peak_42_brf_r22"),
            "farm_sell_to_defend_pct_min": m1.get("farm_sell_to_defend_pct"),
            "dfa_ref_wr_min": dfa_wr,
            "r13_punisher_wr_min": r13_wr,
            "gauntlet_macro_wr_min": g_macro,
            "m3a_farmers_mean_wr_min": m3.get("v4_farmers_mean_score_pct"),
            "m3b_rushers_mean_wr_min": m3.get("v4_rushers_mean_score_pct"),
            "m4_mean_wr_min": m4.get("mean_score_pct"),
            "m4_farmed_wr_min": m4_farmed_block.get("wr_pct"),
            "m4_farmed_rate_min": m4_farmed_block.get("share_pct"),
            "m4_worst_member_wr_min": m4.get("worst_member_score_pct"),
            "m5_v5_randlock_wr_min": m5_ops.get("v5_randlock_anchor", {}).get("score_pct"),
            "m5_c3_t256_wr_min": m5_ops.get("c3_t256_fork25", {}).get("score_pct"),
            "m5_r16_s6_ref_wr_min": m5_ops.get("r16_s6_counter_b", {}).get("score_pct"),
        }
        gates_out["tier2_stretch"] = _evaluate_gate_specs("tier2_stretch", t2_actuals)
        active_thresholds["tier2_stretch"] = dict(TIER2_THRESHOLDS)

    primary_key = {"seed": "seed_gate", "fast": "fast_stop_gate", "full": "tier1_pass"}[tier]
    gates_out["primary_gate_key"] = primary_key
    gates_out["primary_passed"] = bool(gates_out[primary_key]["passed"])
    gates_out["thresholds"] = active_thresholds
    return gates_out


# =============================================================================
# Clean Markdown Scorecard Renderer (NEVER Mentions Raw SPS)
# =============================================================================

def _fmt_opt(v: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "N/A"
    return f"{v:{fmt}}{suffix}"


def render_markdown_scorecard(report: Dict[str, Any]) -> str:
    env_m = report["env"]
    cfg = report["config"]
    meta = report["policy"]
    mods = report["modules"]
    gates = report["gates"]
    bias = meta["actor_place_farm_bias"]

    lines: List[str] = []
    lines.append(f"# Offside-Only Farming Acceptance Report (`tier={cfg['tier']}`)")
    lines.append("")
    lines.append(
        f"- **Checkpoint:** `{meta['label']}` (`{meta['path']}`) | **Update:** `{meta['update']}` | "
        f"**Arch:** `{meta['spatial_arch']}` (`tower_enc={meta.get('tower_encoder_mode', 'flat')}`) | `obs_dim={meta['obs_dim']}` (`ep_locked={meta['has_ep_locked_feature']}`) | "
        f"`map_summary_dim={meta['map_summary_dim']}` | `wait1_only={meta['wait1_only']}` | `disable_reserve={meta['disable_reserve']}` | `forbid_subbrf_farm_p2={meta.get('forbid_subbrf_farm_p2', False)}`"
    )
    lines.append(
        f"- **PlaceFarm Bias:** `actor_type.bias[4]={bias['bias_place_farm']:+.4f}` "
        f"(rank **{bias['rank_place_farm']}/{bias['num_types']}**, range `[{bias['bias_min']:+.3f}, {bias['bias_max']:+.3f}]`)"
    )
    lines.append(
        f"- **Env & Provenance:** `map=offside.toml` | `sim_hash={env_m['offside_sim_hash']}` | "
        f"`SIM_PHYSICS_VERSION={env_m['sim_physics_version']}` | `V5_MASK_VERSION={env_m['mask_version']}` | "
        f"`device={env_m['device']}` (`{env_m['dtype']}`)"
    )
    lines.append(
        f"- **Eval Config:** `sim2real={cfg['sim2real']}` | `greedy={cfg['greedy']}` (T=1.0) | "
        f"`seed={cfg['seed']}` | `boot_resamples={cfg['boot_resamples']}` | "
        f"`games_override={cfg['games_override']}` | **Elapsed:** `{report['elapsed_s']:.1f}s`"
    )
    lines.append("")

    # Gate Verdict Summary (targets rendered directly from single-source-of-truth GATE_THRESHOLDS)
    lines.append("## Acceptance Gate Verdict")
    lines.append("")
    for gkey, gtitle in (
        ("seed_gate", "Seed Gate"),
        ("fast_stop_gate", "Fast Training-Loop Stop-Gate"),
        ("tier1_pass", "Tier-1 PASS Gate"),
        ("tier2_stretch", "Tier-2 STRETCH Gate"),
    ):
        if gkey not in gates:
            continue
        gb = gates[gkey]
        th_key = GATE_BLOCK_TO_THRESHOLD_KEY[gkey]
        th_map = GATE_THRESHOLDS[th_key]
        badge = "PASS" if gb["passed"] else "FAIL"
        lines.append(f"### {gtitle}: **{badge}** (`{gb['passed_count']}/{gb['total_count']}` passed)")
        lines.append("")
        lines.append("| Gate | Actual | Target | Status |")
        lines.append("| :--- | ---: | ---: | :---: |")
        for c in gb["checks"]:
            act_s = f"{c['actual']}{c['unit']}" if c["actual"] is not None else "N/A"
            ckey = c.get("key")
            canonical_th = th_map[ckey] if (ckey and ckey in th_map) else c["threshold"]
            tgt_s = format_gate_target(c["op"], canonical_th, c["unit"])
            gname_md = str(c["name"]).replace("|", "\\|")
            lines.append(f"| {gname_md} | {act_s} | {tgt_s} | **{c['status']}** |")
        lines.append("")

    # M1: Authentic Farming Telemetry
    m1_all = mods["m1_farming_telemetry"]
    m1p = m1_all["pooled_full_games"]
    sp = m1_all["self_play"]
    lines.append("## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)")
    lines.append("")
    lines.append(
        "| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | "
        "1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \\| R18+ | Peak 4-2 BRF \\| R22+ | "
        "Sell->Def% | P(PF \\| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    )
    m1_rows: List[Tuple[str, Dict[str, Any]]] = [("Pooled Full Games", m1p)]
    if isinstance(m1_all.get("pooled_fast_subset"), Mapping):
        m1_rows.append(("Pooled Fast Subset", dict(m1_all["pooled_fast_subset"])))
    for k_mod, v_mod in (m1_all.get("by_module") or {}).items():
        m1_rows.append((k_mod, v_mod))
    for r_label, t in m1_rows:
        if t.get("games", 0) == 0:
            continue
        sd_str = (
            f"{t['farm_sell_to_defend_pct']:.1f}% ({t['farm_sell_to_defend_converted']}/{t['farm_sell_to_defend_events']})"
            if t.get("farm_sell_to_defend_pct") is not None
            else f"N/A (0/0)"
        )
        pf_str = (
            f"{t['p_place_farm_r1_4_pct']:.2f}% (n={t['pf_legal_steps_r1_4']})"
            if t.get("p_place_farm_r1_4_pct") is not None
            else "N/A"
        )
        lines.append(
            f"| **{r_label}** | {t['games']} | {t['early_farm_pct']:.1f}% | {t['farm_pct']:.1f}% | "
            f"{t['max_20_plus']:.2f} | {t['conv_ratio']:.3f} | {t['upg_farm_p1']:.2f} | "
            f"{_fmt_opt(t.get('mean_first_20_round_r8'), '.2f')} | {_fmt_opt(t.get('mean_second_20_round_r12'), '.2f')} | "
            f"{_fmt_opt(t.get('peak_30_plus_r18'), '.2f')} | {_fmt_opt(t.get('peak_42_brf_r22'), '.2f')} | "
            f"{sd_str} | {pf_str} | {t['smfc_per_g']:.2f} | {t['gz_per_g']:.2f} | "
            f"{t['avg_round']:.1f} ({t['r18_pct']:.0f}%/{t['r22_pct']:.0f}%) |"
        )
    lines.append("")
    lines.append("### M1b. Full Farm Upgrade Breakdown (Per-Game Means)")
    lines.append("")
    lines.append(
        "| Scope | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `3-0->4-0` | "
        "Wasted `0-1/1-1` | Wasted `2-1/3-1` | Stranded `x-1`% | "
        "VB `x-2` | Bank `x-3` | BIA `x-4` | CollectBank (Fill%) | BRF `4-1` | BRF `4-2` |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
    for r_label, t in m1_rows:
        if t.get("games", 0) == 0:
            continue
        cb_fill_s = (
            f"{t['collect_bank_cnt']:.2f} ({100.0 * t['collect_bank_mean_fill']:.0f}%)"
            if t.get("collect_bank_mean_fill") is not None
            else f"{t.get('collect_bank_cnt', 0.0):.2f} (N/A)"
        )
        lines.append(
            f"| **{r_label}** | {t.get('upg_f_00_10', 0.0):.2f} | {t.get('upg_f_10_20', 0.0):.2f} | "
            f"{t.get('upg_f_20_30', 0.0):.2f} | {t.get('upg_f_30_40', 0.0):.2f} | "
            f"{t.get('upg_f_wasted_01_11', 0.0):.2f} | {t.get('upg_f_wasted_21_31', 0.0):.2f} | "
            f"{100.0 * float(t.get('stranded_x1_frac', 0.0)):.1f}% | "
            f"{t.get('upg_f_vb_x2', 0.0):.2f} | {t.get('upg_f_bank_x3', 0.0):.2f} | "
            f"{t.get('upg_f_bia_x4', 0.0):.2f} | {cb_fill_s} | "
            f"{t.get('upg_f_brf_41', 0.0):.2f} | {t.get('upg_f_brf_42', 0.0):.2f} |"
        )
    lines.append("")
    lines.append(
        f"- **Self-Play Symmetry Canary (`{sp['games']}g`):** P0 `W-D-L={sp['wdl']}` | "
        f"P0={sp['p0_wr_pct']:.2f}% vs P1={sp['p1_wr_pct']:.2f}% | `seat_skew={sp['seat_skew_pp']:+.2f}pp`"
    )
    lines.append("")

    # M2: Offside Bot Combat
    m2 = mods["m2_bot_combat"]
    lines.append("## M2. Offside Bot Combat (`seat=P0`)")
    lines.append("")
    lines.append(
        "| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |"
    )
    lines.append("| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for label_b, rec in (("DfaRef (mode=26)", m2["dfa_ref"]), ("R13Punisher (mode=32)", m2["r13_punisher"])):
        tb = rec["telemetry"]
        lines.append(
            f"| `{label_b}` | {rec['games']} | `{rec['wdl']}` | **{rec['wr_pct']:.2f}%** | "
            f"[{rec['wilson_ci95_pct'][0]:.1f}, {rec['wilson_ci95_pct'][1]:.1f}] | "
            f"[{rec['boot_ci95_pct'][0]:.1f}, {rec['boot_ci95_pct'][1]:.1f}] | "
            f"{tb['early_farm_pct']:.1f}% | {tb['max_20_plus']:.2f} | {tb['conv_ratio']:.3f} | "
            f"{tb['avg_round']:.1f} | {tb['r18_pct']:.1f}% |"
        )
    if m2.get("gauntlet_10bot"):
        g10 = m2["gauntlet_10bot"]
        tg = g10["telemetry"]
        lines.append(
            f"| **10-Bot Gauntlet (Macro / Pooled)** | {g10['games']} | `{g10['wdl']}` | "
            f"**{g10['macro_wr_pct']:.2f}%** ({g10['wr_pct']:.2f}%) | "
            f"[{g10['wilson_ci95_pct'][0]:.1f}, {g10['wilson_ci95_pct'][1]:.1f}] | "
            f"[{g10['boot_ci95_pct'][0]:.1f}, {g10['boot_ci95_pct'][1]:.1f}] | "
            f"{tg['early_farm_pct']:.1f}% | {tg['max_20_plus']:.2f} | {tg['conv_ratio']:.3f} | "
            f"{tg['avg_round']:.1f} | {tg['r18_pct']:.1f}% |"
        )
        lines.append("")
        lines.append(
            f"- **10-Bot Gauntlet Worst Bot:** `{g10['worst_bot']}` ({g10['worst_bot_wr_pct']:.2f}%) | "
            f"**Best Bot:** `{g10['best_bot']}` ({g10['best_bot_wr_pct']:.2f}%)"
        )
        per_bot_str = ", ".join(
            f"`{bn}`={g10['per_bot'][bn]['wr_pct']:.1f}%" for bn in DEFAULT_BOT_POOL if bn in g10["per_bot"]
        )
        lines.append(f"- **Per-Bot WR%:** {per_bot_str}")
    lines.append("")

    # M3: Split V4 Suite
    if mods.get("m3_v4_suite"):
        m3 = mods["m3_v4_suite"]
        lines.append("## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)")
        lines.append("")
        lines.append(
            "| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | "
            "EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |"
        )
        lines.append("| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for opp_label, rec in m3["matches"].items():
            tm = rec["telemetry"]
            grp_tag = "3a Farmer" if rec["group"] == "v4_farmers" else "3b Rusher"
            lines.append(
                f"| {grp_tag} | `{opp_label}` | {rec['games']} | `{rec['wdl']}` | **{rec['score_pct']:.2f}%** | "
                f"[{rec['paired_ci95_pct'][0]:.1f}, {rec['paired_ci95_pct'][1]:.1f}] | "
                f"{rec['as_p0_wr_pct']:.1f}% / {rec['as_p1_wr_pct']:.1f}% | {rec['seat_skew_pp']:+.1f} | "
                f"{tm['early_farm_pct']:.1f}% | {tm['max_20_plus']:.2f} | {rec.get('opp_farm_pct', 0.0):.1f}% | "
                f"{tm['avg_round']:.1f} |"
            )
        lines.append("")
        lines.append(
            f"- **3a True V4 Farmers Mean WR:** `{_fmt_opt(m3.get('v4_farmers_mean_score_pct'), '.2f', '%')}` | "
            f"**3b 0-Farm V4 Rushers Mean WR:** `{_fmt_opt(m3.get('v4_rushers_mean_score_pct'), '.2f', '%')}` | "
            f"**Mean |seat_skew|:** `{m3['mean_abs_seat_skew_pp']:.2f}pp`"
        )
        lines.append("")

    # M4: Curated 0-Farm V5 Gauntlet
    if mods.get("m4_v5_gauntlet"):
        m4 = mods["m4_v5_gauntlet"]
        pfvz = m4["pooled_farmed_vs_zero_farm"]
        lines.append(f"## M4. Offside 0-Farm V5 Gauntlet ({len(m4['matches'])} Members, Paired-Seed Mirrored)")
        lines.append("")
        lines.append(
            "| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | "
            "WR% \\| Farmed (`2-0+ >= 1`) | WR% \\| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |"
        )
        lines.append("| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |")
        for opp_label, rec in m4["matches"].items():
            tm = rec["telemetry"]
            fvz = rec["farmed_vs_zero_farm"]
            f_s = (
                f"**{fvz['farmed']['wr_pct']:.1f}%** ({fvz['farmed']['games']}g)"
                if fvz["farmed"]["wr_pct"] is not None
                else "N/A (0g)"
            )
            z_s = (
                f"{fvz['zero_farm']['wr_pct']:.1f}% ({fvz['zero_farm']['games']}g)"
                if fvz["zero_farm"]["wr_pct"] is not None
                else "N/A (0g)"
            )
            lines.append(
                f"| `{opp_label}` | {rec['games']} | `{rec['wdl']}` | **{rec['score_pct']:.2f}%** | "
                f"[{rec['paired_ci95_pct'][0]:.1f}, {rec['paired_ci95_pct'][1]:.1f}] | {rec['seat_skew_pp']:+.1f} | "
                f"{f_s} | {z_s} | {tm['early_farm_pct']:.1f}% | {tm['max_20_plus']:.2f} | {tm['avg_round']:.1f} |"
            )
        lines.append("")
        f_all = pfvz["farmed"]
        z_all = pfvz["zero_farm"]
        f_ci = f"[{f_all['wilson_ci95_pct'][0]:.1f}, {f_all['wilson_ci95_pct'][1]:.1f}]" if f_all["wilson_ci95_pct"] else "N/A"
        z_ci = f"[{z_all['wilson_ci95_pct'][0]:.1f}, {z_all['wilson_ci95_pct'][1]:.1f}]" if z_all["wilson_ci95_pct"] else "N/A"
        lines.append(
            f"- **M4 Mean WR:** **{m4['mean_score_pct']:.2f}%** (Worst: `{m4['worst_member']}` {m4['worst_member_score_pct']:.2f}%) | "
            f"**Max |seat_skew|:** `{m4['max_abs_seat_skew_pp']:.2f}pp`"
        )
        lines.append(
            f"- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **{_fmt_opt(f_all['wr_pct'], '.2f', '%')}** "
            f"`{f_all['wdl']}` ({f_all['games']}g, {f_all['share_pct']:.1f}% of M4, Wilson 95% CI {f_ci})"
        )
        lines.append(
            f"- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** {_fmt_opt(z_all['wr_pct'], '.2f', '%')} "
            f"`{z_all['wdl']}` ({z_all['games']}g, {z_all['share_pct']:.1f}% of M4, Wilson 95% CI {z_ci})"
        )
        lines.append("")

    # M5: Offside R16-R28 Mirror-Balanced Forks
    if mods.get("m5_late_forks"):
        m5 = mods["m5_late_forks"]
        lines.append(
            f"## M5. Offside R16-R28 Late-Game Forks (`{m5['n_snaps']}` snaps = `{m5['mirror_balanced_pairs']}` exact base+twin pairs)"
        )
        lines.append("")
        lines.append(
            "| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | "
            "SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |"
        )
        lines.append("| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for opp_label, rec in m5["opponents"].items():
            tf = rec["telemetry"]
            lines.append(
                f"| `{opp_label}` ({rec['opp_arch']}, {rec['role']}) | {rec['games']} | `{rec['wdl']}` | "
                f"**{rec['score_pct']:.2f}%** | [{rec['paired_ci95_pct'][0]:.1f}, {rec['paired_ci95_pct'][1]:.1f}] | "
                f"{rec['seat_skew_pp']:+.1f} | {tf['smfc_per_g']:.2f} | {tf['gz_per_g']:.2f} | "
                f"{tf['net_new_42_brf']:.3f} | {tf['avg_round']:.1f} | {tf['r25_pct']:.1f}% |"
            )
        lines.append("")
        lines.append(
            f"- **Strata:** `{m5['stratum_counts']}` | **Mean |seat_skew|:** `{m5['mean_abs_seat_skew_pp']:.2f}pp`"
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# =============================================================================
# CLI & Main Orchestrator
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Official Offside-Only Farming Capability Acceptance Suite (scripts/eval_offside_farm_suite.py)"
    )
    p.add_argument("--ckpt", required=True, help="V5 .pt checkpoint to evaluate (optional :z suffix).")
    p.add_argument(
        "--tier",
        choices=("seed", "fast", "full"),
        default="fast",
        help="Evaluation tier: seed (DAgger seed gate), fast (training stop-gate), full (Tier-1/Tier-2 audit).",
    )
    p.add_argument(
        "--games-override",
        type=int,
        default=0,
        help="Optional per-matchup game count override for fast smoke tests (e.g. 6 or 8).",
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seed", type=int, default=180001)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument(
        "--bot-batch-size",
        type=int,
        default=0,
        help="Optional batch size for scripted bot matches (0 => auto: max(batch_size, 400) when batch_size >= 200).",
    )
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--fork-archive", default=DEFAULT_FORK_ARCHIVE_REL)
    p.add_argument("--boot-resamples", type=int, default=5000)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--no-sim2real", action="store_false", dest="sim2real")
    p.add_argument("--greedy", action="store_true", default=False, help="Use argmax instead of native T=1.0 sampling.")
    p.add_argument(
        "--no-cuda-graph",
        action="store_false",
        dest="use_cuda_graph",
        default=True,
        help="Disable static CUDA Graph inference (fall back to eager PyTorch for parity testing).",
    )
    p.add_argument("--allow-hash-mismatch", action="store_true", default=True)
    p.add_argument("--out-json", default="", help="Optional output JSON path.")
    p.add_argument("--out-md", default="", help="Optional output Markdown scorecard path.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()

    device, amp_dtype = _resolve_device(args.device)
    offside_path = _resolve_repo_path(OFFSIDE_MAP_REL)
    if not offside_path.exists():
        raise FileNotFoundError(f"Offside map not found: {offside_path}")
    offside_map_str = str(offside_path)

    # Probe exact Offside sim provenance
    probe_env = btdb_env.VecOffsideEnv(
        args.data_dir, 1, args.frame_skip, args.max_ticks, 26, 0.0, False, [offside_map_str], 0, True, False, int(args.seed)
    )
    offside_sim_hash = str(probe_env.sim_hash())
    sim_phys_ver = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    mask_ver = str(getattr(btdb_env, "V5_MASK_VERSION", "unknown"))
    del probe_env

    sim2real = bool(args.sim2real)
    v5_s2r_mask = build_v5_sim2real_mask(int(V5_OBS_DIM), device, amp_dtype) if sim2real else None
    v4_s2r_mask = build_v4_sim2real_mask(int(V4_OBS_DIM), device, amp_dtype) if sim2real else None

    subject = load_v5_policy(
        args.ckpt,
        label_override=None,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=offside_sim_hash,
        allow_hash_mismatch=bool(args.allow_hash_mismatch),
    )
    bias_info = inspect_place_farm_bias(subject.model)
    _log(
        f"Loaded '{subject.label}' | arch={subject.meta['spatial_arch']} tower_enc={subject.meta.get('tower_encoder_mode', 'flat')} obs_dim={subject.meta['obs_dim']} "
        f"map_summary_dim={subject.meta['map_summary_dim']} ep_locked={subject.meta['has_ep_locked_feature']} "
        f"wait1_only={subject.meta['wait1_only']} disable_reserve={subject.meta['disable_reserve']} "
        f"forbid_subbrf_farm_p2={subject.meta['forbid_subbrf_farm_p2']} "
        f"bias[4]={bias_info['bias_place_farm']:+.4f} (rank {bias_info['rank_place_farm']}/{bias_info['num_types']})"
    )

    tier = str(args.tier)
    g_ov = int(args.games_override) if int(args.games_override) > 0 else None

    def _games(default_n: int) -> int:
        return int(g_ov) if g_ov is not None else int(default_n)

    def _pairs(default_games: int) -> int:
        g = _games(default_games)
        return max(1, (g + 1) // 2)

    # Game budgets per tier
    dfa_g = _games(400 if tier == "full" else 100)
    r13_g = _games(400 if tier == "full" else 100)
    sp_g = _games(200 if tier == "full" else 100)
    gaunt_g = _games(200) if tier == "full" else 0
    v4_pairs = _pairs(400 if tier == "full" else 100) if tier in ("fast", "full") else 0
    v5_pairs = _pairs(400 if tier == "full" else 100) if tier in ("fast", "full") else 0
    fork_g_target = _games(400 if tier == "full" else 100) if tier in ("fast", "full") else 0

    full_game_stores: List[GameTelemetryStore] = []
    module_stores: Dict[str, List[GameTelemetryStore]] = collections.defaultdict(list)
    use_cg = bool(args.use_cuda_graph)
    bot_batch = (
        int(args.bot_batch_size)
        if int(args.bot_batch_size) > 0
        else (max(int(args.batch_size), 400) if int(args.batch_size) >= 200 else int(args.batch_size))
    )

    # =========================================================================
    # M2 + M1 Self-Play (all tiers: seed / fast / full)
    # =========================================================================
    _log(f"[M2] Running DfaRef (mode=26, {dfa_g}g), R13Punisher (mode=32, {r13_g}g), Self-Play ({sp_g}g)...")
    res_dfa, st_dfa = eval_vs_bot(
        subject,
        bot_mode=BOT_MODE_DFA_REF,
        offside_map_path=offside_map_str,
        data_dir=args.data_dir,
        n_games=dfa_g,
        batch_size=bot_batch,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        greedy=bool(args.greedy),
        sim2real_mask=v5_s2r_mask,
        device=device,
        amp_dtype=amp_dtype,
        seed=int(args.seed) + 100,
        n_boot=int(args.boot_resamples),
        use_cuda_graph=use_cg,
    )
    full_game_stores.append(st_dfa)
    module_stores["M2_Bots"].append(st_dfa)
    _log(
        f"[M2|DfaRef] {res_dfa['wdl']} | WR={res_dfa['wr_pct']:.2f}% | "
        f"EarlyF={res_dfa['telemetry']['early_farm_pct']:.1f}% Max20+={res_dfa['telemetry']['max_20_plus']:.2f} "
        f"UpgFP1={res_dfa['telemetry']['upg_farm_p1']:.2f} AvgR={res_dfa['telemetry']['avg_round']:.1f}"
    )

    res_r13, st_r13 = eval_vs_bot(
        subject,
        bot_mode=BOT_MODE_R13_PUNISHER,
        offside_map_path=offside_map_str,
        data_dir=args.data_dir,
        n_games=r13_g,
        batch_size=bot_batch,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        greedy=bool(args.greedy),
        sim2real_mask=v5_s2r_mask,
        device=device,
        amp_dtype=amp_dtype,
        seed=int(args.seed) + 200,
        n_boot=int(args.boot_resamples),
        use_cuda_graph=use_cg,
    )
    full_game_stores.append(st_r13)
    module_stores["M2_Bots"].append(st_r13)
    _log(
        f"[M2|R13Punisher] {res_r13['wdl']} | WR={res_r13['wr_pct']:.2f}% | "
        f"EarlyF={res_r13['telemetry']['early_farm_pct']:.1f}% Max20+={res_r13['telemetry']['max_20_plus']:.2f} "
        f"AvgR={res_r13['telemetry']['avg_round']:.1f}"
    )

    res_sp, st_sp = eval_self_play(
        subject,
        offside_map_path=offside_map_str,
        data_dir=args.data_dir,
        n_games=sp_g,
        batch_size=args.batch_size,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        greedy=bool(args.greedy),
        sim2real_mask=v5_s2r_mask,
        device=device,
        amp_dtype=amp_dtype,
        seed=int(args.seed) + 300,
        n_boot=int(args.boot_resamples),
        use_cuda_graph=use_cg,
    )
    full_game_stores.append(st_sp)
    module_stores["M1_SelfPlay"].append(st_sp)
    _log(
        f"[M1|SelfPlay] {res_sp['wdl']} (P0={res_sp['p0_wr_pct']:.1f}% skew={res_sp['seat_skew_pp']:+.1f}pp) | "
        f"EarlyF={res_sp['telemetry']['early_farm_pct']:.1f}% Max20+={res_sp['telemetry']['max_20_plus']:.2f} "
        f"AvgR={res_sp['telemetry']['avg_round']:.1f}"
    )

    gauntlet_res: Optional[Dict[str, Any]] = None
    if tier == "full":
        _log(f"[M2] Running Offside 10-Bot Gauntlet ({gaunt_g}g/bot = {10 * gaunt_g}g)...")
        per_bot: Dict[str, Any] = {}
        gaunt_stores: List[GameTelemetryStore] = []
        for b_idx, bname in enumerate(DEFAULT_BOT_POOL):
            _, bmode = BOT_MODE_REGISTRY[bname.lower()]
            rb, sb = eval_vs_bot(
                subject,
                bot_mode=bmode,
                offside_map_path=offside_map_str,
                data_dir=args.data_dir,
                n_games=gaunt_g,
                batch_size=bot_batch,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=bool(args.greedy),
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 1000 + b_idx * 53,
                n_boot=int(args.boot_resamples),
                use_cuda_graph=use_cg,
            )
            per_bot[bname] = rb
            gaunt_stores.append(sb)
            full_game_stores.append(sb)
            module_stores["M2_Bots"].append(sb)

        cat_g = GameTelemetryStore.concat(gaunt_stores)
        pooled_g = summarize_wdl_scores(cat_g.outcomes, n_boot=int(args.boot_resamples), boot_seed=int(args.seed) + 1999)
        macro_wr = float(np.mean([per_bot[bn]["wr_pct"] for bn in DEFAULT_BOT_POOL]))
        worst_bot = min(DEFAULT_BOT_POOL, key=lambda bn: per_bot[bn]["wr_pct"])
        best_bot = max(DEFAULT_BOT_POOL, key=lambda bn: per_bot[bn]["wr_pct"])
        gauntlet_res = {
            "seat": "P0",
            "games_per_bot": int(gaunt_g),
            "macro_wr_pct": round(macro_wr, 2),
            **pooled_g,
            "worst_bot": worst_bot,
            "worst_bot_wr_pct": per_bot[worst_bot]["wr_pct"],
            "best_bot": best_bot,
            "best_bot_wr_pct": per_bot[best_bot]["wr_pct"],
            "telemetry": summarize_telemetry(cat_g),
            "per_bot": per_bot,
        }
        _log(
            f"[M2|10-Bot Gauntlet] Macro={gauntlet_res['macro_wr_pct']:.2f}% ({gauntlet_res['wdl']}) | "
            f"Worst={worst_bot} ({gauntlet_res['worst_bot_wr_pct']:.1f}%)"
        )

    m2_out: Dict[str, Any] = {
        "dfa_ref": res_dfa,
        "r13_punisher": res_r13,
        "gauntlet_10bot": gauntlet_res,
    }

    # =========================================================================
    # M3: Split Offside V4 Suite (fast / full)
    # =========================================================================
    m3_out: Optional[Dict[str, Any]] = None
    m3_stores_by_label: Dict[str, GameTelemetryStore] = {}
    v4_model_cache: Dict[str, Any] = {}
    if tier in ("fast", "full"):
        all_v4_specs = list(M3A_V4_FARMERS) + list(M3B_V4_RUSHERS)
        active_v4_specs = (
            [s for s in all_v4_specs if s["label"] in M3_FAST_LABELS]
            if tier == "fast"
            else all_v4_specs
        )
        _log(f"[M3] Running Offside V4 Suite ({len(active_v4_specs)} opponents x {2 * v4_pairs}g mirrored)...")
        m3_matches: Dict[str, Any] = {}
        farmer_scores: List[float] = []
        rusher_scores: List[float] = []
        all_skews: List[float] = []

        for idx, spec in enumerate(active_v4_specs):
            vp = _resolve_repo_path(spec["path"])
            if not vp.exists():
                raise FileNotFoundError(f"Missing M3 V4 checkpoint '{spec['label']}': {vp}")
            v4_m, _ = load_spatial_model(
                str(vp), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
            )
            v4_m = v4_m.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                v4_m.gru.flatten_parameters()
            v4_model_cache[spec["label"]] = (v4_m, str(vp))

            r_v4, st_v4 = eval_vs_v4_paired(
                subject,
                v4_m,
                offside_map_path=offside_map_str,
                data_dir=args.data_dir,
                n_pairs=v4_pairs,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=bool(args.greedy),
                v5_s2r_mask=v5_s2r_mask,
                v4_s2r_mask=v4_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 3000 + idx * 101,
                n_boot=int(args.boot_resamples),
                fork_snaps=None,
                use_cuda_graph=use_cg,
            )
            r_v4["group"] = spec["group"]
            r_v4["opp_path"] = str(vp)
            m3_matches[spec["label"]] = r_v4
            m3_stores_by_label[spec["label"]] = st_v4
            full_game_stores.append(st_v4)
            module_stores["M3_V4"].append(st_v4)

            all_skews.append(abs(float(r_v4["seat_skew_pp"])))
            if spec["group"] == "v4_farmers":
                farmer_scores.append(float(r_v4["score_pct"]))
            else:
                rusher_scores.append(float(r_v4["score_pct"]))

            _log(
                f"[M3|{spec['label']}] {r_v4['wdl']} | WR={r_v4['score_pct']:.2f}% "
                f"CI95={r_v4['paired_ci95_pct']} skew={r_v4['seat_skew_pp']:+.1f}pp | "
                f"EarlyF={r_v4['telemetry']['early_farm_pct']:.1f}% Max20+={r_v4['telemetry']['max_20_plus']:.2f}"
            )

        m3_out = {
            "seat": "mirrored_paired",
            "games_per_opponent": int(2 * v4_pairs),
            "v4_farmers_mean_score_pct": round(float(np.mean(farmer_scores)), 2) if farmer_scores else None,
            "v4_rushers_mean_score_pct": round(float(np.mean(rusher_scores)), 2) if rusher_scores else None,
            "mean_abs_seat_skew_pp": round(float(np.mean(all_skews)), 2) if all_skews else 0.0,
            "matches": m3_matches,
        }

    # =========================================================================
    # M4: Curated Offside 0-Farm V5 Gauntlet (fast Top-4 / full 10-Member)
    # =========================================================================
    m4_out: Optional[Dict[str, Any]] = None
    m4_stores_by_label: Dict[str, GameTelemetryStore] = {}
    v5_opp_cache: Dict[str, LoadedV5Policy] = {}
    if tier in ("fast", "full"):
        active_m4_specs = (
            [s for s in M4_V5_GAUNTLET_FULL if s["label"] in M4_V5_TOP4_LABELS]
            if tier == "fast"
            else list(M4_V5_GAUNTLET_FULL)
        )
        _log(f"[M4] Running Offside 0-Farm V5 Gauntlet ({len(active_m4_specs)} opponents x {2 * v5_pairs}g mirrored)...")
        m4_matches: Dict[str, Any] = {}
        m4_stores: List[GameTelemetryStore] = []
        m4_scores: List[float] = []
        m4_abs_skews: List[float] = []

        for idx, spec in enumerate(active_m4_specs):
            opp_pol = load_v5_policy(
                spec["path"],
                label_override=spec["label"],
                device=device,
                amp_dtype=amp_dtype,
                expected_sim_hash=offside_sim_hash,
                allow_hash_mismatch=True,
            )
            v5_opp_cache[spec["label"]] = opp_pol

            r_m4, st_m4 = eval_vs_v5_paired(
                subject,
                opp_pol,
                offside_map_path=offside_map_str,
                data_dir=args.data_dir,
                n_pairs=v5_pairs,
                batch_size=args.batch_size,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                greedy=bool(args.greedy),
                sim2real_mask=v5_s2r_mask,
                device=device,
                amp_dtype=amp_dtype,
                seed=int(args.seed) + 4000 + idx * 101,
                n_boot=int(args.boot_resamples),
                fork_snaps=None,
                use_cuda_graph=use_cg,
            )
            r_m4["opp_path"] = opp_pol.meta["path"]
            m4_matches[spec["label"]] = r_m4
            m4_stores_by_label[spec["label"]] = st_m4
            m4_stores.append(st_m4)
            full_game_stores.append(st_m4)
            module_stores["M4_V5_Gauntlet"].append(st_m4)
            m4_scores.append(float(r_m4["score_pct"]))
            m4_abs_skews.append(abs(float(r_m4["seat_skew_pp"])))

            fvz = r_m4["farmed_vs_zero_farm"]
            _log(
                f"[M4|{spec['label']}] {r_m4['wdl']} | WR={r_m4['score_pct']:.2f}% "
                f"CI95={r_m4['paired_ci95_pct']} skew={r_m4['seat_skew_pp']:+.1f}pp | "
                f"WR|Farmed={_fmt_opt(fvz['farmed']['wr_pct'], '.1f', '%')} ({fvz['farmed']['games']}g) "
                f"WR|0-Farm={_fmt_opt(fvz['zero_farm']['wr_pct'], '.1f', '%')} ({fvz['zero_farm']['games']}g)"
            )

        cat_m4 = GameTelemetryStore.concat(m4_stores)
        worst_m4_label = min(m4_matches.keys(), key=lambda k: m4_matches[k]["score_pct"])
        m4_out = {
            "seat": "mirrored_paired",
            "num_members": len(active_m4_specs),
            "games_per_opponent": int(2 * v5_pairs),
            "mean_score_pct": round(float(np.mean(m4_scores)), 2) if m4_scores else 0.0,
            "worst_member": worst_m4_label,
            "worst_member_score_pct": m4_matches[worst_m4_label]["score_pct"],
            "mean_abs_seat_skew_pp": round(float(np.mean(m4_abs_skews)), 2) if m4_abs_skews else 0.0,
            "max_abs_seat_skew_pp": round(float(np.max(m4_abs_skews)), 2) if m4_abs_skews else 0.0,
            "pooled_telemetry": summarize_telemetry(cat_m4),
            "pooled_farmed_vs_zero_farm": summarize_farmed_vs_zero_farm(cat_m4),
            "matches": m4_matches,
        }

    # =========================================================================
    # M5: Offside R16-R28 Mirror-Balanced Late-Game Forks (fast / full)
    # =========================================================================
    m5_out: Optional[Dict[str, Any]] = None
    if tier in ("fast", "full"):
        arch_p = _resolve_repo_path(args.fork_archive)
        if not arch_p.exists():
            raise FileNotFoundError(f"Fork archive not found: {arch_p}")
        n_snaps = max(2, fork_g_target // 2) if fork_g_target >= 4 else max(1, (fork_g_target + 1) // 2)
        # Ensure even snap count whenever >= 2 so 100% of snaps are exact base+twin mirror pairs
        if n_snaps >= 2 and (n_snaps % 2 == 1):
            n_snaps += 1
        fork_snaps, fork_snap_meta = select_stratified_fork_snaps(
            str(arch_p), n_snaps=n_snaps, seed=int(args.seed)
        )
        active_m5_specs = (
            [s for s in M5_FORK_OPPONENTS_FULL if s["label"] in M5_FORK_FAST_LABELS]
            if tier == "fast"
            else list(M5_FORK_OPPONENTS_FULL)
        )
        _log(
            f"[M5] Running R16-R28 Forks ({len(fork_snaps)} snaps -> {2 * len(fork_snaps)}g mirrored x "
            f"{len(active_m5_specs)} opponents)..."
        )
        m5_opps: Dict[str, Any] = {}
        m5_abs_skews: List[float] = []

        for idx, spec in enumerate(active_m5_specs):
            lbl = spec["label"]
            if spec["arch"] == "v4":
                if lbl in v4_model_cache:
                    v4_m, vp_str = v4_model_cache[lbl]
                else:
                    vp = _resolve_repo_path(spec["path"])
                    if not vp.exists():
                        raise FileNotFoundError(f"Missing M5 V4 checkpoint '{lbl}': {vp}")
                    v4_m, _ = load_spatial_model(
                        str(vp), device, expected_sim_hash=offside_sim_hash, allow_hash_mismatch=True
                    )
                    v4_m = v4_m.to(device=device, dtype=amp_dtype).eval()
                    if device.type == "cuda":
                        v4_m.gru.flatten_parameters()
                    vp_str = str(vp)
                r_fk, st_fk = eval_vs_v4_paired(
                    subject,
                    v4_m,
                    offside_map_path=offside_map_str,
                    data_dir=args.data_dir,
                    n_pairs=len(fork_snaps),
                    batch_size=args.batch_size,
                    frame_skip=args.frame_skip,
                    max_ticks=args.max_ticks,
                    greedy=bool(args.greedy),
                    v5_s2r_mask=v5_s2r_mask,
                    v4_s2r_mask=v4_s2r_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    seed=int(args.seed) + 5000 + idx * 101,
                    n_boot=int(args.boot_resamples),
                    fork_snaps=fork_snaps,
                    use_cuda_graph=use_cg,
                )
                r_fk["opp_arch"] = "v4_spatial"
                r_fk["opp_path"] = vp_str
            else:
                if lbl in v5_opp_cache:
                    opp_v5 = v5_opp_cache[lbl]
                else:
                    opp_v5 = load_v5_policy(
                        spec["path"],
                        label_override=lbl,
                        device=device,
                        amp_dtype=amp_dtype,
                        expected_sim_hash=offside_sim_hash,
                        allow_hash_mismatch=True,
                    )
                    v5_opp_cache[lbl] = opp_v5
                r_fk, st_fk = eval_vs_v5_paired(
                    subject,
                    opp_v5,
                    offside_map_path=offside_map_str,
                    data_dir=args.data_dir,
                    n_pairs=len(fork_snaps),
                    batch_size=args.batch_size,
                    frame_skip=args.frame_skip,
                    max_ticks=args.max_ticks,
                    greedy=bool(args.greedy),
                    sim2real_mask=v5_s2r_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                    seed=int(args.seed) + 5000 + idx * 101,
                    n_boot=int(args.boot_resamples),
                    fork_snaps=fork_snaps,
                    use_cuda_graph=use_cg,
                )
                r_fk["opp_arch"] = "v5"
                r_fk["opp_path"] = opp_v5.meta["path"]

            r_fk["role"] = spec["role"]
            m5_opps[lbl] = r_fk
            module_stores["M5_Forks"].append(st_fk)
            m5_abs_skews.append(abs(float(r_fk["seat_skew_pp"])))
            tf = r_fk["telemetry"]
            _log(
                f"[M5|{lbl}] {r_fk['wdl']} | WR={r_fk['score_pct']:.2f}% CI95={r_fk['paired_ci95_pct']} "
                f"skew={r_fk['seat_skew_pp']:+.1f}pp | SMFC/g={tf['smfc_per_g']:.2f} GZ/g={tf['gz_per_g']:.2f} "
                f"NetNew42BRF/g={tf['net_new_42_brf']:.3f}"
            )

        m5_out = {
            "seat": "mirrored_paired",
            "archive": str(arch_p),
            "n_snaps": len(fork_snaps),
            "games_per_opponent": int(2 * len(fork_snaps)),
            "mirror_balanced_pairs": sum(1 for m in fork_snap_meta if m.get("swapped_twin", False)),
            "stratum_counts": dict(collections.Counter(m["stratum"] for m in fork_snap_meta)),
            "mean_abs_seat_skew_pp": round(float(np.mean(m5_abs_skews)), 2) if m5_abs_skews else 0.0,
            "opponents": m5_opps,
        }

    # =========================================================================
    # Consolidate M1 Authentic Farming Telemetry & Evaluate Gates
    # =========================================================================
    pooled_full_store = GameTelemetryStore.concat(full_game_stores)
    by_module_telem: Dict[str, Any] = {}
    for mod_name, st_list in module_stores.items():
        by_module_telem[mod_name] = summarize_telemetry(GameTelemetryStore.concat(st_list))

    m1_out: Dict[str, Any] = {
        "pooled_full_games": summarize_telemetry(pooled_full_store, bias_info=bias_info),
        "self_play": res_sp,
        "by_module": by_module_telem,
    }
    pooled_fast_subset: Optional[Dict[str, Any]] = None
    if tier == "full":
        pooled_fast_subset = build_pooled_fast_subset_summary(
            st_sp=st_sp,
            st_dfa=st_dfa,
            st_r13=st_r13,
            m3_stores_by_label=m3_stores_by_label,
            m4_stores_by_label=m4_stores_by_label,
            res_dfa=res_dfa,
            res_r13=res_r13,
            m3_matches=(m3_out or {}).get("matches") or {},
            m4_matches=(m4_out or {}).get("matches") or {},
            m5_opponents=(m5_out or {}).get("opponents") or {},
            bias_info=bias_info,
        )
        m1_out["pooled_fast_subset"] = pooled_fast_subset["telemetry"]

    modules: Dict[str, Any] = {
        "m1_farming_telemetry": m1_out,
        "m2_bot_combat": m2_out,
        "m3_v4_suite": m3_out,
        "m4_v5_gauntlet": m4_out,
        "m5_late_forks": m5_out,
    }
    gates = evaluate_all_gates(tier, modules)

    elapsed_s = round(time.perf_counter() - t0, 2)
    policy_meta = dict(subject.meta)
    policy_meta["actor_place_farm_bias"] = bias_info

    report: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "timestamp_utc": _utc_now(),
        "elapsed_s": elapsed_s,
        "env": {
            "map": "offside",
            "map_path": offside_map_str,
            "offside_sim_hash": offside_sim_hash,
            "sim_physics_version": sim_phys_ver,
            "mask_version": mask_ver,
            "v5_obs_dim": int(V5_OBS_DIM),
            "v5_num_types": int(V5_NUM_TYPES),
            "device": str(device),
            "dtype": str(amp_dtype),
        },
        "config": {
            "tier": tier,
            "games_override": g_ov,
            "dfa_ref_games": dfa_g,
            "r13_punisher_games": r13_g,
            "self_play_games": sp_g,
            "gauntlet_games_per_bot": gaunt_g,
            "v4_games_per_opp": int(2 * v4_pairs),
            "v5_games_per_opp": int(2 * v5_pairs),
            "fork_games_per_opp": int(m5_out["games_per_opponent"]) if m5_out else 0,
            "batch_size": int(args.batch_size),
            "frame_skip": int(args.frame_skip),
            "max_ticks": int(args.max_ticks),
            "sim2real": sim2real,
            "greedy": bool(args.greedy),
            "seed": int(args.seed),
            "boot_resamples": int(args.boot_resamples),
        },
        "policy": policy_meta,
        "gates": gates,
        "modules": modules,
    }
    if pooled_fast_subset is not None:
        report["pooled_fast_subset"] = pooled_fast_subset

    md = render_markdown_scorecard(report)
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _log(f"[SAVED] JSON -> {out_j}")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
        _log(f"[SAVED] Markdown -> {out_m}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
