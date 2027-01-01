"""
Comprehensive Unit Verification Suite for External Council Audit Fixes (Phase 1A):
  1. Defect #4 (`scripts/eval_offside_farm_suite.py`):
     Single-source-of-truth Tier-1 / Tier-2 thresholds (`TIER1_THRESHOLDS`, `TIER2_THRESHOLDS`,
     `GATE_THRESHOLDS`, `GATE_SPECS`) shared identically by `evaluate_all_gates(...)`,
     `render_markdown_scorecard(...)`, and `render_gate_thresholds_table_md(...)` (0 mismatches).
  2. Defect #2 (`scripts/eval_offside_farm_suite.py` + `scripts/eval_verdict_utils.py`):
     Exact `pooled_fast_subset` extraction inside `--tier full` JSON outputs &
     `compute_matched_tail_drift(baseline_json, final_json)` alignment (`fast` vs `fast_subset`,
     `full` vs `full`, `fast` vs `fast`, and rejection/warning on unmatched `fast` vs `full`).
  3. Defect #1 (`scripts/eval_verdict_utils.py`):
     `evaluate_single_policy_verdict(...)` & `evaluate_portfolio_verdict(...)` ALWAYS include
     known pool attackers (`effective_worst_attacker_wr = max(known_pool_max_wr, fresh_exploit_max_wr)`)
     and aggregate multi-seed best-iterate exploiter WRs cleanly.
  4. Defect #3 (`rl/train_v5.py`):
     `check_kl_anchor_conv_steer_r13_dead_code(...)` detects silent dead-code R13+ Republic
     conv-steer/cash-gate when `0 < kl_anchor_max_round < 13`, emits `[V5-KL-ANCHOR][WARN]`,
     and wires `kl_anchor_conv_steer_r13_dead_code = True` into startup/JSONL/checkpoint metadata.
"""

from __future__ import annotations

import py_compile
import re
import sys
import types
import unittest
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_btdb_env() -> None:
    if "btdb_env" in sys.modules:
        return
    try:
        import btdb_env  # noqa: F401
        return
    except Exception:
        pass
    stub = types.ModuleType("btdb_env")
    stub.V5_BASE_OBS_DIM = 1030
    stub.V5_OBS_DIM = 1102
    stub.V5_EXTRA_LEAD_FRAC_START = 1030
    stub.V5_EXTRA_ECON_START = 1094
    stub.OBS_EXTRA_LEAD_FRAC_DIM = 64
    stub.OBS_EXTRA_ECON_DIM = 8
    stub.OBS_EXTRA_DIM = 72
    stub.V5_NUM_TYPES = 51
    stub.V5_PTR_TYPE_START = 6
    stub.V5_NUM_PTR_TYPES = 14
    stub.V5_PLACE_TYPES = (3, 4, 5)
    stub.V5_ORACLE_FEAT_DIM = 17
    stub.V5_ORACLE_K_DEFAULT = 128
    stub.V5_MICRO_CELLS = 16
    stub.V5_PRIV_INTENT_OFFSET = 994
    stub.V5_PRIV_INTENT_DIM = 10
    stub.V5_COMBAT_TAIL_OFFSET = 1004
    stub.V5_COMBAT_PLAYER_DIM = 13
    stub.V5_P1_COMPACT_DIM = 46
    stub.V5_ACTION_NAMES = tuple(f"Act{i}" for i in range(51))
    stub.V5_MASK_VERSION = "stub"
    stub.GLOBAL_FEAT_DIM = 28
    stub.BLOON_HIST_DIM = 96
    stub.PLAYER_TOWERS_DIM = 288
    stub.V4_BASE_OBS_DIM = 994
    stub.V4_OBS_DIM = 1066
    stub.V4_SENT_HIST_OFFSET = 802
    stub.SPATIAL_CELLS = 1200
    stub.SPATIAL_W = 30
    stub.SPATIAL_H = 40
    stub.SPATIAL_WORDS = 19
    stub.SPATIAL_FEAT_DIM = 11
    stub.TICK_HZ = 20.0
    stub.VecOffsideEnv = object
    sys.modules["btdb_env"] = stub


_ensure_btdb_env()

from rl.train_v5 import check_kl_anchor_conv_steer_r13_dead_code
from scripts.eval_offside_farm_suite import (
    FAST_SUBSET_OPPONENTS,
    FAST_THRESHOLDS,
    GATE_BLOCK_TO_THRESHOLD_KEY,
    GATE_SPECS,
    GATE_THRESHOLDS,
    M3_FAST_LABELS,
    M3A_V4_FARMERS,
    M3B_V4_RUSHERS,
    M4_V5_GAUNTLET_FULL,
    M4_V5_TOP4_LABELS,
    M5_FORK_FAST_LABELS,
    M5_FORK_OPPONENTS_FULL,
    SEED_THRESHOLDS,
    TIER1_THRESHOLDS,
    TIER2_THRESHOLDS,
    GameTelemetryStore,
    build_pooled_fast_subset_summary,
    evaluate_all_gates,
    format_gate_target,
    render_gate_thresholds_table_md,
    render_markdown_scorecard,
    summarize_telemetry,
)
from scripts.eval_verdict_utils import (
    attacker_wrs_from_defender_wrs,
    compute_matched_tail_drift,
    evaluate_dual_layer_verdict,
    evaluate_portfolio_verdict,
    evaluate_single_policy_verdict,
    summarize_multiseed_exploiters,
)


def _make_store(
    n_games: int,
    *,
    max_20: int,
    early_farm: bool = True,
    max_farms: int = 2,
    farm_places: int = 2,
    upg_farm_p1: int = 4,
    rounds: int = 19,
    max_30: int = 1,
    outcome: int = 1,
) -> GameTelemetryStore:
    st = GameTelemetryStore.allocate(n_games)
    st.outcomes[:] = int(outcome)
    st.rounds[:] = int(rounds)
    st.early_farm[:] = bool(early_farm)
    st.max_farms[:] = int(max_farms)
    st.farm_places[:] = int(farm_places)
    st.max_20[:] = int(max_20)
    st.max_30[:] = int(max_30)
    st.upg_farm_p1[:] = int(upg_farm_p1)
    st.first_20_round[:] = 7 if max_20 >= 1 else -1
    return st


def _make_synthetic_full_report(
    *,
    gauntlet_macro_wr: float = 95.0,
    gauntlet_worst_wr: float = 80.0,
    m5_c3_wr: float = 65.0,
    m5_mean_skew: float = 5.5,
    m4_max_skew: float = 7.5,
) -> Dict[str, Any]:
    telem = {
        "games": 9800,
        "early_farm_pct": 95.0,
        "farm_pct": 99.0,
        "max_farms": 2.5,
        "farm_places": 2.5,
        "max_20_plus": 2.30,
        "conv_ratio": 0.85,
        "conv_ratio_pooled": 0.85,
        "upg_farm_p1": 4.80,
        "mean_first_20_round_r8": 7.20,
        "mean_second_20_round_r12": 10.50,
        "peak_30_plus_r18": 1.60,
        "peak_42_brf_r22": 0.60,
        "net_new_42_brf": 0.25,
        "farm_sell_to_defend_pct": 55.0,
        "farm_sell_to_defend_converted": 55,
        "farm_sell_to_defend_events": 100,
        "p_place_farm_r1_4_pct": 12.5,
        "pf_legal_steps_r1_4": 1000,
        "smfc_per_g": 0.80,
        "gz_per_g": 0.50,
        "avg_round": 21.0,
        "r18_pct": 70.0,
        "r22_pct": 35.0,
        "r25_pct": 15.0,
    }
    bot_rec = {
        "games": 400,
        "wdl": "360-0-40",
        "wr_pct": 90.0,
        "wilson_ci95_pct": [86.6, 92.6],
        "boot_ci95_pct": [87.0, 93.0],
        "telemetry": dict(telem),
    }
    modules = {
        "m1_farming_telemetry": {
            "pooled_full_games": dict(telem),
            "self_play": {
                "games": 200,
                "wdl": "100-0-100",
                "p0_wr_pct": 50.0,
                "p1_wr_pct": 50.0,
                "seat_skew_pp": 0.0,
                "telemetry": dict(telem),
            },
            "by_module": {"M1_SelfPlay": dict(telem)},
        },
        "m2_bot_combat": {
            "dfa_ref": dict(bot_rec),
            "r13_punisher": dict(bot_rec),
            "gauntlet_10bot": {
                "games": 2000,
                "wdl": "1900-0-100",
                "wr_pct": gauntlet_macro_wr,
                "macro_wr_pct": gauntlet_macro_wr,
                "wilson_ci95_pct": [93.9, 95.9],
                "boot_ci95_pct": [94.0, 96.0],
                "worst_bot": "Grandmaster",
                "worst_bot_wr_pct": gauntlet_worst_wr,
                "best_bot": "Aggressive",
                "best_bot_wr_pct": 100.0,
                "telemetry": dict(telem),
                "per_bot": {"Grandmaster": {"wr_pct": gauntlet_worst_wr}},
            },
        },
        "m3_v4_suite": {
            "v4_farmers_mean_score_pct": 85.0,
            "v4_rushers_mean_score_pct": 80.0,
            "mean_abs_seat_skew_pp": 2.0,
            "matches": {
                "v4_macro_v1": {
                    "group": "v4_farmers",
                    "games": 400,
                    "wdl": "340-0-60",
                    "score_pct": 85.0,
                    "paired_ci95_pct": [81.0, 89.0],
                    "as_p0_wr_pct": 86.0,
                    "as_p1_wr_pct": 84.0,
                    "seat_skew_pp": 2.0,
                    "opp_farm_pct": 95.0,
                    "telemetry": dict(telem),
                },
                "c3_t128_fork25": {
                    "group": "v4_rushers",
                    "games": 400,
                    "wdl": "320-0-80",
                    "score_pct": 80.0,
                    "paired_ci95_pct": [76.0, 84.0],
                    "as_p0_wr_pct": 81.0,
                    "as_p1_wr_pct": 79.0,
                    "seat_skew_pp": 2.0,
                    "opp_farm_pct": 0.0,
                    "telemetry": dict(telem),
                },
            },
        },
        "m4_v5_gauntlet": {
            "mean_score_pct": 70.0,
            "worst_member": "exp_r17a_self",
            "worst_member_score_pct": 55.0,
            "max_abs_seat_skew_pp": m4_max_skew,
            "pooled_farmed_vs_zero_farm": {
                "farmed": {
                    "games": 3600,
                    "share_pct": 90.0,
                    "wdl": "2520-0-1080",
                    "wr_pct": 70.0,
                    "wilson_ci95_pct": [68.5, 71.5],
                },
                "zero_farm": {
                    "games": 400,
                    "share_pct": 10.0,
                    "wdl": "280-0-120",
                    "wr_pct": 70.0,
                    "wilson_ci95_pct": [65.3, 74.3],
                },
            },
            "matches": {
                "exp_r17a_self": {
                    "games": 400,
                    "wdl": "280-0-120",
                    "score_pct": 70.0,
                    "paired_ci95_pct": [65.0, 75.0],
                    "seat_skew_pp": m4_max_skew,
                    "telemetry": dict(telem),
                    "farmed_vs_zero_farm": {
                        "farmed": {"games": 360, "wr_pct": 70.0},
                        "zero_farm": {"games": 40, "wr_pct": 70.0},
                    },
                }
            },
        },
        "m5_late_forks": {
            "n_snaps": 200,
            "mirror_balanced_pairs": 100,
            "stratum_counts": {"R16-R20": 100, "R21-R28": 100},
            "mean_abs_seat_skew_pp": m5_mean_skew,
            "opponents": {
                "v5_randlock_anchor": {
                    "opp_arch": "v5",
                    "role": "primary",
                    "games": 400,
                    "wdl": "280-0-120",
                    "score_pct": 70.0,
                    "paired_ci95_pct": [65.0, 75.0],
                    "seat_skew_pp": m5_mean_skew,
                    "telemetry": dict(telem),
                },
                "c3_t256_fork25": {
                    "opp_arch": "v4_spatial",
                    "role": "primary",
                    "games": 400,
                    "wdl": "260-0-140",
                    "score_pct": m5_c3_wr,
                    "paired_ci95_pct": [60.0, 70.0],
                    "seat_skew_pp": m5_mean_skew,
                    "telemetry": dict(telem),
                },
                "r16_s6_counter_b": {
                    "opp_arch": "v5",
                    "role": "reference",
                    "games": 400,
                    "wdl": "240-0-160",
                    "score_pct": 60.0,
                    "paired_ci95_pct": [55.0, 65.0],
                    "seat_skew_pp": m5_mean_skew,
                    "telemetry": dict(telem),
                },
            },
        },
    }
    gates = evaluate_all_gates("full", modules)
    return {
        "schema": "v5_offside_farm_acceptance_v1",
        "elapsed_s": 10.0,
        "env": {
            "offside_sim_hash": "deadbeef",
            "sim_physics_version": "test",
            "mask_version": "test",
            "device": "cpu",
            "dtype": "torch.float32",
        },
        "config": {
            "tier": "full",
            "sim2real": True,
            "greedy": False,
            "seed": 1,
            "boot_resamples": 100,
            "games_override": None,
        },
        "policy": {
            "label": "test_policy",
            "path": "test.pt",
            "update": 750,
            "spatial_arch": "oracle_ptr",
            "tower_encoder_mode": "decoupled",
            "obs_dim": 1102,
            "has_ep_locked_feature": False,
            "map_summary_dim": 48,
            "wait1_only": True,
            "disable_reserve": True,
            "forbid_subbrf_farm_p2": False,
            "actor_place_farm_bias": {
                "bias_place_farm": 0.0,
                "rank_place_farm": 1,
                "num_types": 51,
                "bias_min": -1.0,
                "bias_max": 1.0,
            },
        },
        "gates": gates,
        "modules": modules,
    }


class TestDefect4SingleSourceThresholds(unittest.TestCase):
    def test_single_source_objects_and_spec_key_bijection(self) -> None:
        self.assertIs(GATE_THRESHOLDS["seed"], SEED_THRESHOLDS)
        self.assertIs(GATE_THRESHOLDS["fast"], FAST_THRESHOLDS)
        self.assertIs(GATE_THRESHOLDS["tier1_pass"], TIER1_THRESHOLDS)
        self.assertIs(GATE_THRESHOLDS["tier2_stretch"], TIER2_THRESHOLDS)

        for tier_key, specs in GATE_SPECS.items():
            spec_keys = [s.key for s in specs]
            self.assertEqual(len(spec_keys), len(set(spec_keys)), f"Duplicate keys in GATE_SPECS[{tier_key}]")
            self.assertEqual(set(spec_keys), set(GATE_THRESHOLDS[tier_key].keys()))

        # Canonical reconciled Tier-1 values (resolving old doc mismatch: 90/75, 60, 6pp vs 85/70, 75, 8pp)
        self.assertEqual(TIER1_THRESHOLDS["gauntlet_macro_wr_min"], 90.0)
        self.assertEqual(TIER1_THRESHOLDS["gauntlet_worst_bot_wr_min"], 75.0)
        self.assertEqual(TIER1_THRESHOLDS["m5_c3_t256_wr_min"], 60.0)
        self.assertEqual(TIER1_THRESHOLDS["m5_mean_abs_seat_skew_max"], 6.0)
        self.assertEqual(TIER1_THRESHOLDS["m4_max_abs_seat_skew_max"], 8.0)

    def test_evaluator_dicts_and_rendered_markdown_match_zero_mismatches(self) -> None:
        report = _make_synthetic_full_report()
        md = render_markdown_scorecard(report)

        # Parse every gate section table in rendered Markdown and verify exact 1-to-1 match with GATE_THRESHOLDS
        section_map = {
            "Seed Gate": "seed_gate",
            "Fast Training-Loop Stop-Gate": "fast_stop_gate",
            "Tier-1 PASS Gate": "tier1_pass",
            "Tier-2 STRETCH Gate": "tier2_stretch",
        }
        for title, gkey in section_map.items():
            th_key = GATE_BLOCK_TO_THRESHOLD_KEY[gkey]
            th_dict = GATE_THRESHOLDS[th_key]
            checks = report["gates"][gkey]["checks"]
            self.assertEqual(len(checks), len(GATE_SPECS[th_key]))

            header_pat = rf"### {re.escape(title)}:.*?\n\n\| Gate \| Actual \| Target \| Status \|\n\| :--- \| ---: \| ---: \| :---: \|\n(.*?)\n\n"
            m = re.search(header_pat, md, flags=re.DOTALL)
            self.assertIsNotNone(m, f"Missing Markdown gate table for {title}")
            rows = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]
            self.assertEqual(len(rows), len(checks))

            for row_md, check, spec in zip(rows, checks, GATE_SPECS[th_key]):
                # Split on unescaped pipe characters
                cols = [c.strip() for c in re.split(r"(?<!\\)\|", row_md.strip("|"))]
                self.assertEqual(len(cols), 4)
                rendered_name, _rendered_actual, rendered_target, _rendered_status = cols
                expected_target = format_gate_target(spec.op, th_dict[spec.key], spec.unit)
                self.assertEqual(check["key"], spec.key)
                self.assertEqual(check["threshold"], round(float(th_dict[spec.key]), 3))
                self.assertEqual(check["target_str"], expected_target)
                self.assertEqual(rendered_target, expected_target)
                self.assertEqual(rendered_name.replace("\\|", "|"), spec.name)

        # Also verify standalone threshold reference tables match TIER1_THRESHOLDS / TIER2_THRESHOLDS
        for tier_key in ("tier1_pass", "tier2_stretch"):
            tbl_md = render_gate_thresholds_table_md(tier_key)
            for spec in GATE_SPECS[tier_key]:
                expected_target = format_gate_target(spec.op, GATE_THRESHOLDS[tier_key][spec.key], spec.unit)
                self.assertIn(f"`{spec.key}` | `{expected_target}`", tbl_md)

    def test_reconciled_tier1_boundary_pass_fail(self) -> None:
        # Just below reconciled Tier-1 thresholds -> FAIL
        rep_fail = _make_synthetic_full_report(
            gauntlet_macro_wr=89.9,   # < 90.0 (would have falsely passed 85.0!)
            gauntlet_worst_wr=74.9,   # < 75.0 (would have falsely passed 70.0!)
            m5_c3_wr=59.9,            # < 60.0
            m5_mean_skew=6.1,         # > 6.0  (would have falsely passed 8.0!)
        )
        t1_by_key = {c["key"]: c for c in rep_fail["gates"]["tier1_pass"]["checks"]}
        self.assertFalse(t1_by_key["gauntlet_macro_wr_min"]["passed"])
        self.assertFalse(t1_by_key["gauntlet_worst_bot_wr_min"]["passed"])
        self.assertFalse(t1_by_key["m5_c3_t256_wr_min"]["passed"])
        self.assertFalse(t1_by_key["m5_mean_abs_seat_skew_max"]["passed"])

        # Exactly at reconciled Tier-1 thresholds -> PASS (including m5_c3=60.0 which old doc wrongly listed as 75%)
        rep_pass = _make_synthetic_full_report(
            gauntlet_macro_wr=90.0,
            gauntlet_worst_wr=75.0,
            m5_c3_wr=60.0,
            m5_mean_skew=6.0,
        )
        t1_pass_by_key = {c["key"]: c for c in rep_pass["gates"]["tier1_pass"]["checks"]}
        self.assertTrue(t1_pass_by_key["gauntlet_macro_wr_min"]["passed"])
        self.assertTrue(t1_pass_by_key["gauntlet_worst_bot_wr_min"]["passed"])
        self.assertTrue(t1_pass_by_key["m5_c3_t256_wr_min"]["passed"])
        self.assertTrue(t1_pass_by_key["m5_mean_abs_seat_skew_max"]["passed"])


class TestDefect2PooledFastSubsetAndMatchedTailDrift(unittest.TestCase):
    def test_pooled_fast_subset_strictly_filters_exact_fast_opponents(self) -> None:
        # Fast-subset opponents all have max_20 = 2; non-fast opponents all have max_20 = 9 (deliberate poison)
        st_sp = _make_store(20, max_20=2, upg_farm_p1=4)
        st_dfa = _make_store(40, max_20=2, upg_farm_p1=4)
        st_r13 = _make_store(40, max_20=2, upg_farm_p1=4)

        m3_stores: Dict[str, GameTelemetryStore] = {}
        m3_matches: Dict[str, Dict[str, Any]] = {}
        for spec in list(M3A_V4_FARMERS) + list(M3B_V4_RUSHERS):
            lbl = spec["label"]
            is_fast = lbl in M3_FAST_LABELS
            m3_stores[lbl] = _make_store(40, max_20=(2 if is_fast else 9), upg_farm_p1=(4 if is_fast else 12))
            m3_matches[lbl] = {"score_pct": 82.0 if is_fast else 10.0}

        m4_stores: Dict[str, GameTelemetryStore] = {}
        m4_matches: Dict[str, Dict[str, Any]] = {}
        for spec in M4_V5_GAUNTLET_FULL:
            lbl = spec["label"]
            is_fast = lbl in M4_V5_TOP4_LABELS
            m4_stores[lbl] = _make_store(40, max_20=(2 if is_fast else 9), upg_farm_p1=(4 if is_fast else 12))
            m4_matches[lbl] = {"score_pct": 75.0 if is_fast else 5.0}

        m5_opponents = {
            spec["label"]: {
                "score_pct": 72.0 if spec["label"] in M5_FORK_FAST_LABELS else 15.0,
                "wdl": "288-0-112",
                "games": 400,
                "seat_skew_pp": 1.0,
                "telemetry": {"games": 400, "avg_round": 24.0},
            }
            for spec in M5_FORK_OPPONENTS_FULL
        }

        summary = build_pooled_fast_subset_summary(
            st_sp=st_sp,
            st_dfa=st_dfa,
            st_r13=st_r13,
            m3_stores_by_label=m3_stores,
            m4_stores_by_label=m4_stores,
            res_dfa={"wr_pct": 98.0},
            res_r13={"wr_pct": 96.0},
            m3_matches=m3_matches,
            m4_matches=m4_matches,
            m5_opponents=m5_opponents,
        )

        # Exact fast-subset game count: 20 (SP) + 40 (Dfa) + 40 (R13) + 2*40 (M3 fast) + 4*40 (M4 top-4) = 340
        self.assertEqual(summary["subset_tier"], "fast")
        self.assertEqual(summary["full_game_matchups"], 9)
        self.assertEqual(summary["games"], 340)
        # Zero contamination from poisoned max_20=9 non-fast opponents!
        self.assertAlmostEqual(summary["telemetry"]["max_20_plus"], 2.0, places=6)
        self.assertAlmostEqual(summary["telemetry"]["upg_farm_p1"], 4.0, places=6)
        self.assertEqual(set(summary["m3_v4_suite"].keys()), set(M3_FAST_LABELS))
        self.assertEqual(summary["m4_v5_top4"]["num_members"], 4)
        self.assertEqual(set(summary["m4_v5_top4"]["members"]), set(M4_V5_TOP4_LABELS))
        self.assertAlmostEqual(summary["m4_v5_top4"]["mean_score_pct"], 75.0, places=4)
        self.assertEqual(set(summary["m5_late_forks"].keys()), set(M5_FORK_FAST_LABELS))
        self.assertAlmostEqual(summary["m5_late_forks"]["v5_randlock_anchor"]["score_pct"], 72.0, places=4)
        self.assertEqual(summary["opponent_subset"]["m4_v5"], list(FAST_SUBSET_OPPONENTS["m4_v5"]))

    def test_compute_matched_tail_drift_fast_vs_full_and_unmatched_rejection(self) -> None:
        base_fast = {
            "config": {"tier": "fast"},
            "modules": {
                "m1_farming_telemetry": {
                    "pooled_full_games": {
                        "games": 900,
                        "max_20_plus": 1.25,
                        "early_farm_pct": 99.0,
                        "farm_pct": 100.0,
                        "conv_ratio": 0.72,
                        "upg_farm_p1": 3.50,
                        "mean_first_20_round_r8": 7.50,
                        "peak_30_plus_r18": 0.60,
                        "avg_round": 18.0,
                    }
                },
                "m2_bot_combat": {"dfa_ref": {"wr_pct": 96.0}, "r13_punisher": {"wr_pct": 94.0}},
                "m3_v4_suite": {"matches": {"v4_macro_v1": {"score_pct": 80.0}, "c3_t128_fork25": {"score_pct": 75.0}}},
                "m4_v5_gauntlet": {"mean_score_pct": 85.0},
                "m5_late_forks": {"opponents": {"v5_randlock_anchor": {"score_pct": 70.0}}},
            },
        }
        final_full_with_subset = {
            "config": {"tier": "full"},
            "modules": {
                "m1_farming_telemetry": {
                    # Full 9,800g pooled mean is deliberately very different (1.80) from fast subset (1.00)!
                    "pooled_full_games": {
                        "games": 9800,
                        "max_20_plus": 1.80,
                        "early_farm_pct": 99.5,
                        "farm_pct": 100.0,
                        "conv_ratio": 0.80,
                        "upg_farm_p1": 4.50,
                        "mean_first_20_round_r8": 7.00,
                        "peak_30_plus_r18": 0.90,
                        "avg_round": 21.0,
                    },
                    "pooled_fast_subset": {
                        "games": 3400,
                        "max_20_plus": 1.00,
                        "early_farm_pct": 98.0,
                        "farm_pct": 100.0,
                        "conv_ratio": 0.68,
                        "upg_farm_p1": 3.20,
                        "mean_first_20_round_r8": 7.80,
                        "peak_30_plus_r18": 0.55,
                        "avg_round": 17.5,
                    },
                },
                "m2_bot_combat": {"dfa_ref": {"wr_pct": 99.0}, "r13_punisher": {"wr_pct": 98.0}},
                "m3_v4_suite": {"matches": {"v4_macro_v1": {"score_pct": 85.0}, "c3_t128_fork25": {"score_pct": 78.0}}},
                "m4_v5_gauntlet": {"mean_score_pct": 92.0},
                "m5_late_forks": {"opponents": {"v5_randlock_anchor": {"score_pct": 76.0}}},
            },
            "pooled_fast_subset": {
                "subset_tier": "fast",
                "telemetry": {
                    "games": 3400,
                    "max_20_plus": 1.00,
                    "early_farm_pct": 98.0,
                    "farm_pct": 100.0,
                    "conv_ratio": 0.68,
                    "upg_farm_p1": 3.20,
                    "mean_first_20_round_r8": 7.80,
                    "peak_30_plus_r18": 0.55,
                    "avg_round": 17.5,
                },
                "m2_bot_combat": {"dfa_ref_wr_pct": 99.0, "r13_punisher_wr_pct": 98.0},
                "m3_v4_suite": {"v4_macro_v1": 85.0, "c3_t128_fork25": 78.0},
                "m4_v5_top4": {"mean_score_pct": 88.0},
                "m5_late_forks": {"v5_randlock_anchor": {"score_pct": 76.0}},
            },
        }

        # 1. Fast vs Full (with pooled_fast_subset) -> matched_tier="fast_subset", uses 1.00 (NOT 1.80!)
        drift = compute_matched_tail_drift(base_fast, final_full_with_subset)
        self.assertTrue(drift["matched"])
        self.assertEqual(drift["matched_tier"], "fast_subset")
        self.assertEqual(drift["baseline_games"], 900)
        self.assertEqual(drift["final_games"], 3400)
        self.assertAlmostEqual(drift["max_20_plus_baseline"], 1.25, places=4)
        self.assertAlmostEqual(drift["max_20_plus_final"], 1.00, places=4)
        self.assertAlmostEqual(drift["max_20_plus_delta"], -0.25, places=4)
        self.assertAlmostEqual(drift["max_20_plus_rel_drift_pct"], -20.0, places=2)
        # M4 compares fast top-4 (85.0) vs full's m4_v5_top4 (88.0), NOT full's 10-member 92.0!
        self.assertAlmostEqual(drift["matchup_deltas"]["m4_mean_wr_pct"]["delta"], 3.0, places=4)
        self.assertIsNone(drift["warning"])

        # 2. Full vs Full -> matched_tier="full", compares pooled_full_games (9800 vs 9800)
        drift_ff = compute_matched_tail_drift(final_full_with_subset, final_full_with_subset)
        self.assertTrue(drift_ff["matched"])
        self.assertEqual(drift_ff["matched_tier"], "full")
        self.assertEqual(drift_ff["baseline_games"], 9800)
        self.assertEqual(drift_ff["final_games"], 9800)
        self.assertAlmostEqual(drift_ff["max_20_plus_delta"], 0.0, places=4)

        # 3. Fast vs legacy Full (missing pooled_fast_subset) -> raises in strict mode, warns & flags in non-strict
        legacy_full = {
            "config": {"tier": "full"},
            "modules": {
                "m1_farming_telemetry": {
                    "pooled_full_games": dict(final_full_with_subset["modules"]["m1_farming_telemetry"]["pooled_full_games"])
                }
            },
        }
        with self.assertRaises(ValueError):
            compute_matched_tail_drift(base_fast, legacy_full, strict=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            drift_unmatched = compute_matched_tail_drift(base_fast, legacy_full, strict=False)
        self.assertFalse(drift_unmatched["matched"])
        self.assertEqual(drift_unmatched["matched_tier"], "unmatched_fast_vs_full")
        self.assertIsNotNone(drift_unmatched["warning"])
        self.assertGreaterEqual(len(caught), 1)


class TestDefect1KnownPoolAwareVerdicts(unittest.TestCase):
    def test_single_policy_fails_when_known_pool_exceeds_even_if_fresh_passes(self) -> None:
        known_pool = {
            "exp_farm17_self": 74.5,   # EXCEEDS 68.0%!
            "exp_farm17_cross": 52.0,
            "farm_s17_wB": 49.0,
        }
        fresh_3seed = {
            "seed_101": {"u250": 51.0, "u500": 61.5, "u750": 58.0},
            "seed_202": {"u250": 48.0, "u500": 59.0, "u750": 62.0},
            "seed_303": {"u250": 53.0, "u500": 60.0, "u750": 57.5},
        }
        v = evaluate_single_policy_verdict(
            policy_name="cand_main",
            known_pool_attacker_wrs=known_pool,
            fresh_exploiter_wrs=fresh_3seed,
            threshold=68.0,
            min_fresh_seeds=3,
        )
        self.assertFalse(v["passed"])
        self.assertEqual(v["status"], "FAIL")
        self.assertAlmostEqual(v["known_pool_max_wr"], 74.5, places=4)
        self.assertEqual(v["known_pool_worst_attacker"], "exp_farm17_self")
        self.assertFalse(v["known_pool_passed"])
        self.assertAlmostEqual(v["fresh_exploit_max_wr"], 62.0, places=4)
        self.assertTrue(v["fresh_exploit_passed"])
        self.assertAlmostEqual(v["effective_worst_attacker_wr"], 74.5, places=4)
        self.assertEqual(v["effective_worst_attacker_source"], "known_pool")
        self.assertEqual(v["multiseed_summary"]["num_seeds"], 3)
        self.assertAlmostEqual(
            v["multiseed_summary"]["mean_best_iterate_wr"],
            round((61.5 + 62.0 + 60.0) / 3.0, 4),
            places=4,
        )
        self.assertEqual(v["multiseed_summary"]["per_seed"]["seed_101"]["best_iterate"], "u500")
        self.assertEqual(len(v["known_pool_exceeding_threshold"]), 1)

    def test_single_policy_catches_peak_fresh_iterate_over_final_iterate(self) -> None:
        known_pool = attacker_wrs_from_defender_wrs({"opp_a": 55.0, "opp_b": 40.0})  # attacker WRs: 45, 60
        fresh_3seed = {
            "seed_1": {"u250": 55.0, "u500": 72.5, "u750": 60.0},  # peak at u500 > 68.0!
            "seed_2": {"u250": 50.0, "u500": 63.0, "u750": 61.0},
            "seed_3": {"u250": 49.0, "u500": 58.0, "u750": 64.0},
        }
        v = evaluate_single_policy_verdict(
            policy_name="cand_oscillating",
            known_pool_attacker_wrs=known_pool,
            fresh_exploiter_wrs=fresh_3seed,
            threshold=68.0,
            min_fresh_seeds=3,
        )
        self.assertFalse(v["passed"])
        self.assertTrue(v["known_pool_passed"])
        self.assertFalse(v["fresh_exploit_passed"])
        self.assertAlmostEqual(v["fresh_exploit_max_wr"], 72.5, places=4)
        self.assertAlmostEqual(v["effective_worst_attacker_wr"], 72.5, places=4)
        self.assertEqual(v["effective_worst_attacker_source"], "fresh_exploiter")
        self.assertEqual(v["effective_worst_attacker_name"], "seed_1:u500")

    def test_single_policy_passes_and_rejects_empty_known_pool(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_single_policy_verdict(
                known_pool_attacker_wrs={},
                fresh_exploiter_wrs={"s1": 55.0},
                threshold=68.0,
            )

        v = evaluate_single_policy_verdict(
            known_pool_attacker_wrs={"opp1": 0.61, "opp2": 0.54},
            fresh_exploiter_wrs={"s1": [0.52, 0.64], "s2": [0.55, 0.60], "s3": [0.58, 0.62]},
            threshold=0.68,
            wr_unit="frac",
            min_fresh_seeds=3,
        )
        self.assertTrue(v["passed"])
        self.assertAlmostEqual(v["effective_worst_attacker_wr"], 0.64, places=4)

        # Unit mismatch guard (passing pct value under frac unit raises ValueError)
        with self.assertRaises(ValueError):
            evaluate_single_policy_verdict(
                known_pool_attacker_wrs={"opp1": 61.0},
                fresh_exploiter_wrs={"s1": 0.55},
                threshold=0.68,
                wr_unit="frac",
            )

    def test_portfolio_verdict_matrix_weighting_and_known_pool_failure(self) -> None:
        weights = {"main_a": 0.6, "def_b": 0.4}
        # Attacker 'rush_king' crushes main_a (85%) and goes 55% vs def_b -> mixture = 0.6*85 + 0.4*55 = 73.0% > 68%!
        matrix = {
            "rush_king": {"main_a": 85.0, "def_b": 55.0},
            "macro_ace": {"main_a": 45.0, "def_b": 65.0},  # mixture = 53.0%
        }
        fresh_pass = {
            "s1": {"u300": 58.0, "u600": 63.0},
            "s2": {"u300": 61.0, "u600": 60.0},
            "s3": {"u300": 59.5, "u600": 62.5},
        }
        v_fail = evaluate_portfolio_verdict(
            portfolio_name="mix_v1",
            portfolio_weights=weights,
            known_pool_attacker_wrs=matrix,
            fresh_exploiter_wrs=fresh_pass,
            threshold=68.0,
            min_fresh_seeds=3,
        )
        self.assertFalse(v_fail["passed"])
        self.assertAlmostEqual(v_fail["per_attacker_known_pool_wrs"]["rush_king"], 73.0, places=4)
        self.assertAlmostEqual(v_fail["per_attacker_known_pool_wrs"]["macro_ace"], 53.0, places=4)
        self.assertAlmostEqual(v_fail["known_pool_max_wr"], 73.0, places=4)
        self.assertAlmostEqual(v_fail["effective_worst_attacker_wr"], 73.0, places=4)
        self.assertEqual(v_fail["effective_worst_attacker_source"], "known_pool")

        # Shift weight to 0.3 main_a / 0.7 def_b -> rush_king = 64.0%, macro_ace = 59.0% -> PASS!
        v_pass = evaluate_portfolio_verdict(
            portfolio_name="mix_v2",
            portfolio_weights={"main_a": 0.3, "def_b": 0.7},
            known_pool_attacker_wrs=matrix,
            fresh_exploiter_wrs=fresh_pass,
            threshold=68.0,
            min_fresh_seeds=3,
        )
        self.assertTrue(v_pass["passed"])
        self.assertAlmostEqual(v_pass["known_pool_max_wr"], 64.0, places=4)
        self.assertAlmostEqual(v_pass["fresh_exploit_max_wr"], 63.0, places=4)
        self.assertAlmostEqual(v_pass["effective_worst_attacker_wr"], 64.0, places=4)
        self.assertEqual(v_pass["support_size"], 2)

        # Missing active defender in matrix -> ValueError (never silently skip!)
        with self.assertRaises(ValueError):
            evaluate_portfolio_verdict(
                portfolio_weights=weights,
                known_pool_attacker_wrs={"rush_king": {"main_a": 50.0}},
                fresh_exploiter_wrs=fresh_pass,
            )


class TestDefect3TrainV5DeadCodeGuard(unittest.TestCase):
    def test_dead_code_warning_detection_cases(self) -> None:
        # Active dead-code cases: 0 < kl_anchor_max_round < 13 with cash_gate or conv_steer > 0
        for max_r, steer, cg in (
            (10, 1.5, True),
            (10, 1.5, False),
            (10, 0.0, True),
            (12, 0.5, False),
            (1, 1.0, True),
        ):
            is_dead, msg = check_kl_anchor_conv_steer_r13_dead_code(
                kl_anchor_max_round=max_r,
                kl_anchor_farm_conv_steer=steer,
                kl_anchor_conv_steer_cash_gate=cg,
                kl_anchor_enabled=True,
            )
            self.assertTrue(is_dead, f"Expected dead-code flag for max_r={max_r}, steer={steer}, cg={cg}")
            self.assertIsNotNone(msg)
            self.assertIn("[V5-KL-ANCHOR][WARN]", msg)
            self.assertIn(f"kl_anchor_max_round={max_r}", msg)

        # Clean non-dead-code cases
        for max_r, steer, cg, en in (
            (0, 1.5, True, True),     # uncapped rounds -> R13..18 active
            (13, 1.5, True, True),    # boundary R13 -> R13 active
            (18, 1.5, True, True),    # R13..18 fully active
            (10, 0.0, False, True),   # neither conv_steer nor cash_gate enabled
            (10, 1.5, True, False),   # KL anchor itself disabled
        ):
            is_dead, msg = check_kl_anchor_conv_steer_r13_dead_code(
                kl_anchor_max_round=max_r,
                kl_anchor_farm_conv_steer=steer,
                kl_anchor_conv_steer_cash_gate=cg,
                kl_anchor_enabled=en,
            )
            self.assertFalse(is_dead, f"Unexpected dead-code flag for max_r={max_r}, steer={steer}, cg={cg}, en={en}")
            self.assertIsNone(msg)

    def test_train_v5_wires_warning_and_metadata_and_py_compile(self) -> None:
        src = (REPO_ROOT / "rl" / "train_v5.py").read_text(encoding="utf-8")
        self.assertIn("[V5-KL-ANCHOR][WARN]", src)
        self.assertIn('rec["kl_anchor_conv_steer_r13_dead_code"] = True', src)
        self.assertIn('ckpt_meta["kl_anchor_conv_steer_r13_dead_code"] = True', src)
        self.assertIn('v5_payload["kl_anchor_conv_steer_r13_dead_code"] = True', src)

        for rel in (
            "scripts/eval_offside_farm_suite.py",
            "scripts/eval_verdict_utils.py",
            "rl/train_v5.py",
            "tests/test_council_audit_fixes.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


class TestCouncilStep4DualLayerVerdict(unittest.TestCase):
    """Tests widened Gate 2A / Gate 2B / Gate 4 dual-layer verdict evaluation."""

    def test_dual_layer_verdict_portfolio_matrix_and_missing_regime_guards(self) -> None:
        weights = {"main_a": 0.5, "def_b": 0.5}
        v = evaluate_dual_layer_verdict(
            policy_name="portfolio_v7",
            portfolio_weights=weights,
            known_offside={"off100_s3_rush": {"main_a": 72.0, "def_b": 56.0}},  # mix = 64.0
            known_mm24={"audit_s1_main_s18": {"main_a": 54.0, "def_b": 66.0}},  # mix = 60.0
            known_long4_42k={"long4_endurance": {"main_a": 78.0, "def_b": 64.0}},  # mix = 71.0 > 68!
            fresh_3seed_mm24={"s1": 60.0, "s2": 62.0, "s3": 61.0},
            fresh_3seed_offside={"s1": 59.0, "s2": 63.0, "s3": 60.0},
            gate2b_routes={
                "off100_s3_rush": {"mode": 0, "best_wr": 63.0},
                "off100_s1_main": {"mode": 0, "best_wr": 61.0},
                "long4_endurance_42k": {"mode": 0, "best_wr": 64.0},
            },
            gate4={
                "A_pre20": True,
                "R7": True,
                "BRF": True,
                "GZ": True,
                "mirror_r35_45": True,
                "live_obs_parity": {"max_live_obs_diff": 0.0, "mask_mismatches": 0},
            },
            threshold=68.0,
        )
        self.assertFalse(v["passed"])
        self.assertFalse(v["gate_2a_passed"])
        self.assertTrue(v["gate_2b_passed"])
        self.assertTrue(v["gate_4_passed"])
        self.assertAlmostEqual(v["effective_worst_attacker_wr"], 71.0, places=4)
        self.assertEqual(v["worst_regime"], "known_long4_42k")
        self.assertEqual(v["worst_attacker_name"], "long4_endurance")
        self.assertEqual(len(v["attackers_over_threshold"]), 1)

        # Missing required regime (known_long4_42k=None) MUST fail cleanly!
        v_miss = evaluate_dual_layer_verdict(
            policy_name="incomplete",
            known_offside={"off100_s3_rush": 60.0},
            known_mm24={"audit_s1_main_s18": 60.0},
            known_long4_42k=None,
            fresh_3seed_mm24={"s1": 60.0, "s2": 60.0, "s3": 60.0},
            fresh_3seed_offside={"s1": 60.0, "s2": 60.0, "s3": 60.0},
            gate2b_routes={
                "off100_s3_rush": 60.0,
                "off100_s1_main": 60.0,
                "long4_endurance_42k": 60.0,
            },
            gate4={
                "A_pre20": True,
                "R7": True,
                "BRF": True,
                "GZ": True,
                "mirror_r35_45": True,
                "live_obs_parity": {"max_live_obs_diff": 0.0, "mask_mismatches": 0},
            },
        )
        self.assertFalse(v_miss["passed"])
        self.assertFalse(v_miss["gate_2a_passed"])
        self.assertTrue(v_miss["gate_2a"]["per_regime"]["known_long4_42k"]["missing"])


if __name__ == "__main__":
    unittest.main()
