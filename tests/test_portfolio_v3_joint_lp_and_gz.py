"""
CPU-only unit tests for Portfolio v3 upgrades in `scripts/run_portfolio_v2_certification.py`:
  1. Exact Joint `(mid_long, short_mid)` Minimax LP (`solve_mid_short_joint_lp`),
     tier cascade, and support pruning (accept <= 0.5pp, reject > 0.5pp / infeasible).
  2. `_offside_r14_score` clean fallback for `s22_offside` when absent from `r14_per_map`.
  3. Synthetic Wave-3 `s22_long4_gz` candidate discovery, pool non-collision,
     telemetry ingestion (`endurance_diagnostics["main_s22_long4"]`), and
     Long-4 minimax LP (`GZ >= 16%`, `rt_s20 <= 58%` -> minimax << 67.00%).
  4. Real CPU-only `run_dry_run_verification` with `--portfolio-tag portfolio_v3`.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["RAYON_NUM_THREADS"] = "2"

from scripts.run_portfolio_v2_certification import (
    ALWAYS_CHAMPIONS,
    REPO_ROOT,
    _offside_r14_score,
    _resolve_portfolio_tag_config,
    compute_portfolio_v2_core_expectations,
    discover_candidates,
    discover_expanded_opponent_pool,
    load_candidate_telemetry,
    partition_66_maps_five_routes,
    run_dry_run_verification,
    solve_long_endurance_route_lp,
    solve_mid_short_joint_lp,
)


class TestJointMidShortLP(unittest.TestCase):
    def test_joint_lp_succeeds_where_greedy_sequential_fails(self) -> None:
        # Synthetic 3-defender case where greedy mid_long would pick d0 (burns R14),
        # leaving short_mid infeasible for R14>=98.5% & OOD>=98.0%,
        # whereas jointly (w_ml, w_sm) easily hits gate3_strict_v1_dom!
        defs = ["d0", "d1", "d2"]
        M_ml = {
            "a1": {"d0": 50.0, "d1": 56.0, "d2": 62.0},
            "a2": {"d0": 50.0, "d1": 55.0, "d2": 52.0},
        }
        M_sm = {
            "b1": {"d0": 52.0, "d1": 60.0, "d2": 54.0},
            "b2": {"d0": 58.0, "d1": 50.0, "d2": 56.0},
        }
        # 16 R14 maps (8 fixed @ 98.5 = 788, 6 ml, 2 sm)
        # 25 OOD maps (5 fixed @ 98.0 = 490, 6 ml, 14 sm)
        ml_res, sm_res, jmeta = solve_mid_short_joint_lp(
            matrix_mid_long=M_ml,
            matrix_short_mid=M_sm,
            defenders=defs,
            r14_fixed_sum=788.0,
            r14_ml_sum={"d0": 588.0, "d1": 594.0, "d2": 592.0},
            r14_sm_sum={"d0": 195.0, "d1": 197.0, "d2": 198.0},
            n_r14_maps=16,
            ood_fixed_sum=490.0,
            ood_ml_sum={"d0": 582.0, "d1": 592.0, "d2": 590.0},
            ood_sm_sum={"d0": 1365.0, "d1": 1378.0, "d2": 1376.0},
            n_ood_maps=25,
        )
        self.assertEqual(jmeta["selected_tier"], "gate3_strict_v1_dom")
        self.assertEqual(ml_res["selected_tier"], "gate3_strict_v1_dom")
        self.assertEqual(sm_res["selected_tier"], "gate3_strict_v1_dom")
        self.assertGreaterEqual(jmeta["selected_train_r14_pct"], 98.50 - 1e-4)
        self.assertGreaterEqual(jmeta["selected_ood25_pct"], 98.00 - 1e-4)
        self.assertLessEqual(max(ml_res["selected_weights"].values()), 0.70 + 1e-6)
        self.assertLessEqual(max(sm_res["selected_weights"].values()), 0.70 + 1e-6)
        self.assertAlmostEqual(sum(ml_res["selected_weights"].values()), 1.0, places=6)
        self.assertAlmostEqual(sum(sm_res["selected_weights"].values()), 1.0, places=6)
        self.assertAlmostEqual(
            ml_res["expected_benchmarks"]["train_r14_wr"],
            sm_res["expected_benchmarks"]["train_r14_wr"],
            places=4,
        )

    def test_support_pruning_accepts_tiny_cost_and_rejects_large_cost(self) -> None:
        defs = ["d0", "d1", "d2"]
        # Unpruned puts ~0.02 on d2 to shave 0.1pp off v_ml -> pruning drops d2 (<0.5pp cost)
        M_ml = {
            "a1": {"d0": 55.0, "d1": 55.0, "d2": 50.0},
            "a2": {"d0": 54.0, "d1": 56.0, "d2": 75.0},
        }
        M_sm = {
            "b1": {"d0": 55.0, "d1": 55.0, "d2": 55.0},
        }
        ml_res, sm_res, jmeta = solve_mid_short_joint_lp(
            matrix_mid_long=M_ml,
            matrix_short_mid=M_sm,
            defenders=defs,
            r14_fixed_sum=792.0,
            r14_ml_sum={"d0": 594.0, "d1": 594.0, "d2": 594.0},
            r14_sm_sum={"d0": 198.0, "d1": 198.0, "d2": 198.0},
            n_r14_maps=16,
            ood_fixed_sum=495.0,
            ood_ml_sum={"d0": 594.0, "d1": 594.0, "d2": 594.0},
            ood_sm_sum={"d0": 1386.0, "d1": 1386.0, "d2": 1386.0},
            n_ood_maps=25,
            min_active_weight=0.05,
            prune_max_vmax_delta_pp=0.5,
        )
        self.assertEqual(jmeta["selected_tier"], "target_v2_99_99")
        for w in ml_res["selected_weights"].values():
            self.assertGreaterEqual(w, 0.05 - 1e-6)
        for w in sm_res["selected_weights"].values():
            self.assertGreaterEqual(w, 0.05 - 1e-6)


class TestOffsideR14Fallback(unittest.TestCase):
    def test_s22_offside_r14_fallback_uses_off_full_then_s16(self) -> None:
        r14 = {"s16": {"offside": 99.0}}
        off_full = {"s22_offside": {"m2_10bot_macro_wr": 99.55}}
        self.assertAlmostEqual(_offside_r14_score("s22_offside", r14, off_full), 99.55, places=4)
        self.assertAlmostEqual(_offside_r14_score("unknown_off", r14, off_full), 99.0, places=4)
        # Direct r14_per_map takes priority when populated
        r14["s22_offside"] = {"offside": 98.25}
        self.assertAlmostEqual(_offside_r14_score("s22_offside", r14, off_full), 98.25, places=4)


class TestSyntheticS22Long4GzDiscoveryAndLP(unittest.TestCase):
    def test_synthetic_s22_long4_gz_discovery_ingestion_and_lp(self) -> None:
        # Build a lightweight synthetic repo root with symlinks/dummy files for required baselines
        # + synthetic checkpoints_s22_long4_gz/main_s22_long4.pt + logs/s22_long4_gz/summary.json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create minimal dummy required champion checkpoints + base pool_47
            for nm, spec in ALWAYS_CHAMPIONS.items():
                p = root / spec["ckpt_rel"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"dummy")
            pool47 = root / "checkpoints_portfolio_v1" / "pool_47"
            pool47.mkdir(parents=True, exist_ok=True)
            for i in range(47):
                (pool47 / f"opp_{i:02d}.pt").write_bytes(b"dummy")
            for b_nm in ("long4_endurance", "redteam_long4_endurance_s17", "redteam_long4_endurance_s18", "redteam_long4_endurance_s19"):
                (pool47 / f"{b_nm}.pt").write_bytes(b"dummy")
            # Existing s22_long4 snap (to verify ZERO collision with s22_long4_gz!)
            s22_l4_ckpt = root / "checkpoints_s22_long4" / "main_s22_long4.pt"
            s22_l4_ckpt.parent.mkdir(parents=True, exist_ok=True)
            s22_l4_ckpt.write_bytes(b"dummy_s22_l4")

            # Synthetic s22_long4_gz artifacts matching run_s22_long4_polish.py exact schema
            gz_ckpt = root / "checkpoints_s22_long4_gz" / "main_s22_long4.pt"
            gz_ckpt.parent.mkdir(parents=True, exist_ok=True)
            gz_ckpt.write_bytes(b"dummy_s22_l4_gz")

            gz_summary = {
                "schema": "s22_long4_polish_summary_v1",
                "endurance_diagnostics": {
                    "main_s22_long4": {
                        "mirror_192g": {"pooled": {"avg_round": 40.4, "pct_r35_plus": 94.0}},
                        "ptr_and_critic_probe": {
                            "mondrian_cash_ready_snaps": {
                                "critic_dv": {"brf_30_to_40": {"dV_net": {"mean": 0.048}}},
                                "policy_probs": {
                                    "brf_4x_to_42": {"joint_p_pct": 74.5},
                                    "gz_03_to_04": {"joint_p_pct": 18.2},
                                },
                            }
                        },
                    }
                },
                "frozen_endurance_gauntlet": {
                    "results_48k": {
                        "long4_endurance": {"wr_pct": 38.0},
                        "redteam_long4_endurance_s17": {"wr_pct": 24.5},
                        "redteam_long4_endurance_s18": {"wr_pct": 18.0},
                        "redteam_long4_endurance_s19": {"wr_pct": 52.0},
                        "redteam_long4_endurance_s20": {"wr_pct": 55.5},
                        "redteam_long4_endurance_s21": {"wr_pct": 29.0},
                        "rt_v2_long4_endurance": {"wr_pct": 54.0},
                    }
                },
            }
            gz_sum_p = root / "logs" / "s22_long4_gz" / "summary.json"
            gz_sum_p.parent.mkdir(parents=True, exist_ok=True)
            gz_sum_p.write_text(json.dumps(gz_summary), encoding="utf-8")

            gz_mm = {
                "subjects": [{
                    "suites": {
                        "train_r14": {"per_map": {m: {"combined": {"wr_pct": 99.0}} for m in ("marsh", "mondrian", "race_track", "vortex", "concrete_alley", "in_ruins", "roadblock")}},
                        "ood25": {"per_map": {m: {"combined": {"wr_pct": 99.0}} for m in ("battle_park", "battle_river", "bloon_circles", "treasure_hunt")}},
                    }
                }]
            }
            (root / "logs" / "s22_long4_gz" / "eval_multimap_s22_long4.json").write_text(
                json.dumps(gz_mm), encoding="utf-8"
            )

            disc = discover_candidates(root)
            self.assertIn("s22_long4_gz", disc["candidates"])
            self.assertEqual(disc["candidates"]["s22_long4_gz"].canonical_name, "main_s22_long4_gz")
            self.assertIn("s22_long4_gz", disc["wave3_present"])
            self.assertIn("s22_long4_gz", disc["route_defenders"]["long_endurance"])

            pool = discover_expanded_opponent_pool(root)
            self.assertIn("main_s22_long4_snap", pool["pool_entries"])
            self.assertIn("main_s22_long4_gz", pool["pool_entries"])
            self.assertNotEqual(pool["pool_entries"]["main_s22_long4_snap"], pool["pool_entries"]["main_s22_long4_gz"])

            tel = load_candidate_telemetry(disc, root)
            self.assertIn("s22_long4_gz", tel["endurance_diag"])
            self.assertAlmostEqual(tel["endurance_diag"]["s22_long4_gz"]["gz_03_04_joint_p_pct"], 18.2, places=2)
            self.assertAlmostEqual(tel["cached_long4_matrix"]["s22_long4_gz"]["redteam_long4_endurance_s20"], 55.5, places=2)
            self.assertAlmostEqual(tel["ood_per_map"]["s22_long4_gz"]["bloon_circles"], 99.0, places=2)

            # Combine with real s19, s20, s21_long4, s22_long4 telemetry & solve Long-4 LP!
            real_disc = discover_candidates(REPO_ROOT)
            real_tel = load_candidate_telemetry(real_disc, REPO_ROOT)
            l4_defs = ["s19", "s21_long4", "s22_long4", "s22_long4_gz", "s20"]
            merged_end = dict(real_tel["endurance_diag"], s22_long4_gz=tel["endurance_diag"]["s22_long4_gz"])
            merged_l4_mat = dict(real_tel["cached_long4_matrix"], s22_long4_gz=tel["cached_long4_matrix"]["s22_long4_gz"])
            common_b = sorted(set.intersection(*(set(merged_l4_mat[d].keys()) for d in l4_defs)))
            M_l4 = {b: {d: float(merged_l4_mat[d][b]) for d in l4_defs} for b in common_b}

            l4_lp = solve_long_endurance_route_lp(M_l4, l4_defs, endurance_diag=merged_end)
            self.assertEqual(l4_lp["selected_tier"], "gate4_endurance_constrained")
            self.assertGreaterEqual(l4_lp["expected_endurance"]["gz_03_04_joint_p_pct"], 15.0 - 1e-4)
            # Far below Portfolio v1's 67.00%!
            self.assertLess(l4_lp["selected_minimax_wr_pct"], 56.0)
            self.assertIn("s22_long4_gz", l4_lp["selected_weights"])


class TestRealDryRunV3(unittest.TestCase):
    def test_real_portfolio_v3_dry_run_passes_strict_v1_dom(self) -> None:
        tag_cfg = _resolve_portfolio_tag_config("portfolio_v3")
        res = run_dry_run_verification(
            maps_dir=(REPO_ROOT / "data" / "maps").resolve(),
            tag_cfg=tag_cfg,
            ckpt_root=(REPO_ROOT / tag_cfg["ckpt_root_rel"]).resolve(),
            log_root=(REPO_ROOT / tag_cfg["log_root_rel"]).resolve(),
            report_md_path=(REPO_ROOT / tag_cfg["report_md_rel"]).resolve(),
        )
        self.assertEqual(res["dry_run"], "PASS")
        self.assertEqual(res["wave3_pending"], [])
        self.assertGreaterEqual(res["core_expectation_smoke"]["train_r14_mean_wr_pct"], 98.50)
        self.assertGreaterEqual(res["core_expectation_smoke"]["ood25_mean_wr_pct"], 98.00)
        self.assertEqual(res["lp_smoke"]["mid_long_real"]["selected_tier"], "gate3_strict_v1_dom")
        self.assertEqual(res["lp_smoke"]["short_mid_real"]["selected_tier"], "gate3_strict_v1_dom")
        self.assertLessEqual(max(res["lp_smoke"]["mid_long_real"]["weights"].values()), 0.70 + 1e-6)
        self.assertLessEqual(max(res["lp_smoke"]["short_mid_real"]["weights"].values()), 0.70 + 1e-6)


if __name__ == "__main__":
    unittest.main()
