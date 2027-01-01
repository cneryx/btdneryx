"""
CPU-only unit tests for `scripts/build_portfolio_v2.py`:
  - Exact LP optimality (Rock-Paper-Scissors, asymmetric rusher/macro, large D=8,
    lexicographic tie-breaking, unit normalization).
  - Active constraints & infeasibility diagnostics (`min_m4_worst`, `min_dfa_ref`,
    `max_rusher_wr`, `max_single_weight`, exact concave `min_entropy`).
  - Geometric 66-map router builder & real CPU dry-load compatibility with
    `btdb_live.v5_adapter.V5LiveAgent` (including RAM deduplication & route switching).
  - Dual-Layer Verdict & strict-dominance comparison (`compare_portfolios_from_summaries`).
  - Real `--dry-run-from-v1` verification against `logs/portfolio_v1/summary.json`.
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_portfolio_v2 import (
    DEFAULT_LONG4_PLUS_BC,
    PORTFOLIO_V1_SUMMARY_REL,
    build_geometric_router_spec,
    compare_portfolios_from_summaries,
    load_all_map_geometries,
    main as cli_main,
    run_dry_run_from_v1,
    solve_route_minimax_lp,
)


class TestRouteMinimaxLP(unittest.TestCase):
    def test_rock_paper_scissors_exact_nash(self) -> None:
        # Attacker win rates M[d, a]: RPS payoff in [0, 1] -> Nash is uniform [1/3, 1/3, 1/3], v* = 0.5
        M = np.array([
            [0.5, 1.0, 0.0],
            [0.0, 0.5, 1.0],
            [1.0, 0.0, 0.5],
        ], dtype=np.float64)
        res = solve_route_minimax_lp(
            M,
            defender_names=["rock", "paper", "scissors"],
            attacker_names=["att_r", "att_p", "att_s"],
            wr_unit="frac",
            solver="numpy",
        )
        self.assertTrue(res["feasible"])
        self.assertAlmostEqual(res["minimax_attacker_wr"], 0.5, places=5)
        self.assertAlmostEqual(res["minimax_attacker_wr_pct"], 50.0, places=3)
        for d in ("rock", "paper", "scissors"):
            self.assertAlmostEqual(res["weights"][d], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(res["entropy"], math.log(3.0), places=5)
        self.assertAlmostEqual(res["effective_support"], 3.0, places=3)

    def test_asymmetric_rusher_macro_and_rusher_cap(self) -> None:
        # d0 weak vs rusher (0.80), strong vs macro (0.30)
        # d1 strong vs rusher (0.20), weak vs macro (0.70)
        # Unconstrained intersection: 0.8w + 0.2(1-w) = 0.3w + 0.7(1-w) => 0.6w + 0.2 = 0.7 - 0.4w => w = 0.5, v* = 0.50
        M = np.array([
            [0.80, 0.30],
            [0.20, 0.70],
        ], dtype=np.float64)
        unc = solve_route_minimax_lp(
            M,
            defender_names=["macro_def", "rush_def"],
            attacker_names=["rusher_a", "macro_a"],
            rusher_cols=["rusher_a"],
            macro_cols=["macro_a"],
            wr_unit="frac",
        )
        self.assertTrue(unc["feasible"])
        self.assertAlmostEqual(unc["weights"]["macro_def"], 0.5, places=5)
        self.assertAlmostEqual(unc["weights"]["rush_def"], 0.5, places=5)
        self.assertAlmostEqual(unc["minimax_attacker_wr"], 0.5, places=5)
        self.assertAlmostEqual(unc["worst_rusher_wr"], 0.5, places=5)

        # Now cap rusher WR <= 0.38: 0.2 + 0.6*w <= 0.38 => w <= 0.30
        # Optimal w = 0.30 -> rusher = 0.38, macro = 0.3*0.3 + 0.7*0.7 = 0.58
        capped = solve_route_minimax_lp(
            M,
            defender_names=["macro_def", "rush_def"],
            attacker_names=["rusher_a", "macro_a"],
            rusher_cols=[0],
            macro_cols=[1],
            max_rusher_wr=0.38,
            wr_unit="frac",
        )
        self.assertTrue(capped["feasible"])
        self.assertAlmostEqual(capped["weights"]["macro_def"], 0.30, places=5)
        self.assertAlmostEqual(capped["weights"]["rush_def"], 0.70, places=5)
        self.assertAlmostEqual(capped["worst_rusher_wr"], 0.38, places=5)
        self.assertAlmostEqual(capped["minimax_attacker_wr"], 0.58, places=5)
        self.assertEqual(capped["worst_attacker"], "macro_a")

    def test_lexicographic_tiebreak_prefers_lower_mean_and_rusher(self) -> None:
        # Both d0 and d1 achieve identical minimax v* = 0.60 against a_main,
        # but d1 crushes a_rush (0.10 vs 0.55) and a_other (0.20 vs 0.50).
        M = np.array([
            [0.60, 0.55, 0.50],
            [0.60, 0.10, 0.20],
        ], dtype=np.float64)
        res = solve_route_minimax_lp(
            M,
            defender_names=["d0_flat", "d1_strong"],
            attacker_names=["a_main", "a_rush", "a_other"],
            rusher_cols=["a_rush"],
            wr_unit="frac",
            lexicographic_tiebreak=True,
        )
        self.assertTrue(res["feasible"])
        self.assertAlmostEqual(res["minimax_attacker_wr"], 0.60, places=5)
        self.assertAlmostEqual(res["weights"]["d1_strong"], 1.0, places=5)
        self.assertAlmostEqual(res["worst_rusher_wr"], 0.10, places=5)
        self.assertTrue(res["diagnostics"]["stage2_tiebreak_applied"])

    def test_large_8_defender_25_attacker_simplex_scale(self) -> None:
        rng = np.random.default_rng(2027)
        M = rng.uniform(0.15, 0.85, size=(8, 25))
        res = solve_route_minimax_lp(M, wr_unit="frac", solver="numpy")
        self.assertTrue(res["feasible"])
        w = np.array(res["weights_array"], dtype=np.float64)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)
        self.assertGreaterEqual(float(w.min()), -1e-7)
        # Minimax must strictly beat or equal every pure defender and uniform
        pure_best = float(np.min(np.max(M, axis=1)))
        unif_val = float(np.max(M.mean(axis=0)))
        self.assertLessEqual(res["minimax_attacker_wr"], pure_best + 1e-6)
        self.assertLessEqual(res["minimax_attacker_wr"], unif_val + 1e-6)

    def test_pct_and_frac_unit_equivalence(self) -> None:
        M_frac = np.array([
            [0.72, 0.40, 0.55],
            [0.25, 0.68, 0.52],
            [0.45, 0.50, 0.60],
        ], dtype=np.float64)
        r_frac = solve_route_minimax_lp(M_frac, wr_unit="frac")
        r_pct = solve_route_minimax_lp(M_frac * 100.0, wr_unit="pct")
        self.assertTrue(r_frac["feasible"] and r_pct["feasible"])
        self.assertAlmostEqual(r_frac["minimax_attacker_wr_pct"], r_pct["minimax_attacker_wr_pct"], places=4)
        for d in r_frac["weights"]:
            self.assertAlmostEqual(r_frac["weights"][d], r_pct["weights"][d], places=5)


class TestConstraintsAndInfeasibility(unittest.TestCase):
    def test_min_m4_worst_active_and_infeasible(self) -> None:
        M = np.array([
            [0.50, 0.45],  # d0 strong vs attackers, weak M4 (0.72)
            [0.62, 0.58],  # d1 weaker vs attackers, strong M4 (0.88)
        ], dtype=np.float64)
        m4 = {"d0": 0.72, "d1": 0.88}
        dfa = {"d0": 0.99, "d1": 0.97}

        # Feasible: min_m4_worst = 0.80 => w_d1 >= 0.50
        ok_res = solve_route_minimax_lp(
            M,
            defender_names=["d0", "d1"],
            m4_worst_wr=m4,
            dfa_ref_wr=dfa,
            min_m4_worst=0.80,
            min_dfa_ref=0.975,
            wr_unit="frac",
        )
        self.assertTrue(ok_res["feasible"])
        self.assertAlmostEqual(ok_res["weights"]["d1"], 0.50, places=5)
        self.assertAlmostEqual(ok_res["expected_benchmarks"]["m4_worst_wr"], 0.80, places=4)
        self.assertGreaterEqual(ok_res["expected_benchmarks"]["dfa_ref_wr"], 0.975 - 1e-4)

        # Infeasible: min_m4_worst = 0.92 > max(0.72, 0.88)
        bad_res = solve_route_minimax_lp(
            M,
            defender_names=["d0", "d1"],
            m4_worst_wr=m4,
            min_m4_worst=0.92,
            wr_unit="frac",
        )
        self.assertFalse(bad_res["feasible"])
        self.assertEqual(bad_res["status"], "infeasible")
        self.assertIn("infeasibility_reason", bad_res["diagnostics"])

    def test_max_single_weight_active_and_infeasible(self) -> None:
        # d0 dominates d1 and d2 completely, so unconstrained gives w_d0 = 1.0
        M = np.array([
            [0.30, 0.30],
            [0.50, 0.45],
            [0.45, 0.55],
        ], dtype=np.float64)
        capped = solve_route_minimax_lp(
            M, defender_names=["d0", "d1", "d2"], max_single_weight=0.40, wr_unit="frac"
        )
        self.assertTrue(capped["feasible"])
        self.assertLessEqual(capped["max_weight"], 0.40001)
        self.assertAlmostEqual(capped["weights"]["d0"], 0.40, places=5)

        # Infeasible: 3 defenders * 0.25 = 0.75 < 1.0
        infeas = solve_route_minimax_lp(
            M, defender_names=["d0", "d1", "d2"], max_single_weight=0.25, wr_unit="frac"
        )
        self.assertFalse(infeas["feasible"])
        self.assertEqual(infeas["status"], "infeasible")

    def test_min_entropy_exact_feasible_and_infeasible(self) -> None:
        M = np.array([
            [0.30, 0.40, 0.35],
            [0.55, 0.48, 0.50],
            [0.65, 0.60, 0.58],
        ], dtype=np.float64)
        # Unconstrained chooses pure d0 (entropy = 0.0)
        unc = solve_route_minimax_lp(M, wr_unit="frac")
        self.assertAlmostEqual(unc["entropy"], 0.0, places=5)

        # Require H(w) >= 0.85 (feasible since log(3) = 1.0986)
        ent = solve_route_minimax_lp(M, min_entropy=0.85, wr_unit="frac")
        self.assertTrue(ent["feasible"])
        self.assertGreaterEqual(ent["entropy"], 0.85 - 1e-4)
        self.assertTrue(ent["diagnostics"]["entropy_constraint_active"])
        # Must strictly beat uniform [1/3, 1/3, 1/3] whose max attacker is (0.30+0.55+0.65)/3 = 0.50
        self.assertLess(ent["minimax_attacker_wr"], 0.50)

        # Impossible entropy > log(3)
        too_high = solve_route_minimax_lp(M, min_entropy=1.20, wr_unit="frac")
        self.assertFalse(too_high["feasible"])
        self.assertEqual(too_high["status"], "infeasible")

        # Entropy impossible inside constrained polytope (w_d0 >= 0.90 caps entropy < 0.40)
        poly_infeas = solve_route_minimax_lp(
            M,
            defender_names=["d0", "d1", "d2"],
            min_weights={"d0": 0.90, "d1": 0.0, "d2": 0.0},
            min_entropy=0.80,
            wr_unit="frac",
        )
        self.assertFalse(poly_infeas["feasible"])
        self.assertEqual(poly_infeas["status"], "infeasible")


class TestGeometricRouterAndLiveAdapter(unittest.TestCase):
    def test_66_map_geometries_exact(self) -> None:
        geoms = load_all_map_geometries()
        self.assertEqual(len(geoms), 66)
        self.assertIn("offside", geoms)
        self.assertAlmostEqual(geoms["offside"].rbs_s, 14.32, places=2)
        self.assertTrue(geoms["offside"].same_paths)
        self.assertEqual(geoms["offside"].num_ai_lanes, 1)

        # Disjoint dual-AI-lane vs crossing dual-AI-lane
        self.assertEqual(geoms["indoor_pools"].num_ai_lanes, 2)
        self.assertGreater(geoms["indoor_pools"].ai_sep_min, 100.0)
        self.assertEqual(geoms["off_piste"].num_ai_lanes, 2)
        self.assertAlmostEqual(geoms["off_piste"].ai_sep_min, 0.0, places=3)

        # Longest endurance map
        self.assertAlmostEqual(geoms["bloon_circles"].rbs_s, 33.1, places=2)
        self.assertTrue(geoms["bloon_circles"].same_paths)

    def test_geometric_rbs_threshold_and_v5_live_agent_cpu_dry_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_router = Path(tmpdir) / "deploy_router_portfolio_v2_test.json"
            payload = build_geometric_router_spec(
                offside_weights={"s16": 0.45, "s18": 0.25, "s19": 0.30},
                default_weights={"s16": 0.64, "s17": 0.16, "s18": 0.20},
                long_endurance_weights={"s19": 1.0},
                dual_lane_weights={"main_c11": 1.0},
                long_rbs_threshold=25.0,
                explicit_long_maps=DEFAULT_LONG4_PLUS_BC,
                explicit_overrides={"wizard_s_keep": {"s16": 1.0}},
                inspect_checkpoints=True,
                out_path=out_router,
            )
            self.assertEqual(payload["schema"], "v5_deploy_router_v1")
            self.assertEqual(payload["routing_policy"]["num_total_maps_audited"], 66)
            exact_routes = set(payload["routing_policy"]["exact_map_routes"])
            # Disjoint dual-lane rule picks indoor_pools, NOT crossing-lane off_piste
            self.assertIn("indoor_pools", exact_routes)
            self.assertNotIn("off_piste", exact_routes)
            # RBS >= 25.0 + explicit Long-4 picks vortex, mondrian, race_track, marsh, bloon_circles, battle_park, interchange, shapes
            for m in ("vortex", "mondrian", "race_track", "marsh", "bloon_circles", "battle_park"):
                self.assertIn(m, exact_routes)
            # Every route sums to 1.0 exactly
            for r_key, r_node in payload["routes"].items():
                self.assertAlmostEqual(sum(r_node["weights"].values()), 1.0, places=6, msg=f"route={r_key}")

            # CPU dry-load directly into V5LiveAgent & test route switches + RAM deduplication
            from btdb_live.state_tracker import LiveStateTracker
            from btdb_live.v5_adapter import V5LiveAgent

            agent = V5LiveAgent(
                router_json=str(out_router),
                map_slug="offside",
                device="cpu",
                deterministic=True,
                seed=1234,
            )
            self.assertTrue(agent.is_router)
            # 5 unique checkpoints: s16, s17, s18, s19, main_c11
            self.assertEqual(agent.num_unique_loaded_models, 5)
            self.assertEqual(agent.active_route, "offside")
            self.assertEqual(len(agent.member_names), 3)

            agent.set_map("indoor_pools")
            self.assertEqual(agent.active_route, "indoor_pools")
            self.assertEqual(agent.member_names, ["main_c11"])

            agent.set_map("bloon_circles")
            self.assertEqual(agent.active_route, "bloon_circles")
            self.assertEqual(agent.member_names, ["main_s19_search_v7"])

            agent.set_map("wizard_s_keep")
            self.assertEqual(agent.active_route, "wizard_s_keep")
            self.assertEqual(agent.member_names, ["main_s16_search_v4"])

            # off_piste and a_game must fall back cleanly to 'default'
            agent.set_map("off_piste")
            self.assertEqual(agent.active_route, "default")
            self.assertEqual(len(agent.member_names), 3)

            # 1-tick synthetic CPU inference check on offside
            agent.set_map("offside")
            tracker = LiveStateTracker(specs=agent.specs)
            decoded, obs_np, type_mask = agent.step_live(tracker, deterministic=True)
            self.assertEqual(obs_np.shape, (1102,))
            self.assertEqual(type_mask.shape, (52,))
            self.assertGreaterEqual(decoded.act_type, 0)
            self.assertLess(decoded.act_type, 52)


class TestPortfolioComparisonAndDominance(unittest.TestCase):
    def test_strict_dominance_promote_vs_hold_and_dual_layer_verdict(self) -> None:
        v1_path = REPO_ROOT / PORTFOLIO_V1_SUMMARY_REL
        v1_raw = json.loads(v1_path.read_text(encoding="utf-8"))

        # Candidate A: strictly dominates Portfolio v1 on G2A/G2B & TRAIN_R14 while passing all gates
        cand_dom = copy.deepcopy(v1_raw)
        cand_dom["dual_layer_verdict"]["gate_2a"]["per_regime"]["known_long4_42k"]["per_attacker_wrs"]["redteam_long4_endurance_s19"] = 61.5
        cand_dom["dual_layer_verdict"]["gate_2b"]["per_route"]["long4_endurance_42k"]["best_wr"] = 61.5
        cand_dom["scorecard"]["gate3_core_benchmarks"]["train_r14_wr_pct"] = 98.85

        # Candidate B: regresses OOD25 by -0.5pp -> MUST HOLD_V1
        cand_reg = copy.deepcopy(cand_dom)
        cand_reg["scorecard"]["gate3_core_benchmarks"]["ood25_wr_pct"] = 97.50

        # Candidate C: fails Gate 2A (>68% known attacker) -> caught by evaluate_dual_layer_verdict -> MUST HOLD_V1
        cand_fail = copy.deepcopy(cand_dom)
        cand_fail["dual_layer_verdict"]["gate_2a"]["per_regime"]["known_offside"]["per_attacker_wrs"]["audit_s1_main_s14"] = 70.5

        comp = compare_portfolios_from_summaries(
            portfolio_v1_summary=v1_raw,
            candidate_summaries={
                "Portfolio v2 (Dominating)": cand_dom,
                "Portfolio v2 (OOD Regressed)": cand_reg,
                "Portfolio v2 (G2A Fail)": cand_fail,
            },
        )
        self.assertTrue(comp["baseline"]["dual_layer_passed"])
        self.assertEqual(comp["dominance"]["Portfolio v2 (Dominating)"]["recommendation"], "PROMOTE_V2")
        self.assertTrue(comp["dominance"]["Portfolio v2 (Dominating)"]["strictly_dominates"])
        self.assertEqual(comp["dominance"]["Portfolio v2 (OOD Regressed)"]["recommendation"], "HOLD_V1")
        self.assertFalse(comp["dominance"]["Portfolio v2 (OOD Regressed)"]["strictly_dominates"])
        self.assertEqual(comp["dominance"]["Portfolio v2 (G2A Fail)"]["recommendation"], "HOLD_V1")
        self.assertFalse(comp["dominance"]["Portfolio v2 (G2A Fail)"]["gates_ok"])
        self.assertIn("Portfolio v1", comp["markdown"])
        self.assertIn("Portfolio v2 (Dominating)", comp["markdown"])
        self.assertIn("s19", comp["markdown"])


class TestDryRunFromV1(unittest.TestCase):
    def test_real_v1_dry_run_bit_exact_and_fast(self) -> None:
        res = run_dry_run_from_v1(inspect_checkpoints=False)
        self.assertLess(res["wall_s"], 2.0)
        self.assertTrue(res["v1_agreement"]["bit_exact_ok"])
        self.assertLess(res["v1_agreement"]["offside_unconstrained_abs_err_pp"], 1e-3)
        self.assertLess(res["v1_agreement"]["offside_antirush_abs_err_pp"], 1e-3)
        self.assertLess(res["v1_agreement"]["default_gate3_diverse_abs_err_pp"], 1e-3)

        # Verify exact Offside v1 anti-rush reproduction
        off_ar = res["offside_solutions"]["v1_antirush_repro"]
        self.assertAlmostEqual(off_ar["minimax_attacker_wr_pct"], 58.825, places=3)
        self.assertAlmostEqual(off_ar["weights"]["s16"], 0.45, places=4)
        self.assertAlmostEqual(off_ar["weights"]["s18"], 0.25, places=4)
        self.assertAlmostEqual(off_ar["weights"]["s19"], 0.30, places=4)

        # Verify s19-in-default sensitivity findings
        def_all4 = res["default_solutions"]["all4_with_s19_gate3"]
        self.assertTrue(def_all4["feasible"])
        self.assertAlmostEqual(def_all4["weights"].get("s19", 0.0), 0.0, places=4)
        self.assertAlmostEqual(def_all4["minimax_attacker_wr_pct"], 57.2384, places=3)

        def_cap50 = res["default_solutions"]["all4_with_s19_gate3_cap50"]
        self.assertTrue(def_cap50["feasible"])
        self.assertGreater(def_cap50["weights"].get("s19", 0.0), 0.30)
        self.assertLessEqual(def_cap50["max_weight"], 0.50001)
        self.assertGreaterEqual(def_cap50["expected_benchmarks"]["train_r14_wr"], 98.5 - 1e-3)
        self.assertGreaterEqual(def_cap50["expected_benchmarks"]["ood25_wr"], 97.5 - 1e-3)

        # Verify CLI --dry-run-from-v1 exits 0 cleanly
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--dry-run-from-v1"])
        self.assertEqual(rc, 0)
        self.assertIn("bit_exact_ok", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
