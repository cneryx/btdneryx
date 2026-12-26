"""Unit tests for scripts/viz_progression_dashboard.py (CPU-only)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import viz_progression_dashboard as viz  # noqa: E402


class TestVizProgressionDashboard(unittest.TestCase):
    """Comprehensive tests for data loaders, minimax LP, R14 extensibility, and PNG rendering."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.r8_dir = REPO_ROOT / "logs" / "v5_nash_psro_r8"
        cls.r11_dir = REPO_ROOT / "logs" / "r11_qre_psro"
        cls.r12_dir = REPO_ROOT / "logs" / "r12_qre_psro"
        cls.r13_dir = REPO_ROOT / "logs" / "r13_orthogonal"
        cls.charts_dir = REPO_ROOT / "docs" / "charts"

    def test_solve_deploy_minimax_lp_rps_exact(self) -> None:
        rps = np.array(
            [
                [0.5, 0.9, 0.1],
                [0.1, 0.5, 0.9],
                [0.9, 0.1, 0.5],
            ],
            dtype=np.float64,
        )
        v, w, eff = viz.solve_deploy_minimax_lp(rps)
        self.assertAlmostEqual(v, 0.5, places=6)
        self.assertAlmostEqual(eff, 3.0, places=5)
        for wi in w:
            self.assertAlmostEqual(float(wi), 1.0 / 3.0, places=5)

    def test_solve_deploy_minimax_matches_committed_r12_r13_jsons(self) -> None:
        cases = [
            (self.r12_dir / "psro" / "payoff_gen1_post_main_deploy_minimax.json", 56.7485, 1.9695),
            (self.r12_dir / "psro" / "payoff_gen1_end.json", 98.4425, 1.4208),
            (self.r13_dir / "payoff_post_main_deploy_minimax.json", 50.0000, 2.9722),
            (self.r13_dir / "payoff_end_deploy_minimax.json", 78.3534, 2.6260),
        ]
        for path, exp_wr, exp_eff in cases:
            wr, eff, weights = viz._compute_deploy_minimax_from_payoff(path)
            self.assertAlmostEqual(wr, exp_wr, places=2, msg=str(path))
            self.assertAlmostEqual(eff, exp_eff, places=2, msg=str(path))
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=4)

    def test_wilson_ci_bounds(self) -> None:
        lo, hi = viz.wilson_ci_pct(396.0, 400)
        self.assertGreater(lo, 97.0)
        self.assertLessEqual(hi, 100.0)
        self.assertLessEqual(lo, 99.0)
        self.assertGreaterEqual(hi, 99.0)

    def test_load_exploitability_trajectory_r8_to_r13(self) -> None:
        pts = viz.load_exploitability_trajectory(
            self.r8_dir, self.r11_dir, self.r12_dir, self.r13_dir, r14_dir=None
        )
        self.assertEqual(len(pts), 5)
        by_tag = {p.label.split("\n")[0]: p for p in pts}
        self.assertEqual(list(by_tag.keys()), ["R8", "R9", "R11", "R12", "R13"])

        self.assertAlmostEqual(by_tag["R8"].worst_exp_wr_pct, 98.50, places=2)
        self.assertAlmostEqual(by_tag["R9"].worst_exp_wr_pct, 76.625, places=2)
        self.assertAlmostEqual(by_tag["R11"].worst_exp_wr_pct, 99.668, places=2)
        self.assertAlmostEqual(by_tag["R12"].post_main_minimax_pct, 56.7485, places=2)
        self.assertAlmostEqual(by_tag["R12"].end_minimax_pct, 98.4425, places=2)
        self.assertAlmostEqual(by_tag["R12"].worst_exp_wr_pct, 99.359, places=2)

        self.assertAlmostEqual(by_tag["R13"].post_main_minimax_pct, 50.00, places=2)
        self.assertAlmostEqual(by_tag["R13"].post_main_eff_support, 2.972, places=2)
        self.assertAlmostEqual(by_tag["R13"].end_minimax_pct, 78.35, places=2)
        self.assertAlmostEqual(by_tag["R13"].end_eff_support, 2.626, places=2)
        self.assertAlmostEqual(by_tag["R13"].worst_exp_wr_pct, 99.29, places=2)
        self.assertAlmostEqual(by_tag["R13"].other_exp_wr_pct or 0.0, 90.09, places=2)

    def test_load_ood9_heatmap_data(self) -> None:
        ood = viz.load_ood9_heatmap_data(
            self.r13_dir, r12_dir=self.r12_dir, r11_dir=self.r11_dir, r14_dir=None
        )
        self.assertEqual(ood.models, viz.DEFAULT_COMPARE_MODELS)
        self.assertEqual(ood.maps, viz.OOD9_MAPS)
        self.assertEqual(ood.mean_matrix.shape, (6, 9))
        self.assertFalse(ood.includes_r14)

        i_gen = ood.models.index("r13_s1_gen")
        i_r12 = ood.models.index("r12_s2")
        j_bc = ood.maps.index("bloon_circles")
        self.assertAlmostEqual(float(ood.mean_matrix[i_gen, j_bc]), 18.0, places=1)
        self.assertAlmostEqual(float(ood.mean_matrix[i_r12, j_bc]), 2.0, places=1)
        self.assertAlmostEqual(ood.pooled_scores[i_gen], 84.11, places=2)
        self.assertAlmostEqual(ood.pooled_scores[i_r12], 84.22, places=2)

    def test_load_r13_portfolio_data(self) -> None:
        port = viz.load_r13_portfolio_data(self.r13_dir)
        self.assertEqual(len(port.ordered_labels), 15)
        self.assertEqual(port.matrix.shape, (15, 15))
        self.assertEqual(port.ordered_labels[:3], ["r13_s1_gen", "r13_s2_jugg", "r12_s1"])
        for i in range(15):
            self.assertTrue(np.isnan(port.matrix[i, i]))
        self.assertAlmostEqual(port.post_main_minimax_pct, 50.00, places=2)
        self.assertAlmostEqual(port.post_main_eff_support, 2.972, places=2)
        self.assertAlmostEqual(port.end_minimax_pct, 78.35, places=2)
        self.assertAlmostEqual(port.exp_self_vs_cross_pct, 84.50, places=2)
        self.assertAlmostEqual(sum(port.post_main_weights.values()), 1.0, places=3)
        self.assertAlmostEqual(sum(port.end_weights.values()), 1.0, places=3)

        rps_map = {(a, b): wr for a, b, wr in port.rps_edges}
        self.assertAlmostEqual(rps_map[("r13_s1_gen", "r12_s1")], 95.5, places=1)
        self.assertAlmostEqual(rps_map[("r12_s1", "r13_s2_jugg")], 98.375, places=2)
        self.assertAlmostEqual(rps_map[("r13_s2_jugg", "r13_s1_gen")], 88.25, places=2)

    def test_load_late_game_and_dfaref_data(self) -> None:
        lg = viz.load_late_game_and_dfaref_data(self.r13_dir, r14_dir=None)
        self.assertEqual(lg.models, viz.DEFAULT_COMPARE_MODELS)
        self.assertAlmostEqual(lg.dfa_scores["battle_park"]["r13_s1_gen"].score_pct, 92.0, places=1)
        self.assertAlmostEqual(lg.dfa_scores["battle_park"]["r12_s2"].score_pct, 14.0, places=1)
        self.assertAlmostEqual(lg.fork_scores["c3_t256_fork25"]["r13_s1_gen"].score_pct, 77.25, places=2)
        self.assertAlmostEqual(lg.fork_scores["v5_randlock_anchor"]["r13_s1_gen"].score_pct, 47.75, places=2)
        self.assertAlmostEqual(lg.suite_scores["3-HO V4 Mean"]["r13_s1_gen"].score_pct, 96.75, places=2)
        self.assertAlmostEqual(lg.suite_scores["10-Bot Gauntlet"]["r13_s3_tempo"].score_pct, 99.70, places=2)

        # Verify all CIs are ordered and within [0, 100]
        for bucket in (lg.dfa_scores, lg.fork_scores, lg.suite_scores):
            for grp, model_map in bucket.items():
                for mname, bp in model_map.items():
                    self.assertLessEqual(bp.ci_lo, bp.score_pct + 1e-6, f"{grp}/{mname}")
                    self.assertGreaterEqual(bp.ci_hi, bp.score_pct - 1e-6, f"{grp}/{mname}")
                    self.assertGreaterEqual(bp.ci_lo, 0.0)
                    self.assertLessEqual(bp.ci_hi, 100.0)

    def test_optional_r14_dir_missing_graceful_and_synthetic_r14_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1) Non-existent --r14-dir should gracefully skip R14
            pts_missing = viz.load_exploitability_trajectory(
                self.r8_dir, self.r11_dir, self.r12_dir, self.r13_dir, r14_dir=tmp / "nonexistent_r14"
            )
            self.assertEqual(len(pts_missing), 5)

            # 2) Synthetic complete R14 Gen 5 directory
            r14_fake = tmp / "r14_gen5"
            (r14_fake / "audit").mkdir(parents=True)
            (r14_fake / "stage2_summary.json").write_text(
                json.dumps(
                    {
                        "deploy_minimax_post_main": {
                            "minimax_attacker_wr_pct": 50.0,
                            "eff_support": 3.45,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (r14_fake / "stage3_summary.json").write_text(
                json.dumps(
                    {
                        "deploy_minimax_end": {
                            "minimax_attacker_wr_pct": 63.5,
                            "eff_support": 3.12,
                        },
                        "exploiters": {
                            "exp_r14_self": {"mixture_wr_pct": 66.8},
                            "exp_r14_cross": {"mixture_wr_pct": 64.2},
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Clone r13_s1_gen audit entry as a synthetic r14_s1_gen main
            r13_audit = json.loads((self.r13_dir / "audit" / "audit_summary.json").read_text(encoding="utf-8"))
            r14_m = json.loads(json.dumps(r13_audit["models"]["r13_s1_gen"]))
            r14_m["name"] = "r14_s1_gen"
            r14_m["ood9"]["combined_ood9_pct"] = 89.5
            r14_m["ood9"]["combined_ci95"] = [87.3, 91.4]
            r14_m["ood9"]["per_map"]["bloon_circles"]["gm_score"] = 52.0
            r14_m["ood9"]["per_map"]["bloon_circles"]["pf_score"] = 68.0
            (r14_fake / "audit" / "audit_summary.json").write_text(
                json.dumps({"models": {"r14_s1_gen": r14_m, "exp_r14_self": r14_m}}),
                encoding="utf-8",
            )

            out_tmp = tmp / "charts_out"
            rc = viz.main([
                "--r14-dir", str(r14_fake),
                "--out-dir", str(out_tmp),
                "--scale", "1",
            ])
            self.assertEqual(rc, 0)

            pts_r14 = viz.load_exploitability_trajectory(
                self.r8_dir, self.r11_dir, self.r12_dir, self.r13_dir, r14_dir=r14_fake
            )
            self.assertEqual(len(pts_r14), 6)
            self.assertIn("R14", pts_r14[-1].label)
            self.assertAlmostEqual(pts_r14[-1].worst_exp_wr_pct, 66.8, places=2)

            ood_r14 = viz.load_ood9_heatmap_data(self.r13_dir, r14_dir=r14_fake)
            self.assertTrue(ood_r14.includes_r14)
            self.assertIn("r14_s1_gen", ood_r14.models)
            self.assertNotIn("exp_r14_self", ood_r14.models)

            for fname in (
                "exploitability_trajectory.png",
                "ood9_map_heatmap.png",
                "r13_portfolio_matrix.png",
                "late_game_and_dfaref_progress.png",
            ):
                fp = out_tmp / fname
                self.assertTrue(fp.exists(), f"Missing {fname}")
                self.assertGreater(fp.stat().st_size, 15_000)
                with Image.open(fp) as im:
                    self.assertEqual(im.format, "PNG")
                    self.assertGreaterEqual(im.width, 1200)
                    self.assertGreaterEqual(im.height, 650)

    def test_committed_docs_charts_are_valid_high_res_pngs(self) -> None:
        expected = [
            "exploitability_trajectory.png",
            "ood9_map_heatmap.png",
            "r13_portfolio_matrix.png",
            "late_game_and_dfaref_progress.png",
        ]
        for fname in expected:
            fp = self.charts_dir / fname
            self.assertTrue(fp.exists(), f"Committed chart missing: {fp}")
            self.assertGreater(fp.stat().st_size, 50_000, f"Chart unexpectedly small: {fp}")
            with Image.open(fp) as im:
                self.assertEqual(im.format, "PNG")
                self.assertGreaterEqual(im.width, 1200)
                self.assertGreaterEqual(im.height, 650)
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                self.assertGreater(float(arr.std()), 15.0, f"Chart appears blank: {fp}")

    def test_no_raw_simulator_sps_mentions_in_dashboard_code(self) -> None:
        src = (SCRIPTS_DIR / "viz_progression_dashboard.py").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\bsps\b", src, flags=re.IGNORECASE))
        self.assertNotIn("steps/sec", src.lower())
        self.assertNotIn("steps per sec", src.lower())


if __name__ == "__main__":
    unittest.main()
