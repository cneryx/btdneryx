"""
R16 Stage 0 CPU-Only Unit Tests for Capped & Anchored Blended `train_meta` Solver
(`project_bounded_simplex` + `solve_capped_anchored_train_meta` in `rl/nash_psro.py`).

Run strictly on CPU:
  CUDA_VISIBLE_DEVICES="" .\\.venv\\Scripts\\python.exe -m unittest tests/test_r16_capped_train_meta.py -v
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.nash_psro import (
    project_bounded_simplex,
    solve_blended_train_meta,
    solve_capped_anchored_train_meta,
    solve_restricted_minimax_deploy,
)

R16_K10_POOL: List[str] = [
    "r15_s1_gen",
    "r15_s2_jugg",
    "r15_s3_tempo",
    "r15_s4_early",
    "exp_r15_cross",
    "exp_r15_self",
    "r14_s2_jugg",
    "r14_s3_tempo",
    "r12_s1",
    "exp_r14_end_diag",
]

R16_EXPLICIT_FLOORS: Dict[str, float] = {
    "r12_s1": 0.08,
    "exp_r15_self": 0.18,
    "r15_s4_early": 0.06,
    "exp_r14_end_diag": 0.05,
    "r15_s3_tempo": 0.05,
}


def _load_r15_end_matrix(path: Path) -> Tuple[np.ndarray, List[str], Dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [str(c["meta"]["label"]) for c in payload["checkpoints"]]
    k = len(names)
    M = np.full((k, k), 0.5, dtype=np.float64)
    mat = payload["h2h"]["matrix"]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                M[i, j] = float(mat[a][b]["wr_pct"]) / 100.0
    roles = {str(nm): str(r) for nm, r in payload["meta"]["roles"].items()}
    return M, names, roles


class TestR16CappedTrainMeta(unittest.TestCase):
    def test_project_bounded_simplex_edge_cases(self) -> None:
        # 1. Exact proportional preservation on unclamped coordinates
        w = np.array([0.70, 0.20, 0.08, 0.02], dtype=np.float64)
        lo = np.array([0.05, 0.05, 0.05, 0.10], dtype=np.float64)
        hi = np.array([0.40, 0.60, 0.60, 0.60], dtype=np.float64)
        x = project_bounded_simplex(w, lo, hi)
        self.assertAlmostEqual(float(np.sum(x)), 1.0, places=12)
        self.assertTrue(np.all(x >= lo - 1e-12))
        self.assertTrue(np.all(x <= hi + 1e-12))
        self.assertAlmostEqual(float(x[0]), 0.40, places=12)
        self.assertAlmostEqual(float(x[3]), 0.10, places=12)
        # Remaining 0.50 split proportionally 0.20 : 0.08 (5 : 2)
        self.assertAlmostEqual(float(x[1] / x[2]), 0.20 / 0.08, places=12)

        # 2. Cascading upper cap: capping coord 0 pushes coord 1 over its cap too
        w_casc = np.array([0.60, 0.35, 0.03, 0.02], dtype=np.float64)
        x_casc = project_bounded_simplex(w_casc, 0.02, 0.40)
        self.assertAlmostEqual(float(np.sum(x_casc)), 1.0, places=12)
        self.assertAlmostEqual(float(x_casc[0]), 0.40, places=12)
        self.assertAlmostEqual(float(x_casc[1]), 0.40, places=12)
        self.assertAlmostEqual(float(x_casc[2]), 0.12, places=12)
        self.assertAlmostEqual(float(x_casc[3]), 0.08, places=12)

        # 3. Tight floors: sum(lo) == 1.0 -> unique feasible point is lo
        lo_tight = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64)
        hi_loose = np.array([0.80, 0.80, 0.80, 0.80], dtype=np.float64)
        x_lo_tight = project_bounded_simplex([0.01, 0.01, 0.01, 0.97], lo_tight, hi_loose)
        np.testing.assert_allclose(x_lo_tight, lo_tight, atol=1e-12)
        self.assertAlmostEqual(float(np.sum(x_lo_tight)), 1.0, places=12)

        # 4. Tight caps: sum(hi) == 1.0 -> unique feasible point is hi
        lo_zero = np.zeros(4, dtype=np.float64)
        hi_tight = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        x_hi_tight = project_bounded_simplex([0.97, 0.01, 0.01, 0.01], lo_zero, hi_tight)
        np.testing.assert_allclose(x_hi_tight, hi_tight, atol=1e-12)
        self.assertAlmostEqual(float(np.sum(x_hi_tight)), 1.0, places=12)

        # 5. Adversarial conflict: simultaneous cap+floor pinning would leave free set empty
        #    Excess from coord 0 (+0.40) must lift coords 1 & 2 above their 0.08 floor.
        w_adv = np.array([0.90, 0.06, 0.04], dtype=np.float64)
        lo_adv = np.array([0.0, 0.08, 0.08], dtype=np.float64)
        hi_adv = np.array([0.50, 0.50, 0.50], dtype=np.float64)
        x_adv = project_bounded_simplex(w_adv, lo_adv, hi_adv)
        self.assertAlmostEqual(float(np.sum(x_adv)), 1.0, places=12)
        self.assertTrue(np.all(x_adv >= lo_adv - 1e-12))
        self.assertTrue(np.all(x_adv <= hi_adv + 1e-12))
        np.testing.assert_allclose(x_adv, [0.50, 0.30, 0.20], atol=1e-12)

        # 6. Symmetric adversarial conflict: deficit from coord 2 pulls coord 0 below its cap
        w_adv2 = np.array([0.55, 0.44, 0.01], dtype=np.float64)
        lo_adv2 = np.array([0.0, 0.10, 0.50], dtype=np.float64)
        hi_adv2 = np.array([0.50, 0.50, 0.60], dtype=np.float64)
        x_adv2 = project_bounded_simplex(w_adv2, lo_adv2, hi_adv2)
        self.assertAlmostEqual(float(np.sum(x_adv2)), 1.0, places=12)
        self.assertTrue(np.all(x_adv2 >= lo_adv2 - 1e-12))
        self.assertTrue(np.all(x_adv2 <= hi_adv2 + 1e-12))
        self.assertAlmostEqual(float(x_adv2[2]), 0.50, places=12)
        self.assertAlmostEqual(float(x_adv2[0] / x_adv2[1]), 0.55 / 0.44, places=12)

        # 7. Zero input weight vector & unnormalized inputs
        x_zero = project_bounded_simplex([0.0, 0.0, 0.0], [0.1, 0.2, 0.1], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(float(np.sum(x_zero)), 1.0, places=12)
        self.assertTrue(np.all(x_zero >= np.array([0.1, 0.2, 0.1]) - 1e-12))
        self.assertTrue(np.all(x_zero <= np.array([0.5, 0.5, 0.5]) + 1e-12))

    def test_project_bounded_simplex_infeasible_raises_value_error(self) -> None:
        # sum(lo) > 1.0
        with self.assertRaises(ValueError):
            project_bounded_simplex([0.5, 0.5], [0.6, 0.5], [0.8, 0.8])

        # sum(hi) < 1.0
        with self.assertRaises(ValueError):
            project_bounded_simplex([0.5, 0.5], [0.1, 0.1], [0.4, 0.4])

        # lo > hi on a coordinate
        with self.assertRaises(ValueError):
            project_bounded_simplex([0.5, 0.5], [0.4, 0.2], [0.3, 0.9])

        # negative lo
        with self.assertRaises(ValueError):
            project_bounded_simplex([0.5, 0.5], [-0.1, 0.2], [0.8, 0.8])

        # empty input
        with self.assertRaises(ValueError):
            project_bounded_simplex([], [], [])

        # shape mismatch
        with self.assertRaises(ValueError):
            project_bounded_simplex([0.5, 0.5], [0.1, 0.1, 0.1], [0.8, 0.8])

        # non-finite values
        with self.assertRaises(ValueError):
            project_bounded_simplex([float("nan"), 0.5], [0.0, 0.0], [1.0, 1.0])

    def test_project_bounded_simplex_randomized_invariants(self) -> None:
        rng = np.random.default_rng(20261227)
        for _ in range(100):
            k = int(rng.integers(2, 16))
            # Construct guaranteed-feasible random [lo, hi] around a random simplex point z
            z = rng.dirichlet(np.ones(k))
            lo = z * rng.uniform(0.0, 0.95, size=k)
            hi = np.minimum(1.0, z + (1.0 - z) * rng.uniform(0.05, 1.0, size=k))
            w = rng.exponential(scale=1.0, size=k)
            if rng.random() < 0.2:
                w[rng.integers(0, k)] = 0.0
            x = project_bounded_simplex(w, lo, hi)
            self.assertEqual(x.shape, (k,))
            self.assertAlmostEqual(float(np.sum(x)), 1.0, places=12)
            self.assertTrue(np.all(x >= lo - 1e-12), f"lo violated: min(x-lo)={np.min(x - lo)}")
            self.assertTrue(np.all(x <= hi + 1e-12), f"hi violated: max(x-hi)={np.max(x - hi)}")

    def test_r15_end_k10_lossless_pruning_and_capped_anchored_train_meta(self) -> None:
        r15_path = REPO_ROOT / "logs" / "r15_gen6" / "payoff_end_deploy_minimax.json"
        self.assertTrue(r15_path.exists(), f"Missing R15 end payoff matrix: {r15_path}")
        M_16, names_16, roles = _load_r15_end_matrix(r15_path)
        self.assertEqual(M_16.shape, (16, 16))

        # 1. Decoupled 11-main eligibility on full 16x16 matrix -> exact 67.0926% LP
        elig_16 = [i for i, nm in enumerate(names_16) if roles[nm] == "main"]
        self.assertEqual(len(elig_16), 11)
        dm_16 = solve_restricted_minimax_deploy(M_16, elig_16, names=names_16)
        self.assertAlmostEqual(100.0 * dm_16["minimax_attacker_wr"], 67.0926, delta=0.001)

        # 2. Lossless K=10 pruned submatrix -> 0.0000 pp delta (exact 67.0926% LP)
        idx_10 = [names_16.index(nm) for nm in R16_K10_POOL]
        M_10 = M_16[np.ix_(idx_10, idx_10)]
        elig_mask_10 = [roles[nm] == "main" for nm in R16_K10_POOL]
        elig_idx_10 = [i for i, flag in enumerate(elig_mask_10) if flag]
        self.assertEqual(len(elig_idx_10), 7)

        dm_10 = solve_restricted_minimax_deploy(M_10, elig_idx_10, names=R16_K10_POOL)
        self.assertAlmostEqual(100.0 * dm_10["minimax_attacker_wr"], 67.0926, delta=0.001)
        self.assertAlmostEqual(
            100.0 * (dm_10["minimax_attacker_wr"] - dm_16["minimax_attacker_wr"]),
            0.0,
            places=4,
        )

        # 3. Verify raw solve_blended_train_meta (dual=0.60, tau=0.12) exhibits Condorcet concentration
        raw_blended = solve_blended_train_meta(
            M_10,
            R16_K10_POOL,
            elig_mask_10,
            dual_weight=0.60,
            qre_tau=0.12,
            min_floor=0.01,
        )
        self.assertGreater(raw_blended["weights_by_name"]["exp_r15_cross"], 0.50)
        self.assertLess(raw_blended["weights_by_name"]["exp_r14_end_diag"], 0.025)
        self.assertLess(raw_blended["weights_by_name"]["r15_s3_tempo"], 0.015)

        # 4. Solve R16 Capped & Anchored Blended train_meta on K=10
        res = solve_capped_anchored_train_meta(
            M_10,
            R16_K10_POOL,
            elig_mask_10,
            dual_weight=0.50,
            qre_tau=0.14,
            single_cap=0.32,
            min_floor=0.02,
            explicit_floors=R16_EXPLICIT_FLOORS,
        )

        # Verify rich dict schema (solve_blended_train_meta keys + new R16 keys)
        for req_key in (
            "weights",
            "weights_by_name",
            "raw_blend_weights",
            "raw_blended_weights",
            "dual_attacker_weights",
            "q_star",
            "qre_weights",
            "dual_value",
            "dual_weight",
            "qre_tau",
            "single_cap",
            "min_floor",
            "explicit_floors",
            "clamped_high_names",
            "clamped_low_names",
            "eff_support",
            "eligible_indices",
            "eligible_names",
            "solver",
        ):
            self.assertIn(req_key, res, f"Missing required result key: {req_key}")

        w = np.asarray(res["weights"], dtype=np.float64)
        w_by = res["weights_by_name"]
        self.assertEqual(w.shape, (10,))
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
        self.assertAlmostEqual(100.0 * res["dual_value"], 67.0926, delta=0.001)

        # Exact Reviewer #1 bounded weight checks
        self.assertLessEqual(w_by["exp_r15_cross"], 0.32 + 1e-12)
        self.assertAlmostEqual(w_by["exp_r15_cross"], 0.32, places=9)
        self.assertGreaterEqual(w_by["r12_s1"], 0.08 - 1e-12)
        self.assertAlmostEqual(w_by["r12_s1"], 0.210899, delta=0.005)
        self.assertGreaterEqual(w_by["exp_r15_self"], 0.18 - 1e-12)
        self.assertAlmostEqual(w_by["exp_r15_self"], 0.18, places=9)
        self.assertGreaterEqual(w_by["r15_s4_early"], 0.06 - 1e-12)
        self.assertAlmostEqual(w_by["r15_s4_early"], 0.06, places=9)
        self.assertGreaterEqual(w_by["exp_r14_end_diag"], 0.05 - 1e-12)
        self.assertAlmostEqual(w_by["exp_r14_end_diag"], 0.05, places=9)
        self.assertGreaterEqual(w_by["r15_s3_tempo"], 0.05 - 1e-12)
        self.assertAlmostEqual(w_by["r15_s3_tempo"], 0.05, places=9)

        # Global floor & cap invariants across every K=10 opponent
        for nm in R16_K10_POOL:
            self.assertGreaterEqual(w_by[nm], 0.02 - 1e-12, f"{nm} fell below 0.02 floor: {w_by[nm]}")
            self.assertLessEqual(w_by[nm], 0.32 + 1e-12, f"{nm} exceeded 0.32 cap: {w_by[nm]}")

        # Diversity invariant: eff_support > 4.5 (actual ~5.19)
        expected_eff = 1.0 / float(np.sum(np.square(w)))
        self.assertAlmostEqual(float(res["eff_support"]), expected_eff, places=9)
        self.assertGreater(float(res["eff_support"]), 4.5)

        # Clamping diagnostics
        self.assertEqual(res["clamped_high_names"], ["exp_r15_cross"])
        for nm in ("exp_r15_self", "r15_s4_early", "exp_r14_end_diag", "r15_s3_tempo", "r15_s1_gen", "r14_s3_tempo"):
            self.assertIn(nm, res["clamped_low_names"])
        self.assertNotIn("r12_s1", res["clamped_low_names"])
        self.assertEqual(res["single_cap"], 0.32)
        self.assertEqual(res["explicit_floors"], R16_EXPLICIT_FLOORS)

        # Verify raw_blend_weights == 0.50 * dual_attacker_weights + 0.50 * qre_weights
        expected_raw = 0.50 * res["dual_attacker_weights"] + 0.50 * res["qre_weights"]
        expected_raw /= float(np.sum(expected_raw))
        np.testing.assert_allclose(res["raw_blend_weights"], expected_raw, atol=1e-12)

        # Verify integer eligible_indices gives identical result to boolean eligible_mask
        res_idx = solve_capped_anchored_train_meta(
            M_10,
            R16_K10_POOL,
            elig_idx_10,
            dual_weight=0.50,
            qre_tau=0.14,
            single_cap=0.32,
            min_floor=0.02,
            explicit_floors=R16_EXPLICIT_FLOORS,
        )
        np.testing.assert_allclose(res_idx["weights"], res["weights"], atol=1e-12)

    def test_solve_capped_anchored_train_meta_validation_errors(self) -> None:
        # 3x3 Rock-Paper-Scissors matrix
        M_rps = np.array(
            [
                [0.5, 0.8, 0.2],
                [0.2, 0.5, 0.8],
                [0.8, 0.2, 0.5],
            ],
            dtype=np.float64,
        )
        names = ["rock", "paper", "scissors"]
        elig = [True, True, True]

        # single_cap * 3 < 1.0 -> infeasible
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(M_rps, names, elig, single_cap=0.30, min_floor=0.0)

        # explicit_floor > single_cap -> infeasible
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(
                M_rps, names, elig, single_cap=0.40, min_floor=0.05, explicit_floors={"rock": 0.45}
            )

        # sum(explicit_floors) > 1.0 -> infeasible
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(
                M_rps,
                names,
                elig,
                single_cap=0.80,
                min_floor=0.05,
                explicit_floors={"rock": 0.55, "paper": 0.55},
            )

        # invalid dual_weight
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(M_rps, names, elig, dual_weight=1.5)

        # invalid single_cap
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(M_rps, names, elig, single_cap=0.0)

        # empty eligible_mask
        with self.assertRaises(ValueError):
            solve_capped_anchored_train_meta(M_rps, names, [False, False, False])

    def test_py_compile_owned_files(self) -> None:
        for rel in ("rl/nash_psro.py", "tests/test_r16_capped_train_meta.py"):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
