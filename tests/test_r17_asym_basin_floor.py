"""
R17 Stage 0 CPU-Only Unit Tests for Asymmetric Per-Basin Floor & Hard-Basin
`deploy_minimax` LP Solver (`solve_basin_floored_deploy_minimax` in `rl/nash_psro.py`).

Run strictly on CPU:
  CUDA_VISIBLE_DEVICES="" .\\.venv\\Scripts\\python.exe -m unittest tests/test_r17_asym_basin_floor.py -v
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.nash_psro import (
    _solve_basin_floored_lp_once,
    export_v5_payoff_json,
    solve_basin_floored_deploy_minimax,
    solve_restricted_minimax_deploy,
)


def _load_r16_post_wave_b_matrix(
    path: Path,
) -> Tuple[np.ndarray, List[str], List[int], Dict[str, int], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [str(c["meta"]["label"]) for c in payload["checkpoints"]]
    k = len(names)
    M = np.full((k, k), 0.5, dtype=np.float64)
    mat = payload["h2h"]["matrix"]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                M[i, j] = float(mat[a][b]["wr_pct"]) / 100.0
    elig = [int(i) for i in payload["meta"]["deploy_minimax"]["eligible_indices"]]
    idx = {nm: i for i, nm in enumerate(names)}
    return M, names, elig, idx, payload


def _build_r17_seven_basins(idx: Dict[str, int]) -> Dict[str, List[int]]:
    """Splits `jugg_r13_def = [r14_s2_jugg]` cleanly from `moab_midgame = [r16_s2_moab, r15_s2_jugg]`."""
    return {
        "jugg_r13_def": [idx["r14_s2_jugg"]],
        "moab_midgame": [idx["r16_s2_moab"], idx["r15_s2_jugg"]],
        "gen": [idx["r16_s1_gen"], idx["r15_s1_gen"]],
        "tempo": [idx["r16_s3_tempo"], idx["r15_s3_tempo"], idx["r14_s3_tempo"]],
        "early": [idx["r16_s4_early"], idx["r15_s4_early"]],
        "counter_a": [idx["r16_s5_counter_a"]],
        "counter_b": [idx["r16_s6_counter_b"]],
    }


class TestR17AsymmetricBasinFloorLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.r16_path = REPO_ROOT / "logs" / "r16_gen7" / "payoff_post_main_deploy_minimax.json"
        if not cls.r16_path.exists():
            raise AssertionError(f"Missing R16 post-wave-B payoff matrix: {cls.r16_path}")
        cls.M, cls.names, cls.elig, cls.idx, cls.payload = _load_r16_post_wave_b_matrix(cls.r16_path)
        cls.basins_7 = _build_r17_seven_basins(cls.idx)
        cls.all_att = list(range(len(cls.names)))

    def _assert_valid_asym_result(
        self,
        res: dict,
        M: np.ndarray,
        eligible_indices: List[int],
        attacker_indices: List[int],
    ) -> None:
        k = M.shape[0]
        w = np.asarray(res["weights"], dtype=np.float64)
        self.assertEqual(w.shape, (k,))
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=9)
        self.assertTrue(np.all(w >= -1e-12))

        elig_set = set(eligible_indices)
        for i in range(k):
            if i not in elig_set:
                self.assertEqual(float(w[i]), 0.0, f"Ineligible index {i} received weight {w[i]}")

        att_wrs = M[attacker_indices] @ w
        self.assertAlmostEqual(float(np.max(att_wrs)), float(res["minimax_attacker_wr"]), places=9)

        expected_eff = 1.0 / float(np.sum(np.square(w)))
        self.assertAlmostEqual(float(res["eff_support"]), expected_eff, places=9)

        # All legacy R15 keys + all new R17 asymmetric/hard-basin keys must be present
        for req_key in (
            "weights",
            "minimax_attacker_wr",
            "eff_support",
            "attacker_wr_by_idx",
            "unconstrained_minimax_attacker_wr",
            "lp_penalty_pp",
            "basin_floor_applied",
            "requested_min_basin_weight",
            "effective_min_basin_weight",
            "requested_basin_floors",
            "effective_basin_floors",
            "hard_basins",
            "hard_basins_exceeded_cap",
            "effective_soft_scale",
            "basin_weights",
            "active_basin_groups",
            "solver",
        ):
            self.assertIn(req_key, res, f"Missing required result key: {req_key}")

        # Verify every active basin satisfies its reported effective floor
        for b_name, eff_fl in res["effective_basin_floors"].items():
            self.assertGreaterEqual(
                res["basin_weights"][b_name],
                eff_fl - 1e-7,
                f"Basin {b_name} fell below effective floor {eff_fl}: {res['basin_weights'][b_name]}",
            )

    def test_r16_post_wave_b_baseline_and_jugg_alone_floors(self) -> None:
        self.assertEqual(self.M.shape, (18, 18))

        # Unconstrained LP baseline = 51.1755%, drops r14_s2_jugg to 0.0
        base = solve_restricted_minimax_deploy(self.M, self.elig, names=self.names)
        self.assertAlmostEqual(100.0 * base["minimax_attacker_wr"], 51.1755, delta=0.002)
        self.assertEqual(base["weights_by_name"]["r14_s2_jugg"], 0.0)

        # Uniform 7-basin floor with max_penalty_pp=5.0 crushes jugg_r13_def down to ~5.98%
        res_unif = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.12,
            max_penalty_pp=5.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_unif, self.M, self.elig, self.all_att)
        self.assertAlmostEqual(100.0 * res_unif["minimax_attacker_wr"], 56.1755, delta=0.005)
        self.assertAlmostEqual(res_unif["basin_weights"]["jugg_r13_def"], 0.05976, delta=0.001)
        self.assertFalse(res_unif["hard_basins_exceeded_cap"])

        # 1. jugg_r13_def >= 0.15 alone (max_penalty_pp=10.0) -> ~55.59%, jugg == 15.0%
        res_15 = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            {"jugg_r13_def": [self.idx["r14_s2_jugg"]]},
            min_basin_weights={"jugg_r13_def": 0.15},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=10.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_15, self.M, self.elig, self.all_att)
        self.assertTrue(res_15["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_15["minimax_attacker_wr"], 55.5921, delta=0.02)
        self.assertAlmostEqual(res_15["basin_weights"]["jugg_r13_def"], 0.15, places=6)
        self.assertAlmostEqual(res_15["weights_by_name"]["r14_s2_jugg"], 0.15, places=6)
        self.assertEqual(res_15["hard_basins"], ["jugg_r13_def"])
        self.assertFalse(res_15["hard_basins_exceeded_cap"])
        self.assertAlmostEqual(res_15["effective_soft_scale"], 1.0, places=9)

        # 2. jugg_r13_def >= 0.20 alone (max_penalty_pp=10.0) -> ~57.15%, jugg == 20.0%
        res_20 = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            {"jugg_r13_def": [self.idx["r14_s2_jugg"]]},
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=10.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_20, self.M, self.elig, self.all_att)
        self.assertTrue(res_20["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_20["minimax_attacker_wr"], 57.1505, delta=0.02)
        self.assertAlmostEqual(res_20["basin_weights"]["jugg_r13_def"], 0.20, places=6)
        self.assertAlmostEqual(res_20["weights_by_name"]["r14_s2_jugg"], 0.20, places=6)
        self.assertFalse(res_20["hard_basins_exceeded_cap"])
        self.assertAlmostEqual(res_20["effective_soft_scale"], 1.0, places=9)

    def test_r16_post_wave_b_asymmetric_hard_and_soft_floors(self) -> None:
        # 3. Asymmetric jugg_r13_def >= 0.20 (hard) + 6 other basins >= 0.05 (max_penalty_pp=8.5)
        #    -> ~59.50%, jugg >= 20.0%, eff_supp >= 4.4 (~4.52)
        res = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.05,
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=8.5,
            names=self.names,
        )
        self._assert_valid_asym_result(res, self.M, self.elig, self.all_att)
        self.assertTrue(res["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res["minimax_attacker_wr"], 59.4958, delta=0.02)
        self.assertLessEqual(res["lp_penalty_pp"], 8.5 + 1e-9)
        self.assertGreaterEqual(res["basin_weights"]["jugg_r13_def"], 0.20 - 1e-7)
        self.assertGreaterEqual(res["weights_by_name"]["r14_s2_jugg"], 0.20 - 1e-7)
        self.assertGreaterEqual(res["eff_support"], 4.4)
        self.assertAlmostEqual(res["eff_support"], 4.5245, delta=0.02)
        self.assertEqual(res["hard_basins"], ["jugg_r13_def"])
        self.assertFalse(res["hard_basins_exceeded_cap"])
        self.assertAlmostEqual(res["effective_soft_scale"], 1.0, places=9)
        self.assertAlmostEqual(res["effective_basin_floors"]["jugg_r13_def"], 0.20, places=9)
        for b_name in self.basins_7:
            if b_name != "jugg_r13_def":
                self.assertAlmostEqual(res["requested_basin_floors"][b_name], 0.05, places=9)
                self.assertAlmostEqual(res["effective_basin_floors"][b_name], 0.05, places=9)
                self.assertGreaterEqual(res["basin_weights"][b_name], 0.05 - 1e-7)

    def test_r16_post_wave_b_hard_basin_protection_tight_penalty_cap(self) -> None:
        # 4. Tight cap max_penalty_pp=6.5: jugg_r13_def stays strictly >= 20.0%
        #    while ONLY soft basins scale cleanly to satisfy lp_penalty_pp <= 6.50 pp
        res_tight = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.05,
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=6.5,
            names=self.names,
        )
        self._assert_valid_asym_result(res_tight, self.M, self.elig, self.all_att)
        self.assertTrue(res_tight["basin_floor_applied"])
        self.assertFalse(res_tight["hard_basins_exceeded_cap"])
        self.assertLessEqual(res_tight["lp_penalty_pp"], 6.50 + 1e-9)
        self.assertGreater(res_tight["lp_penalty_pp"], 6.49, "Soft-basin binary search should saturate cap")
        self.assertAlmostEqual(100.0 * res_tight["minimax_attacker_wr"], 57.6755, delta=0.02)

        # Hard basin is NEVER squeezed below 20.0%
        self.assertGreaterEqual(res_tight["basin_weights"]["jugg_r13_def"], 0.20 - 1e-7)
        self.assertAlmostEqual(res_tight["effective_basin_floors"]["jugg_r13_def"], 0.20, places=9)

        # Soft basins are scaled proportionally by alpha* in (0, 1)
        alpha = res_tight["effective_soft_scale"]
        self.assertGreater(alpha, 0.40)
        self.assertLess(alpha, 0.55)
        self.assertAlmostEqual(alpha, 0.463614, delta=0.002)
        for b_name in self.basins_7:
            if b_name != "jugg_r13_def":
                expected_soft = alpha * 0.05
                self.assertAlmostEqual(res_tight["effective_basin_floors"][b_name], expected_soft, places=9)
                self.assertGreaterEqual(res_tight["basin_weights"][b_name], expected_soft - 1e-7)

    def test_r16_post_wave_b_hard_only_exceeds_cap_never_squeezes_hard_basin(self) -> None:
        # 5. Hard-only alone costs +5.975 pp > max_penalty_pp=3.0:
        #    MUST preserve jugg_r13_def >= 20.0% verbatim, scale soft basins to 0.0,
        #    and flag hard_basins_exceeded_cap == True!
        res_exc = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.05,
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=3.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_exc, self.M, self.elig, self.all_att)
        self.assertTrue(res_exc["basin_floor_applied"])
        self.assertTrue(res_exc["hard_basins_exceeded_cap"])
        self.assertEqual(res_exc["effective_soft_scale"], 0.0)
        self.assertGreaterEqual(res_exc["basin_weights"]["jugg_r13_def"], 0.20 - 1e-7)
        self.assertGreaterEqual(res_exc["weights_by_name"]["r14_s2_jugg"], 0.20 - 1e-7)
        self.assertAlmostEqual(res_exc["effective_basin_floors"]["jugg_r13_def"], 0.20, places=9)
        self.assertAlmostEqual(100.0 * res_exc["minimax_attacker_wr"], 57.1505, delta=0.02)
        self.assertAlmostEqual(res_exc["lp_penalty_pp"], 5.9750, delta=0.02)
        self.assertIn("diagnostic_note", res_exc)
        self.assertIn("jugg_r13_def", res_exc["diagnostic_note"])
        for b_name in self.basins_7:
            if b_name != "jugg_r13_def":
                self.assertEqual(res_exc["effective_basin_floors"][b_name], 0.0)

    def test_fast_path_step6_proportional_scaling_and_validation(self) -> None:
        base = solve_restricted_minimax_deploy(self.M, self.elig, names=self.names)

        # 1. Fast path when unconstrained LP already satisfies asymmetric floors
        #    In base LP: tempo (r14_s3_tempo + r16_s3_tempo) ~ 38.08%, counter_b ~ 46.10%, moab_midgame ~ 13.72%
        res_fast = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            {
                "tempo": self.basins_7["tempo"],
                "counter_b": self.basins_7["counter_b"],
                "moab_midgame": self.basins_7["moab_midgame"],
            },
            min_basin_weights={"tempo": 0.25, "counter_b": 0.30, "moab_midgame": 0.10},
            hard_basins=["counter_b"],
            max_penalty_pp=2.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_fast, self.M, self.elig, self.all_att)
        self.assertFalse(res_fast["basin_floor_applied"])
        self.assertEqual(res_fast["lp_penalty_pp"], 0.0)
        self.assertFalse(res_fast["hard_basins_exceeded_cap"])
        self.assertEqual(res_fast["effective_soft_scale"], 1.0)
        self.assertEqual(
            res_fast["effective_basin_floors"],
            {"tempo": 0.25, "counter_b": 0.30, "moab_midgame": 0.10},
        )
        np.testing.assert_allclose(res_fast["weights"], base["weights"], atol=1e-12)

        # 2. Empty hard_basins with asymmetric min_basin_weights scales ALL basins proportionally (Step 6)
        res_prop = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.05,
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=None,
            max_penalty_pp=5.0,
            names=self.names,
        )
        self._assert_valid_asym_result(res_prop, self.M, self.elig, self.all_att)
        self.assertTrue(res_prop["basin_floor_applied"])
        self.assertEqual(res_prop["hard_basins"], [])
        self.assertFalse(res_prop["hard_basins_exceeded_cap"])
        self.assertLessEqual(res_prop["lp_penalty_pp"], 5.0 + 1e-9)
        self.assertGreater(res_prop["lp_penalty_pp"], 4.99)
        alpha_prop = res_prop["effective_soft_scale"]
        self.assertGreater(alpha_prop, 0.0)
        self.assertLess(alpha_prop, 1.0)
        # Ratio of effective jugg floor to soft floor stays exactly 4:1 (0.20 : 0.05)
        self.assertAlmostEqual(
            res_prop["effective_basin_floors"]["jugg_r13_def"],
            4.0 * res_prop["effective_basin_floors"]["gen"],
            places=9,
        )

        # 3. Exact equivalence between legacy scalar min_basin_weight and uniform min_basin_weights
        res_scalar = solve_basin_floored_deploy_minimax(
            self.M, self.elig, self.basins_7, min_basin_weight=0.12, max_penalty_pp=5.0, names=self.names
        )
        res_dict_unif = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weights={b: 0.12 for b in self.basins_7},
            max_penalty_pp=5.0,
            names=self.names,
        )
        np.testing.assert_allclose(res_scalar["weights"], res_dict_unif["weights"], atol=1e-12)
        self.assertAlmostEqual(
            res_scalar["minimax_attacker_wr"], res_dict_unif["minimax_attacker_wr"], places=12
        )

        # 4. Input validation & infeasibility errors
        # sum(req_floor.values()) > 1.0 on disjoint basins -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(
                self.M,
                self.elig,
                self.basins_7,
                min_basin_weight=0.15,
                min_basin_weights={"jugg_r13_def": 0.25},  # 0.25 + 6*0.15 = 1.15 > 1.0
                hard_basins=["jugg_r13_def"],
            )

        # Negative per-basin floor -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(
                self.M,
                self.elig,
                self.basins_7,
                min_basin_weights={"jugg_r13_def": -0.05},
            )

        # Per-basin floor > 1.0 -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(
                self.M,
                self.elig,
                self.basins_7,
                min_basin_weights={"jugg_r13_def": 1.05},
            )

        # Non-finite per-basin floor -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(
                self.M,
                self.elig,
                self.basins_7,
                min_basin_weights={"jugg_r13_def": float("nan")},
            )

    def test_vector_lp_helper_simplex_and_frank_wolfe_and_json_export(self) -> None:
        M_AS = self.M[:, self.elig]
        loc = {g_i: l_i for l_i, g_i in enumerate(self.elig)}
        groups_local = [[loc[g_i] for g_i in grp] for grp in self.basins_7.values()]
        eps_vec = [0.20 if b == "jugg_r13_def" else 0.05 for b in self.basins_7]

        p_lp, v_lp, s_lp = _solve_basin_floored_lp_once(
            M_AS, groups_local, eps_vec, allow_scipy=False, allow_simplex=True
        )
        p_fw, v_fw, s_fw = _solve_basin_floored_lp_once(
            M_AS, groups_local, eps_vec, allow_scipy=False, allow_simplex=False
        )
        self.assertEqual(s_lp, "simplex_lp")
        self.assertEqual(s_fw, "frank_wolfe")
        self.assertIsNotNone(p_lp)
        self.assertIsNotNone(p_fw)
        self.assertAlmostEqual(float(np.sum(p_fw)), 1.0, places=9)
        for grp, eb in zip(groups_local, eps_vec):
            self.assertGreaterEqual(float(np.sum(p_lp[grp])), eb - 1e-7)
            self.assertGreaterEqual(float(np.sum(p_fw[grp])), eb - 1e-7)
        self.assertGreaterEqual(v_fw, v_lp - 1e-7)
        self.assertLess(v_fw - v_lp, 0.005)

        # JSON serialization round-trip preserves all R17 asymmetric fields
        base = solve_restricted_minimax_deploy(self.M, self.elig, names=self.names)
        res_exc = solve_basin_floored_deploy_minimax(
            self.M,
            self.elig,
            self.basins_7,
            min_basin_weight=0.05,
            min_basin_weights={"jugg_r13_def": 0.20},
            hard_basins=["jugg_r13_def"],
            max_penalty_pp=3.0,
            names=self.names,
        )
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "payoff_r17_asym.json"
            export_v5_payoff_json(
                out_p,
                self.names,
                res_exc["weights"],
                self.M,
                meta={"sim_hash": "test_hash", "mask_version": "test_mask"},
                deploy_minimax=base,
                deploy_minimax_basin_floored=res_exc,
            )
            loaded = json.loads(out_p.read_text(encoding="utf-8"))
            bf = loaded["meta"]["deploy_minimax_basin_floored"]
            self.assertEqual(bf["hard_basins"], ["jugg_r13_def"])
            self.assertTrue(bf["hard_basins_exceeded_cap"])
            self.assertEqual(bf["effective_soft_scale"], 0.0)
            self.assertAlmostEqual(bf["requested_basin_floors"]["jugg_r13_def"], 0.20, places=6)
            self.assertAlmostEqual(bf["effective_basin_floors"]["jugg_r13_def"], 0.20, places=6)
            self.assertEqual(bf["effective_basin_floors"]["early"], 0.0)
            self.assertIn("diagnostic_note", bf)

    def test_py_compile_owned_files(self) -> None:
        for rel in ("rl/nash_psro.py", "tests/test_r17_asym_basin_floor.py"):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
