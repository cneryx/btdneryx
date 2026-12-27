"""
R15 Stage 0 CPU-Only Unit Tests for Targeted Orthogonal Basin-Floor `deploy_minimax` LP Solver
(`solve_basin_floored_deploy_minimax` + `export_v5_payoff_json` serialization).

Run strictly on CPU:
  CUDA_VISIBLE_DEVICES="" .\\.venv\\Scripts\\python.exe -m unittest tests/test_r15_basin_floor_lp.py -v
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


def _load_r14_payoff_matrix(path: Path) -> Tuple[np.ndarray, List[str], List[int], Dict[str, int], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = [c["meta"]["label"] for c in payload["checkpoints"]]
    k = len(names)
    M = np.full((k, k), 0.5, dtype=np.float64)
    mat = payload["h2h"]["matrix"]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                M[i, j] = float(mat[a][b]["wr_pct"]) / 100.0
    elig = [int(i) for i in payload["meta"]["deploy_minimax"]["eligible_indices"]]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    return M, names, elig, name_to_idx, payload


class TestR15BasinFloorLP(unittest.TestCase):
    def _assert_valid_deploy_mixture(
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
                self.assertEqual(float(w[i]), 0.0, f"Ineligible index {i} received non-zero weight {w[i]}")

        # Recompute exact attacker WRs and verify minimax_attacker_wr
        att_wrs = M[attacker_indices] @ w
        self.assertAlmostEqual(float(np.max(att_wrs)), float(res["minimax_attacker_wr"]), places=9)
        for a_i, wr in zip(attacker_indices, att_wrs.tolist()):
            self.assertAlmostEqual(res["attacker_wr_by_idx"][a_i], wr, places=9)

        # Verify effective support
        expected_eff = 1.0 / float(np.sum(np.square(w)))
        self.assertAlmostEqual(float(res["eff_support"]), expected_eff, places=9)

        # Verify required schema keys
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
            "basin_weights",
            "solver",
        ):
            self.assertIn(req_key, res, f"Missing required result key: {req_key}")

    def test_r14_end_16x16_exact_lp_and_basin_floors(self) -> None:
        end_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_end_deploy_minimax.json"
        self.assertTrue(end_path.exists(), f"Missing R14 end matrix: {end_path}")
        M, names, elig, idx, payload = _load_r14_payoff_matrix(end_path)
        self.assertEqual(M.shape, (16, 16))
        all_att = list(range(16))

        # 1. Verify exact unconstrained LP baseline = 63.5621%
        base = solve_restricted_minimax_deploy(M, elig, names=names)
        self.assertAlmostEqual(100.0 * base["minimax_attacker_wr"], 63.5621, delta=0.001)
        self.assertAlmostEqual(
            100.0 * base["minimax_attacker_wr"],
            float(payload["meta"]["deploy_minimax"]["minimax_attacker_wr_pct"]),
            delta=0.001,
        )
        self.assertEqual(base["weights_by_name"]["r14_s1_gen"], 0.0)

        # 2. Forcing w(r14_s1_gen) >= 0.10 -> exact 64.39% (+0.83 pp <= 2.0 pp)
        res_gen = solve_basin_floored_deploy_minimax(
            M,
            elig,
            {"gen": [idx["r14_s1_gen"]]},
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_gen, M, elig, all_att)
        self.assertTrue(res_gen["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_gen["unconstrained_minimax_attacker_wr"], 63.5621, delta=0.001)
        self.assertAlmostEqual(100.0 * res_gen["minimax_attacker_wr"], 64.3870, delta=0.01)
        self.assertAlmostEqual(res_gen["lp_penalty_pp"], 0.8249, delta=0.01)
        self.assertLessEqual(res_gen["lp_penalty_pp"], 2.0)
        self.assertAlmostEqual(res_gen["effective_min_basin_weight"], 0.10, places=9)
        self.assertGreaterEqual(res_gen["weights_by_name"]["r14_s1_gen"], 0.10 - 1e-7)
        self.assertGreaterEqual(res_gen["basin_weights"]["gen"], 0.10 - 1e-7)

        # 3. Forcing 4-Gen5 basins (gen, jugg, tempo, early) >= 0.10 -> ~65.43% (+1.87 pp <= 2.0 pp)
        gen5_basins = {
            "gen": [idx["r14_s1_gen"]],
            "jugg": [idx["r14_s2_jugg"]],
            "tempo": [idx["r14_s3_tempo"]],
            "early": [idx["r14_s4_early"]],
        }
        res_4 = solve_basin_floored_deploy_minimax(
            M,
            elig,
            gen5_basins,
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_4, M, elig, all_att)
        self.assertTrue(res_4["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_4["minimax_attacker_wr"], 65.4259, delta=0.02)
        self.assertAlmostEqual(res_4["lp_penalty_pp"], 1.8638, delta=0.02)
        self.assertLessEqual(res_4["lp_penalty_pp"], 2.0)
        self.assertAlmostEqual(res_4["effective_min_basin_weight"], 0.10, places=9)
        for b_name, b_idxs in gen5_basins.items():
            self.assertGreaterEqual(
                res_4["basin_weights"][b_name],
                0.10 - 1e-7,
                f"Basin {b_name} fell below 0.10: {res_4['basin_weights'][b_name]}",
            )
            self.assertAlmostEqual(
                res_4["basin_weights"][b_name],
                float(res_4["weights"][b_idxs[0]]),
                places=9,
            )

    def test_r14_post_main_14x14_binary_search_penalty_cap(self) -> None:
        pm_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_post_main_deploy_minimax.json"
        self.assertTrue(pm_path.exists(), f"Missing R14 post-main matrix: {pm_path}")
        M, names, elig, idx, payload = _load_r14_payoff_matrix(pm_path)
        self.assertEqual(M.shape, (14, 14))
        all_att = list(range(14))

        # 1. Exact unconstrained LP = 53.056%, dropping both r14_s1_gen and r14_s2_jugg to 0%
        base = solve_restricted_minimax_deploy(M, elig, names=names)
        self.assertAlmostEqual(100.0 * base["minimax_attacker_wr"], 53.0560, delta=0.001)
        self.assertAlmostEqual(
            100.0 * base["minimax_attacker_wr"],
            float(payload["meta"]["deploy_minimax"]["minimax_attacker_wr_pct"]),
            delta=0.001,
        )
        self.assertEqual(base["weights_by_name"]["r14_s1_gen"], 0.0)
        self.assertEqual(base["weights_by_name"]["r14_s2_jugg"], 0.0)

        gen5_basins = {
            "gen": [idx["r14_s1_gen"]],
            "jugg": [idx["r14_s2_jugg"]],
            "tempo": [idx["r14_s3_tempo"]],
            "early": [idx["r14_s4_early"]],
        }

        # 2. Uncapped eps=0.10 costs +3.23 pp (56.29%) > 2.0 pp
        res_uncapped = solve_basin_floored_deploy_minimax(
            M,
            elig,
            gen5_basins,
            min_basin_weight=0.10,
            max_penalty_pp=100.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_uncapped, M, elig, all_att)
        self.assertTrue(res_uncapped["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_uncapped["minimax_attacker_wr"], 56.2862, delta=0.02)
        self.assertAlmostEqual(res_uncapped["lp_penalty_pp"], 3.2302, delta=0.02)
        self.assertGreater(res_uncapped["lp_penalty_pp"], 2.0)

        # 3. Capped at max_penalty_pp=2.0 -> 20-step binary search automatically scales eps*
        res_capped = solve_basin_floored_deploy_minimax(
            M,
            elig,
            gen5_basins,
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_capped, M, elig, all_att)
        self.assertTrue(res_capped["basin_floor_applied"])
        self.assertAlmostEqual(100.0 * res_capped["unconstrained_minimax_attacker_wr"], 53.0560, delta=0.001)
        self.assertLessEqual(res_capped["lp_penalty_pp"], 2.0 + 1e-9)
        self.assertGreater(res_capped["lp_penalty_pp"], 1.99, "Binary search should saturate tight against 2.0 pp cap")
        self.assertAlmostEqual(100.0 * res_capped["minimax_attacker_wr"], 55.0560, delta=0.01)

        eps_star = res_capped["effective_min_basin_weight"]
        self.assertGreater(eps_star, 0.05)
        self.assertLess(eps_star, 0.10)
        self.assertAlmostEqual(eps_star, 0.061916, delta=0.001)
        self.assertAlmostEqual(res_capped["requested_min_basin_weight"], 0.10, places=9)

        # Both r14_s2_jugg and r14_s1_gen MUST receive positive floor weights >= eps*!
        self.assertGreaterEqual(res_capped["weights_by_name"]["r14_s2_jugg"], eps_star - 1e-7)
        self.assertGreaterEqual(res_capped["weights_by_name"]["r14_s1_gen"], eps_star - 1e-7)
        for b_name in gen5_basins:
            self.assertGreaterEqual(res_capped["basin_weights"][b_name], eps_star - 1e-7)

    def test_noop_fast_path_and_empty_or_filtered_basins(self) -> None:
        end_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_end_deploy_minimax.json"
        M, names, elig, idx, _ = _load_r14_payoff_matrix(end_path)
        all_att = list(range(16))
        base = solve_restricted_minimax_deploy(M, elig, names=names)

        # 1. Unconstrained LP already gives r14_s2_jugg=45.0%, r14_s4_early=35.5%, and gen-family (r13+r14)=10.3%
        res_fast = solve_basin_floored_deploy_minimax(
            M,
            elig,
            {
                "gen_family": [idx["r13_s1_gen"], idx["r14_s1_gen"]],
                "jugg": [idx["r14_s2_jugg"]],
                "early": [idx["r14_s4_early"]],
                "ignored_exploiter_only": [idx["exp_r14_self"], idx["exp_r14_cross"]],
                "ignored_empty": [],
            },
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_fast, M, elig, all_att)
        self.assertFalse(res_fast["basin_floor_applied"])
        self.assertEqual(res_fast["lp_penalty_pp"], 0.0)
        self.assertAlmostEqual(res_fast["effective_min_basin_weight"], 0.10, places=9)
        self.assertNotIn("ignored_exploiter_only", res_fast["basin_weights"])
        self.assertNotIn("ignored_empty", res_fast["basin_weights"])
        np.testing.assert_allclose(res_fast["weights"], base["weights"], atol=1e-12)
        self.assertAlmostEqual(res_fast["minimax_attacker_wr"], base["minimax_attacker_wr"], places=12)

        # 2. All basins empty after filtering to eligible_indices -> clean fast path
        res_empty = solve_basin_floored_deploy_minimax(
            M,
            elig,
            {"exp_only": [idx["exp_r14_self"]]},
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self._assert_valid_deploy_mixture(res_empty, M, elig, all_att)
        self.assertFalse(res_empty["basin_floor_applied"])
        self.assertEqual(res_empty["lp_penalty_pp"], 0.0)
        self.assertEqual(res_empty["basin_weights"], {})
        np.testing.assert_allclose(res_empty["weights"], base["weights"], atol=1e-12)

        # 3. Duplicate indices inside a basin must NOT double-count weight
        res_dup = solve_basin_floored_deploy_minimax(
            M,
            elig,
            {"gen_dup": [idx["r14_s1_gen"], idx["r14_s1_gen"], idx["exp_r14_self"]]},
            min_basin_weight=0.10,
            max_penalty_pp=2.0,
            names=names,
        )
        self.assertTrue(res_dup["basin_floor_applied"])
        self.assertEqual(res_dup["active_basin_groups"]["gen_dup"], [idx["r14_s1_gen"]])
        self.assertGreaterEqual(res_dup["weights_by_name"]["r14_s1_gen"], 0.10 - 1e-7)

    def test_infeasible_floor_and_input_validation_raise_value_error(self) -> None:
        end_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_end_deploy_minimax.json"
        M, names, elig, idx, _ = _load_r14_payoff_matrix(end_path)
        gen5_basins = {
            "gen": [idx["r14_s1_gen"]],
            "jugg": [idx["r14_s2_jugg"]],
            "tempo": [idx["r14_s3_tempo"]],
            "early": [idx["r14_s4_early"]],
        }

        # 4 disjoint basins * 0.30 = 1.20 > 1.0 -> MUST raise ValueError!
        with self.assertRaises(ValueError) as ctx:
            solve_basin_floored_deploy_minimax(
                M, elig, gen5_basins, min_basin_weight=0.30, max_penalty_pp=2.0, names=names
            )
        self.assertIn("infeasible", str(ctx.exception).lower())

        # Negative or > 1.0 min_basin_weight -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(M, elig, gen5_basins, min_basin_weight=-0.05)
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(M, elig, gen5_basins, min_basin_weight=1.05)

        # Negative max_penalty_pp -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(M, elig, gen5_basins, min_basin_weight=0.10, max_penalty_pp=-1.0)

        # Out-of-bounds basin index -> ValueError
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(M, elig, {"bad": [99]}, min_basin_weight=0.10)

        # Overlapping basins that are still infeasible (e.g. [10,11], [11,12], [13] with eps=0.6 -> p_13>=0.6 leaves 0.4)
        with self.assertRaises(ValueError):
            solve_basin_floored_deploy_minimax(
                M,
                elig,
                {
                    "b1": [idx["r14_s1_gen"], idx["r14_s2_jugg"]],
                    "b2": [idx["r14_s2_jugg"], idx["r14_s3_tempo"]],
                    "b3": [idx["r14_s4_early"]],
                },
                min_basin_weight=0.60,
                max_penalty_pp=100.0,
            )

        # Exact tight boundary 4 * 0.25 == 1.0 IS feasible!
        res_tight = solve_basin_floored_deploy_minimax(
            M, elig, gen5_basins, min_basin_weight=0.25, max_penalty_pp=100.0, names=names
        )
        self._assert_valid_deploy_mixture(res_tight, M, elig, list(range(16)))
        for b_name in gen5_basins:
            self.assertAlmostEqual(res_tight["basin_weights"][b_name], 0.25, places=6)

    def test_frank_wolfe_fallback_feasibility_and_accuracy(self) -> None:
        end_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_end_deploy_minimax.json"
        M, names, elig, idx, _ = _load_r14_payoff_matrix(end_path)
        M_AS = M[:, elig]
        loc = {g_i: l_i for l_i, g_i in enumerate(elig)}
        groups_local = [
            [loc[idx["r14_s1_gen"]]],
            [loc[idx["r14_s2_jugg"]]],
            [loc[idx["r14_s3_tempo"]]],
            [loc[idx["r14_s4_early"]]],
        ]

        p_lp, v_lp, s_lp = _solve_basin_floored_lp_once(
            M_AS, groups_local, 0.10, allow_scipy=False, allow_simplex=True
        )
        p_fw, v_fw, s_fw = _solve_basin_floored_lp_once(
            M_AS, groups_local, 0.10, allow_scipy=False, allow_simplex=False
        )
        self.assertEqual(s_lp, "simplex_lp")
        self.assertEqual(s_fw, "frank_wolfe")
        self.assertIsNotNone(p_lp)
        self.assertIsNotNone(p_fw)
        self.assertAlmostEqual(float(np.sum(p_fw)), 1.0, places=9)
        for grp in groups_local:
            self.assertGreaterEqual(float(np.sum(p_fw[grp])), 0.10 - 1e-7)
        # Frank-Wolfe upper bound must be >= exact LP and within 0.5 pp
        self.assertGreaterEqual(v_fw, v_lp - 1e-7)
        self.assertLess(v_fw - v_lp, 0.005)

    def test_export_v5_payoff_json_basin_floored_serialization_and_backcompat(self) -> None:
        pm_path = REPO_ROOT / "logs" / "r14_gen5" / "payoff_post_main_deploy_minimax.json"
        M, names, elig, idx, _ = _load_r14_payoff_matrix(pm_path)
        base = solve_restricted_minimax_deploy(M, elig, names=names)
        gen5_basins = {
            "gen": [idx["r14_s1_gen"]],
            "jugg": [idx["r14_s2_jugg"]],
            "tempo": [idx["r14_s3_tempo"]],
            "early": [idx["r14_s4_early"]],
        }
        floored = solve_basin_floored_deploy_minimax(
            M, elig, gen5_basins, min_basin_weight=0.10, max_penalty_pp=2.0, names=names
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. Existing callers without deploy_minimax_basin_floored remain 100% unchanged
            p_legacy = td_p / "payoff_legacy.json"
            payload_legacy = export_v5_payoff_json(
                p_legacy,
                names,
                base["weights"],
                M,
                meta={"sim_hash": "test_hash", "mask_version": "test_mask"},
                deploy_minimax=base,
            )
            self.assertIn("deploy_minimax", payload_legacy["meta"])
            self.assertNotIn("deploy_minimax_basin_floored", payload_legacy["meta"])
            self.assertNotIn("basin_floor_applied", payload_legacy["meta"]["deploy_minimax"])

            # 2. Explicit keyword arg deploy_minimax_basin_floored serializes cleanly
            p_kw = td_p / "payoff_floored_kw.json"
            export_v5_payoff_json(
                p_kw,
                names,
                floored["weights"],
                M,
                meta={"sim_hash": "test_hash", "mask_version": "test_mask"},
                deploy_minimax=base,
                deploy_minimax_basin_floored=floored,
            )
            loaded_kw = json.loads(p_kw.read_text(encoding="utf-8"))
            self.assertIn("deploy_minimax", loaded_kw["meta"])
            self.assertIn("deploy_minimax_basin_floored", loaded_kw["meta"])
            bf = loaded_kw["meta"]["deploy_minimax_basin_floored"]
            self.assertTrue(bf["basin_floor_applied"])
            self.assertAlmostEqual(bf["unconstrained_minimax_attacker_wr_pct"], 53.056, delta=0.005)
            self.assertAlmostEqual(bf["minimax_attacker_wr_pct"], 55.056, delta=0.01)
            self.assertLessEqual(bf["lp_penalty_pp"], 2.0)
            self.assertAlmostEqual(bf["requested_min_basin_weight"], 0.10, places=6)
            self.assertAlmostEqual(bf["effective_min_basin_weight"], floored["effective_min_basin_weight"], places=5)
            self.assertAlmostEqual(bf["basin_weights"]["jugg"], floored["basin_weights"]["jugg"], places=6)
            self.assertEqual(bf["active_basin_names"]["jugg"], ["r14_s2_jugg"])
            self.assertIn("r14_s2_jugg", bf["weights"])

            # 3. Passing raw result inside meta["deploy_minimax_basin_floored"] also serializes cleanly
            p_meta = td_p / "payoff_floored_meta.json"
            export_v5_payoff_json(
                p_meta,
                names,
                floored["weights"],
                M,
                meta={
                    "sim_hash": "test_hash",
                    "mask_version": "test_mask",
                    "deploy_minimax_basin_floored": floored,
                },
                deploy_minimax=base,
            )
            loaded_meta = json.loads(p_meta.read_text(encoding="utf-8"))
            self.assertEqual(
                loaded_meta["meta"]["deploy_minimax_basin_floored"],
                loaded_kw["meta"]["deploy_minimax_basin_floored"],
            )

    def test_py_compile_owned_files(self) -> None:
        for rel in ("rl/nash_psro.py", "tests/test_r15_basin_floor_lp.py"):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
