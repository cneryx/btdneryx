"""
R14 Stage 0 CPU-Only Unit Tests for PSRO Eval Hygiene, Dual-LP `train_meta`,
and Scoreboard `D_map=48` Wiring.

Run strictly on CPU:
  CUDA_VISIBLE_DEVICES="" .\\.venv\\Scripts\\python.exe -m unittest tests/test_r14_eval_hygiene.py -v
"""

from __future__ import annotations

import json
import os
import py_compile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

import btdb_env
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM, build_cand_map_summary
from rl.nash_psro import (
    PayoffMatrixCache,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    solve_blended_train_meta,
    solve_restricted_minimax_deploy,
    solve_restricted_minimax_dual_attacker,
)
from rl.train_v5 import V5_NUM_TYPES, V5_OBS_DIM, V5DFAGruPolicy
import scripts.eval_v4_vs_v5_h2h as eval_v4_v5
import scripts.eval_v5_scoreboard as eval_v5_sb
import scripts.run_nash_psro as run_psro

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestR14EvalHygiene(unittest.TestCase):
    def test_dual_lp_attacker_and_blended_train_meta_on_r13_matrix(self) -> None:
        r13_path = REPO_ROOT / "logs" / "r13_orthogonal" / "payoff_end_deploy_minimax.json"
        self.assertTrue(r13_path.exists(), f"Missing R13 payoff matrix: {r13_path}")
        payload = json.loads(r13_path.read_text(encoding="utf-8"))

        names = [c["meta"]["label"] for c in payload["checkpoints"]]
        k = len(names)
        self.assertEqual(k, 15)

        M = np.full((k, k), 0.5, dtype=np.float64)
        mat = payload["h2h"]["matrix"]
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    M[i, j] = float(mat[a][b]["wr_pct"]) / 100.0

        dm_ref = payload["meta"]["deploy_minimax"]
        eligible_indices = list(dm_ref["eligible_indices"])
        eligible_mask = [i in eligible_indices for i in range(k)]

        # 1. Exact Dual-LP Attacker Solver
        dual = solve_restricted_minimax_dual_attacker(M, eligible_indices, names=names)
        q_by_name = dual["attacker_weights_by_name"]
        self.assertAlmostEqual(float(np.sum(dual["attacker_weights"])), 1.0, places=9)
        self.assertTrue(np.all(dual["attacker_weights"] >= -1e-12))
        self.assertAlmostEqual(100.0 * dual["dual_value"], 78.3534, delta=0.05)
        self.assertAlmostEqual(100.0 * q_by_name["exp_r13_self"], 50.62, delta=0.10)
        self.assertAlmostEqual(100.0 * q_by_name["exp_r13_cross"], 27.70, delta=0.10)
        self.assertAlmostEqual(100.0 * q_by_name["r13_s2_jugg"], 21.68, delta=0.10)

        # 2. Primal deploy_minimax exposes exact dual attacker_weights / q_star with zero duality gap
        primal = solve_restricted_minimax_deploy(M, eligible_indices, names=names)
        self.assertIn("attacker_weights", primal)
        self.assertIn("q_star", primal)
        self.assertLess(float(primal["duality_gap"]), 1e-6)
        self.assertAlmostEqual(100.0 * primal["minimax_attacker_wr"], 78.3534, delta=0.05)
        np.testing.assert_allclose(primal["attacker_weights"], dual["attacker_weights"], atol=1e-9)

        # 3. Blended train_meta: 0.70 * q* + 0.30 * QRE(tau=0.12) + 0.01 floor
        blended = solve_blended_train_meta(
            M,
            names,
            eligible_mask,
            dual_weight=0.70,
            qre_tau=0.12,
            min_floor=0.01,
        )
        w_blend = blended["weights"]
        self.assertAlmostEqual(float(np.sum(w_blend)), 1.0, places=9)
        self.assertTrue(np.all(w_blend >= 0.01 - 1e-9))
        self.assertGreater(
            blended["weights_by_name"]["exp_r13_cross"],
            0.20,
            f"Blended train_meta must give exp_r13_cross > 20%, got {blended['weights_by_name']['exp_r13_cross']:.4f}",
        )
        self.assertAlmostEqual(100.0 * blended["dual_value"], 78.3534, delta=0.05)

    def test_export_v5_payoff_json_preserves_draws_telemetry_and_seat_skew(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_p = td_p / "payoff_matrix.json"
            cache = PayoffMatrixCache(cache_p)
            shas = ["sha_a", "sha_b", "sha_c"]
            names = ["pol_a", "pol_b", "pol_c"]

            # Cell (0, 1): exact 276-1-123 (wr = 69.125%), avg_r=18.42, r20_pct=37.5, seat skew=+4.25pp
            cache.put_symmetric_pair(
                "sha_a",
                "sha_b",
                "simhash_r14",
                "mask_r14",
                400,
                1,
                200,
                {
                    "w": 276,
                    "d": 1,
                    "l": 123,
                    "score": (276 + 0.5) / 400.0,
                    "ci_lo": 0.644,
                    "ci_hi": 0.735,
                    "avg_r": 18.42,
                    "r20_pct": 37.5,
                    "upg_farm_p1": 9.1,
                    "net_max_20": 4.0,
                    "a_as_p0_wr_pct": 71.25,
                    "a_as_p1_wr_pct": 67.00,
                    "seat_skew_pp": 4.25,
                    "seat_skew_z": 0.92,
                    "seed_scores": [1.0, 0.5, 0.75, 0.25],
                },
            )
            cache.put_symmetric_pair(
                "sha_a",
                "sha_c",
                "simhash_r14",
                "mask_r14",
                400,
                1,
                200,
                {
                    "w": 180,
                    "d": 4,
                    "l": 216,
                    "score": (180 + 2.0) / 400.0,
                    "ci_lo": 0.405,
                    "ci_hi": 0.505,
                    "avg_r": 16.80,
                    "r20_pct": 21.25,
                    "upg_farm_p1": 7.0,
                    "net_max_20": 3.0,
                    "a_as_p0_wr_pct": 44.5,
                    "a_as_p1_wr_pct": 46.5,
                    "seat_skew_pp": -2.0,
                    "seat_skew_z": -0.40,
                    "seed_scores": [0.5, 0.5, 0.25, 0.5],
                },
            )
            cache.put_symmetric_pair(
                "sha_b",
                "sha_c",
                "simhash_r14",
                "mask_r14",
                400,
                1,
                200,
                {
                    "w": 210,
                    "d": 2,
                    "l": 188,
                    "score": (210 + 1.0) / 400.0,
                    "ci_lo": 0.478,
                    "ci_hi": 0.576,
                    "avg_r": 17.50,
                    "r20_pct": 28.0,
                    "upg_farm_p1": 8.0,
                    "net_max_20": 3.5,
                    "a_as_p0_wr_pct": 53.5,
                    "a_as_p1_wr_pct": 52.0,
                    "seat_skew_pp": 1.5,
                    "seat_skew_z": 0.30,
                    "seed_scores": [0.75, 0.5, 0.5, 0.25],
                },
            )
            cache.save()

            # Reload from disk and verify mirrored seat_skew & seed_scores persistence
            cache2 = PayoffMatrixCache(cache_p)
            rec_ba = cache2.get("sha_b", "sha_a", "simhash_r14", "mask_r14", 400, 1, 200)
            self.assertIsNotNone(rec_ba)
            self.assertEqual(rec_ba["w"], 123)
            self.assertEqual(rec_ba["d"], 1)
            self.assertEqual(rec_ba["l"], 276)
            self.assertAlmostEqual(rec_ba["a_as_p0_wr_pct"], 33.0, places=3)
            self.assertAlmostEqual(rec_ba["a_as_p1_wr_pct"], 28.75, places=3)
            self.assertAlmostEqual(rec_ba["seat_skew_pp"], 4.25, places=3)
            self.assertEqual(rec_ba["seed_scores"], [0.0, 0.5, 0.25, 0.75])

            M, _, _ = cache2.build_matrix(shas, "simhash_r14", "mask_r14", 400, 1, 200)
            cells = cache2.build_cells_map(shas, "simhash_r14", "mask_r14", 400, 1, 200)
            out_json = td_p / "payoff_export.json"
            payload = export_v5_payoff_json(
                out_json,
                names,
                [0.4, 0.3, 0.3],
                M,
                meta={"sim_hash": "simhash_r14", "mask_version": "mask_r14", "games_per_pair": 400, "cells": cells},
            )

            ab = payload["h2h"]["matrix"]["pol_a"]["pol_b"]
            self.assertEqual((ab["a_wins"], ab["draws"], ab["b_wins"]), (276, 1, 123))
            self.assertAlmostEqual(ab["wr_pct"], 69.125, places=3)
            self.assertAlmostEqual(ab["avg_round"], 18.42, places=2)
            self.assertAlmostEqual(ab["r20_pct"], 37.5, places=2)
            self.assertAlmostEqual(ab["a_as_p0_wr_pct"], 71.25, places=2)
            self.assertAlmostEqual(ab["a_as_p1_wr_pct"], 67.00, places=2)
            self.assertAlmostEqual(ab["seat_skew_pp"], 4.25, places=2)
            self.assertAlmostEqual(ab["seat_skew_z"], 0.92, places=2)

            sk = payload["h2h"]["seat_skew"]
            self.assertEqual(sk["n_pairs"], 3)
            self.assertAlmostEqual(sk["max_abs_pp"], 4.25, places=3)
            self.assertAlmostEqual(sk["mean_abs_pp"], (4.25 + 2.0 + 1.5) / 3.0, places=3)

    def test_evaluate_exploiter_vs_nash_mixture_paired_and_multinomial_fallback(self) -> None:
        rng = np.random.default_rng(123)
        s0 = rng.choice([0.0, 0.5, 1.0], size=80, p=[0.25, 0.05, 0.70])
        s1 = rng.choice([0.0, 0.5, 1.0], size=80, p=[0.45, 0.05, 0.50])
        per_mem = {"m0": float(s0.mean()), "m1": float(s1.mean())}
        weights = {"m0": 0.6, "m1": 0.4}

        # 1. With paired seed_scores_by_member
        res_paired = evaluate_exploiter_vs_nash_mixture(
            per_mem,
            weights,
            seed_scores_by_member={"m0": s0, "m1": s1},
            n_boot=2000,
            seed=7,
            gate_threshold=0.68,
        )
        self.assertEqual(res_paired["ci_method"], "paired_seed_bootstrap")
        self.assertIsNotNone(res_paired["ci_lo"])
        self.assertIsNotNone(res_paired["ci_hi"])
        self.assertEqual(res_paired["n_seeds_paired"], 80)
        self.assertLess(res_paired["ci_lo"], res_paired["mixture_score"])
        self.assertLess(res_paired["mixture_score"], res_paired["ci_hi"])

        # 2. Without seed_scores_by_member + with explicit member_wdl -> 10,000-resample multinomial fallback
        res_wdl = evaluate_exploiter_vs_nash_mixture(
            {"m0": 276.5 / 400.0, "m1": 210.0 / 400.0},
            weights,
            seed_scores_by_member=None,
            member_wdl={"m0": (276, 1, 123), "m1": (208, 4, 188)},
            seed=7,
            gate_threshold=0.68,
        )
        self.assertEqual(res_wdl["ci_method"], "multinomial_wdl_bootstrap")
        self.assertGreaterEqual(res_wdl["n_boot"], 10000)
        self.assertIsNotNone(res_wdl["ci_lo"])
        self.assertIsNotNone(res_wdl["ci_hi"])
        self.assertIsNotNone(res_wdl["ci_lo_pct"])
        self.assertIsNotNone(res_wdl["ci_hi_pct"])
        self.assertLess(res_wdl["ci_lo"], res_wdl["mixture_score"])
        self.assertLess(res_wdl["mixture_score"], res_wdl["ci_hi"])
        self.assertIsNotNone(res_wdl["per_member"]["m0"]["ci95"])

        # 3. With empty seed_scores_by_member={} and no member_wdl -> STILL never emits None!
        res_empty = evaluate_exploiter_vs_nash_mixture(
            {"m0": 0.70, "m1": 0.50},
            weights,
            seed_scores_by_member={},
            seed=11,
            gate_threshold=0.68,
        )
        self.assertEqual(res_empty["ci_method"], "multinomial_wdl_bootstrap")
        self.assertGreaterEqual(res_empty["n_boot"], 10000)
        self.assertIsNotNone(res_empty["ci_lo"])
        self.assertIsNotNone(res_empty["ci_hi"])
        self.assertLess(res_empty["ci_lo"], res_empty["mixture_score"])
        self.assertLess(res_empty["mixture_score"], res_empty["ci_hi"])

    def test_sim2real_defaults_true_and_no_sim2real_escape_hatch(self) -> None:
        # eval_v5_scoreboard.py
        a_default = eval_v5_sb.parse_args(["--ckpt", "dummy.pt"])
        self.assertTrue(a_default.sim2real)
        a_explicit = eval_v5_sb.parse_args(["--ckpt", "dummy.pt", "--sim2real"])
        self.assertTrue(a_explicit.sim2real)
        a_disabled = eval_v5_sb.parse_args(["--ckpt", "dummy.pt", "--no-sim2real"])
        self.assertFalse(a_disabled.sim2real)

        # eval_v4_vs_v5_h2h.py
        b_default = eval_v4_v5.parse_args(["--v5-ckpt", "v5.pt", "--v4-ckpts", "v4.pt"])
        self.assertTrue(b_default.sim2real)
        b_explicit = eval_v4_v5.parse_args(["--v5-ckpt", "v5.pt", "--v4-ckpts", "v4.pt", "--sim2real"])
        self.assertTrue(b_explicit.sim2real)
        b_disabled = eval_v4_v5.parse_args(["--v5-ckpt", "v5.pt", "--v4-ckpts", "v4.pt", "--no-sim2real"])
        self.assertFalse(b_disabled.sim2real)

    def test_gate_exploitability_068_and_dynamic_scorecard_md(self) -> None:
        self.assertAlmostEqual(run_psro.GATE_EXPLOITABILITY, 0.68, places=9)
        args_def = run_psro.parse_args([])
        self.assertAlmostEqual(args_def.gate_exploitability, 0.68, places=9)
        args_custom = run_psro.parse_args(["--gate-exploitability", "0.70"])
        self.assertAlmostEqual(args_custom.gate_exploitability, 0.70, places=9)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            log_dir = td_p / "logs"
            work_dir = td_p / "work"
            rep = run_psro.run_orchestrator(
                run_psro.parse_args(
                    [
                        "--arch", "v5",
                        "--generations", "1",
                        "--updates-per-gen", "10",
                        "--seeds", "701", "702",
                        "--work-dir", str(work_dir),
                        "--log-dir", str(log_dir),
                        "--dry-run",
                    ]
                )
            )
            self.assertAlmostEqual(rep["config"]["gate_exploitability"], 0.68, places=9)
            md_txt = (log_dir / "scorecard.md").read_text(encoding="utf-8")
            self.assertIn("Gate (<=68%)", md_txt)
            self.assertNotIn("Gate (<=75%)", md_txt)

            # Verify exported payoff_gen1.json preserved non-zero avg_round & r20_pct via meta["cells"]
            payoff1 = json.loads((log_dir / "payoff_gen1.json").read_text(encoding="utf-8"))
            self.assertIn("seat_skew", payoff1["h2h"])
            first_pair = payoff1["h2h"]["pairs"][0]
            self.assertGreater(first_pair["avg_round"], 0.0)
            self.assertGreater(first_pair["r20_pct"], 0.0)

            # Verify dynamic header with custom gate 0.70
            rep_custom = dict(rep)
            rep_custom["config"] = dict(rep["config"], gate_exploitability=0.70)
            md_custom = run_psro._render_scorecard_md(rep_custom)
            self.assertIn("Gate (<=70%)", md_custom)

    def test_bot_telemetry_seat_p0_and_true_game_level_bootstrap(self) -> None:
        # Alternating [1, 0, 1, 0, ...] would collapse to [0.5, 0.5, ...] under adjacent-game pairing!
        alt_scores = [1.0, 0.0] * 100
        stats = {
            k: [0.0] * 200
            for k in (
                "max_farms", "upg_farm_p1", "max_20", "farm_places", "dart_places", "ace_places",
                "sends", "boosts", "reserves", "cancel_reserves", "set_target", "set_ace",
                "abilities", "spikes", "sells",
            )
        }
        res = eval_v5_sb._summarize_v5_bot_telemetry(
            wins=100,
            draws=0,
            losses=100,
            rounds_list=[15] * 200,
            game_stats=stats,
            action_hist=np.zeros((V5_NUM_TYPES,), dtype=np.int64),
            total_awake_steps=200,
            action_names=[f"Act_{i}" for i in range(V5_NUM_TYPES)],
            game_scores=alt_scores,
            boot_seed=42,
        )
        self.assertEqual(res["seat"], "P0")
        # True game-level bootstrap over 200 Bernoulli(0.5) outcomes has CI width ~ 13.8 pp (NOT 0.0!)
        ci_width = res["boot_ci_hi_pct"] - res["boot_ci_lo_pct"]
        self.assertGreater(ci_width, 5.0, f"Adjacent-game pairing bug detected: width={ci_width:.3f}")
        self.assertLess(res["ci_lo_pct"], 50.0)
        self.assertGreater(res["ci_hi_pct"], 50.0)

        # Markdown header must explicitly state seat=P0
        fake_report = {
            "timestamp_utc": "2026-12-26T00:00:00Z",
            "elapsed_s": 1.0,
            "env": {"sim_hash": "a" * 64, "sim_physics_version": "test", "v5_obs_dim": V5_OBS_DIM, "v5_num_types": V5_NUM_TYPES},
            "config": {"games": 200, "frame_skip": 6, "max_ticks": 20000, "greedy": False, "sim2real": True, "map_paths": ["data/maps/offside.toml"]},
            "checkpoints": [
                {
                    "meta": {"label": "pol_a", "spatial_arch": "oracle_ptr", "update": 100, "tag": "t", "obs_dim": V5_OBS_DIM},
                    "bots": {"DfaReferenceBot": res},
                    "aggregate": eval_v5_sb._aggregate_v5_bot_results({"DfaReferenceBot": res}),
                }
            ],
            "h2h": None,
        }
        self.assertEqual(fake_report["checkpoints"][0]["aggregate"]["seat"], "P0")
        md = eval_v5_sb.render_v5_markdown(fake_report)
        self.assertIn("seat=P0", md)

    def test_h2h_seed_ab_equals_seed_ba_and_slot_indexed_pair_scores(self) -> None:
        # 1. Verify eval_v5_scoreboard.evaluate_v5_h2h_pair uses IDENTICAL seed across halves & exports pair_scores
        captured_v5_seeds = []

        def _fake_v5_half(*args, **kwargs):
            captured_v5_seeds.append(kwargs["seed"])
            if len(captured_v5_seeds) == 1:
                # Half 0: A=P0, B=P1
                return {"completed": 4, "p0_wins": 3, "draws": 0, "p1_wins": 1, "rounds": [15, 16, 17, 18], "p0_scores": [1.0, 1.0, 0.0, 1.0]}
            # Half 1: B=P0, A=P1 -> B wins slot 2 & draws slot 1, so A as P1 scores [1.0, 0.5, 0.0, 1.0]
            return {"completed": 4, "p0_wins": 1, "draws": 1, "p1_wins": 2, "rounds": [14, 15, 20, 21], "p0_scores": [0.0, 0.5, 1.0, 0.0]}

        with mock.patch.object(eval_v5_sb, "evaluate_v5_h2h_half", side_effect=_fake_v5_half):
            res_v5 = eval_v5_sb.evaluate_v5_h2h_pair(
                None, None, "data", ["data/maps/offside.toml"], 8, 4, 6, 2000,
                False, None, torch.device("cpu"), torch.float32, seed=99,
            )
        self.assertEqual(len(captured_v5_seeds), 2)
        self.assertEqual(captured_v5_seeds[0], captured_v5_seeds[1], "seed_ab MUST equal seed_ba!")
        self.assertEqual(res_v5["pair_scores"], [1.0, 0.75, 0.0, 1.0])
        self.assertIn("paired_ci_lo_pct", res_v5)
        self.assertIn("paired_ci_hi_pct", res_v5)
        self.assertIn("r20_pct", res_v5)
        self.assertAlmostEqual(res_v5["r20_pct"], 25.0, places=2)

        # 2. Verify eval_v4_vs_v5_h2h.evaluate_v5_vs_v4_pair uses IDENTICAL seed across halves & exports pair_scores
        captured_v4_seeds = []

        def _fake_v4_half(*args, **kwargs):
            # seed is the last positional arg
            captured_v4_seeds.append(kwargs.get("seed", args[-1]))
            if len(captured_v4_seeds) == 1:
                return {"completed": 4, "v5_wins": 2, "draws": 1, "v4_wins": 1, "rounds": [15, 16, 17, 20], "v5_scores": [1.0, 0.5, 0.0, 1.0], "v5_farm_games": 2, "v4_farm_games": 2}
            return {"completed": 4, "v5_wins": 3, "draws": 0, "v4_wins": 1, "rounds": [14, 18, 22, 19], "v5_scores": [1.0, 1.0, 0.0, 1.0], "v5_farm_games": 3, "v4_farm_games": 1}

        with mock.patch.object(eval_v4_v5, "_eval_mixed_half", side_effect=_fake_v4_half):
            res_v4 = eval_v4_v5.evaluate_v5_vs_v4_pair(
                None, {}, None, "data", ["data/maps/offside.toml"], 8, 4, 6, 2000,
                False, None, None, torch.device("cpu"), torch.float32, seed=123,
            )
        self.assertEqual(len(captured_v4_seeds), 2)
        self.assertEqual(captured_v4_seeds[0], captured_v4_seeds[1], "V4-vs-V5 s0 MUST equal s1!")
        self.assertEqual(res_v4["pair_scores"], [1.0, 0.75, 0.0, 1.0])
        self.assertIn("paired_ci_lo_pct", res_v4)
        self.assertIn("paired_ci_hi_pct", res_v4)

    def test_map_summaries_compat_helper_and_cpu_smoke(self) -> None:
        # 1. Verify _call_act_v5_batch_with_map_summaries forwards map_summaries when accepted
        dummy_ms = torch.zeros((1, CAND_MAP_SUMMARY_DIM), dtype=torch.float32)

        def _fn_with_ms(x=0, map_summaries=None):
            return {"x": x, "ms": map_summaries}

        def _fn_without_ms(x=0):
            return {"x": x}

        out_yes = eval_v5_sb._call_act_v5_batch_with_map_summaries(_fn_with_ms, map_summaries=dummy_ms, x=5)
        self.assertIs(out_yes["ms"], dummy_ms)
        out_no = eval_v5_sb._call_act_v5_batch_with_map_summaries(_fn_without_ms, map_summaries=dummy_ms, x=5)
        self.assertEqual(out_no, {"x": 5})

        # 2. Live CPU smoke of evaluate_v5_vs_bot + evaluate_v5_h2h_pair with map_summary_dim=48
        #    (verifies live D_map=48 map_summaries wiring + pair_scores + seat="P0")
        m_kwargs = dict(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        import inspect

        if "map_summary_dim" in inspect.signature(V5DFAGruPolicy.__init__).parameters:
            m_kwargs["map_summary_dim"] = CAND_MAP_SUMMARY_DIM
        m_cpu = V5DFAGruPolicy(**m_kwargs).eval()
        bot_res = eval_v5_sb.evaluate_v5_vs_bot(
            model=m_cpu,
            data_dir=str(REPO_ROOT / "data"),
            map_paths=[str(REPO_ROOT / "data" / "maps" / "offside.toml")],
            bot_mode=26,
            n_games=2,
            batch_size=2,
            frame_skip=6,
            max_ticks=400,
            greedy=True,
            sim2real_mask=None,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=7,
        )
        self.assertEqual(bot_res["seat"], "P0")
        self.assertEqual(bot_res["completed"], 2)

        h2h_res = eval_v5_sb.evaluate_v5_h2h_pair(
            model_a=m_cpu,
            model_b=m_cpu,
            data_dir=str(REPO_ROOT / "data"),
            map_paths=[str(REPO_ROOT / "data" / "maps" / "offside.toml")],
            n_games=4,
            batch_size=2,
            frame_skip=6,
            max_ticks=400,
            greedy=True,
            sim2real_mask=None,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            seed=19,
        )
        self.assertEqual(h2h_res["completed"], 4)
        self.assertEqual(len(h2h_res["pair_scores"]), 2)
        for ps in h2h_res["pair_scores"]:
            self.assertIn(ps, (0.0, 0.25, 0.5, 0.75, 1.0))

    def test_py_compile_all_owned_files(self) -> None:
        for rel in (
            "rl/nash_psro.py",
            "scripts/eval_v5_scoreboard.py",
            "scripts/eval_v4_vs_v5_h2h.py",
            "scripts/run_nash_psro.py",
            "tests/test_r14_eval_hygiene.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
