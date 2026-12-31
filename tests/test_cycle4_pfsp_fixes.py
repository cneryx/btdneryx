"""
CPU-only unit tests for Pre-Cycle-4 PFSP (`compute_nash_adapt_probs`), Offside-specific EMA tracking,
new CLI flags, and fixed counterfactual search wiring in `rl/train_v5.py`.
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.train_v5 import compute_nash_adapt_probs, parse_args, run_v5_training


def _legacy_additive_wipeout_probs(
    base_probs: np.ndarray,
    ema_wrs: np.ndarray,
    games: np.ndarray,
    solved_wr: float = 0.88,
    solved_min_games: int = 40,
    solved_cap: float = 0.08,
    hard_wr: float = 0.65,
    hard_min_games: int = 20,
    hard_boost: float = 2.0,
    single_cap: float = 0.28,
    min_floor: float = 0.01,
) -> np.ndarray:
    """Reference implementation of the pre-Cycle-4 additive-shift + lower-bound wipeout bug."""
    p = np.asarray(base_probs, dtype=np.float64).copy()
    p /= float(p.sum())
    k = int(p.size)
    ema = np.asarray(ema_wrs, dtype=np.float64)
    g = np.asarray(games, dtype=np.float64)
    eff_floor = float(min(max(min_floor, 0.0), 0.5 / float(k)))
    eff_cap = float(min(1.0, max(single_cap, 1.0 / float(k) + 1e-6)))
    eff_solved_cap = float(min(eff_cap, max(eff_floor, solved_cap)))
    lo = np.full((k,), eff_floor, dtype=np.float64)
    hi = np.full((k,), eff_cap, dtype=np.float64)
    is_solved = (g >= float(solved_min_games)) & (ema > float(solved_wr))
    is_hard = (~is_solved) & (g >= float(hard_min_games)) & (ema < float(hard_wr))
    for i in range(k):
        if bool(is_solved[i]):
            p[i] = min(float(p[i]), eff_solved_cap)
            hi[i] = eff_solved_cap
        elif bool(is_hard[i]):
            boosted = min(eff_cap, max(float(p[i]) * float(hard_boost), eff_solved_cap))
            p[i] = boosted
            lo[i] = max(eff_floor, boosted)
    if float(lo.sum()) > 1.0 - 1e-12:
        lo[:] = eff_floor
    t_lo = float(np.min(lo - p)) - 1.0
    t_hi = float(np.max(hi - p)) + 1.0
    for _ in range(80):
        t_mid = 0.5 * (t_lo + t_hi)
        if float(np.clip(p + t_mid, lo, hi).sum()) < 1.0:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return np.clip(p + 0.5 * (t_lo + t_hi), lo, hi)


class TestCycle4PfspFixes(unittest.TestCase):
    def test_cycle3_u100_nine_hard_opponents_no_additive_wipeout(self) -> None:
        """
        Exact reproduction of Cycle-3 U=100 (14 opponents, 9 simultaneous `is_hard`):
          - Old additive wipeout crushed `offside_s14_jugg_defender` (ema=39.1%, base=0.015) down to ~1.4%.
          - New proportional lower-bound shrink + multiplicative projection gives it >= 4.5%
            and strictly higher than solved `exp_farm18_cross`!
        """
        names = [
            "hard_top_1",
            "hard_top_2",
            "hard_top_3",
            "hard_mid_1",
            "hard_mid_2",
            "hard_mid_3",
            "hard_low_1",
            "hard_low_2",
            "offside_s14_jugg_defender",  # index 8: 9th simultaneous is_hard opponent
            "exp_farm18_cross",           # index 9: solved opponent
            "neutral_1",
            "neutral_2",
            "neutral_3",
            "neutral_4",
        ]
        # Base Nash weights summing to 1.0 across 14 opponents
        base = np.array(
            [0.145, 0.135, 0.120, 0.105, 0.090, 0.080, 0.040, 0.025, 0.015, 0.110, 0.055, 0.040, 0.025, 0.015],
            dtype=np.float64,
        )
        self.assertAlmostEqual(float(base.sum()), 1.0, places=12)

        ema = np.array(
            [0.42, 0.48, 0.51, 0.45, 0.52, 0.55, 0.49, 0.58, 0.391, 0.96, 0.74, 0.78, 0.80, 0.75],
            dtype=np.float64,
        )
        games = np.array(
            [120, 110, 100, 95, 90, 85, 70, 60, 45, 130, 80, 75, 65, 50],
            dtype=np.float64,
        )
        jugg_idx = names.index("offside_s14_jugg_defender")
        solved_idx = names.index("exp_farm18_cross")

        # Confirm the old bug genuinely reproduces the ~1.4% wipeout on this exact fixture
        p_old = _legacy_additive_wipeout_probs(base, ema, games)
        self.assertLess(
            float(p_old[jugg_idx]),
            0.025,
            f"Fixture should reproduce old wipeout (<2.5%), got {100.0 * p_old[jugg_idx]:.2f}%",
        )

        # Verify the fixed multiplicative projection rescues offside_s14_jugg_defender
        p_new = compute_nash_adapt_probs(base, ema, games)
        self.assertTrue(np.isfinite(p_new).all())
        self.assertAlmostEqual(float(p_new.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(p_new.min()), 0.01 - 1e-12)
        self.assertLessEqual(float(p_new.max()), 0.28 + 1e-12)
        self.assertGreaterEqual(
            float(p_new[jugg_idx]),
            0.045,
            f"Expected offside_s14_jugg_defender >= 4.5%, got {100.0 * p_new[jugg_idx]:.2f}% (p={p_new})",
        )
        self.assertGreater(
            float(p_new[jugg_idx]),
            float(p_new[solved_idx]) + 0.02,
            f"Hard jugg_defender ({p_new[jugg_idx]:.4f}) must strictly exceed solved exp_farm18_cross ({p_new[solved_idx]:.4f})",
        )
        # Also verify with Cycle-4 tighter bounds (min_floor=0.02, single_cap=0.22)
        p_c4 = compute_nash_adapt_probs(base, ema, games, min_floor=0.02, single_cap=0.22)
        self.assertAlmostEqual(float(p_c4.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(p_c4.min()), 0.02 - 1e-12)
        self.assertLessEqual(float(p_c4.max()), 0.22 + 1e-12)
        self.assertGreaterEqual(float(p_c4[jugg_idx]), 0.045)
        self.assertGreater(float(p_c4[jugg_idx]), float(p_c4[solved_idx]))

    def test_min_games_explore_prevents_n0_starvation(self) -> None:
        """
        `min_games_explore=30` boosts `n=0` opponents cleanly above `min_floor`, both in a
        normal league AND even under 9 simultaneous `is_hard` opponents.
        """
        k = 14
        base = np.array(
            [0.145, 0.135, 0.120, 0.105, 0.090, 0.080, 0.040, 0.025, 0.020, 0.110, 0.055, 0.040, 0.030, 0.005],
            dtype=np.float64,
        )
        self.assertAlmostEqual(float(base.sum()), 1.0, places=12)

        # Case A: Normal regime (2 hard, 2 solved, index 13 unvisited at n=0)
        ema_norm = np.array([0.50, 0.55, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.95, 0.94, 0.75, 0.75, 0.50])
        g_norm = np.array([100, 100, 80, 80, 80, 80, 80, 80, 80, 100, 100, 80, 80, 0], dtype=np.float64)
        p_no_exp = compute_nash_adapt_probs(base, ema_norm, g_norm, min_games_explore=0)
        p_exp = compute_nash_adapt_probs(base, ema_norm, g_norm, min_games_explore=30)
        self.assertAlmostEqual(float(p_exp.sum()), 1.0, places=12)
        self.assertGreater(float(p_exp[-1]), 0.05, f"Unvisited opponent not boosted cleanly: {p_exp[-1]:.4f}")
        self.assertGreater(float(p_exp[-1]), float(p_no_exp[-1]) * 3.0)

        # Case B: Extreme regime (9 simultaneous is_hard + index 13 unvisited at n=0)
        ema_9h = np.array([0.42, 0.48, 0.51, 0.45, 0.52, 0.55, 0.49, 0.58, 0.391, 0.96, 0.74, 0.78, 0.80, 0.50])
        g_9h = np.array([120, 110, 100, 95, 90, 85, 70, 60, 45, 130, 80, 75, 65, 0], dtype=np.float64)
        p_9h_exp = compute_nash_adapt_probs(base, ema_9h, g_9h, min_games_explore=30)
        self.assertAlmostEqual(float(p_9h_exp.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(p_9h_exp.min()), 0.01 - 1e-12)
        self.assertLessEqual(float(p_9h_exp.max()), 0.28 + 1e-12)
        self.assertGreater(
            float(p_9h_exp[-1]),
            0.03,
            f"n=0 opponent starved under 9 hard opponents: {100.0 * p_9h_exp[-1]:.2f}%",
        )
        # Once games reach >= min_games_explore, exploration boost turns off (exact match with min_games_explore=0)
        g_done = g_norm.copy()
        g_done[-1] = 30.0
        p_after = compute_nash_adapt_probs(base, ema_norm, g_done, min_games_explore=30)
        p_after_no_exp = compute_nash_adapt_probs(base, ema_norm, g_done, min_games_explore=0)
        self.assertTrue(np.allclose(p_after, p_after_no_exp, atol=1e-12))

    def test_offside_ema_worst_case_override(self) -> None:
        """
        `ema_offside_wrs` overrides pooled `ema` via `min(ema, ema_offside)` when
        `games_offside >= offside_min_games` (default 10):
          - Pooled 68% EMA cannot hide a 15% Offside EMA -> opponent is promoted to `is_hard`!
          - Pooled 95% EMA cannot falsely cap an opponent as `is_solved` when Offside EMA is 30%!
          - When `games_offside < 10`, pooled EMA is unchanged.
          - High Offside EMA (99%) never masks a bad pooled EMA (35%).
        """
        base = np.array([0.12, 0.14, 0.18, 0.18, 0.19, 0.19], dtype=np.float64)
        ema_pooled = np.array([0.68, 0.95, 0.75, 0.75, 0.35, 0.75], dtype=np.float64)
        games_total = np.array([80, 100, 80, 80, 80, 80], dtype=np.float64)

        # Without offside tracking: idx 0 is neutral (68%), idx 1 is solved (95% -> <=0.08), idx 4 is hard (35%)
        p_pooled_only = compute_nash_adapt_probs(base, ema_pooled, games_total)
        self.assertLessEqual(float(p_pooled_only[1]), 0.08 + 1e-12)
        self.assertGreaterEqual(float(p_pooled_only[4]), 0.28 - 1e-12)

        # With offside tracking:
        #   idx 0: offside EMA 15% (g_off=12 >= 10) -> eff_ema=0.15 -> is_hard! boosted to >= 0.24
        #   idx 1: offside EMA 30% (g_off=15 >= 10) -> eff_ema=0.30 -> NOT solved, is_hard! boosted to 0.28
        #   idx 2: offside EMA 10% (g_off=9 < 10)   -> ignored (below offside_min_games=10)
        #   idx 4: offside EMA 99% (g_off=25 >= 10) -> min(0.35, 0.99) = 0.35 -> still hard!
        ema_off = np.array([0.15, 0.30, 0.10, 0.80, 0.99, 0.75], dtype=np.float64)
        g_off = np.array([12, 15, 9, 20, 25, 20], dtype=np.float64)
        p_off = compute_nash_adapt_probs(
            base, ema_pooled, games_total, ema_offside_wrs=ema_off, games_offside=g_off
        )
        self.assertAlmostEqual(float(p_off.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(p_off[0]), 0.23 - 1e-12, f"Hidden Offside leak not boosted: {p_off}")
        self.assertGreater(float(p_off[0]), float(p_pooled_only[0]) + 0.08)
        self.assertGreaterEqual(float(p_off[1]), 0.25 - 1e-12, f"Offside-failing opp stayed solved: {p_off}")
        self.assertGreaterEqual(float(p_off[4]), 0.25 - 1e-12, f"High Offside EMA masked bad pooled EMA: {p_off}")
        # idx 2 (g_off=9 < 10) must NOT be treated as hard
        self.assertLess(float(p_off[2]), float(p_off[0]))

    def test_cold_start_exact_and_randomized_stress_bounds(self) -> None:
        """
        Cold-start returns exact `base_probs` when feasible, and 250 randomized stress trials
        across K in [1..24], arbitrary floors/caps/explore/offside/NaNs satisfy exact sum-to-1
        and `[eff_floor, eff_cap]` bounds with zero NaNs.
        """
        # Cold-start exact preservation
        base = np.array([0.22, 0.19, 0.15, 0.13, 0.11, 0.09, 0.06, 0.05], dtype=np.float64)
        p_cold = compute_nash_adapt_probs(base, np.full(8, 0.5), np.zeros(8))
        self.assertTrue(np.allclose(p_cold, base, atol=1e-12), (p_cold, base))

        # Randomized stress suite
        rng = np.random.default_rng(20260401)
        for trial in range(250):
            k = int(rng.integers(1, 25))
            raw = rng.exponential(scale=1.0, size=k)
            if trial % 10 == 0:
                raw[rng.random(k) < 0.4] = 0.0  # sparse zero-weight Nash entries
            if trial % 17 == 0:
                raw[0] = np.nan
            ema = rng.uniform(0.0, 1.0, size=k)
            g = rng.integers(0, 200, size=k).astype(np.float64)
            if trial % 7 == 0:
                g[rng.random(k) < 0.3] = 0.0
            min_floor = float(rng.choice([0.0, 0.005, 0.01, 0.02, 0.05]))
            single_cap = float(rng.choice([0.15, 0.22, 0.28, 0.40, 1.0]))
            min_explore = int(rng.choice([0, 0, 15, 30]))
            use_off = bool(trial % 2 == 0)
            ema_off = rng.uniform(0.0, 1.0, size=k) if use_off else None
            g_off = rng.integers(0, 50, size=k).astype(np.float64) if use_off else None

            out = compute_nash_adapt_probs(
                raw,
                ema,
                g,
                single_cap=single_cap,
                min_floor=min_floor,
                ema_offside_wrs=ema_off,
                games_offside=g_off,
                min_games_explore=min_explore,
            )
            self.assertEqual(out.shape, (k,))
            self.assertTrue(np.isfinite(out).all(), f"Non-finite output on trial {trial}: {out}")
            self.assertAlmostEqual(float(out.sum()), 1.0, places=11, msg=f"Sum != 1 on trial {trial}: {out.sum()}")
            if k >= 2:
                eff_floor = float(min(max(min_floor, 0.0), 0.5 / float(k)))
                eff_cap = float(min(1.0, max(single_cap, 1.0 / float(k) + 1e-6)))
                self.assertGreaterEqual(
                    float(out.min()),
                    eff_floor - 1e-10,
                    f"Min below eff_floor on trial {trial}: min={out.min()} < {eff_floor}",
                )
                self.assertLessEqual(
                    float(out.max()),
                    eff_cap + 1e-10,
                    f"Max above eff_cap on trial {trial}: max={out.max()} > {eff_cap}",
                )

    def test_cli_flags_and_search_defaults(self) -> None:
        """
        Verifies legacy defaults and explicit parsing for the 4 new PFSP flags,
        bumped `--search-r` default == 8, `--search-every` default == 0, and
        backward-compatible `--allow-broken-search` no-op flag.
        """
        ns_def = parse_args([])
        self.assertAlmostEqual(float(ns_def.pfsp_nash_min_floor), 0.01, places=12)
        self.assertAlmostEqual(float(ns_def.pfsp_nash_single_cap), 0.28, places=12)
        self.assertEqual(int(ns_def.pfsp_nash_min_explore), 0)
        self.assertFalse(bool(ns_def.pfsp_offside_track))
        self.assertEqual(int(ns_def.search_every), 0)
        self.assertEqual(int(ns_def.search_r), 8)
        self.assertFalse(bool(ns_def.allow_broken_search))

        ns_c4 = parse_args(
            [
                "--pfsp-mode", "nash_adapt",
                "--pfsp-nash-min-floor", "0.02",
                "--pfsp-nash-single-cap", "0.22",
                "--pfsp-nash-min-explore", "30",
                "--pfsp-offside-track",
                "--search-every", "25",
                "--allow-broken-search",
            ]
        )
        self.assertEqual(ns_c4.pfsp_mode, "nash_adapt")
        self.assertAlmostEqual(float(ns_c4.pfsp_nash_min_floor), 0.02, places=12)
        self.assertAlmostEqual(float(ns_c4.pfsp_nash_single_cap), 0.22, places=12)
        self.assertEqual(int(ns_c4.pfsp_nash_min_explore), 30)
        self.assertTrue(bool(ns_c4.pfsp_offside_track))
        self.assertEqual(int(ns_c4.search_every), 25)
        self.assertEqual(int(ns_c4.search_r), 8)
        self.assertTrue(bool(ns_c4.allow_broken_search))

    def test_train_v5_search_and_offside_wiring_invariants(self) -> None:
        """Static wiring check confirming R6 guard removal, self-play mask, distill_optimizer, and Offside tracking."""
        src = inspect.getsource(run_v5_training)
        # R6 broken-search ValueError guard must be removed
        self.assertNotIn("unresolved R6 audit blockers", src)
        self.assertNotIn("allow_broken_search", src)
        # Fixed search caller hooks must be wired
        self.assertIn("default_selfplay_mask=search_sp_mask", src)
        self.assertIn("is_selfplay_mask=search_sp_mask", src)
        self.assertIn("build_distill_optimizer(", src)
        self.assertIn("distill_optimizer=search_distill_opt", src)
        self.assertIn("forbid_subbrf_farm_p2=forbid_subbrf_farm_p2", src)
        self.assertIn("rnd_np[d0_bool] = 1", src)
        # Offside PFSP tracking hooks must be wired
        self.assertIn("offside_map_ids", src)
        self.assertIn("env_v5_ep_map_id", src)
        self.assertIn("league_offside_ema_wr", src)
        self.assertIn("league_offside_games", src)


if __name__ == "__main__":
    unittest.main()
