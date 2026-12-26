"""
CPU-Only 66-Map Live-Play Readiness Verification Suite (`tests/test_btdb_live_readiness.py`).

Verifies end-to-end CPU readiness of `btdb_live/` (`v5_adapter.py`, `state_tracker.py`,
`executor.py`, `config.py`, `map_loader.py`, `run_live.py`, and `benchmark_readiness.py`):
  1. Cold oracle + `build_cand_map_summary` loading across all 66 active maps.
  2. Real R13 `deploy_minimax` Post-Main 3-member ensemble (`r13_s1_gen`, `r13_s2_jugg`,
     `r12_s1`) exported cleanly via `scripts/export_deploy_bundle.py` and stressed for
     10 ticks/map across all 66 maps on CPU vs the 300 ms live tick budget.
  3. Synthetic R14 `map_summary_dim=48` checkpoint warm-started from `r13_s1_gen` via
     `load_cand_map_summary_state_strict_compat` (verified 0.00e+00 warm-start drift)
     and stressed for 10 ticks/map across all 66 maps on CPU.
  4. Exhaustive 52-type V5 action-decoding & playfield-bounds verification across all 66 maps
     (0 crashes, 0 out-of-bounds clicks in `[0, 800]x[0, 600]`, 0 NaNs).
  5. End-to-end offline dry-run check via `btdb_live/run_live.py --offline ... --dry-run`.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .venv/Scripts/python.exe -m unittest tests/test_btdb_live_readiness.py -v
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btdb_live.benchmark_readiness import (
    DEFAULT_OFFLINE_FRAME,
    DEFAULT_PAYOFF_JSON,
    DEFAULT_TICK_BUDGET_MS,
    DEFAULT_WARMSTART_CKPT,
    _load_all_map_profiles,
    benchmark_agent_across_maps,
    benchmark_cold_oracle_and_summary,
    build_synthetic_r14_map_summary_checkpoint,
    export_r13_deploy_bundle_to_temp,
    get_process_memory_mb,
    run_offline_dry_run_check,
    verify_52_action_decoding_all_maps,
)
from btdb_live.config import V5_NUM_TYPES, load_specs
from btdb_live.v5_adapter import V5LiveAgent
from rl.cand_map_summary import CAND_MAP_SUMMARY_DIM
from rl.map_partitions import ALL_ACTIVE_MAPS


class TestBtdbLive66MapReadiness(unittest.TestCase):
    """66-map CPU-only latency, action-decoding, and offline dry-run readiness tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="test_btdb_live_readiness_")
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.specs = load_specs()
        cls.map_profiles = _load_all_map_profiles(ALL_ACTIVE_MAPS)

        cls.bundle_path = cls.tmp_path / "r13_post_main_deploy_minimax_bundle.json"
        cls.export_info = export_r13_deploy_bundle_to_temp(
            DEFAULT_PAYOFF_JSON,
            cls.bundle_path,
            min_weight=1e-4,
            verify_load_cpu=True,
        )
        cls.agent_r13 = V5LiveAgent(
            ensemble_json=cls.bundle_path,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=2026,
            specs=cls.specs,
        )

        cls.r14_ckpt_path = cls.tmp_path / "r14_synth_d48_warmstart.pt"
        cls.r14_build_info = build_synthetic_r14_map_summary_checkpoint(
            DEFAULT_WARMSTART_CKPT,
            cls.r14_ckpt_path,
            map_summary_dim=CAND_MAP_SUMMARY_DIM,
        )
        cls.agent_r14 = V5LiveAgent(
            ckpt_path=cls.r14_ckpt_path,
            map_slug="offside",
            device="cpu",
            deterministic=True,
            seed=2026,
            specs=cls.specs,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_1_cold_oracle_and_map_summary_all_66_maps(self) -> None:
        res = benchmark_cold_oracle_and_summary(ALL_ACTIVE_MAPS)
        self.assertEqual(res["maps_tested"], 66)
        self.assertTrue(res["passed"])
        self.assertEqual(res["nan_count"], 0)
        self.assertEqual(res["zero_valid_pools"], 0)
        self.assertLess(res["combined_cold_load_ms"]["max_ms"], DEFAULT_TICK_BUDGET_MS)
        for slug in ALL_ACTIVE_MAPS:
            entry = res["per_map"][slug]
            self.assertTrue(entry["finite"], f"Non-finite oracle/summary on {slug}")
            self.assertGreater(entry["valid_dart"], 0, f"Zero valid Dart spots on {slug}")
            self.assertGreater(entry["valid_farm"], 0, f"Zero valid Farm spots on {slug}")
            self.assertGreater(entry["valid_ace"], 0, f"Zero valid Ace spots on {slug}")

    def test_2_r13_deploy_minimax_ensemble_all_66_maps_cpu(self) -> None:
        expected_members = {"r13_s1_gen", "r13_s2_jugg", "r12_s1"}
        self.assertTrue(self.export_info["cpu_verify_passed"])
        self.assertEqual(set(self.export_info["member_names"]), expected_members)
        self.assertLess(self.export_info["weight_drift"], 1e-6)
        self.assertEqual(self.agent_r13.device.type, "cpu")
        self.assertEqual(set(self.agent_r13.member_names), expected_members)

        bench = benchmark_agent_across_maps(
            self.agent_r13,
            map_slugs=ALL_ACTIVE_MAPS,
            ticks_per_map=10,
            specs=self.specs,
            map_profiles=self.map_profiles,
            budget_ms=DEFAULT_TICK_BUDGET_MS,
            rotate_members=True,
        )
        self.assertTrue(bench["passed"])
        self.assertEqual(bench["maps_tested"], 66)
        self.assertEqual(bench["total_ticks"], 660)
        self.assertEqual(bench["crash_count"], 0)
        self.assertEqual(bench["nan_count"], 0)
        self.assertEqual(bench["illegal_count"], 0)
        self.assertEqual(bench["oob_count"], 0)
        self.assertEqual(bench["over_budget_ticks"], 0)
        self.assertEqual(set(bench["members_exercised"].keys()), expected_members)
        self.assertLess(bench["tick_latency_ms"]["p99_ms"], DEFAULT_TICK_BUDGET_MS)
        self.assertLess(bench["tick_latency_ms"]["max_ms"], DEFAULT_TICK_BUDGET_MS)

    def test_3_synthetic_r14_d48_warmstart_all_66_maps_cpu(self) -> None:
        self.assertEqual(self.r14_build_info["map_summary_dim"], CAND_MAP_SUMMARY_DIM)
        self.assertEqual(self.r14_build_info["warm_start_mode"], "warm_start_legacy")
        self.assertEqual(self.r14_build_info["max_logit_drift"], 0.0)
        self.assertEqual(self.r14_build_info["max_val_drift"], 0.0)
        self.assertEqual(self.agent_r14.active_member.map_summary_dim, CAND_MAP_SUMMARY_DIM)
        self.assertEqual(self.agent_r14.device.type, "cpu")

        bench = benchmark_agent_across_maps(
            self.agent_r14,
            map_slugs=ALL_ACTIVE_MAPS,
            ticks_per_map=10,
            specs=self.specs,
            map_profiles=self.map_profiles,
            budget_ms=DEFAULT_TICK_BUDGET_MS,
            rotate_members=False,
        )
        self.assertTrue(bench["passed"])
        self.assertEqual(bench["maps_tested"], 66)
        self.assertEqual(bench["total_ticks"], 660)
        self.assertEqual(bench["map_summary_dim"], CAND_MAP_SUMMARY_DIM)
        self.assertEqual(bench["crash_count"], 0)
        self.assertEqual(bench["nan_count"], 0)
        self.assertEqual(bench["illegal_count"], 0)
        self.assertEqual(bench["oob_count"], 0)
        self.assertEqual(bench["over_budget_ticks"], 0)
        self.assertLess(bench["tick_latency_ms"]["p99_ms"], DEFAULT_TICK_BUDGET_MS)
        self.assertLess(bench["tick_latency_ms"]["max_ms"], DEFAULT_TICK_BUDGET_MS)

    def test_4_exhaustive_52_action_decoding_and_bounds_all_66_maps(self) -> None:
        audit = verify_52_action_decoding_all_maps(
            self.agent_r13,
            map_slugs=ALL_ACTIVE_MAPS,
            specs=self.specs,
            map_profiles=self.map_profiles,
        )
        self.assertTrue(audit["passed"], f"Action audit failed: {audit.get('notes')}")
        self.assertEqual(audit["maps_tested"], 66)
        self.assertEqual(audit["action_types_covered"], V5_NUM_TYPES)
        self.assertEqual(audit["missing_action_types"], [])
        self.assertEqual(audit["crash_count"], 0)
        self.assertEqual(audit["oob_click_count"], 0)
        self.assertEqual(audit["oob_canonical_count"], 0)
        self.assertEqual(audit["nan_count"], 0)
        self.assertGreater(audit["total_oracle_candidates_checked"], 10000)
        self.assertGreater(audit["total_executor_clicks_verified"], 10000)
        # Verify all major LiveExecutor plan categories were exercised
        for expected_plan in (
            "noop",
            "place",
            "upgrade",
            "sell",
            "toggle_target",
            "cycle_ace",
            "ability_smfc",
            "ability_gz",
            "collect_bank",
            "tower_boost",
            "bloon_boost",
            "spikes",
            "send",
        ):
            self.assertIn(expected_plan, audit["plan_types_exercised"])

    def test_5_offline_dry_run_r13_bundle_and_memory_probe(self) -> None:
        off = run_offline_dry_run_check(self.bundle_path, offline_frame=DEFAULT_OFFLINE_FRAME)
        self.assertTrue(off["passed"], f"Offline dry-run failed: {off}")
        self.assertEqual(off["returncode"], 0)
        self.assertEqual(off["auto_detected_map"], "Offside")
        self.assertIn(off["active_member"], {"r13_s1_gen", "r13_s2_jugg", "r12_s1"})
        self.assertLess(off["nn_ms"], DEFAULT_TICK_BUDGET_MS)
        rss_mb, peak_mb = get_process_memory_mb()
        self.assertGreaterEqual(peak_mb, rss_mb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
