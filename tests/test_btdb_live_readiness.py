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

import dataclasses
import math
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

from btdb_live import executor as executor_mod
from btdb_live.benchmark_readiness import (
    DEFAULT_OFFLINE_FRAME,
    DEFAULT_PAYOFF_JSON,
    DEFAULT_TICK_BUDGET_MS,
    DEFAULT_WARMSTART_CKPT,
    PLAYFIELD_SCREEN_H,
    PLAYFIELD_SCREEN_W,
    RecordingExecutor,
    _load_all_map_profiles,
    benchmark_agent_across_maps,
    benchmark_cold_oracle_and_summary,
    build_synthetic_r14_map_summary_checkpoint,
    export_r13_deploy_bundle_to_temp,
    get_process_memory_mb,
    run_offline_dry_run_check,
    verify_52_action_decoding_all_maps,
)
from btdb_live.capture import ClientRect
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, UI_UV, V5_NUM_SENDS, V5_NUM_TYPES, load_specs
from btdb_live.executor import (
    CAMO_MOD_UV,
    PRIVATE_SEND_UI_UV,
    REGROW_MOD_UV,
    get_send_ui_uvs,
    resolve_send_ui_page_slot,
)
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import V5LiveAgent, _polyline_point_at_frac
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

    def test_6_grouped_rainbows_send_ui_mapping_and_all_24_sends_bounds(self) -> None:
        """
        Verify `send_idx=23` (`GroupedRainbows`) clicks Page 1 Slot 7 ($550) with NO regrow/camo
        modifier toggles, while `send_idx=14` (`RegrowRainbows`) and `send_idx=15`
        (`CamoRegrowRainbows`) preserve their exact modifiers and all 24 sends stay in-bounds.
        """
        self.assertEqual(resolve_send_ui_page_slot(23), (1, 7))
        self.assertEqual(resolve_send_ui_page_slot(14), (1, 7))
        self.assertEqual(resolve_send_ui_page_slot(15), (1, 7))
        self.assertEqual(resolve_send_ui_page_slot(13), (1, 6))
        self.assertEqual(resolve_send_ui_page_slot(11), (1, 4))
        self.assertEqual(resolve_send_ui_page_slot(12), (1, 1))
        for idx in range(23):
            if idx in (11, 12, 13, 14, 15):
                continue
            self.assertEqual(resolve_send_ui_page_slot(idx), (min(2, idx // 8), idx % 8))

        spec_gr = self.specs.all_sends[23]
        spec_rr = self.specs.all_sends[14]
        spec_crr = self.specs.all_sends[15]
        self.assertEqual(spec_gr.name, "GroupedRainbows")
        self.assertFalse(spec_gr.camo)
        self.assertFalse(spec_gr.regrow)
        self.assertEqual(spec_rr.name, "RegrowRainbows")
        self.assertFalse(spec_rr.camo)
        self.assertTrue(spec_rr.regrow)
        self.assertEqual(spec_crr.name, "CamoRegrowRainbows")
        self.assertTrue(spec_crr.camo)
        self.assertTrue(spec_crr.regrow)

        rect = ClientRect(0, 0, 0, PLAYFIELD_SCREEN_W, PLAYFIELD_SCREEN_H, True)
        orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None
        try:
            for side in ("left", "right"):
                ex = RecordingExecutor(player_side=side)
                slots_uv, prev_uv, next_uv, camo_uv, regrow_uv = get_send_ui_uvs(side)

                def _expected_click(uv: tuple[float, float]) -> tuple[int, int, bool]:
                    sx, sy = rect.uv_to_screen(*uv)
                    return (sx, sy, False)

                # 1. From Page 0 -> GroupedRainbows (send_idx=23): Page 0->1 + Slot 7, NO modifiers
                ex.clear_events()
                self.assertEqual(ex._send_page, 0)
                ok = ex.execute_plan({"type": "send", "send_idx": 23, "spec": spec_gr}, rect)
                self.assertTrue(ok)
                self.assertEqual(ex._send_page, 1)
                self.assertEqual(
                    ex.clicks,
                    [
                        _expected_click(next_uv),
                        _expected_click(slots_uv[7]),
                    ],
                )
                self.assertNotIn(_expected_click(camo_uv), ex.clicks)
                self.assertNotIn(_expected_click(regrow_uv), ex.clicks)

                # 2. Already on Page 1 -> RegrowRainbows (send_idx=14): Regrow ON, Slot 7, Regrow OFF
                ex.clear_events()
                ok = ex.execute_plan({"type": "send", "send_idx": 14, "spec": spec_rr}, rect)
                self.assertTrue(ok)
                self.assertEqual(ex._send_page, 1)
                self.assertEqual(
                    ex.clicks,
                    [
                        _expected_click(regrow_uv),
                        _expected_click(slots_uv[7]),
                        _expected_click(regrow_uv),
                    ],
                )
                self.assertNotIn(_expected_click(camo_uv), ex.clicks)

                # 3. Already on Page 1 -> CamoRegrowRainbows (send_idx=15): Camo+Regrow ON, Slot 7 (Rainbows), OFF
                ex.clear_events()
                ok = ex.execute_plan({"type": "send", "send_idx": 15, "spec": spec_crr}, rect)
                self.assertTrue(ok)
                self.assertEqual(ex._send_page, 1)
                self.assertEqual(
                    ex.clicks,
                    [
                        _expected_click(camo_uv),
                        _expected_click(regrow_uv),
                        _expected_click(slots_uv[7]),
                        _expected_click(camo_uv),
                        _expected_click(regrow_uv),
                    ],
                )

                # 4. From Page 2 -> GroupedRainbows (send_idx=23): Page 2->1 via send_prev + Slot 7, NO modifiers
                ex._send_page = 2
                ex.clear_events()
                ok = ex.execute_plan({"type": "send", "send_idx": 23, "spec": spec_gr}, rect)
                self.assertTrue(ok)
                self.assertEqual(ex._send_page, 1)
                self.assertEqual(
                    ex.clicks,
                    [
                        _expected_click(prev_uv),
                        _expected_click(slots_uv[7]),
                    ],
                )

                # 5. All 24 sends (0..23) produce strictly in-bounds clicks & exact target page
                for s_idx in range(V5_NUM_SENDS):
                    ex.clear_events()
                    spec_i = self.specs.all_sends[s_idx]
                    ok = ex.execute_plan({"type": "send", "send_idx": s_idx, "spec": spec_i}, rect)
                    self.assertTrue(ok)
                    exp_page, _exp_slot = resolve_send_ui_page_slot(s_idx)
                    self.assertEqual(ex._send_page, exp_page)
                    self.assertGreater(len(ex.clicks), 0)
                    for sx, sy, _is_r in ex.clicks:
                        self.assertTrue(
                            0 <= sx <= PLAYFIELD_SCREEN_W and 0 <= sy <= PLAYFIELD_SCREEN_H,
                            f"Out-of-bounds click ({sx}, {sy}) for send_idx={s_idx} side={side}",
                        )
        finally:
            executor_mod.time.sleep = orig_sleep

    def test_7_place_spikes_sent_exit_targets_sent_path_all_66_maps(self) -> None:
        """
        Verify `PlaceSpikesSentExit` (`act_type=26`) samples `sent_paths[0]` at `frac=0.94`
        (differing from `ai_paths[0]` on asymmetric maps like `marsh`, `yin_yang`, `area_52`,
        `shapes`, `offside`), falls back safely to `ai_paths[0]` if `sent_paths` is empty,
        and stays strictly in-bounds on all 66 maps (both left and right sides).
        """
        rect = ClientRect(0, 0, 0, PLAYFIELD_SCREEN_W, PLAYFIELD_SCREEN_H, True)
        exec_l = RecordingExecutor(player_side="left")
        exec_r = RecordingExecutor(player_side="right")

        # 1. Explicit asymmetric map checks
        for slug in ("marsh", "yin_yang", "area_52", "shapes", "offside"):
            mprof = self.map_profiles[slug]
            exp_sent_x, exp_sent_y = _polyline_point_at_frac(mprof.sent_paths[0], 0.94)
            ai_x, ai_y = mprof.point_at_frac(0.94)
            self.assertGreater(
                math.hypot(exp_sent_x - ai_x, exp_sent_y - ai_y),
                1.0,
                f"Expected asymmetric sent vs AI exit on {slug}",
            )

            dec_sent = self.agent_r13.decode_action(act_type=26, map_profile=mprof)
            self.assertEqual(dec_sent.spikes, "sent_exit")
            self.assertIsNotNone(dec_sent.tower_xy)
            self.assertAlmostEqual(dec_sent.tower_xy[0], exp_sent_x, places=4)
            self.assertAlmostEqual(dec_sent.tower_xy[1], exp_sent_y, places=4)

            tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=mprof)
            plan = self.agent_r13.apply_decoded_action(dec_sent, tracker, map_profile=mprof)
            self.assertEqual(plan["type"], "spikes")
            self.assertAlmostEqual(plan["x"], exp_sent_x, places=4)
            self.assertAlmostEqual(plan["y"], exp_sent_y, places=4)
            self.assertAlmostEqual(plan["track_frac"], 0.94, places=6)

            # PlaceSpikesAiExit (act_type=27) matches Rust v5_mdp.rs: frac=0.94 on split-path (!same_paths), 0.65 on same_paths
            exp_ai_frac = 0.65 if getattr(mprof, "same_paths", False) else 0.94
            exp_ai_x, exp_ai_y = mprof.point_at_frac(exp_ai_frac)
            dec_ai = self.agent_r13.decode_action(act_type=27, map_profile=mprof)
            self.assertEqual(dec_ai.spikes, "ai_exit")
            self.assertIsNotNone(dec_ai.tower_xy)
            self.assertAlmostEqual(dec_ai.tower_xy[0], exp_ai_x, places=4)
            self.assertAlmostEqual(dec_ai.tower_xy[1], exp_ai_y, places=4)

        # 2. Safe fallback to ai_paths[0] when sent_paths is empty
        marsh_empty_sent = dataclasses.replace(self.map_profiles["marsh"], sent_paths=[])
        fb_x, fb_y = marsh_empty_sent.point_at_frac(0.94)
        dec_fb = self.agent_r13.decode_action(act_type=26, map_profile=marsh_empty_sent)
        self.assertIsNotNone(dec_fb.tower_xy)
        self.assertAlmostEqual(dec_fb.tower_xy[0], fb_x, places=4)
        self.assertAlmostEqual(dec_fb.tower_xy[1], fb_y, places=4)
        tracker_fb = LiveStateTracker(self.specs, practice_mode=False, map_profile=marsh_empty_sent)
        plan_fb = self.agent_r13.apply_decoded_action(dec_fb, tracker_fb, map_profile=marsh_empty_sent)
        self.assertAlmostEqual(plan_fb["x"], fb_x, places=4)
        self.assertAlmostEqual(plan_fb["y"], fb_y, places=4)

        # 3. All 66 active maps: matches sent_paths[0] (frac=0.94), strictly in-bounds canonical & 800x600 L/R
        for slug in ALL_ACTIVE_MAPS:
            mprof = self.map_profiles[slug]
            self.assertGreater(len(mprof.sent_paths), 0, f"Empty sent_paths on {slug}")
            exp_x, exp_y = _polyline_point_at_frac(mprof.sent_paths[0], 0.94)

            dec = self.agent_r13.decode_action(act_type=26, map_profile=mprof)
            self.assertIsNotNone(dec.tower_xy)
            cx, cy = dec.tower_xy
            self.assertTrue(math.isfinite(cx) and math.isfinite(cy), f"Non-finite spike coords on {slug}")
            self.assertTrue(
                0.0 <= cx <= MAP_WIDTH and 0.0 <= cy <= MAP_HEIGHT,
                f"Out-of-bounds canonical spike coords ({cx}, {cy}) on {slug}",
            )
            self.assertAlmostEqual(cx, exp_x, places=4)
            self.assertAlmostEqual(cy, exp_y, places=4)

            tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=mprof)
            plan = self.agent_r13.apply_decoded_action(dec, tracker, map_profile=mprof)
            self.assertAlmostEqual(plan["x"], cx, places=4)
            self.assertAlmostEqual(plan["y"], cy, places=4)

            for ex in (exec_l, exec_r):
                ex.clear_events()
                ok = ex.execute_plan(plan, rect)
                self.assertTrue(ok)
                self.assertEqual(len(ex.clicks), 2)
                for sx, sy, _is_r in ex.clicks:
                    self.assertTrue(
                        0 <= sx <= PLAYFIELD_SCREEN_W and 0 <= sy <= PLAYFIELD_SCREEN_H,
                        f"Out-of-bounds spike screen click ({sx}, {sy}) on {slug} side={ex.player_side}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
