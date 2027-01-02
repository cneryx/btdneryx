"""
CPU-only unit tests for Track B2 (--use-farmer state & wiring), Track B3 (Victory/Defeat/Match-Ended
modal clean exit), and send-plan `round_num` forwarding.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="2"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_farmer_and_endscreen.py
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import run_live as run_live_mod
from btdb_live.capture import ClientRect
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import (
    FARMER_FOOTPRINT_RADIUS,
    FARMER_PICKUP_RADIUS,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    PendingExpectation,
    TrackedTower,
)
from btdb_live.v5_adapter import build_v5_live_obs
from btdb_live.vision import HudReading


def _min_dist_to_polylines(x: float, y: float, polylines) -> float:
    return LiveStateTracker._min_dist_to_polylines(x, y, polylines)


class TestStateTrackerFarmerHelpers(unittest.TestCase):
    """Verify Monkey Farmer state tracking, coverage, optimal placement, and 100% obs/mask invariance."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.offside = load_map_profile("offside", legacy_offside=False)

    def _new_tracker(self) -> LiveStateTracker:
        return LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)

    def test_register_coverage_and_reset(self) -> None:
        tr = self._new_tracker()
        self.assertEqual(tr.farmers_xyr, [])
        self.assertFalse(tr.has_farmer_covering(100.0, 100.0))

        entry = tr.register_farmer(100.0, 120.0)
        self.assertEqual(entry, (100.0, 120.0, FARMER_PICKUP_RADIUS))
        self.assertEqual(len(tr.farmers_xyr), 1)
        self.assertTrue(tr.has_farmer_covering(100.0, 120.0))
        self.assertTrue(tr.has_farmer_covering(220.0, 120.0))
        self.assertFalse(tr.has_farmer_covering(220.1, 120.0))
        self.assertFalse(tr.has_farmer_covering(215.0, 120.0, margin=10.0))
        self.assertTrue(tr.has_farmer_covering(210.0, 120.0, margin=10.0))

        tr.reset()
        self.assertEqual(tr.farmers_xyr, [])
        self.assertFalse(tr.has_farmer_covering(100.0, 120.0))

    def test_find_farmer_placement_bounds_track_towers_and_invariance(self) -> None:
        tr = self._new_tracker()
        f1_x, f1_y = self.offside.farm_slots[0]
        f2_x, f2_y = self.offside.farm_slots[1]
        d_x, d_y = self.offside.dart_zones[0]
        tr.towers.append(
            TrackedTower(1, KIND_FARM, f1_x, f1_y, total_invested=1000.0, obs_slot=0, cash_confirmed=True)
        )
        tr.towers.append(
            TrackedTower(2, KIND_FARM, f2_x, f2_y, total_invested=1000.0, obs_slot=1, cash_confirmed=True)
        )
        tr.towers.append(
            TrackedTower(3, KIND_DART, d_x, d_y, total_invested=200.0, obs_slot=2, cash_confirmed=True)
        )

        # Snapshot towers, v2 obs, v2 mask, and v5 obs before farmer placement
        zero_hist = np.zeros((16 * 6,), dtype=np.float32)
        towers_before = list(tr.towers)
        obs_v2_before = tr.build_observation(zero_hist, bloon_hist_p1=zero_hist).copy()
        mask_before = tr.compute_action_mask().copy()
        obs_v5_before = build_v5_live_obs(tr, map_profile=self.offside).copy()

        xy = tr.find_farmer_placement_xy(f1_x, f1_y, map_profile=self.offside)
        self.assertIsNotNone(xy)
        fx, fy = xy

        # Strict bounds [22..458] x [34..610]
        self.assertGreaterEqual(fx, 22.0)
        self.assertLessEqual(fx, 458.0)
        self.assertGreaterEqual(fy, 34.0)
        self.assertLessEqual(fy, 610.0)

        # Covers target farm
        self.assertLessEqual(math.hypot(fx - f1_x, fy - f1_y), FARMER_PICKUP_RADIUS)

        # Clear of every tracked tower
        for t in tr.towers:
            req = t.footprint_radius(self.specs) + FARMER_FOOTPRINT_RADIUS + 4.0
            self.assertGreaterEqual(math.hypot(fx - t.x, fy - t.y), req - 1e-6)

        # Clear of track centerlines (>= 24px)
        track_polys = list(self.offside.ai_paths) + list(self.offside.sent_paths)
        self.assertGreaterEqual(_min_dist_to_polylines(fx, fy, track_polys), 24.0 - 1e-6)

        # Registering farmer must NOT touch towers, v2 obs, mask, or v5 obs!
        tr.register_farmer(fx, fy)
        self.assertEqual(tr.towers, towers_before)
        np.testing.assert_array_equal(tr.build_observation(zero_hist, bloon_hist_p1=zero_hist), obs_v2_before)
        np.testing.assert_array_equal(tr.compute_action_mask(), mask_before)
        np.testing.assert_array_equal(build_v5_live_obs(tr, map_profile=self.offside), obs_v5_before)

        # Second farmer near same farm must not overlap first farmer
        xy2 = tr.find_farmer_placement_xy(f1_x, f1_y, map_profile=self.offside)
        self.assertIsNotNone(xy2)
        fx2, fy2 = xy2
        self.assertGreaterEqual(
            math.hypot(fx2 - fx, fy2 - fy),
            2.0 * FARMER_FOOTPRINT_RADIUS + 4.0 - 1e-6,
        )

    def test_find_farmer_placement_respects_is_land_legal_and_terrain_lut(self) -> None:
        tr = self._new_tracker()

        class _RightOnlyProfile:
            ai_paths = []
            sent_paths = []

            @staticmethod
            def is_land_legal(x: float, y: float, radius: float = 0.0) -> bool:
                return x >= 200.0 and y >= 200.0

        xy = tr.find_farmer_placement_xy(190.0, 190.0, map_profile=_RightOnlyProfile())
        self.assertIsNotNone(xy)
        self.assertGreaterEqual(xy[0], 200.0)
        self.assertGreaterEqual(xy[1], 200.0)

        class _NoLandProfile:
            ai_paths = []
            sent_paths = []

            @staticmethod
            def is_land_legal(x: float, y: float, radius: float = 0.0) -> bool:
                return False

        self.assertIsNone(tr.find_farmer_placement_xy(190.0, 190.0, map_profile=_NoLandProfile()))

        # 2D terrain LUT support
        lut = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        lut[260:420, 260:420] = 1

        class _LutProfile:
            ai_paths = []
            sent_paths = []
            terrain_lut = lut

        xy_lut = tr.find_farmer_placement_xy(300.0, 300.0, map_profile=_LutProfile())
        self.assertIsNotNone(xy_lut)
        self.assertGreaterEqual(xy_lut[0], 260.0)
        self.assertLessEqual(xy_lut[0], 420.0)
        self.assertGreaterEqual(xy_lut[1], 260.0)
        self.assertLessEqual(xy_lut[1], 420.0)

    def test_legacy_apply_action_optimistic_send_includes_round_num(self) -> None:
        tr = self._new_tracker()
        tr.round_num = 13
        tr.cash = 5000.0
        plan = tr.apply_action_optimistic(36)  # Send idx 0
        self.assertEqual(plan["type"], "send")
        self.assertEqual(plan["send_idx"], 0)
        self.assertEqual(plan["round_num"], 13)


class TestRunLiveFarmerEndscreenAndSendRoundNum(unittest.TestCase):
    """End-to-end mocked live loop tests for Track B2 (--use-farmer), Track B3 (modals), and send round_num."""

    @staticmethod
    def _make_fake_vision_cls(hud_sequence, excl_log):
        class _FakeVision:
            def __init__(self, specs, enable_ocr=True) -> None:
                self.specs = specs
                self.player_side = "left"
                self.ref_bgr = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH), 3), dtype=np.uint8)
                self.ref_f32 = self.ref_bgr.astype(np.float32)
                self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
                self._bg_calibrated_live = True
                self._idx = 0

            def set_map_profile(self, map_profile, player_side="left") -> None:
                self.player_side = player_side

            def read_hud(self, frame, check_practice=False) -> HudReading:
                i = min(self._idx, len(hud_sequence) - 1)
                self._idx += 1
                return hud_sequence[i]

            def warp_pitch(self, frame, right_side=False) -> np.ndarray:
                return self.ref_bgr

            def extract_bloons(self, *args, **kwargs):
                if kwargs.get("right_side") is False:
                    excl_log.append(list(kwargs.get("exclude_towers_xyr") or []))
                return np.zeros((16 * 6,), dtype=np.float32), []

            def extract_opp_towers(self, *args, **kwargs):
                return []

        return _FakeVision

    def test_use_farmer_places_on_confirmed_farm_respects_max_skips_bank_and_wires_excl_sweep(self) -> None:
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        class _FakeCapture:
            def __init__(self) -> None:
                self._sct = object()

            def grab(self):
                return fake_frame, fg_rect

            def close(self) -> None:
                pass

        # Tick 0: unconfirmed bank farm only -> should NOT place farmer
        # Tick 1: unconfirmed non-bank farm (pending, <1s) -> should NOT place farmer
        # Tick 2: cash drops -> farm #1 confirmed -> places Farmer #1!
        # Tick 3: Farmer #1 now in `excl` and passed to `maybe_sweep_bananas`!
        # Tick 4: distant confirmed non-bank farm #2 (time_s jumped +4s past cooldown) -> places Farmer #2!
        # Tick 5: third distant confirmed non-bank farm #3 (time_s jumped +4s) -> blocked by --max-farmers 2!
        hud_seq = [
            HudReading(cash=2000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=1.0, is_practice_mode=True),
            HudReading(cash=2000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=1.3, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=1.6, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=2.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=2, timer_s=6.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=2, timer_s=10.5, is_practice_mode=True),
        ]
        excl_log: list = []
        FakeVision = self._make_fake_vision_cls(hud_seq, excl_log)

        @dataclass
        class _FakeMember:
            name: str = "test_member"

        @dataclass
        class _FakeDecoded:
            act_type: int = 0
            value_est: float = 0.0
            sleeping: bool = False
            active_member: str = "test_member"

            def format_short(self) -> str:
                return "Wait"

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = False
                self.active_route_label = ""
                self.active_member = _FakeMember()
                self.tick = 0

            def set_map(self, slug: str) -> None:
                pass

            def step_live(self, tracker: LiveStateTracker, **kwargs):
                t = self.tick
                self.tick += 1
                if t == 0:
                    # Bank farm (path2=3, cash_confirmed=True) -> MUST be skipped!
                    tracker.towers.append(
                        TrackedTower(
                            1, KIND_FARM, 74.0, 82.0, path1=2, path2=3,
                            total_invested=6000.0, placed_time=0.0, obs_slot=0, cash_confirmed=True,
                        )
                    )
                elif t == 1:
                    # Unconfirmed non-bank farm with active _pending -> MUST NOT trigger farmer yet!
                    tracker.towers.append(
                        TrackedTower(
                            2, KIND_FARM, 144.0, 82.0, path1=1, path2=0,
                            total_invested=1000.0, placed_time=tracker.time_s, obs_slot=1, cash_confirmed=False,
                        )
                    )
                    tracker._pending = PendingExpectation(
                        "place", 2, 1000.0, 2000.0, tracker.time_s, action_id=4, tower_kind=KIND_FARM
                    )
                elif t == 2:
                    # Tick 2 HUD cash dropped 2000 -> 1000, so update_from_hud automatically confirmed Farm #2!
                    pass
                elif t == 4:
                    # Distant non-bank farm #3 (>120px away) -> Farmer #2 placed!
                    tracker.towers.append(
                        TrackedTower(
                            3, KIND_FARM, 426.0, 552.0, path1=2, path2=0,
                            total_invested=1500.0, placed_time=tracker.time_s - 2.0, obs_slot=2, cash_confirmed=True,
                        )
                    )
                elif t == 5:
                    # Third distant non-bank farm #4 -> blocked by --max-farmers 2!
                    tracker.towers.append(
                        TrackedTower(
                            4, KIND_FARM, 74.0, 548.0, path1=2, path2=0,
                            total_invested=1500.0, placed_time=tracker.time_s - 2.0, obs_slot=3, cash_confirmed=True,
                        )
                    )
                return _FakeDecoded(), None, None

        farmer_placements: list = []
        sweep_farmers_snapshots: list = []

        class _FakeExecutor:
            def __init__(self, *args, **kwargs) -> None:
                self.player_side = kwargs.get("player_side", "left")

            def set_map_context(self, *args, **kwargs) -> None:
                pass

            def check_kill_switch(self) -> bool:
                return False

            def execute_plan(self, plan, rect, cap_sct=None) -> bool:
                return True

            def place_farmer(self, rect, fx: float, fy: float, cap_sct=None) -> bool:
                farmer_placements.append((fx, fy, cap_sct is not None))
                return True

            def maybe_sweep_bananas(
                self, rect, towers, now_s, *, interval_s=0.75, max_farms_per_tick=2, urgent_defense=False, farmers_xyr=None
            ) -> bool:
                sweep_farmers_snapshots.append(list(farmers_xyr) if farmers_xyr is not None else None)
                return False

        buf = io.StringIO()
        with (
            mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
            mock.patch.object(run_live_mod, "OffsideVision", FakeVision),
            mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
            mock.patch.object(run_live_mod, "LiveExecutor", _FakeExecutor),
            mock.patch.object(run_live_mod.time, "sleep", return_value=None),
            mock.patch.object(sys, "stdout", buf),
        ):
            run_live_mod.main(
                argv=[
                    "--map", "offside",
                    "--mode", "practice",
                    "--live",
                    "--use-farmer",
                    "--max-farmers", "2",
                    "--cpu",
                    "--track-hz", "0",
                    "--max-steps", "6",
                    "--log-match-dir", "none",
                    "--snapshot-every-s", "0",
                ]
            )

        out = buf.getvalue()
        self.assertIn("Farmer=ON(max=2)", out)
        # Exactly 2 farmers placed (bank skipped, unconfirmed skipped, 3rd distant farm capped by max_farmers=2)
        self.assertEqual(len(farmer_placements), 2, f"Expected 2 farmer placements, got {farmer_placements}")
        self.assertTrue(all(has_sct for (_fx, _fy, has_sct) in farmer_placements))
        f1x, f1y, _ = farmer_placements[0]
        f2x, f2y, _ = farmer_placements[1]
        # Farmer #1 covers Farm #2 at (144, 82); Farmer #2 covers Farm #3 at (426, 552)
        self.assertLessEqual(math.hypot(f1x - 144.0, f1y - 82.0), FARMER_PICKUP_RADIUS)
        self.assertLessEqual(math.hypot(f2x - 426.0, f2y - 552.0), FARMER_PICKUP_RADIUS)

        # Tick 3's vision `excl` MUST contain Farmer #1 at (f1x, f1y, 26.0)
        self.assertIn((f1x, f1y, 26.0), excl_log[3])
        # Tick 5's vision `excl` MUST contain BOTH Farmers
        self.assertIn((f1x, f1y, 26.0), excl_log[5])
        self.assertIn((f2x, f2y, 26.0), excl_log[5])

        # `maybe_sweep_bananas` received `farmers_xyr` with 0 on ticks 0-1, 1 on ticks 2-3, 2 on ticks 4-5
        self.assertEqual([len(x) for x in sweep_farmers_snapshots], [0, 0, 1, 1, 2, 2])

    def test_call_maybe_sweep_bananas_signature_safe_fallback(self) -> None:
        calls = []

        class _LegacyExecutor:
            def maybe_sweep_bananas(self, rect, towers, now_s, interval_s=2.0, max_farms_per_tick=2, urgent_defense=False):
                calls.append((interval_s, max_farms_per_tick, urgent_defense))
                return True

        ok = run_live_mod.call_maybe_sweep_bananas(
            _LegacyExecutor(),
            ClientRect(0, 0, 0, 200, 120, True),
            [],
            1.0,
            farmers_xyr=[(100.0, 100.0, 120.0)],
        )
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)

    def test_modal_termination_blocks_clicks_tick1_and_exits_cleanly_defeat_and_victory(self) -> None:
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        def _run_modal_case(hud_seq, expected_exit_reason: str, expect_exec_count: int):
            class _FakeCapture:
                def grab(self):
                    return fake_frame, fg_rect

                def close(self) -> None:
                    pass

            excl_log: list = []
            FakeVision = self._make_fake_vision_cls(hud_seq, excl_log)

            @dataclass
            class _FakeMember:
                name: str = "test_member"

            @dataclass
            class _FakeDecoded:
                act_type: int = 24  # Active action (Tower Boost) so clicks WOULD fire if not blocked!
                value_est: float = 0.0
                sleeping: bool = False
                active_member: str = "test_member"

                def format_short(self) -> str:
                    return "TowerBoost"

            class _FakeV5Agent:
                def __init__(self, *args, **kwargs) -> None:
                    self.is_router = False
                    self.active_route_label = ""
                    self.active_member = _FakeMember()

                def set_map(self, slug: str) -> None:
                    pass

                def step_live(self, tracker, **kwargs):
                    return _FakeDecoded(), None, None

                def apply_decoded_action(self, decoded, tracker, map_profile=None):
                    return {"action_id": 24, "type": "tower_boost"}

            exec_calls: list = []
            farmer_calls: list = []
            sweep_calls: list = []

            class _FakeExecutor:
                def __init__(self, *args, **kwargs) -> None:
                    self.player_side = kwargs.get("player_side", "left")

                def set_map_context(self, *args, **kwargs) -> None:
                    pass

                def check_kill_switch(self) -> bool:
                    return False

                def execute_plan(self, plan, rect, cap_sct=None) -> bool:
                    exec_calls.append(plan)
                    return True

                def place_farmer(self, rect, fx: float, fy: float, cap_sct=None) -> bool:
                    farmer_calls.append((fx, fy))
                    return True

                def maybe_sweep_bananas(self, *args, **kwargs) -> bool:
                    sweep_calls.append(1)
                    return False

            with tempfile.TemporaryDirectory() as tmp:
                with (
                    mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
                    mock.patch.object(run_live_mod, "OffsideVision", FakeVision),
                    mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
                    mock.patch.object(run_live_mod, "LiveExecutor", _FakeExecutor),
                    mock.patch.object(run_live_mod.time, "sleep", return_value=None),
                ):
                    run_live_mod.main(
                        argv=[
                            "--map", "offside",
                            "--mode", "private",
                            "--live",
                            "--use-farmer",
                            "--cpu",
                            "--track-hz", "0",
                            "--max-steps", "10",
                            "--log-match-dir", tmp,
                            "--snapshot-every-s", "5.0",
                        ]
                    )

                self.assertEqual(len(exec_calls), expect_exec_count)
                self.assertEqual(len(sweep_calls), expect_exec_count)
                self.assertEqual(len(farmer_calls), 0)

                jsonl_files = sorted(Path(tmp).glob("match_*.jsonl"))
                self.assertEqual(len(jsonl_files), 1)
                recs = [
                    json.loads(ln)
                    for ln in jsonl_files[0].read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                summary = [r for r in recs if r.get("record_type") == "summary"]
                self.assertEqual(len(summary), 1)
                self.assertEqual(summary[0]["exit_reason"], expected_exit_reason)

                # Confirm snapshotter wrote at least one frame on exit
                frames_dirs = list(Path(tmp).glob("match_*_frames"))
                self.assertEqual(len(frames_dirs), 1)
                jpgs = list(frames_dirs[0].glob("*.jpg"))
                self.assertGreaterEqual(len(jpgs), 1)

        # Case 1: 1 normal live tick, then 2 consecutive DEFEAT modal frames -> 0 clicks on modal frames, exit_reason='defeat'
        h_normal = HudReading(cash=650.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=10, is_practice_mode=False)
        h_defeat = HudReading(cash=650.0, eco=250.0, lives_p0=10, lives_p1=150, round_num=10, is_practice_mode=False)
        setattr(h_defeat, "match_outcome", "defeat")
        _run_modal_case([h_normal, h_defeat, h_defeat], expected_exit_reason="defeat", expect_exec_count=1)

        # Case 2: 2 consecutive VICTORY frames right away (0 clicks!) -> exit_reason='victory'
        h_victory = HudReading(cash=1200.0, eco=400.0, lives_p0=150, lives_p1=50, round_num=13, is_practice_mode=False)
        setattr(h_victory, "match_outcome", "victory")
        _run_modal_case([h_victory, h_victory], expected_exit_reason="victory", expect_exec_count=0)

        # Case 3: 1 frame of defeat + lives_p0 already 0 -> immediate 1-tick confirmation, 0 clicks on modal!
        h_zero_1 = HudReading(cash=650.0, eco=250.0, lives_p0=0, lives_p1=150, round_num=12, is_practice_mode=False)
        h_zero_2 = HudReading(cash=650.0, eco=250.0, lives_p0=0, lives_p1=150, round_num=12, is_practice_mode=False)
        h_zero_modal = HudReading(cash=650.0, eco=250.0, lives_p0=0, lives_p1=150, round_num=12, is_practice_mode=False)
        setattr(h_zero_modal, "match_outcome", "defeat")
        # 3 ticks with lives=0 debounce tracker.lives_p0 -> 0; tick 3 has defeat modal -> exits immediately on 1 modal tick!
        _run_modal_case([h_zero_1, h_zero_2, h_zero_modal], expected_exit_reason="defeat", expect_exec_count=2)

        # Case 4: Victory/Defeat banner transitioning into Battle Arena Rematch screen ('match_ended')
        h_rematch = HudReading(cash=650.0, eco=250.0, lives_p0=10, lives_p1=150, round_num=24, is_practice_mode=False)
        setattr(h_rematch, "match_outcome", "match_ended")
        _run_modal_case([h_normal, h_defeat, h_rematch], expected_exit_reason="defeat", expect_exec_count=1)

        # Case 5: 2 consecutive 'match_ended' frames (post-match Rematch screen) -> exit_reason='match_ended'
        _run_modal_case([h_normal, h_rematch, h_rematch], expected_exit_reason="match_ended", expect_exec_count=1)

        # Case 6: Single-frame modal glitch ('defeat' then normal) blocks clicks on glitch frame, resets, and continues!
        _run_modal_case(
            [h_normal, h_defeat, h_normal, h_victory, h_victory],
            expected_exit_reason="victory",
            expect_exec_count=2,
        )

    def test_failed_farmer_placement_respects_cooldown_without_spamming(self) -> None:
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        class _FakeCapture:
            def grab(self):
                return fake_frame, fg_rect

            def close(self) -> None:
                pass

        # 5 ticks spaced 0.5s apart (total 2.0s < 3.0s cooldown), then tick 5 jumps +3.5s -> exactly 2 attempts!
        hud_seq = [
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=1.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=1.5, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=2.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=2.5, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=3.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=1, timer_s=4.5, is_practice_mode=True),
        ]
        FakeVision = self._make_fake_vision_cls(hud_seq, [])

        @dataclass
        class _FakeMember:
            name: str = "test_member"

        @dataclass
        class _FakeDecoded:
            act_type: int = 0
            value_est: float = 0.0
            sleeping: bool = False
            active_member: str = "test_member"

            def format_short(self) -> str:
                return "Wait"

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = False
                self.active_route_label = ""
                self.active_member = _FakeMember()
                self.added = False

            def set_map(self, slug: str) -> None:
                pass

            def step_live(self, tracker: LiveStateTracker, **kwargs):
                if not self.added:
                    self.added = True
                    tracker.towers.append(
                        TrackedTower(
                            1, KIND_FARM, 144.0, 82.0, path1=1, path2=0,
                            total_invested=1000.0, placed_time=0.0, obs_slot=0, cash_confirmed=True,
                        )
                    )
                return _FakeDecoded(), None, None

        attempts = []

        class _FailingFarmerExecutor:
            def __init__(self, *args, **kwargs) -> None:
                self.player_side = "left"

            def set_map_context(self, *args, **kwargs) -> None:
                pass

            def check_kill_switch(self) -> bool:
                return False

            def place_farmer(self, rect, fx: float, fy: float, cap_sct=None) -> bool:
                attempts.append((fx, fy))
                return False

            def maybe_sweep_bananas(self, *args, **kwargs) -> bool:
                return False

        with (
            mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
            mock.patch.object(run_live_mod, "OffsideVision", FakeVision),
            mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
            mock.patch.object(run_live_mod, "LiveExecutor", _FailingFarmerExecutor),
            mock.patch.object(run_live_mod.time, "sleep", return_value=None),
        ):
            run_live_mod.main(
                argv=[
                    "--map", "offside",
                    "--mode", "practice",
                    "--live",
                    "--use-farmer",
                    "--cpu",
                    "--track-hz", "0",
                    "--max-steps", "6",
                    "--log-match-dir", "none",
                    "--snapshot-every-s", "0",
                ]
            )

        self.assertEqual(len(attempts), 2, f"Cooldown should allow exactly 2 attempts across t=1.0..4.5s, got {len(attempts)}")

    def test_send_plan_round_num_forwarded_v5_and_legacy(self) -> None:
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)
        specs = load_specs()

        # --- V5 send plan round_num forwarding ---
        v5_plans: list = []

        class _FakeCapture:
            def grab(self):
                return fake_frame, fg_rect

            def close(self) -> None:
                pass

        # 3 frames of R4 advance tracker.round_num to 4 (large jump debounce = 3 frames)
        hud_r4 = [
            HudReading(cash=2000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=4, is_practice_mode=False)
            for _ in range(4)
        ]
        FakeVision = self._make_fake_vision_cls(hud_r4, [])

        @dataclass
        class _FakeMember:
            name: str = "test_member"

        @dataclass
        class _FakeDecoded:
            act_type: int = 28  # V5 Send #0
            value_est: float = 0.0
            sleeping: bool = False
            active_member: str = "test_member"

            def format_short(self) -> str:
                return "Send0"

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = False
                self.active_route_label = ""
                self.active_member = _FakeMember()

            def set_map(self, slug: str) -> None:
                pass

            def step_live(self, tracker, **kwargs):
                return _FakeDecoded(), None, None

            def apply_decoded_action(self, decoded, tracker, map_profile=None):
                # Deliberately omit round_num to prove run_live.py injects it via setdefault!
                return {"action_id": 28, "type": "send", "send_idx": 0, "spec": specs.sends[0]}

        class _FakeExecutor:
            def __init__(self, *args, **kwargs) -> None:
                self.player_side = kwargs.get("player_side", "left")

            def set_map_context(self, *args, **kwargs) -> None:
                pass

            def check_kill_switch(self) -> bool:
                return False

            def execute_plan(self, plan, rect, cap_sct=None) -> bool:
                v5_plans.append(dict(plan))
                return True

            def maybe_sweep_bananas(self, *args, **kwargs) -> bool:
                return False

        with (
            mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
            mock.patch.object(run_live_mod, "OffsideVision", FakeVision),
            mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
            mock.patch.object(run_live_mod, "LiveExecutor", _FakeExecutor),
            mock.patch.object(run_live_mod.time, "sleep", return_value=None),
        ):
            run_live_mod.main(
                argv=[
                    "--map", "offside",
                    "--mode", "private",
                    "--live",
                    "--cpu",
                    "--track-hz", "0",
                    "--max-steps", "4",
                    "--log-match-dir", "none",
                    "--snapshot-every-s", "0",
                ]
            )

        self.assertEqual(len(v5_plans), 4)
        self.assertEqual(v5_plans[0]["round_num"], 1)
        self.assertEqual(v5_plans[-1]["round_num"], 4)

        # --- Legacy V2 send plan round_num forwarding ---
        legacy_plans: list = []

        class _FakeLegacyPolicy:
            def init_hidden(self, batch, device=None, dtype=None):
                return torch.zeros((1, batch, 1), dtype=torch.float32)

            def act(self, obs_t, mask_t, hx, deterministic=True):
                return torch.tensor([36]), torch.tensor([0.0]), torch.tensor([0.0]), hx

        class _FakeLegacyExecutor(_FakeExecutor):
            def execute_plan(self, plan, rect, cap_sct=None) -> bool:
                legacy_plans.append(dict(plan))
                return True

        FakeVisionLegacy = self._make_fake_vision_cls(hud_r4, [])
        with (
            mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
            mock.patch.object(run_live_mod, "OffsideVision", FakeVisionLegacy),
            mock.patch.object(run_live_mod, "load_policy", return_value=(_FakeLegacyPolicy(), False)),
            mock.patch.object(run_live_mod, "LiveExecutor", _FakeLegacyExecutor),
            mock.patch.object(run_live_mod.time, "sleep", return_value=None),
        ):
            run_live_mod.main(
                argv=[
                    "--arch", "v2",
                    "--ckpt", "dummy_v2.pt",
                    "--map", "offside",
                    "--mode", "private",
                    "--live",
                    "--cpu",
                    "--track-hz", "0",
                    "--max-steps", "4",
                    "--log-match-dir", "none",
                    "--snapshot-every-s", "0",
                ]
            )

        self.assertEqual(len(legacy_plans), 4)
        self.assertEqual(legacy_plans[0]["round_num"], 1)
        self.assertEqual(legacy_plans[-1]["round_num"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
