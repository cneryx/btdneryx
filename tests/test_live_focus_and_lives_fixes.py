"""
Focused CPU-only unit tests for live-match focus pause, confirmed-map header gate,
CPU torch-thread configuration, fast-leak lives debounce, and large round-jump debounce.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_live_focus_and_lives_fixes.py
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import run_live as run_live_mod
from btdb_live.capture import ClientRect
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.vision import HudReading


class TestFastLeakLivesAndRoundDebounce(unittest.TestCase):
    """Verify fast-leak lives tracking (both p0 & p1) and tightened round-jump debounce."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.offside = load_map_profile("offside", legacy_offside=False)

    def _new_tracker(self) -> LiveStateTracker:
        return LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)

    def test_fast_leak_sequence_updates_smoothly_without_freezing(self) -> None:
        # 1a. Full fast-leak progression 150 -> 148 -> 137 -> 119 -> 89 -> 53 -> 24 -> 14 -> 14 -> 0
        tr = self._new_tracker()
        seq_to_14 = [150, 148, 137, 119, 89, 53, 24, 14]
        seen = []
        for val in seq_to_14:
            tr.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
            seen.append(tr.lives_p0)
        # Never frozen at 89; already dropped well past 89 during the fast leak
        self.assertLess(tr.lives_p0, 89, f"lives_p0 froze during fast leak: {seen}")
        self.assertEqual(tr.lives_p1, tr.lives_p0)

        # Next steady reading at 14 confirms 14; then fatal 0 confirms 0 cleanly
        tr.update_from_hud(HudReading(lives_p0=14, lives_p1=14))
        self.assertEqual(tr.lives_p0, 14)
        self.assertEqual(tr.lives_p1, 14)

        tr.update_from_hud(HudReading(lives_p0=0, lives_p1=0))
        tr.update_from_hud(HudReading(lives_p0=0, lives_p1=0))
        self.assertEqual(tr.lives_p0, 0)
        self.assertEqual(tr.lives_p1, 0)

        # 1b. Exact reproduced match bug: already at lives=89, leaking >5/tick (53 -> 24 -> 14 -> 0)
        tr2 = self._new_tracker()
        tr2.lives_p0 = 89
        tr2.lives_p1 = 89
        for val in (53, 24, 14):
            tr2.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr2.lives_p0, 14, "Must drop smoothly from 89 -> 53 -> 24 -> 14 without freezing at 89")
        self.assertEqual(tr2.lives_p1, 14)

        # Also verify direct 150 -> ... -> 14 -> 0 without repeating 14 reaches 0 on the 0 frame
        tr3 = self._new_tracker()
        for val in (150, 148, 137, 119, 89, 53, 24, 14, 0):
            tr3.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr3.lives_p0, 0)
        self.assertEqual(tr3.lives_p1, 0)

    def test_single_and_two_frame_ocr_lives_glitches_rejected(self) -> None:
        # Single-frame glitch: 150 -> 3 -> 150
        tr = self._new_tracker()
        for val in (3, 150):
            tr.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr.lives_p0, 150)
        self.assertEqual(tr.lives_p1, 150)

        # Two-frame glitch: 150 -> 3 -> 3 -> 150
        for val in (3, 3, 150):
            tr.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr.lives_p0, 150)
        self.assertEqual(tr.lives_p1, 150)

        # Two-frame glitch to 0: 150 -> 0 -> 0 -> 150
        for val in (0, 0, 150):
            tr.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr.lives_p0, 150)
        self.assertEqual(tr.lives_p1, 150)

        # Small drop followed by spurious 0 glitch (pending_cand=145 > 15 must NOT treat 0 as continuation!)
        for val in (145, 0, 150):
            tr.update_from_hud(HudReading(lives_p0=val, lives_p1=val))
        self.assertEqual(tr.lives_p0, 150)
        self.assertEqual(tr.lives_p1, 150)

    def test_round_jump_debounce_rules(self) -> None:
        # 1 -> 3 for 2 frames must be IGNORED (requires 3 frames for +2..+4 jump)
        tr = self._new_tracker()
        self.assertEqual(tr.round_num, 1)
        tr.update_from_hud(HudReading(round_num=3, in_pregame=False))
        tr.update_from_hud(HudReading(round_num=3, in_pregame=False))
        self.assertEqual(tr.round_num, 1, "2-frame R1->R3 glitch must be ignored")

        # 1 -> 2 for 2 frames advances to 2
        tr.update_from_hud(HudReading(round_num=2, in_pregame=False))
        self.assertEqual(tr.round_num, 1)
        tr.update_from_hud(HudReading(round_num=2, in_pregame=False))
        self.assertEqual(tr.round_num, 2)

        # Fresh tracker: 1 -> 4 for 2 frames is ignored; 3rd consecutive frame advances to 4
        tr2 = self._new_tracker()
        tr2.update_from_hud(HudReading(round_num=4, in_pregame=False))
        tr2.update_from_hud(HudReading(round_num=4, in_pregame=False))
        self.assertEqual(tr2.round_num, 1)
        tr2.update_from_hud(HudReading(round_num=4, in_pregame=False))
        self.assertEqual(tr2.round_num, 4)

        # Fresh tracker: 1 -> 3 for 3 frames advances to 3
        tr3 = self._new_tracker()
        for _ in range(3):
            tr3.update_from_hud(HudReading(round_num=3, in_pregame=False))
        self.assertEqual(tr3.round_num, 3)


class TestLiveFocusPauseAndMapConfirmGate(unittest.TestCase):
    """Verify run_live.py focus pause, confirmed-map header gate, and CPU torch thread setup."""

    def test_evaluate_live_tick_gate_and_torch_threads_helpers(self) -> None:
        # Offline never skips regardless of foreground/map_confirmed
        self.assertIsNone(
            run_live_mod.evaluate_live_tick_gate(offline=True, is_foreground=False, map_confirmed=False)
        )
        self.assertIsNone(
            run_live_mod.evaluate_live_tick_gate(offline=True, is_foreground=True, map_confirmed=False)
        )
        # Live mode pauses when not foreground, waits when map unconfirmed, runs once both True
        self.assertEqual(
            run_live_mod.evaluate_live_tick_gate(offline=False, is_foreground=False, map_confirmed=False),
            "background",
        )
        self.assertEqual(
            run_live_mod.evaluate_live_tick_gate(offline=False, is_foreground=False, map_confirmed=True),
            "background",
        )
        self.assertEqual(
            run_live_mod.evaluate_live_tick_gate(offline=False, is_foreground=True, map_confirmed=False),
            "unconfirmed_map",
        )
        self.assertIsNone(
            run_live_mod.evaluate_live_tick_gate(offline=False, is_foreground=True, map_confirmed=True)
        )

        # CPU torch threads helper
        orig_threads = torch.get_num_threads()
        try:
            with mock.patch.object(torch, "set_num_threads") as mock_set:
                self.assertEqual(run_live_mod.configure_cpu_torch_threads(torch.device("cpu"), 4), 4)
                mock_set.assert_called_once_with(4)

            with mock.patch.object(torch, "set_num_threads") as mock_set:
                self.assertIsNone(run_live_mod.configure_cpu_torch_threads(torch.device("cpu"), 0))
                mock_set.assert_not_called()

            with mock.patch.object(torch, "set_num_threads") as mock_set:
                self.assertIsNone(run_live_mod.configure_cpu_torch_threads(torch.device("cuda"), 4))
                mock_set.assert_not_called()
        finally:
            torch.set_num_threads(orig_threads)

    def test_run_live_skips_background_and_unconfirmed_map_until_confirmed(self) -> None:
        """
        Drive the real `run_live.main()` loop across:
          - Frames 0..2: background (`is_foreground=False`, occluded desktop) -> zero OCR/policy/header/snapshots
          - Frame 3: foreground (`is_foreground=True`), map not yet recognized (`None`) -> zero OCR/policy/header/snapshots
          - Frame 4: foreground, side="right", map=("industrial_zone", 0.971) -> header written with true map/side/member + tick 0
          - Frame 5: mid-match background alt-tab (`is_foreground=False`) -> zero OCR/policy/tick/snapshot
          - Frame 6: foreground resumed -> tick 1 written, cleanly exits at `--max-steps 2`
        """
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        bg_rect = ClientRect(0, 0, 0, 200, 120, False)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        frames_seq = [
            (fake_frame, bg_rect),  # 0: background before focus
            (fake_frame, bg_rect),  # 1: background before focus
            (fake_frame, bg_rect),  # 2: background before focus
            (fake_frame, fg_rect),  # 3: foreground, map unconfirmed
            (fake_frame, fg_rect),  # 4: foreground, map confirmed -> tick 0
            (fake_frame, bg_rect),  # 5: mid-match alt-tab out -> paused!
            (fake_frame, fg_rect),  # 6: foreground resumed -> tick 1 -> exit (max_steps=2)
        ]

        class _FakeCapture:
            def __init__(self) -> None:
                self.idx = 0

            def grab(self):
                if self.idx >= len(frames_seq):
                    return None, None
                item = frames_seq[self.idx]
                self.idx += 1
                return item

            def close(self) -> None:
                pass

        hud_calls: list[int] = []

        class _FakeVision:
            def __init__(self, specs, enable_ocr=True) -> None:
                self.specs = specs
                self.player_side = "left"
                self.ref_bgr = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH), 3), dtype=np.uint8)
                self.ref_f32 = self.ref_bgr.astype(np.float32)
                self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
                self._bg_calibrated_live = True

            def set_map_profile(self, map_profile, player_side="left") -> None:
                self.player_side = player_side

            def read_hud(self, frame, check_practice=False) -> HudReading:
                hud_calls.append(len(hud_calls))
                return HudReading(
                    cash=650.0,
                    eco=250.0,
                    lives_p0=150,
                    lives_p1=150,
                    round_num=1,
                    in_pregame=False,
                    is_practice_mode=False,
                )

            def warp_pitch(self, frame, right_side=False) -> np.ndarray:
                return self.ref_bgr

            def extract_bloons(self, *args, **kwargs):
                return np.zeros((16, 6), dtype=np.float32), []

            def extract_opp_towers(self, *args, **kwargs):
                return []

        @dataclass
        class _FakeMember:
            name: str

        @dataclass
        class _FakeDecoded:
            act_type: int = 0
            value_est: float = 0.05
            sleeping: bool = False
            active_member: str = "main_s16_search_v4"

            def format_short(self) -> str:
                return "Wait"

        agent_steps: list[tuple[str, float]] = []
        agent_set_maps: list[str] = []

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = True
                self.active_route_label = "offside_default"
                self.active_member = _FakeMember("main_s19_search_v7")

            def set_map(self, slug: str) -> None:
                agent_set_maps.append(slug)
                if slug == "industrial_zone":
                    self.active_route_label = "industrial_zone_route"
                    self.active_member = _FakeMember("main_s16_search_v4")

            def step_live(self, tracker, **kwargs):
                agent_steps.append((self.active_member.name, tracker.time_s))
                return _FakeDecoded(active_member=self.active_member.name), None, None

        detect_results = [None, ("industrial_zone", 0.971)]
        detect_calls = {"n": 0}

        def _fake_auto_detect(frame, side="left", min_score=0.50):
            i = detect_calls["n"]
            detect_calls["n"] += 1
            return detect_results[i] if i < len(detect_results) else ("industrial_zone", 0.971)

        def _fake_detect_side(frame, practice_mode=None):
            # Return wrong side on unconfirmed frame 3, true side on confirmed frame 4!
            return "left" if detect_calls["n"] == 0 else "right"

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
                mock.patch.object(run_live_mod, "OffsideVision", _FakeVision),
                mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
                mock.patch.object(run_live_mod, "auto_detect_map", side_effect=_fake_auto_detect),
                mock.patch.object(run_live_mod, "detect_player_side", side_effect=_fake_detect_side),
                mock.patch.object(run_live_mod.LiveExecutor, "check_kill_switch", return_value=False),
                mock.patch.object(run_live_mod.time, "sleep", return_value=None),
                mock.patch.object(torch, "set_num_threads") as mock_set_threads,
            ):
                run_live_mod.main(
                    argv=[
                        "--mode", "private",
                        "--dry-run",
                        "--cpu",
                        "--torch-threads", "4",
                        "--track-hz", "0",
                        "--max-steps", "2",
                        "--log-match-dir", tmp,
                        "--snapshot-every-s", "0",
                    ]
                )

            mock_set_threads.assert_called_once_with(4)
            # Only the 2 confirmed foreground ticks (frames 4 & 6) ran HUD OCR and V5 policy!
            self.assertEqual(len(hud_calls), 2, f"Expected exactly 2 HUD reads, got {len(hud_calls)}")
            self.assertEqual(len(agent_steps), 2, f"Expected exactly 2 policy steps, got {len(agent_steps)}")
            self.assertEqual(agent_set_maps, ["industrial_zone"])
            self.assertEqual([m for m, _ in agent_steps], ["main_s16_search_v4", "main_s16_search_v4"])

            # Verify JSONL filename & header reflect the confirmed map, side, confidence, and routed member
            jsonl_files = sorted(Path(tmp).glob("match_*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            self.assertIn("_industrial_zone_right", jsonl_files[0].stem)
            recs = [json.loads(ln) for ln in jsonl_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            header = recs[0]
            ticks = [r for r in recs if r.get("record_type") == "tick"]
            self.assertEqual(header["record_type"], "header")
            self.assertEqual(header["map_slug"], "industrial_zone")
            self.assertEqual(header["player_side"], "right")
            self.assertAlmostEqual(header["map_confidence"], 0.971, places=3)
            self.assertEqual(header["active_member"], "main_s16_search_v4")
            self.assertEqual(len(ticks), 2)
            self.assertEqual([t["tick_idx"] for t in ticks], [0, 1])

    def test_run_live_unknown_map_aborts_before_any_hud_policy_or_header(self) -> None:
        """In live mode on an unknown map, abort cleanly after max_attempts with 0 OCR, 0 policy, 0 JSONL files."""
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        class _FakeCapture:
            def grab(self):
                return fake_frame, fg_rect

            def close(self) -> None:
                pass

        hud_calls = []
        agent_calls = []

        class _FakeVision:
            def __init__(self, specs, enable_ocr=True) -> None:
                self.player_side = "left"
                self.ref_bgr = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH), 3), dtype=np.uint8)
                self.ref_f32 = self.ref_bgr.astype(np.float32)
                self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
                self._bg_calibrated_live = True

            def set_map_profile(self, map_profile, player_side="left") -> None:
                self.player_side = player_side

            def read_hud(self, *args, **kwargs):
                hud_calls.append(1)
                return HudReading()

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = False
                self.active_route_label = ""
                self.active_member = type("_M", (), {"name": "main_s16_search_v4"})()

            def step_live(self, *args, **kwargs):
                agent_calls.append(1)
                raise AssertionError("step_live must never run before map confirmation")

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
                mock.patch.object(run_live_mod, "OffsideVision", _FakeVision),
                mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
                mock.patch.object(run_live_mod, "auto_detect_map", return_value=None),
                mock.patch.object(run_live_mod, "detect_player_side", return_value="left"),
                mock.patch.object(run_live_mod.LiveExecutor, "check_kill_switch", return_value=False),
                mock.patch.object(run_live_mod.time, "sleep", return_value=None),
            ):
                run_live_mod.main(
                    argv=[
                        "--mode", "private",
                        "--live",
                        "--cpu",
                        "--max-map-detect-attempts", "2",
                        "--log-match-dir", tmp,
                        "--snapshot-every-s", "0",
                    ]
                )

            self.assertEqual(len(hud_calls), 0)
            self.assertEqual(len(agent_calls), 0)
            self.assertEqual(list(Path(tmp).glob("match_*.jsonl")), [])

    def test_auto_detect_map_yin_yang_dual_palette_right_side(self) -> None:
        """Dual-theme maps like Yin Yang must auto-detect even when playing on the right side."""
        import cv2
        from btdb_live.config import LEFT_PITCH_UV, RIGHT_PITCH_UV
        from btdb_live.map_loader import auto_detect_map

        yy_path = Path("calibration/maps/yin_yang_left.png")
        if not yy_path.exists():
            self.skipTest("yin_yang_left.png missing")
        yy_left = cv2.imread(str(yy_path))
        self.assertIsNotNone(yy_left)

        # Build a synthetic 16:9 full-client frame: left half = yin_yang_left, right half = inverted dark theme
        H, W = 900, 1600
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        lx0, ly0, lx1, ly1 = [int(round(v)) for v in (LEFT_PITCH_UV[0] * W, LEFT_PITCH_UV[1] * H, LEFT_PITCH_UV[2] * W, LEFT_PITCH_UV[3] * H)]
        rx0, ry0, rx1, ry1 = [int(round(v)) for v in (RIGHT_PITCH_UV[0] * W, RIGHT_PITCH_UV[1] * H, RIGHT_PITCH_UV[2] * W, RIGHT_PITCH_UV[3] * H)]
        frame[ly0:ly1, lx0:lx1] = cv2.resize(yy_left, (lx1 - lx0, ly1 - ly0), interpolation=cv2.INTER_AREA)
        yy_right_dark = cv2.flip(255 - yy_left, 1)
        frame[ry0:ry1, rx0:rx1] = cv2.resize(yy_right_dark, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_AREA)

        det_r = auto_detect_map(frame, side="right")
        self.assertIsNotNone(det_r)
        self.assertEqual(det_r[0], "yin_yang")
        self.assertGreater(det_r[1], 0.90)

        det_l = auto_detect_map(frame, side="left")
        self.assertIsNotNone(det_l)
        self.assertEqual(det_l[0], "yin_yang")
        self.assertGreater(det_l[1], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
