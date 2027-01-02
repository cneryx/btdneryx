"""
CPU-Only Unit Test Suite for Phase-A Track A2:
R1+ Live Background Calibration (`btdb_live/vision.py`) &
Immediate Hover-Verify Context (`btdb_live/executor.py`).

Run (strictly CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_phase_a_calibration.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import executor as executor_mod
from btdb_live.capture import ClientRect
from btdb_live.config import LEFT_PITCH_UV, MAP_HEIGHT, MAP_WIDTH, RIGHT_PITCH_UV, load_specs
from btdb_live.executor import LiveExecutor, build_hover_bg_valid_mask
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import KIND_DART
from btdb_live.vision import OffsideVision


class _DummyUser32:
    """Zero-side-effect stand-in for Win32 `user32` in unit tests."""

    def GetAsyncKeyState(self, _vk: int) -> int:
        return 0

    def GetCursorPos(self, _pt_ref) -> int:
        return 0

    def MapVirtualKeyW(self, vk: int, _mode: int) -> int:
        return int(vk) & 0xFF

    def SendInput(self, n: int, _inputs, _size: int) -> int:
        return int(n)

    def SetCursorPos(self, _x: int, _y: int) -> int:
        return 1


class _FakeScreenCapture:
    """Synthetic screen grabber over a full client frame `(H, W, 4)` BGRA buffer."""

    def __init__(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, :3] = frame_bgr
        bgra[:, :, 3] = 255
        self.bgra = bgra

    def grab(self, mon: dict) -> np.ndarray:
        h, w = self.bgra.shape[:2]
        x0 = int(mon["left"])
        y0 = int(mon["top"])
        mw = int(mon["width"])
        mh = int(mon["height"])
        out = np.zeros((mh, mw, 4), dtype=np.uint8)
        out[:, :, 3] = 255
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(w, x0 + mw)
        sy1 = min(h, y0 + mh)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.bgra[sy0:sy1, sx0:sx1]
        return out


def _compose_two_pitch_client(
    left_canonical_bgr: np.ndarray,
    right_canonical_bgr: np.ndarray,
    client_w: int = 1506,
    client_h: int = 850,
) -> np.ndarray:
    """Embed canonical left and mirrored-right 480x640 pitches into a 16:9 client frame."""
    frame = np.full((client_h, client_w, 3), 24, dtype=np.uint8)
    for pitch_bgr, uv, do_flip in (
        (left_canonical_bgr, LEFT_PITCH_UV, False),
        (right_canonical_bgr, RIGHT_PITCH_UV, True),
    ):
        u0, v0, u1, v1 = uv
        x0, y0 = int(round(u0 * client_w)), int(round(v0 * client_h))
        x1, y1 = int(round(u1 * client_w)), int(round(v1 * client_h))
        src = cv2.flip(pitch_bgr, 1) if do_flip else pitch_bgr
        frame[y0:y1, x0:x1] = cv2.resize(src, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return frame


def _paint_red_bloons_on_track(
    pitch_bgr: np.ndarray,
    map_profile,
    fracs: tuple[float, ...] = (0.22, 0.50, 0.78),
    radius: int = 15,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Paint bright synthetic R1 Red bloons directly along the map track centerline."""
    out = pitch_bgr.copy()
    centers: list[tuple[float, float]] = []
    for frac in fracs:
        bx, by = map_profile.point_at_frac(frac, lane_idx=0)
        centers.append((bx, by))
        cv2.circle(out, (int(round(bx)), int(round(by))), int(radius), (18, 18, 238), thickness=-1)
    return out, centers


def _paint_hover_circle(
    pitch_bgr: np.ndarray,
    cx: float,
    cy: float,
    mode: str,
    inner_r: int = 12,
    outer_r: int = 31,
) -> np.ndarray:
    """Paint BTDB1 OpenGL hover preview (`legal`=dark-gray, `blocked`=red)."""
    out = pitch_bgr.astype(np.float32).copy()
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (d2 >= inner_r * inner_r) & (d2 <= outer_r * outer_r)
    if mode == "legal":
        out[ring] = out[ring] * 0.55
    elif mode == "blocked":
        out[ring, 0] = out[ring, 0] * 0.45 + 10.0
        out[ring, 1] = out[ring, 1] * 0.45 + 10.0
        out[ring, 2] = np.clip(out[ring, 2] * 0.45 + 135.0, 0.0, 255.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class TestPhaseACalibrationAndHoverContext(unittest.TestCase):
    """CPU-only verification of R1+ masked live calibration and immediate hover-verify context."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.offside_profile = load_map_profile("offside")
        cls.river_profile = load_map_profile("battle_river")
        cls.rect = ClientRect(0, 0, 0, 1506, 850, True)

    # ------------------------------------------------------------------
    # 1. R1+ Masked Live Background Calibration (`vision.py`)
    # ------------------------------------------------------------------

    def test_1_r1_mask_track_calibration_shifted_pitch_with_red_bloons(self) -> None:
        vision = OffsideVision(self.specs, enable_ocr=False)
        self.assertFalse(vision._bg_calibrated_live)
        self.assertIsNotNone(vision.ref_bgr)

        vision.set_map_profile(self.offside_profile, player_side="left")
        self.assertFalse(vision._bg_calibrated_live)
        self.assertIsNotNone(vision.ref_bgr)

        static_ref = vision.ref_bgr.copy()
        # Global lighting shift (+15 BGR) across the entire map + 3 bright R1 Red bloons on track
        shifted_clean = np.clip(static_ref.astype(np.int16) + 15, 0, 255).astype(np.uint8)
        r1_pitch, bloon_centers = _paint_red_bloons_on_track(
            shifted_clean, self.offside_profile, fracs=(0.20, 0.50, 0.80), radius=15
        )

        # Calibrate live on R1 frame with mask_track=True
        ok = vision.calibrate_background(r1_pitch, mask_track=True)
        self.assertTrue(ok)
        self.assertTrue(vision._bg_calibrated_live)

        # A. Off-track pixels MUST match the live shifted background (diff < 1.0)
        off_track = vision.track_mask == 0
        max_off_diff_left = float(
            np.abs(vision.ref_f32[off_track].astype(np.float32) - r1_pitch[off_track].astype(np.float32)).max()
        )
        max_off_diff_right = float(
            np.abs(vision.ref_right_f32[off_track].astype(np.float32) - r1_pitch[off_track].astype(np.float32)).max()
        )
        self.assertLess(max_off_diff_left, 1.0, f"Off-track left ref diff={max_off_diff_left}")
        self.assertLess(max_off_diff_right, 1.0, f"Off-track right ref diff={max_off_diff_right}")

        # B. extract_opp_towers emits ZERO phantom opp towers on the live shifted R1 pitch
        opp_towers = vision.extract_opp_towers(r1_pitch)
        self.assertEqual(len(opp_towers), 0, f"Expected 0 phantom opp towers, got {opp_towers}")

        # C. On-track R1 Red bloons were NOT baked into ref_f32 -> extract_bloons detects all of them!
        for bx, by in bloon_centers:
            ix, iy = int(round(bx)), int(round(by))
            ref_pix = vision.ref_f32[iy, ix]
            bloon_pix = r1_pitch[iy, ix].astype(np.int16)
            diff_sum = int(np.abs(bloon_pix - ref_pix).sum())
            self.assertGreater(
                diff_sum,
                150,
                f"Red bloon at ({ix},{iy}) was mistakenly baked into ref_f32 (diff_sum={diff_sum})",
            )

        hist, detected = vision.extract_bloons(r1_pitch, round_num=1, round_elapsed_s=5.0)
        self.assertGreaterEqual(len(detected), 3, f"Expected >=3 detected R1 Red bloons, got {detected}")
        self.assertTrue(all(b.kind == 0 for b in detected), f"Expected all Red (kind=0), got {detected}")
        self.assertGreater(float(hist.sum()), 0.0)

        # D. Empty shifted track produces 0 false-positive bloons (on-track lighting offset matched cleanly!)
        hist_empty, det_empty = vision.extract_bloons(shifted_clean, round_num=1, round_elapsed_s=5.0)
        self.assertEqual(len(det_empty), 0, f"Empty shifted track emitted phantom bloons: {det_empty}")
        self.assertEqual(float(hist_empty.sum()), 0.0)

    def test_2_r1_mask_track_calibration_full_client_frame_and_map_switch_reset(self) -> None:
        """Full 16:9 client frame calibration works on both left & right sides, and set_map_profile resets flag."""
        vision = OffsideVision(self.specs, enable_ocr=False)

        for side in ("left", "right"):
            vision.set_map_profile(self.river_profile, player_side=side)
            self.assertFalse(vision._bg_calibrated_live)
            self.assertFalse(vision._bg_right_calibrated_live)

            static_ref = vision.ref_bgr.copy()
            # Strong lighting + slight color tint shift (would cause phantom opp towers if uncalibrated!)
            own_shifted = np.clip(static_ref.astype(np.int16) + np.array([+18, +14, +20]), 0, 255).astype(np.uint8)
            opp_shifted = np.clip(static_ref.astype(np.int16) + np.array([+42, +38, +45]), 0, 255).astype(np.uint8)

            own_r1, _ = _paint_red_bloons_on_track(own_shifted, self.river_profile, fracs=(0.25, 0.65), radius=15)
            opp_r1, _ = _paint_red_bloons_on_track(opp_shifted, self.river_profile, fracs=(0.35, 0.72), radius=15)

            # Confirm uncalibrated opp_shifted WOULD trigger phantom opp towers before calibration!
            pre_phantom = vision.extract_opp_towers(opp_r1)
            self.assertGreater(len(pre_phantom), 0, "Sanity check: strong shift should trigger phantom towers pre-calib")

            # Assemble full 16:9 client frame according to player side
            if side == "left":
                full_frame = _compose_two_pitch_client(own_r1, opp_r1)
            else:
                full_frame = _compose_two_pitch_client(opp_r1, own_r1)

            ok = vision.calibrate_background(full_frame, mask_track=True)
            self.assertTrue(ok)
            self.assertTrue(vision._bg_calibrated_live)
            self.assertTrue(vision._bg_right_calibrated_live)

            warped_own = vision.warp_pitch(full_frame, right_side=(side == "right"))
            warped_opp = vision.warp_pitch(full_frame, right_side=(side != "right"))

            off_track = vision.track_mask == 0
            self.assertLess(
                float(np.abs(vision.ref_f32[off_track] - warped_own[off_track].astype(np.int16)).max()),
                1.0,
            )
            self.assertLess(
                float(np.abs(vision.ref_right_f32[off_track] - warped_opp[off_track].astype(np.int16)).max()),
                1.0,
            )

            # Zero phantom opp towers on opponent pitch after masked live calibration!
            self.assertEqual(len(vision.extract_opp_towers(warped_opp)), 0)

            # R1 Red bloons still cleanly detected on BOTH own and opponent tracks!
            _, det_own = vision.extract_bloons(warped_own, right_side=False, round_num=1, round_elapsed_s=5.0)
            _, det_opp = vision.extract_bloons(warped_opp, right_side=True, round_num=1, round_elapsed_s=5.0)
            self.assertGreaterEqual(len(det_own), 2, f"side={side} missed own R1 bloons: {det_own}")
            self.assertGreaterEqual(len(det_opp), 2, f"side={side} missed opp R1 bloons: {det_opp}")
            self.assertTrue(all(b.kind == 0 for b in det_own))
            self.assertTrue(all(b.kind == 0 for b in det_opp))

        # Switching maps MUST reset _bg_calibrated_live back to False while keeping ref_bgr populated
        vision.set_map_profile(self.offside_profile, player_side="left")
        self.assertFalse(vision._bg_calibrated_live)
        self.assertFalse(vision._bg_right_calibrated_live)
        self.assertIsNotNone(vision.ref_bgr)

        # Backward-compatible pregame calibration (mask_track=False default)
        pregame_pitch = vision.ref_bgr.copy()
        ok_pre = vision.calibrate_background(pregame_pitch)
        self.assertTrue(ok_pre)
        self.assertTrue(vision._bg_calibrated_live)

    # ------------------------------------------------------------------
    # 2. Immediate `executor.set_map_context` & Fallback Auto-Load
    # ------------------------------------------------------------------

    def test_3_executor_set_map_context_populates_bg_pad_both_sides_and_none_fallback(self) -> None:
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.river_profile, player_side="left")
        r = int(getattr(executor_mod, "HOVER_FARM_PATCH_R", 32))
        expected_shape = (int(MAP_HEIGHT) + 2 * r, int(MAP_WIDTH) + 2 * r, 3)
        expected_valid = build_hover_bg_valid_mask(r)

        for side in ("left", "right"):
            # 2a. Passing LiveMapProfile directly + vision.ref_bgr populates _bg_pad & _bg_valid_pad
            ex = LiveExecutor(dry_run=False, player_side=side, hover_verify=True)
            self.assertIsNone(ex._bg_pad)
            ex.set_map_context(self.river_profile, clean_bg_bgr=vision.ref_bgr, player_side=side)
            self.assertEqual(ex._map_slug, "battle_river")
            self.assertEqual(ex.player_side, side)
            self.assertIsNotNone(ex._bg_pad)
            self.assertEqual(ex._bg_pad.shape, expected_shape)
            np.testing.assert_array_equal(ex._bg_valid_pad, expected_valid)
            self.assertEqual(int(ex._bg_pad[~ex._bg_valid_pad].sum()), 0)

            # 2b. Passing clean_bg_bgr=None with LiveMapProfile auto-loads *_left.png (never leaves _bg_pad=None!)
            ex_none_prof = LiveExecutor(dry_run=False, player_side=side, hover_verify=True)
            ex_none_prof.set_map_context(self.river_profile, clean_bg_bgr=None, player_side=side)
            self.assertIsNotNone(ex_none_prof._bg_pad)
            self.assertEqual(ex_none_prof._bg_pad.shape, expected_shape)
            self.assertGreater(int(ex_none_prof._bg_pad[ex_none_prof._bg_valid_pad].sum()), 0)

            # 2c. Passing clean_bg_bgr=None with string map slug auto-loads *_left.png
            ex_none_slug = LiveExecutor(dry_run=False, player_side=side, hover_verify=True)
            ex_none_slug.set_map_context("offside", clean_bg_bgr=None, player_side=side)
            self.assertIsNotNone(ex_none_slug._bg_pad)
            self.assertEqual(ex_none_slug._bg_pad.shape, expected_shape)
            self.assertGreater(int(ex_none_slug._bg_pad[ex_none_slug._bg_valid_pad].sum()), 0)

        # 2d. Custom map_profile object with `ref_path` attribute auto-loads that image when clean_bg_bgr=None
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_png = Path(tmpdir) / "custom_left.png"
            synth = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (44, 132, 66), dtype=np.uint8)
            cv2.imwrite(str(custom_png), synth)
            fake_profile = SimpleNamespace(slug="custom_arena", ref_path=custom_png)
            ex_custom = LiveExecutor(dry_run=False, player_side="left", hover_verify=True)
            ex_custom.set_map_context(fake_profile, clean_bg_bgr=None, player_side="left")
            self.assertEqual(ex_custom._map_slug, "custom_arena")
            self.assertIsNotNone(ex_custom._bg_pad)
            center_pix = ex_custom._bg_pad[r + 320, r + 240]
            np.testing.assert_array_equal(center_pix, np.array([44, 132, 66], dtype=np.uint8))

    # ------------------------------------------------------------------
    # 3. Clean `_bg_pad` Refresh After `calibrate_background`
    # ------------------------------------------------------------------

    def test_4_executor_bg_pad_cleanly_refreshes_after_live_calibration(self) -> None:
        vision = OffsideVision(self.specs, enable_ocr=False)
        r = int(getattr(executor_mod, "HOVER_FARM_PATCH_R", 32))

        with patch.object(executor_mod, "user32", _DummyUser32()), patch.object(
            executor_mod.time, "sleep", side_effect=lambda _s: None
        ):
            for side in ("left", "right"):
                vision.set_map_profile(self.offside_profile, player_side=side)
                ex = LiveExecutor(dry_run=False, player_side=side, hover_verify=True)

                # Step 1: Immediate set_map_context on map confirmation (static ref)
                ex.set_map_context(self.offside_profile, clean_bg_bgr=vision.ref_bgr, player_side=side)
                bg_pad_before = ex._bg_pad.copy()

                # Step 2: R1 live frame with +25 lighting shift + R1 Red bloons on track
                static_ref = vision.ref_bgr.copy()
                live_shifted = np.clip(static_ref.astype(np.int16) + 25, 0, 255).astype(np.uint8)
                r1_pitch, _ = _paint_red_bloons_on_track(
                    live_shifted, self.offside_profile, fracs=(0.25, 0.70), radius=15
                )

                ok = vision.calibrate_background(r1_pitch, mask_track=True)
                self.assertTrue(ok)

                # Step 3: Second set_map_context right after calibrate_background refreshes _bg_pad cleanly
                ex.set_map_context(self.offside_profile, clean_bg_bgr=vision.ref_bgr, player_side=side)
                self.assertIsNotNone(ex._bg_pad)
                self.assertEqual(int(ex._bg_pad[~ex._bg_valid_pad].sum()), 0)

                # Interior valid off-track pixels MUST reflect the newly calibrated +25 shifted background
                valid_interior = ex._bg_valid_pad[r : r + int(MAP_HEIGHT), r : r + int(MAP_WIDTH)]
                off_track_valid = valid_interior & (vision.track_mask == 0)
                refreshed_interior = ex._bg_pad[r : r + int(MAP_HEIGHT), r : r + int(MAP_WIDTH)]
                self.assertGreater(
                    float(np.abs(refreshed_interior[off_track_valid].astype(np.float32) - bg_pad_before[r : r + int(MAP_HEIGHT), r : r + int(MAP_WIDTH)][off_track_valid].astype(np.float32)).mean()),
                    15.0,
                    "set_map_context failed to refresh _bg_pad after calibrate_background",
                )
                self.assertLess(
                    float(np.abs(refreshed_interior[off_track_valid].astype(np.float32) - live_shifted[off_track_valid].astype(np.float32)).max()),
                    1.0,
                )

                # Step 4: Hover-verify works accurately against the live-refreshed `_bg_pad` on both sides
                sx_can, sy_can = 240.0, 320.0
                legal_pitch = _paint_hover_circle(live_shifted, sx_can, sy_can, "legal")
                blocked_pitch = _paint_hover_circle(live_shifted, sx_can, sy_can, "blocked")
                frame_legal = _compose_two_pitch_client(legal_pitch, legal_pitch)
                frame_blocked = _compose_two_pitch_client(blocked_pitch, blocked_pitch)

                res_legal = ex._hover_verify_and_nudge(
                    self.rect, _FakeScreenCapture(frame_legal), sx_can, sy_can, KIND_DART, max_probes=1
                )
                res_blocked = ex._hover_verify_and_nudge(
                    self.rect, _FakeScreenCapture(frame_blocked), sx_can, sy_can, KIND_DART, max_probes=1
                )
                self.assertEqual(res_legal, (sx_can, sy_can), f"side={side} hover_verify failed on legal shifted frame")
                self.assertIsNone(res_blocked, f"side={side} hover_verify failed on blocked shifted frame")


if __name__ == "__main__":
    unittest.main(verbosity=2)
