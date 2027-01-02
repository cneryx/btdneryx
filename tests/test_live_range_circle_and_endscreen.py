"""
CPU-Only Unit Tests for:
  1. Selected-tower range-circle alpha-shadow rejection (`_is_range_circle_shadow`) and
     tightened low-saturation bloon classification (`_classify_bloon_hsv`) in `btdb_live/vision.py`.
  2. Victory / Defeat / Battle Arena post-match Rematch modal detection (`HudReading.match_outcome`
     and `OffsideVision.detect_match_outcome`) with 0.0 ms overhead during normal gameplay.
  3. Real-frame regression tests on captured Concrete Alley and Offside live match frames
     (cleanly skipped when local capture directories are absent).

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="2"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_live_range_circle_and_endscreen.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.capture import ClientRect
from btdb_live.config import (
    BLOON_NAMES,
    HUD_UV,
    MAP_HEIGHT,
    MAP_WIDTH,
    load_specs,
)
from btdb_live.executor import LiveExecutor
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import KIND_DART, KIND_FARM
from btdb_live.vision import (
    OffsideVision,
    _classify_bloon_hsv,
    _is_range_circle_shadow,
    _match_outcome_text,
)


CONCRETE_ALLEY_FRAMES_DIR = (
    ROOT / "logs" / "live_matches" / "match_20270102T053707Z_concrete_alley_right_frames"
)
OFFSIDE_LEFT_FRAMES_DIR = (
    ROOT / "logs" / "live_matches" / "match_20270102T051753Z_offside_left_frames"
)
OFFSIDE_RIGHT_FRAMES_DIR = (
    ROOT / "logs" / "live_matches" / "match_20270102T062659Z_offside_right_frames"
)


def _draw_synthetic_modal_frame(
    banner_text: str,
    *,
    banner_center_uv: tuple[float, float] = (0.50, 0.50),
    banner_color_bgr: tuple[int, int, int] = (20, 165, 255),
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Create a dark end-of-match modal screenshot with clear centered banner text."""
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    cx = int(round(banner_center_uv[0] * width))
    cy = int(round(banner_center_uv[1] * height))
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 2.6
    thick = 6
    (tw, th), _ = cv2.getTextSize(banner_text, font, scale, thick)
    tx = max(10, cx - tw // 2)
    ty = max(th + 10, cy + th // 2)
    # Dark outline + bright text (mimicking BTDB1 Victory/Defeat modal banner)
    cv2.putText(frame, banner_text, (tx, ty), font, scale, (10, 10, 10), thick + 6, cv2.LINE_AA)
    cv2.putText(frame, banner_text, (tx, ty), font, scale, banner_color_bgr, thick, cv2.LINE_AA)
    return frame


def _draw_synthetic_gameplay_hud_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a synthetic live gameplay frame with valid HUD text in every calibrated HUD_UV crop."""
    frame = np.full((height, width, 3), (50, 130, 55), dtype=np.uint8)

    def _put_in_uv(uv: tuple[float, float, float, float], text: str, bg_bgr: tuple[int, int, int] = (40, 40, 40)) -> None:
        x0 = int(round(uv[0] * width))
        y0 = int(round(uv[1] * height))
        x1 = int(round(uv[2] * width))
        y1 = int(round(uv[3] * height))
        cv2.rectangle(frame, (x0, y0), (x1, y1), bg_bgr, thickness=-1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        bh = max(12, y1 - y0)
        scale = max(0.45, min(1.0, (bh * 0.62) / 22.0))
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        tx = x0 + max(2, (x1 - x0 - tw) // 2)
        ty = y0 + max(th + 2, (y1 - y0 + th) // 2)
        cv2.putText(frame, text, (tx, ty), font, scale, (255, 255, 255), 2, cv2.LINE_AA)

    _put_in_uv(HUD_UV["lives_p0"], "150")
    _put_in_uv(HUD_UV["lives_p1"], "150")
    _put_in_uv(HUD_UV["round_hdr"], "Round")
    _put_in_uv(HUD_UV["round"], "6")
    _put_in_uv(HUD_UV["timer"], "01:42")
    _put_in_uv(HUD_UV["cash"], "$1640")
    _put_in_uv(HUD_UV["eco"], "$250")
    return frame


class TestLiveRangeCircleAndEndscreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.concrete_alley = load_map_profile("concrete_alley", legacy_offside=False)
        cls.offside = load_map_profile("offside", legacy_offside=False)
        cls.industrial = load_map_profile("industrial_zone", legacy_offside=False)
        cls.ocr_vision = OffsideVision(cls.specs, enable_ocr=True)

    # ------------------------------------------------------------------
    # 1. Range-circle alpha-shadow rejection & low-sat bloon classification
    # ------------------------------------------------------------------

    def test_1_synthetic_range_circle_over_concrete_gray_track_zero_phantoms(self) -> None:
        """A translucent 0.64x range circle over Concrete Alley gray track produces 0 phantom bloons."""
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.concrete_alley, player_side="right")

        # Concrete Alley neutral gray track [146, 146, 146]
        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (146, 146, 146), dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        # Pick an on-track center and apply a large translucent dark-gray range circle (0.64x)
        ai_path = np.asarray(self.concrete_alley.ai_paths[0], dtype=np.float32)
        mid = ai_path[len(ai_path) // 2]
        cx, cy = int(round(float(mid[0]))), int(round(float(mid[1])))

        img = bg.copy()
        circle_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        cv2.circle(circle_mask, (cx, cy), 110, 255, thickness=-1)
        m = circle_mask > 0
        img[m] = np.clip(np.round(img[m].astype(np.float32) * 0.64), 0, 255).astype(np.uint8)

        for rnum in (6, 10, 15):
            hist, det = vision.extract_bloons(img, round_num=rnum)
            self.assertEqual(
                len(det),
                0,
                f"Expected 0 phantom bloons from 0.64x range circle on Concrete Alley R{rnum}, got {det}",
            )
            self.assertEqual(float(hist.sum()), 0.0)

    def test_2_synthetic_range_circle_over_offside_green_turf_zero_phantoms(self) -> None:
        """A translucent 0.64x range circle over Offside green turf produces 0 phantom bloons."""
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside, player_side="left")

        # Offside green turf BGR=(52, 138, 68)
        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (52, 138, 68), dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        tx, ty = self.specs.point_at_frac(0.45)
        cx, cy = int(round(tx)), int(round(ty))

        img = bg.copy()
        circle_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        cv2.circle(circle_mask, (cx, cy), 110, 255, thickness=-1)
        m = circle_mask > 0
        img[m] = np.clip(np.round(img[m].astype(np.float32) * 0.64), 0, 255).astype(np.uint8)

        for rnum in (6, 10, 15):
            hist, det = vision.extract_bloons(img, round_num=rnum)
            self.assertEqual(
                len(det),
                0,
                f"Expected 0 phantom bloons from 0.64x range circle on Offside green turf R{rnum}, got {det}",
            )
            self.assertEqual(float(hist.sum()), 0.0)

    def test_3_real_synthetic_black_bloon_r6_still_detected(self) -> None:
        """A real Black bloon (V=28 dark oval + white specular highlight) on R6 is detected as Black (kind=5)."""
        for map_prof, bg_bgr, side in (
            (self.concrete_alley, (146, 146, 146), "right"),
            (self.offside, (52, 138, 68), "left"),
        ):
            vision = OffsideVision(self.specs, enable_ocr=False)
            vision.set_map_profile(map_prof, player_side=side)
            bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), bg_bgr, dtype=np.uint8)
            vision.calibrate_background(bg, mask_track=False)

            ai_path = np.asarray(map_prof.ai_paths[0], dtype=np.float32)
            p = ai_path[len(ai_path) // 2]
            cx, cy = int(round(float(p[0]))), int(round(float(p[1])))

            img = bg.copy()
            # Dark Black bloon body (BGR=(28, 28, 28), V=28) with crisp white specular dot
            cv2.ellipse(img, (cx, cy), (14, 18), 0, 0, 360, (28, 28, 28), thickness=-1)
            cv2.circle(img, (cx - 4, cy - 6), 4, (245, 245, 245), thickness=-1)

            _, det = vision.extract_bloons(img, round_num=6)
            self.assertGreaterEqual(len(det), 1, f"Black bloon must be detected on {map_prof.slug}")
            self.assertIn(5, [b.kind for b in det], f"Expected Black (kind=5) on {map_prof.slug}, got {det}")

    def test_4_real_synthetic_lead_bloon_r10_on_green_turf_still_detected(self) -> None:
        """A real Lead bloon (V=135 shiny grey on green turf, non-uniform cur/bg) on R10 detects as Lead (kind=7)."""
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside, player_side="left")

        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (48, 138, 62), dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        tx, ty = self.specs.point_at_frac(0.40)
        cx, cy = int(round(tx)), int(round(ty))

        img = bg.copy()
        # Metallic Lead bloon body (BGR=(135, 135, 135), S=0, V=135) + bright metallic shine
        cv2.ellipse(img, (cx, cy), (15, 19), 0, 0, 360, (135, 135, 135), thickness=-1)
        cv2.circle(img, (cx - 4, cy - 6), 4, (235, 235, 235), thickness=-1)

        _, det = vision.extract_bloons(img, round_num=10)
        self.assertGreaterEqual(len(det), 1, "Lead bloon on green turf must be detected")
        self.assertIn(7, [b.kind for b in det], f"Expected Lead (kind=7), got {det}")

    def test_5_classify_bloon_hsv_and_shadow_helper_boundaries(self) -> None:
        """Tightened low-saturation rules reject medium-gray V=93 on R5-R8 while keeping Black/White/Lead."""
        # Medium gray V=93 on R6 must NOT become Black!
        self.assertEqual(_classify_bloon_hsv(0.0, 0.0, 93.0, 950.0, 0.1, round_num=6)[0], -1)
        # Real dark Black (V=28) on R6 -> Black (5)
        self.assertEqual(_classify_bloon_hsv(0.0, 5.0, 28.0, 950.0, 0.1, round_num=6)[0], 5)
        # Medium gray Lead (V=135) on R10 -> Lead (7)
        self.assertEqual(_classify_bloon_hsv(0.0, 5.0, 135.0, 950.0, 0.1, round_num=10)[0], 7)
        # White (V=225) on R8 -> White (6)
        self.assertEqual(_classify_bloon_hsv(0.0, 8.0, 225.0, 950.0, 0.1, round_num=8)[0], 6)
        # R4 monochrome -> rejected (-1)
        self.assertEqual(_classify_bloon_hsv(0.0, 5.0, 28.0, 950.0, 0.1, round_num=4)[0], -1)

        # Direct _is_range_circle_shadow checks
        bg_gray = np.full((20, 20, 3), 146, dtype=np.uint8)
        cur_shadow = np.full((20, 20, 3), 93, dtype=np.uint8)
        mask = np.ones((20, 20), dtype=bool)
        self.assertTrue(_is_range_circle_shadow(cur_shadow, bg_gray, mask, med_s=0.0, med_v=93.0))

        # Real black bloon with V=28 on gray track -> NOT a range-circle shadow
        cur_black = np.full((20, 20, 3), 28, dtype=np.uint8)
        self.assertFalse(_is_range_circle_shadow(cur_black, bg_gray, mask, med_s=0.0, med_v=28.0))

    # ------------------------------------------------------------------
    # 2. Victory / Defeat / Match-Ended modal detector (synthetic)
    # ------------------------------------------------------------------

    def test_6_match_outcome_text_matcher(self) -> None:
        self.assertEqual(_match_outcome_text("VICTORY"), "victory")
        self.assertEqual(_match_outcome_text("VICT0RY!"), "victory")
        self.assertEqual(_match_outcome_text("You Win"), "victory")
        self.assertEqual(_match_outcome_text("DEFEAT"), "defeat")
        self.assertEqual(_match_outcome_text("D3FEAT"), "defeat")
        self.assertEqual(_match_outcome_text("You Lose"), "defeat")
        self.assertEqual(_match_outcome_text("REMATCH?"), "match_ended")
        self.assertEqual(_match_outcome_text("BATTLE ARENA"), "match_ended")
        self.assertEqual(_match_outcome_text("SHARE REPLAY"), "match_ended")
        self.assertEqual(_match_outcome_text("REPORT PLAYER?"), "match_ended")
        self.assertIsNone(_match_outcome_text("Round 6"))
        self.assertIsNone(_match_outcome_text("$1640"))

    def test_7_synthetic_victory_and_defeat_modals_and_normal_hud(self) -> None:
        """Synthetic Victory & Defeat modals return 'victory'/'defeat'; normal gameplay HUD returns None."""
        # Center-banner Victory (real BTDB1 position)
        vic_center = _draw_synthetic_modal_frame("VICTORY", banner_center_uv=(0.50, 0.50), banner_color_bgr=(30, 220, 255))
        hud_vc = self.ocr_vision.read_hud(vic_center, check_practice=False)
        self.assertEqual(hud_vc.match_outcome, "victory")

        # Center-banner Defeat (real BTDB1 position)
        def_center = _draw_synthetic_modal_frame("DEFEAT", banner_center_uv=(0.50, 0.50), banner_color_bgr=(20, 120, 255))
        hud_dc = self.ocr_vision.read_hud(def_center, check_practice=False)
        self.assertEqual(hud_dc.match_outcome, "defeat")

        # Upper-banner Victory (center-upper modal crop fallback)
        vic_upper = _draw_synthetic_modal_frame("VICTORY", banner_center_uv=(0.50, 0.23), banner_color_bgr=(30, 220, 255))
        hud_vu = self.ocr_vision.read_hud(vic_upper, check_practice=False)
        self.assertEqual(hud_vu.match_outcome, "victory")

        # Upper-banner Defeat (center-upper modal crop fallback)
        def_upper = _draw_synthetic_modal_frame("DEFEAT", banner_center_uv=(0.50, 0.23), banner_color_bgr=(20, 120, 255))
        hud_du = self.ocr_vision.read_hud(def_upper, check_practice=False)
        self.assertEqual(hud_du.match_outcome, "defeat")

        # Normal live gameplay HUD frame -> match_outcome is None
        live_frame = _draw_synthetic_gameplay_hud_frame()
        hud_live = self.ocr_vision.read_hud(live_frame, check_practice=False)
        self.assertIsNone(hud_live.match_outcome)
        self.assertEqual(hud_live.round_num, 6)
        self.assertEqual(hud_live.lives_p0, 150)
        self.assertEqual(hud_live.lives_p1, 150)

    # ------------------------------------------------------------------
    # 3. Real-frame regressions (cleanly skipped if logs are absent)
    # ------------------------------------------------------------------

    @unittest.skipUnless(CONCRETE_ALLEY_FRAMES_DIR.exists(), "Concrete Alley live match frames not present")
    def test_8_real_concrete_alley_range_circle_and_endscreens(self) -> None:
        """
        Verify on real Concrete Alley frames:
          - t0100 (R5), t0130 (R6), t0169 (R7): 0 phantom Black bloons, real Red/Blue/Yellow/Green kept.
          - t0100, t0130, t0169, t0881: read_hud(...).match_outcome is None.
          - t1069: read_hud(...).match_outcome == 'defeat'.
          - t1084, t1087: read_hud(...).match_outcome == 'match_ended'.
        """
        first_frames = sorted(CONCRETE_ALLEY_FRAMES_DIR.glob("*.jpg"))
        if not first_frames:
            self.skipTest("No jpg frames in Concrete Alley directory")

        p_t0100 = CONCRETE_ALLEY_FRAMES_DIR / "t0100_r05_0083s_round.jpg"
        p_t0130 = CONCRETE_ALLEY_FRAMES_DIR / "t0130_r06_0102s_round.jpg"
        p_t0169 = CONCRETE_ALLEY_FRAMES_DIR / "t0169_r07_0123s_periodic.jpg"
        p_t0881 = CONCRETE_ALLEY_FRAMES_DIR / "t0881_r22_0447s_round.jpg"
        p_t1069 = CONCRETE_ALLEY_FRAMES_DIR / "t1069_r24_0532s_periodic.jpg"
        p_t1084 = CONCRETE_ALLEY_FRAMES_DIR / "t1084_r24_0537s_periodic.jpg"
        p_t1087 = CONCRETE_ALLEY_FRAMES_DIR / "t1087_r24_0538s_exit.jpg"

        for p in (p_t0100, p_t0130, p_t0169):
            if not p.exists():
                self.skipTest(f"Missing expected frame: {p.name}")

        vision = OffsideVision(self.specs, enable_ocr=True)
        vision.set_map_profile(self.concrete_alley, player_side="right")
        vision.calibrate_background(frame_bgr=cv2.imread(str(first_frames[0])), mask_track=True)

        # Range-circle phantom rejection + real bloon preservation
        expected_real = (
            (p_t0100, 5, {0, 1}),  # Reds & Blues
            (p_t0130, 6, {0, 1, 3}),  # Reds, Blues & Yellows
            (p_t0169, 7, {0, 2}),  # Reds & Greens
        )
        for frame_path, rnum, req_kinds in expected_real:
            img = cv2.imread(str(frame_path))
            self.assertIsNotNone(img)
            pitch = vision.warp_pitch(img, right_side=True)
            _, det = vision.extract_bloons(pitch, right_side=False, round_num=rnum)
            black_cnt = sum(b.count_est for b in det if b.kind == 5)
            kinds_seen = {b.kind for b in det}
            self.assertEqual(
                black_cnt,
                0.0,
                f"Expected 0 phantom Black bloons on {frame_path.name}, got {black_cnt} ({[BLOON_NAMES[b.kind] for b in det]})",
            )
            for rk in req_kinds:
                self.assertIn(
                    rk,
                    kinds_seen,
                    f"Real {BLOON_NAMES[rk]} bloons must still be detected on {frame_path.name}; saw {kinds_seen}",
                )

            hud = vision.read_hud(img, check_practice=False)
            self.assertIsNone(hud.match_outcome, f"Normal gameplay frame {frame_path.name} must have match_outcome=None")

        if p_t0881.exists():
            hud_881 = vision.read_hud(cv2.imread(str(p_t0881)), check_practice=False)
            self.assertIsNone(hud_881.match_outcome)

        if p_t1069.exists():
            hud_1069 = vision.read_hud(cv2.imread(str(p_t1069)), check_practice=False)
            self.assertEqual(hud_1069.match_outcome, "defeat")

        for p_end in (p_t1084, p_t1087):
            if p_end.exists():
                hud_end = vision.read_hud(cv2.imread(str(p_end)), check_practice=False)
                self.assertEqual(hud_end.match_outcome, "match_ended", f"Expected match_ended on {p_end.name}")

    @unittest.skipUnless(OFFSIDE_LEFT_FRAMES_DIR.exists(), "Offside left live match frames not present")
    def test_9_real_offside_left_rush_no_regression(self) -> None:
        """Verify t0079 and t0083 still detect >= 45 bloons across 16 buckets."""
        p_t0005 = OFFSIDE_LEFT_FRAMES_DIR / "t0005_r01_0006s_first.jpg"
        p_t0079 = OFFSIDE_LEFT_FRAMES_DIR / "t0079_r03_0041s_lives_drop.jpg"
        p_t0083 = OFFSIDE_LEFT_FRAMES_DIR / "t0083_r03_0042s_lives_drop.jpg"
        for p in (p_t0005, p_t0079, p_t0083):
            if not p.exists():
                self.skipTest(f"Missing expected frame: {p.name}")

        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.industrial, player_side="right")
        vision.calibrate_background(frame_bgr=cv2.imread(str(p_t0005)), mask_track=True)

        for p_rush in (p_t0079, p_t0083):
            img = cv2.imread(str(p_rush))
            pitch = vision.warp_pitch(img, right_side=True)
            _, det = vision.extract_bloons(pitch, right_side=False, round_num=3)
            total_cnt = sum(b.count_est for b in det)
            n_buckets = len({b.bucket for b in det})
            self.assertGreaterEqual(total_cnt, 45.0, f"Expected >= 45 bloons on {p_rush.name}, got {total_cnt}")
            self.assertEqual(n_buckets, 16, f"Expected all 16 buckets on {p_rush.name}, got {n_buckets}")

    # ------------------------------------------------------------------
    # 4. Monochrome R11+ Camo detection & real Farm hover-ring regression
    # ------------------------------------------------------------------

    def test_10_monochrome_camo_unit_and_real_frames(self) -> None:
        """
        Verify R11+ monochrome colored Camo bloons (Green, Yellow, Blue, Red, Pink) are detected
        via interior blotch texture while smooth plain bloons & pre-R11 bloons stay non-camo.
        """
        # 1. Synthetic unit boundary checks on _classify_bloon_hsv
        # Monochrome Camo Green (low circ_std=0.15, strong camo_patch_frac=0.22, v_hf_std=32.0) on R12 -> Camo!
        k_cg, _, c_cg = _classify_bloon_hsv(52.0, 248.0, 192.0, 950.0, 0.15, round_num=12, camo_patch_frac=0.22, v_hf_std=32.0)
        self.assertEqual(k_cg, 2)
        self.assertTrue(c_cg)
        # Same texture on R10 -> NEVER Camo (camo starts R12, -1 buffer = R11)
        _, _, c_r10 = _classify_bloon_hsv(52.0, 248.0, 192.0, 950.0, 0.15, round_num=10, camo_patch_frac=0.22, v_hf_std=32.0)
        self.assertFalse(c_r10)
        # Plain smooth Green on R12 (low camo_patch_frac=0.04, low v_hf_std=12.0) -> NOT Camo!
        k_pg, _, c_pg = _classify_bloon_hsv(52.0, 250.0, 210.0, 950.0, 0.10, round_num=12, camo_patch_frac=0.04, v_hf_std=12.0)
        self.assertEqual(k_pg, 2)
        self.assertFalse(c_pg)
        # Glossy plain Blue with white highlight (cpf=0.28 from specular S<95, but smooth v_hf_std=10.0) -> NOT Camo!
        k_pb, _, c_pb = _classify_bloon_hsv(102.0, 180.0, 219.0, 950.0, 0.25, round_num=12, camo_patch_frac=0.28, v_hf_std=10.0)
        self.assertEqual(k_pb, 1)
        self.assertFalse(c_pb)
        # Monochrome Camo Yellow on R13 -> Camo!
        k_cy, _, c_cy = _classify_bloon_hsv(28.0, 248.0, 230.0, 950.0, 0.12, round_num=13, camo_patch_frac=0.20, v_hf_std=38.0)
        self.assertEqual(k_cy, 3)
        self.assertTrue(c_cy)

        # 2. Real Offside R12 & R13 Camo wave recall
        if OFFSIDE_RIGHT_FRAMES_DIR.exists():
            p_cal = OFFSIDE_RIGHT_FRAMES_DIR / "t0000_r01_0007s_first.jpg"
            p_500 = OFFSIDE_RIGHT_FRAMES_DIR / "t0500_r12_0217s_round.jpg"
            p_554 = OFFSIDE_RIGHT_FRAMES_DIR / "t0554_r13_0242s_lives_drop.jpg"
            if p_cal.exists() and p_500.exists() and p_554.exists():
                vis = OffsideVision(self.specs, enable_ocr=False)
                vis.set_map_profile(self.offside, player_side="right")
                vis.calibrate_background(frame_bgr=cv2.imread(str(p_cal)), mask_track=True)

                _, det_500 = vis.extract_bloons(
                    vis.warp_pitch(cv2.imread(str(p_500)), right_side=True),
                    right_side=False,
                    round_num=12,
                )
                camo_500 = sum(1 for b in det_500 if b.camo)
                self.assertGreaterEqual(
                    camo_500,
                    15,
                    f"Expected >= 15 camo detections on t0500 R12 Camo wave, got {camo_500}/{len(det_500)}",
                )

                _, det_554 = vis.extract_bloons(
                    vis.warp_pitch(cv2.imread(str(p_554)), right_side=True),
                    right_side=False,
                    round_num=13,
                )
                camo_554 = sum(1 for b in det_554 if b.camo)
                self.assertGreaterEqual(
                    camo_554,
                    26,
                    f"Expected >= 26 camo detections on t0554 R13 Camo wave, got {camo_554}/{len(det_554)}",
                )

        # 3. Real Concrete Alley plain R11 & R22 bloons specificity (no false-positive explosion)
        if CONCRETE_ALLEY_FRAMES_DIR.exists():
            p_ca0 = CONCRETE_ALLEY_FRAMES_DIR / "t0000_r01_0013s_first.jpg"
            p_336 = CONCRETE_ALLEY_FRAMES_DIR / "t0336_r11_0207s_rollback.jpg"
            p_881 = CONCRETE_ALLEY_FRAMES_DIR / "t0881_r22_0447s_round.jpg"
            if p_ca0.exists() and p_336.exists() and p_881.exists():
                vis_ca = OffsideVision(self.specs, enable_ocr=False)
                vis_ca.set_map_profile(self.concrete_alley, player_side="right")
                vis_ca.calibrate_background(frame_bgr=cv2.imread(str(p_ca0)), mask_track=True)

                _, det_336 = vis_ca.extract_bloons(
                    vis_ca.warp_pitch(cv2.imread(str(p_336)), right_side=True),
                    right_side=False,
                    round_num=11,
                )
                camo_336 = sum(1 for b in det_336 if b.camo)
                self.assertLessEqual(
                    camo_336,
                    5,
                    f"Expected <= 5 camo flags on plain R11 t0336 (baseline 5/22), got {camo_336}/{len(det_336)}",
                )

                _, det_881 = vis_ca.extract_bloons(
                    vis_ca.warp_pitch(cv2.imread(str(p_881)), right_side=True),
                    right_side=False,
                    round_num=22,
                )
                camo_881 = sum(1 for b in det_881 if b.camo)
                self.assertLessEqual(
                    camo_881,
                    2,
                    f"Expected <= 2 camo flags on plain R22 t0881 (baseline 2/21), got {camo_881}/{len(det_881)}",
                )

    @unittest.skipUnless(OFFSIDE_RIGHT_FRAMES_DIR.exists(), "Offside right live match frames not present")
    def test_11_real_t0074_farm_hover_ring_classifies_legal(self) -> None:
        """
        Verify on real `t0074_r03_0040s_periodic.jpg` (Banana Farm held legally at canonical (344, 54)
        on Right Offside pitch) that KIND_FARM's outer annulus `r=[40..56]` classifies as `'legal'`
        instead of falsely hitting the brown wooden crate (`r=[18..30]` -> `'blocked'`).
        """
        p_cal = OFFSIDE_RIGHT_FRAMES_DIR / "t0000_r01_0007s_first.jpg"
        p_074 = OFFSIDE_RIGHT_FRAMES_DIR / "t0074_r03_0040s_periodic.jpg"
        if not (p_cal.exists() and p_074.exists()):
            self.skipTest("Missing t0000 or t0074 frame")

        f0 = cv2.imread(str(p_cal))
        f74 = cv2.imread(str(p_074))
        self.assertIsNotNone(f0)
        self.assertIsNotNone(f74)

        vis = OffsideVision(self.specs, enable_ocr=False)
        vis.set_map_profile(self.offside, player_side="right")
        bg_pitch = vis.warp_pitch(f0, right_side=True)

        ex = LiveExecutor(dry_run=True, player_side="right", hover_verify=True)
        ex.set_map_context(self.offside, clean_bg_bgr=bg_pitch, player_side="right")

        h, w = f74.shape[:2]
        rect = ClientRect(0, 0, 0, w, h, True)
        bgra74 = np.empty((h, w, 4), dtype=np.uint8)
        bgra74[:, :, :3] = f74
        bgra74[:, :, 3] = 255

        class _FrameMSS:
            def grab(self, mon: dict) -> np.ndarray:
                x0, y0 = int(mon["left"]), int(mon["top"])
                mw, mh = int(mon["width"]), int(mon["height"])
                out = np.zeros((mh, mw, 4), dtype=np.uint8)
                out[:, :, 3] = 255
                sx0, sy0 = max(0, x0), max(0, y0)
                sx1, sy1 = min(w, x0 + mw), min(h, y0 + mh)
                if sx1 > sx0 and sy1 > sy0:
                    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = bgra74[sy0:sy1, sx0:sx1]
                return out

        sct = _FrameMSS()
        status_farm = ex._probe_hover_status(rect, sct, 344.0, 54.0, kind=KIND_FARM)
        status_dart_ring = ex._probe_hover_status(rect, sct, 344.0, 54.0, kind=KIND_DART)
        self.assertEqual(status_farm, "legal", "KIND_FARM outer annulus must classify t0074 held Farm as 'legal'")
        self.assertEqual(status_dart_ring, "blocked", "Old inner r=[18..30] ring hits brown Farm crate as 'blocked'")


if __name__ == "__main__":
    unittest.main(verbosity=2)
