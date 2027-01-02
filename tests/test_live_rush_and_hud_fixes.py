"""
CPU-Only Unit Tests for Live Match Rush-Blindness & HUD OCR Crop Tightening Fixes:
  1. Continuous / curved multi-bloon snake contour splitting in `OffsideVision.extract_bloons`
     so dense rushes & C-/O-shaped loops whose global centroid falls > 26px off-track never
     get dropped (while keeping single compact R18+ MOAB/BFB/ZOMG classification intact).
  2. Tightened HUD OCR crop UVs in `btdb_live/config.py`:
       - `HUD_UV["round"]` (`v1 = 0.072`) avoids clipping the `x3` Bloon Boost badge below.
       - `HUD_UV_RIGHT_LIVES["lives_p1"]` (`u1 = 0.822`) avoids clipping the green Wi-Fi icon.
  3. Real-frame regression checks on `logs/live_matches/match_20270102T051753Z_offside_left_frames/`
     (skipped cleanly when the local capture directory is absent).

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_live_rush_and_hud_fixes.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.config import (
    HUD_UV,
    HUD_UV_RIGHT_LIVES,
    MAP_HEIGHT,
    MAP_WIDTH,
    load_specs,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.vision import OffsideVision


LIVE_FRAMES_DIR = ROOT / "logs" / "live_matches" / "match_20270102T051753Z_offside_left_frames"


class TestLiveRushAndHudFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.industrial = load_map_profile("industrial_zone", legacy_offside=False)
        cls.offside = load_map_profile("offside", legacy_offside=False)

    def test_1_hud_uv_bounds_tightened(self) -> None:
        self.assertAlmostEqual(HUD_UV["round"][3], 0.072, places=6)
        self.assertAlmostEqual(HUD_UV_RIGHT_LIVES["lives_p1"][2], 0.822, places=6)

    def test_2_synthetic_c_shaped_red_snake_off_track_centroid(self) -> None:
        """
        Draw a continuous C-shaped Red bloon snake along the `industrial_zone` central loop
        whose single merged contour centroid sits > 40px off the track polyline.
        `extract_bloons` MUST split the contour, preserve Red classification, span multiple
        buckets, and report total `count_est >= 8` (never 0!).
        """
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.industrial, player_side="right")

        # Use a clean neutral grey background so pure Red (BGR=(20, 20, 235)) has high diff everywhere
        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), 120, dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        # Sample dense consecutive points around the central C-loop of industrial_zone
        ai_path = np.asarray(self.industrial.ai_paths[0], dtype=np.float32)
        seg_vecs = ai_path[1:] - ai_path[:-1]
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum[-1])

        def _pt_at(frac: float) -> tuple[int, int]:
            target = float(np.clip(frac, 0.0, 1.0)) * total_len
            for i in range(len(seg_lens)):
                if target <= cum[i + 1] or i == len(seg_lens) - 1:
                    u = (target - cum[i]) / max(float(seg_lens[i]), 1e-6)
                    p = ai_path[i] + np.clip(u, 0.0, 1.0) * seg_vecs[i]
                    return int(round(float(p[0]))), int(round(float(p[1])))
            return int(round(float(ai_path[-1, 0]))), int(round(float(ai_path[-1, 1])))

        # Find a continuous arc along the path whose merged contour has global centroid > 40px off-track
        img = bg.copy()
        snake_pts = [_pt_at(f) for f in np.linspace(0.30, 0.84, 160)]
        for i in range(len(snake_pts) - 1):
            cv2.line(img, snake_pts[i], snake_pts[i + 1], (20, 20, 235), thickness=28)

        # Verify our synthetic fixture genuinely reproduces the >40px off-track global centroid failure mode
        diff = np.abs(img.astype(np.int16) - vision.ref_f32).sum(axis=2)
        fg = cv2.bitwise_and((diff > 95).astype(np.uint8) * 255, vision.track_mask)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.assertEqual(len(cnts), 1, "Synthetic C-snake must merge into a single contour")
        m = cv2.moments(cnts[0])
        gcx, gcy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        _, gdists = vision._project_points(np.array([[gcx, gcy]], dtype=np.float32))
        self.assertGreater(
            float(gdists[0]),
            40.0,
            f"Fixture precondition failed: expected global centroid > 40px off-track, got {gdists[0]:.1f}px",
        )

        # Now verify extract_bloons recovers the entire rush across multiple buckets
        hist, det = vision.extract_bloons(img, round_num=3)
        total_cnt = sum(b.count_est for b in det)
        unique_buckets = {b.bucket for b in det}
        self.assertGreaterEqual(len(unique_buckets), 5, f"Expected >=5 buckets, got {unique_buckets}")
        self.assertGreaterEqual(total_cnt, 8.0, f"Expected count_est >= 8, got {total_cnt}")
        self.assertTrue(all(b.kind == 0 for b in det), f"Expected Red bloons (kind=0), got {[b.kind for b in det]}")
        self.assertGreater(float(hist.sum()), 0.0)

    def test_3_mixed_red_and_blue_snake_classifies_locally(self) -> None:
        """A merged Red+Blue rush classifies both Red (0) and Blue (1) locally per spatial tile."""
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside, player_side="left")
        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), 120, dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        img = bg.copy()
        # First half Red, second half Blue, touching continuously along Offside track
        red_pts = [tuple(int(round(v)) for v in self.specs.point_at_frac(f)) for f in np.linspace(0.15, 0.42, 60)]
        blue_pts = [tuple(int(round(v)) for v in self.specs.point_at_frac(f)) for f in np.linspace(0.42, 0.70, 60)]
        for i in range(len(red_pts) - 1):
            cv2.line(img, red_pts[i], red_pts[i + 1], (20, 20, 235), thickness=26)
        for i in range(len(blue_pts) - 1):
            cv2.line(img, blue_pts[i], blue_pts[i + 1], (235, 90, 20), thickness=26)

        _, det = vision.extract_bloons(img, round_num=3)
        kinds_seen = {b.kind for b in det}
        self.assertIn(0, kinds_seen, f"Expected Red bloons in mixed snake, got kinds={kinds_seen}")
        self.assertIn(1, kinds_seen, f"Expected Blue bloons in mixed snake, got kinds={kinds_seen}")
        self.assertGreaterEqual(len({b.bucket for b in det}), 5)

    def test_4_single_compact_r18_moab_stays_unsplit_and_classifies_moab(self) -> None:
        """
        A single compact MOAB on R18 (area ~ 4000, bw=bh=70, centroid on track) MUST stay
        unsplit and classify as MOAB (`kind=11`) with non-zero MOAB HP in the histogram.
        """
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside, player_side="left")
        bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), 120, dtype=np.uint8)
        vision.calibrate_background(bg, mask_track=False)

        # Pick a clean on-track point where track_mask is wide enough (or open corridor) for a ~70x70 MOAB
        # Note: track_mask has thickness=44 along a straight segment, or wider around a bend/U-turn.
        # Ensure we place the MOAB on a track bend / widen local track_mask slightly if needed so
        # the foreground contour inside track_mask genuinely has area ~ 4000 and bw=bh=70.
        tx, ty = self.specs.point_at_frac(0.30)
        cx, cy = int(round(tx)), int(round(ty))
        # Widen track_mask locally at the test bend to allow a 70x70 MOAB footprint (as occurs on real maps at turns/intersections)
        cv2.circle(vision.track_mask, (cx, cy), 45, 255, thickness=-1)

        img = bg.copy()
        # Blue MOAB body: circle of radius 35 -> bw=bh=70, area ~ pi * 35^2 = 3848 px^2 (within 3400..9000)
        cv2.circle(img, (cx, cy), 35, (235, 110, 20), thickness=-1)

        hist, det = vision.extract_bloons(img, round_num=18)
        self.assertEqual(len(det), 1, f"Single compact MOAB on R18 must NOT be split; got {det}")
        moab = det[0]
        self.assertEqual(moab.kind, 11, f"Expected MOAB (kind=11), got kind={moab.kind}, area={moab.area}")
        self.assertGreaterEqual(moab.area, 3400.0)
        self.assertLessEqual(moab.area, 9000.0)
        self.assertGreater(float(hist[moab.bucket * 6 + 5]), 0.0, "MOAB HP histogram channel must be > 0")

    @unittest.skipUnless(LIVE_FRAMES_DIR.exists(), "Real live match frames directory not present")
    def test_5_real_industrial_zone_frames_rush_and_hud_ocr(self) -> None:
        """
        Verify both fixes on real 2498x1405 `industrial_zone` right-side live match frames:
          - `t0005` (empty track): 0 bloons, round == 1, lives_p0 == 150
          - `t0044`, `t0045`: round == 2
          - `t0059`: lives_p0 == 130 (no Wi-Fi icon '1300' corruption) and bln > 0
          - `t0079`, `t0083`: bln > 0 and total `count_est >= 20` across multiple buckets
        """
        p_t0005 = LIVE_FRAMES_DIR / "t0005_r01_0006s_first.jpg"
        p_t0044 = LIVE_FRAMES_DIR / "t0044_r01_0027s_periodic.jpg"
        p_t0045 = LIVE_FRAMES_DIR / "t0045_r03_0027s_round.jpg"
        p_t0059 = LIVE_FRAMES_DIR / "t0059_r03_0033s_periodic.jpg"
        p_t0079 = LIVE_FRAMES_DIR / "t0079_r03_0041s_lives_drop.jpg"
        p_t0083 = LIVE_FRAMES_DIR / "t0083_r03_0042s_lives_drop.jpg"

        for p in (p_t0005, p_t0044, p_t0045, p_t0059, p_t0079, p_t0083):
            if not p.exists():
                self.skipTest(f"Missing expected frame: {p.name}")

        vision = OffsideVision(self.specs, enable_ocr=True)
        vision.set_map_profile(self.industrial, player_side="right")

        f0 = cv2.imread(str(p_t0005))
        self.assertIsNotNone(f0)
        vision.calibrate_background(frame_bgr=f0, mask_track=True)

        # t0005: empty track -> 0 bloons, clean round=1, lives_p0=150
        hud_05 = vision.read_hud(f0, check_practice=False)
        self.assertEqual(hud_05.round_num, 1)
        self.assertEqual(hud_05.lives_p0, 150)
        _, det_05 = vision.extract_bloons(vision.warp_pitch(f0, right_side=True), right_side=False, round_num=1)
        self.assertEqual(len(det_05), 0, f"Empty track t0005 must detect 0 bloons, got {det_05}")

        # t0044 & t0045: round == 2 (no '1.' -> R3 corruption)
        for p_r2 in (p_t0044, p_t0045):
            img_r2 = cv2.imread(str(p_r2))
            hud_r2 = vision.read_hud(img_r2, check_practice=False)
            self.assertEqual(hud_r2.round_num, 2, f"Expected round==2 on {p_r2.name}, raw={hud_r2.raw_texts}")

        # t0059: lives_p0 == 130 (no Wi-Fi icon '1300' -> None) and non-zero rush detection
        img_59 = cv2.imread(str(p_t0059))
        hud_59 = vision.read_hud(img_59, check_practice=False)
        self.assertEqual(hud_59.lives_p0, 130, f"Expected lives_p0==130 on t0059, raw={hud_59.raw_texts}")
        _, det_59 = vision.extract_bloons(vision.warp_pitch(img_59, right_side=True), right_side=False, round_num=2)
        self.assertGreater(len(det_59), 0, "Expected non-zero bloon detections on t0059")

        # t0079 & t0083: massive continuous snake rush -> bln > 0, count_est >= 20, multiple track buckets
        for p_rush in (p_t0079, p_t0083):
            img_rush = cv2.imread(str(p_rush))
            hud_rush = vision.read_hud(img_rush, check_practice=False)
            _, det_rush = vision.extract_bloons(
                vision.warp_pitch(img_rush, right_side=True),
                right_side=False,
                round_num=hud_rush.round_num or 3,
            )
            tot_cnt = sum(b.count_est for b in det_rush)
            bkts = {b.bucket for b in det_rush}
            self.assertGreater(len(det_rush), 0, f"Expected bln > 0 on {p_rush.name}")
            self.assertGreaterEqual(tot_cnt, 20.0, f"Expected count_est >= 20 on {p_rush.name}, got {tot_cnt}")
            self.assertGreaterEqual(len(bkts), 6, f"Expected >= 6 track buckets on {p_rush.name}, got {bkts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
