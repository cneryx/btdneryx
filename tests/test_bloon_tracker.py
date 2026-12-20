"""
CPU-only unit & real-video tests for `btdb_live.bloon_tracker.TemporalBloonTracker`.

Run with:
    .venv/Scripts/python.exe -m unittest tests/test_bloon_tracker.py -v
"""

from __future__ import annotations

import math
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from btdb_live.bloon_tracker import TemporalBloonTracker, load_bloon_physics
from btdb_live.config import BLOON_NAMES, BLOON_RBE, BUCKET_FEAT_DIM, CALIB_DIR, TRACK_BUCKETS, load_specs
from btdb_live.vision import DetectedBloon, OffsideVision


def _mk_det(
    specs,
    frac: float,
    kind: int,
    count: float = 1.0,
    camo: bool = False,
    regrow: bool = False,
    lane_idx: int = 0,
) -> DetectedBloon:
    x, y = specs.point_at_frac(frac)
    b = min(TRACK_BUCKETS - 1, max(0, int(frac * TRACK_BUCKETS)))
    return DetectedBloon(
        x=x,
        y=y,
        track_frac=frac,
        bucket=b,
        kind=kind,
        count_est=count,
        area=950.0 * count,
        camo=camo,
        regrow=regrow,
        lane_idx=lane_idx,
    )


class TestTemporalBloonTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = load_specs()
        self.physics = load_bloon_physics()
        self.L = self.specs.total_track_len

    def test_red_pink_overtaking_preserves_both_bloons(self) -> None:
        """
        Scenario: Opponent sends Red, then faster Pink right behind it.
        When Pink overtakes Red, single-frame CV collapses both into ONE Pink blob.
        The temporal tracker must keep BOTH alive through overlap and separate them after.
        """
        tr = TemporalBloonTracker(self.specs, physics=self.physics)
        v_red = self.physics.speed_px_s(0)    # 94.77 px/s
        v_pink = self.physics.speed_px_s(4)   # 331.7 px/s
        dt = 0.05

        d_red = 25.0
        d_pink = -100.0  # spawns later at t=0.40s
        pink_spawned = False

        overlap_frames_checked = 0
        for step in range(36):  # 1.8 seconds at 20 Hz
            t = step * dt
            d_red += v_red * dt
            if t >= 0.35:
                if not pink_spawned:
                    d_pink = 20.0
                    pink_spawned = True
                else:
                    d_pink += v_pink * dt

            dets = []
            if pink_spawned and abs(d_pink - d_red) < 24.0:
                # Single-frame CV sees ONLY one merged Pink blob!
                dets.append(_mk_det(self.specs, d_pink / self.L, kind=4, count=1.0))
                overlap_frames_checked += 1
            else:
                dets.append(_mk_det(self.specs, d_red / self.L, kind=0, count=1.0))
                if pink_spawned:
                    dets.append(_mk_det(self.specs, d_pink / self.L, kind=4, count=1.0))

            _hist, out = tr.update(dets, dt=dt, round_num=5)
            if pink_spawned and abs(d_pink - d_red) < 24.0:
                kinds = sorted(b.kind for b in out)
                self.assertEqual(kinds, [0, 4], f"Lost Red during Pink overtake at t={t:.2f}s: {kinds}")

        self.assertGreaterEqual(overlap_frames_checked, 2)
        # After separation, both Red and Pink should still be tracked cleanly
        final_kinds = sorted(b.kind for b in out)
        self.assertEqual(final_kinds, [0, 4])

    def test_tower_occlusion_bridges_blind_frames(self) -> None:
        """A Yellow bloon passing behind a tower exclusion zone stays present for 0.4s without flickering."""
        tr = TemporalBloonTracker(self.specs, physics=self.physics)
        v_yel = self.physics.speed_px_s(3)
        dt = 0.10

        # Enter near entrance (confirmed immediately)
        d = 40.0
        for _ in range(3):
            _hist, out = tr.update([_mk_det(self.specs, d / self.L, kind=3)], dt=dt, round_num=8)
            self.assertEqual(len(out), 1)
            d += v_yel * dt

        # Now place an exclusion circle right along the next 4 frames' path and drop raw detections
        occl_x, occl_y = self.specs.point_at_frac((d + v_yel * 0.15) / self.L)
        excl = [(occl_x, occl_y, 90.0)]
        for _ in range(4):  # 0.40s completely blind behind tower/Ace
            hist, out = tr.update([], dt=dt, round_num=8, exclude_towers_xyr=excl)
            self.assertEqual(len(out), 1, "Bloon dropped while occluded behind tower!")
            self.assertEqual(out[0].kind, 3)
            self.assertGreater(float(hist.sum()), 0.0)
            d += v_yel * dt

        # Re-emerge on the far side -> should re-associate seamlessly
        _hist, out = tr.update([_mk_det(self.specs, d / self.L, kind=3)], dt=dt, round_num=8, exclude_towers_xyr=excl)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].kind, 3)

    def test_midtrack_phantom_rejected_while_entrance_instant(self) -> None:
        """1-frame mid-track pop flash is rejected; entrance Lead rush is confirmed on frame 1."""
        tr = TemporalBloonTracker(self.specs, physics=self.physics)
        # Prime frame 0 empty so first_frame init is over
        tr.update([], dt=0.05, round_num=10)

        # Frame 1: 1-frame phantom mid-track at frac=0.55 -> MUST NOT appear in output
        hist, out = tr.update([_mk_det(self.specs, 0.55, kind=2)], dt=0.05, round_num=10)
        self.assertEqual(len(out), 0)
        self.assertEqual(float(hist.sum()), 0.0)

        # Frame 2: phantom gone -> still 0 tracks
        hist, out = tr.update([], dt=0.05, round_num=10)
        self.assertEqual(len(out), 0)

        # Frame 3: real Spaced Lead crosses entrance at frac=0.03 -> confirmed IMMEDIATELY (0-frame latency!)
        hist, out = tr.update([_mk_det(self.specs, 0.03, kind=7, camo=True)], dt=0.05, round_num=12)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].kind, 7)
        self.assertTrue(out[0].camo)
        # Verify exact histogram values in bucket 0
        self.assertAlmostEqual(float(hist[0]), math.log(BLOON_RBE[7] + 1.0) * 0.1, places=5)
        self.assertAlmostEqual(float(hist[1]), math.log(1.0 + 1.0) * 0.2, places=5)
        self.assertAlmostEqual(float(hist[2]), (7 + 1.0) / len(BLOON_NAMES), places=5)
        self.assertAlmostEqual(float(hist[3]), 1.0, places=5)

    def test_camo_regrow_persists_across_pop_down(self) -> None:
        """Camo Regrow Rainbow enters isolated, then pops to Zebra mid-track where CV misses camo/regrow."""
        tr = TemporalBloonTracker(self.specs, physics=self.physics)
        tr.update([], dt=0.05, round_num=13)

        # Enters at entrance with Camo + Regrow cleanly detected
        d = 50.0
        v_rbw = self.physics.speed_px_s(9)
        dt = 0.20
        _, out = tr.update([_mk_det(self.specs, d / self.L, kind=9, camo=True, regrow=True)], dt=dt, round_num=13)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].camo and out[0].regrow)

        # Advances and pops down to 2 Zebras; CV loses camo/regrow in the explosion
        d += v_rbw * dt
        hist, out = tr.update([_mk_det(self.specs, d / self.L, kind=8, count=2.0, camo=False, regrow=False)], dt=dt, round_num=13)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].kind, 8)
        self.assertTrue(out[0].camo, "Camo flag should persist onto popped child!")
        self.assertTrue(out[0].regrow, "Regrow flag should persist onto popped child!")
        b = out[0].bucket
        self.assertAlmostEqual(float(hist[b * BUCKET_FEAT_DIM + 3]), 1.0, places=5)
        self.assertAlmostEqual(float(hist[b * BUCKET_FEAT_DIM + 4]), 1.0, places=5)

    def test_known_outgoing_send_injection(self) -> None:
        """Opponent-side tracker spawns exact known send train when executor sends SpacedLeads."""
        tr = TemporalBloonTracker(self.specs, physics=self.physics, is_opponent=True)
        lead_spec = next(s for s in self.specs.sends if s.name == "SpacedLeads")
        tr.enqueue_known_send(lead_spec, delay_s=0.0)

        # Advance 0.10s -> first Lead spawned
        _, out1 = tr.update([], dt=0.10, round_num=10)
        self.assertEqual([b.kind for b in out1], [7])

        # Advance past spacing_s=1.05s (keeping first Lead matched visually so it doesn't time out)
        d0 = tr.tracks[0].dist_px
        v_lead = self.physics.speed_px_s(7)
        for _ in range(11):
            d0 += v_lead * 0.10
            _, out2 = tr.update([_mk_det(self.specs, d0 / self.L, kind=7)], dt=0.10, round_num=10)
        self.assertEqual(sorted(b.kind for b in out2), [7, 7])

    def test_dense_r13_pileup_never_undercounted(self) -> None:
        """If a chaotic R13 split suddenly spikes raw bucket count, tracker reconciles within 2 frames."""
        tr = TemporalBloonTracker(self.specs, physics=self.physics)
        tr.update([], dt=0.05, round_num=13)
        # Seed 1 Zebra in bucket 6
        f = 6.5 / TRACK_BUCKETS
        tr.update([_mk_det(self.specs, f, kind=8, count=1.0)], dt=0.20, round_num=13)
        tr.update([_mk_det(self.specs, f + 0.02, kind=8, count=1.0)], dt=0.20, round_num=13)
        # Raw visual count jumps to 10 Zebras in same bucket for 2 consecutive frames
        tr.update([_mk_det(self.specs, f + 0.04, kind=8, count=10.0)], dt=0.05, round_num=13)
        _, out = tr.update([_mk_det(self.specs, f + 0.05, kind=8, count=10.0)], dt=0.05, round_num=13)
        total_cnt = sum(b.count_est for b in out)
        self.assertGreaterEqual(total_cnt, 8.0)

    def test_real_offside_r1_video_cpu(self) -> None:
        """Replay recorded 60fps Offside Round 1 video on CPU and verify low latency + smooth tracking."""
        vid_path = CALIB_DIR / "offside_r1_60fps.mp4"
        if not vid_path.exists():
            self.skipTest(f"Missing sample video {vid_path}")

        cap = cv2.VideoCapture(str(vid_path))
        self.assertTrue(cap.isOpened())
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        stride = max(1, int(round(fps / 20.0)))  # 20 Hz sub-step cadence
        dt = stride / fps

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # Calibrate clean pitch background from frame 0 (pregame) and replay the active bloon segment
        ok0, frame0 = cap.read()
        self.assertTrue(ok0 and frame0 is not None)
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.calibrate_background(vision.warp_pitch(frame0, right_side=False))
        tr = TemporalBloonTracker(self.specs, physics=self.physics)

        raw_counts = []
        trk_counts = []
        raw_drops = 0
        trk_drops = 0
        t0 = time.perf_counter()
        n_frames = 0
        # Start near t=8.5s (right as R1 Reds enter) with a single seek, then read sequentially
        frame_idx = min(max(1, int(round(fps * 8.5))), max(1, total_frames - stride * 80))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        vis_trk_ms_total = 0.0
        while n_frames < 120 and frame_idx < total_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_step0 = time.perf_counter()
            pitch = vision.warp_pitch(frame, right_side=False)
            _rh, raw_b = vision.extract_bloons(pitch, right_side=False, round_num=1, round_elapsed_s=float(n_frames) * dt + 3.0)
            _th, trk_b = tr.update(raw_b, dt=dt, round_num=1)
            vis_trk_ms_total += (time.perf_counter() - t_step0) * 1000.0

            rc = sum(b.count_est for b in raw_b)
            tc = sum(b.count_est for b in trk_b)
            if raw_counts and raw_counts[-1] >= 1.0 and rc == 0.0:
                raw_drops += 1
            if trk_counts and trk_counts[-1] >= 1.0 and tc == 0.0:
                trk_drops += 1
            raw_counts.append(rc)
            trk_counts.append(tc)

            n_frames += 1
            frame_idx += stride
            for _ in range(stride - 1):
                if not cap.grab():
                    break
        cap.release()
        ms_per_frame = vis_trk_ms_total / max(1, n_frames)

        # Ensure we processed real frames quickly on CPU and actually saw real bloons
        self.assertGreater(n_frames, 20)
        self.assertGreater(max(trk_counts), 0.0, "Expected real R1 bloons in offside_r1_60fps.mp4")
        self.assertLess(ms_per_frame, 20.0)
        self.assertLessEqual(trk_drops, raw_drops)
        print(
            f"\n[real video 20Hz] frames={n_frames} (total={total_frames}) | {ms_per_frame:.2f} ms/frame (warp+CV+tracker) | "
            f"max_raw={max(raw_counts):.1f} max_trk={max(trk_counts):.1f} | "
            f"zero_drops raw={raw_drops} -> trk={trk_drops}"
        )


if __name__ == "__main__":
    unittest.main()
