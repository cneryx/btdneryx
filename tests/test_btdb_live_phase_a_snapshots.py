"""
CPU-Only Unit & Integration Test Suite for Phase-A Track A1:
  - `btdb_live/frame_snapshotter.py` (`AsyncFrameSnapshotter`, periodic + 5 event triggers,
    bounded drop-if-full non-blocking queue, JPEG quality=90, final-2 exit flush, exception safety)
  - `btdb_live/match_logger.py` (`frames_dir` header + `snapshots_saved`/`snapshots_dropped` footer)
  - `btdb_live/run_live.py` (`--snapshot-every-s`, `--offline` auto-disable, and Track A2/A3 hooks:
    R1+ `set_map_context`, first-clean-frame live BG calibration with `mask_track`, and
    signature-safe `confirm_pending_placement_visual` forwarding)

Run strictly on CPU:
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_phase_a_snapshots.py tests/test_btdb_live_match_logger.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, load_specs
from btdb_live.executor import LiveExecutor
from btdb_live.frame_snapshotter import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_SNAPSHOT_EVERY_S,
    AsyncFrameSnapshotter,
    format_snapshot_filename,
    resolve_snapshot_every_s,
    sanitize_reason,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.match_logger import MatchTelemetryLogger
from btdb_live.run_live import (
    call_confirm_pending_placement_visual,
    maybe_calibrate_live_background,
    sync_executor_map_context,
)
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.vision import OffsideVision


def _make_bgr_frame(seed: int = 0, h: int = 180, w: int = 320) -> np.ndarray:
    """Create a deterministic, textured raw BGR frame identifiable by its top-left color block."""
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    # Stamp solid marker patch in top-left so JPEG round-trip identity is easy to verify
    b = int((seed * 53 + 20) % 240)
    g = int((seed * 97 + 40) % 240)
    r = int((seed * 131 + 60) % 240)
    img[:32, :32] = (b, g, r)
    return img


class TestAsyncFrameSnapshotter(unittest.TestCase):
    """Unit tests for `btdb_live/frame_snapshotter.py`."""

    def test_1_filename_convention_and_reason_sanitization(self) -> None:
        self.assertEqual(
            format_snapshot_filename(123, 12, 210.0, "round"),
            "t0123_r12_0210s_round.jpg",
        )
        self.assertEqual(
            format_snapshot_filename(0, 1, 0.4, "first"),
            "t0000_r01_0000s_first.jpg",
        )
        self.assertEqual(
            format_snapshot_filename(42, 8, 95.6, "Lives Drop!! / P0"),
            "t0042_r08_0096s_lives_drop_p0.jpg",
        )
        self.assertEqual(sanitize_reason("   "), "snap")
        self.assertEqual(format_snapshot_filename(-5, -1, float("nan"), ""), "t0000_r00_0000s_snap.jpg")

    def test_2_resolve_snapshot_every_s_defaults_and_disable(self) -> None:
        self.assertEqual(resolve_snapshot_every_s(None, offline=False), DEFAULT_SNAPSHOT_EVERY_S)
        self.assertEqual(resolve_snapshot_every_s(None, offline=True), 0.0)
        self.assertEqual(resolve_snapshot_every_s(0.0, offline=False), 0.0)
        self.assertEqual(resolve_snapshot_every_s(-2.5, offline=False), 0.0)
        self.assertEqual(resolve_snapshot_every_s(float("nan"), offline=False), 0.0)
        self.assertEqual(resolve_snapshot_every_s(5.0, offline=True), 5.0)
        self.assertEqual(resolve_snapshot_every_s(2.5, offline=False), 2.5)

    def test_3_periodic_5s_capture_and_valid_raw_jpeg_quality_90(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "match_test_frames"
            snap = AsyncFrameSnapshotter(fdir, every_s=5.0, jpeg_quality=DEFAULT_JPEG_QUALITY)
            self.assertTrue(snap.enabled)

            # Simulate 12.0s at 0.5s ticks with constant round/lives -> first (0s), periodic (5s, 10s)
            reasons = []
            for i in range(25):
                el_s = i * 0.5
                frame = _make_bgr_frame(seed=i, h=240, w=426)
                r = snap.maybe_capture(
                    frame,
                    tick_idx=i,
                    elapsed_s=el_s,
                    round_num=1,
                    lives_p0=150,
                    rolled_back=False,
                )
                if r is not None:
                    reasons.append((i, el_s, r))
                # Mutate caller's buffer right after capture to prove snapshotter copied cleanly!
                frame[:] = 0

            stats = snap.close(timeout=2.0)
            self.assertEqual(reasons, [(0, 0.0, "first"), (10, 5.0, "periodic"), (20, 10.0, "periodic")])
            # 3 async frames (first + 2 periodic) + 2 synchronous exit frames (ticks 23 & 24)
            self.assertEqual(stats["saved_count"], 5)
            self.assertEqual(stats["dropped_count"], 0)
            self.assertEqual(stats["frames_dir"], str(fdir))

            files = sorted(p.name for p in fdir.glob("*.jpg"))
            self.assertEqual(
                files,
                [
                    "t0000_r01_0000s_first.jpg",
                    "t0010_r01_0005s_periodic.jpg",
                    "t0020_r01_0010s_periodic.jpg",
                    "t0023_r01_0012s_exit.jpg",
                    "t0024_r01_0012s_exit.jpg",
                ],
            )
            # Verify every saved JPEG is valid, readable, exact raw dimensions, and uncorrupted by post-capture zeroing
            for fname in files:
                img = cv2.imread(str(fdir / fname), cv2.IMREAD_COLOR)
                self.assertIsNotNone(img, f"Failed to decode JPEG {fname}")
                self.assertEqual(img.shape, (240, 426, 3))
                self.assertGreater(float(np.mean(img[:32, :32])), 5.0, f"Buffer mutation leaked into {fname}")

    def test_4_all_five_event_triggers_and_rate_limiting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "events_frames"
            snap = AsyncFrameSnapshotter(fdir, every_s=50.0, min_event_gap_s=0.6)

            # Tick 0: first
            self.assertEqual(
                snap.maybe_capture(_make_bgr_frame(0), tick_idx=0, elapsed_s=0.0, round_num=1, lives_p0=150),
                "first",
            )
            # Tick 1 (0.3s): round 1 -> 2 (NO rate limit on round)
            self.assertEqual(
                snap.maybe_capture(_make_bgr_frame(1), tick_idx=1, elapsed_s=0.3, round_num=2, lives_p0=150),
                "round",
            )
            # Tick 2 (0.4s): round 2 -> 3 immediately 0.1s later (still NO rate limit on round!)
            self.assertEqual(
                snap.maybe_capture(_make_bgr_frame(2), tick_idx=2, elapsed_s=0.4, round_num=3, lives_p0=150),
                "round",
            )
            # Tick 3 (1.0s): rollback via rolled_back=True
            self.assertEqual(
                snap.maybe_capture(
                    _make_bgr_frame(3), tick_idx=3, elapsed_s=1.0, round_num=3, lives_p0=150, rolled_back=True
                ),
                "rollback",
            )
            # Tick 4 (1.3s): rollback rate-limited (< 0.6s since 1.0s)
            self.assertIsNone(
                snap.maybe_capture(
                    _make_bgr_frame(4), tick_idx=4, elapsed_s=1.3, round_num=3, lives_p0=150, rolled_back=True
                )
            )
            # Tick 5 (1.6s): rollback via exec_ok=False on active action (gap == 0.6s -> allowed!)
            self.assertEqual(
                snap.maybe_capture(
                    _make_bgr_frame(5),
                    tick_idx=5,
                    elapsed_s=1.6,
                    round_num=3,
                    lives_p0=150,
                    exec_ok=False,
                    is_active_action=True,
                ),
                "rollback",
            )
            # Tick 6 (2.0s): lives_drop 150 -> 142
            self.assertEqual(
                snap.maybe_capture(_make_bgr_frame(6), tick_idx=6, elapsed_s=2.0, round_num=3, lives_p0=142),
                "lives_drop",
            )
            # Tick 7 (2.3s): lives_drop 142 -> 130 rate-limited (< 0.6s since 2.0s)
            self.assertIsNone(
                snap.maybe_capture(_make_bgr_frame(7), tick_idx=7, elapsed_s=2.3, round_num=3, lives_p0=130)
            )
            # Tick 8 (2.6s): lives_drop 130 -> 115 (gap == 0.6s -> allowed!)
            self.assertEqual(
                snap.maybe_capture(_make_bgr_frame(8), tick_idx=8, elapsed_s=2.6, round_num=3, lives_p0=115),
                "lives_drop",
            )
            # Tick 9 (2.9s): quiet penultimate frame (enters exit ring)
            self.assertIsNone(
                snap.maybe_capture(_make_bgr_frame(9), tick_idx=9, elapsed_s=2.9, round_num=3, lives_p0=115)
            )
            # Tick 10 (3.2s): quiet final frame (enters exit ring)
            self.assertIsNone(
                snap.maybe_capture(_make_bgr_frame(10), tick_idx=10, elapsed_s=3.2, round_num=3, lives_p0=115)
            )

            stats = snap.close(timeout=2.0)
            # Idempotent second close
            stats2 = snap.close(timeout=2.0)
            self.assertEqual(stats, stats2)

            files = sorted(p.name for p in fdir.glob("*.jpg"))
            self.assertEqual(
                files,
                [
                    "t0000_r01_0000s_first.jpg",
                    "t0001_r02_0000s_round.jpg",
                    "t0002_r03_0000s_round.jpg",
                    "t0003_r03_0001s_rollback.jpg",
                    "t0005_r03_0002s_rollback.jpg",
                    "t0006_r03_0002s_lives_drop.jpg",
                    "t0008_r03_0003s_lives_drop.jpg",
                    "t0009_r03_0003s_exit.jpg",
                    "t0010_r03_0003s_exit.jpg",
                ],
            )
            self.assertEqual(stats["saved_count"], 9)
            self.assertEqual(stats["dropped_count"], 0)

    def test_5_bounded_queue_drop_if_full_non_blocking_under_slow_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "slow_frames"
            written_paths = []

            def _slow_writer(path: Path, _frame: np.ndarray, _quality: int) -> bool:
                time.sleep(0.08)
                written_paths.append(path.name)
                return True

            snap = AsyncFrameSnapshotter(
                fdir,
                every_s=5.0,
                max_queue=4,
                writer_fn=_slow_writer,
            )

            frame = _make_bgr_frame(seed=7, h=180, w=320)
            enqueue_times_ms = []
            # Trigger 24 consecutive round changes rapidly while writer sleeps 80ms per frame
            for i in range(24):
                t0 = time.perf_counter()
                snap.maybe_capture(
                    frame,
                    tick_idx=i,
                    elapsed_s=i * 0.3,
                    round_num=i + 1,
                    lives_p0=150,
                )
                enqueue_times_ms.append((time.perf_counter() - t0) * 1000.0)

            mean_ms = float(np.mean(enqueue_times_ms))
            p95_ms = float(np.percentile(enqueue_times_ms, 95))
            self.assertLess(mean_ms, 2.0, f"Mean enqueue {mean_ms:.3f}ms >= 2.0ms under slow writer")
            self.assertLess(p95_ms, 2.0, f"p95 enqueue {p95_ms:.3f}ms >= 2.0ms under slow writer")
            self.assertGreater(snap.dropped_count, 0, "Expected drops when bounded queue (maxsize=4) fills")

            stats = snap.close(timeout=0.25)
            self.assertGreater(stats["dropped_count"], 0)
            self.assertGreaterEqual(stats["saved_count"], 2)  # At least the 2 synchronous exit frames

    def test_6_disabled_mode_and_exception_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 6a. Disabled snapshotter (every_s=0) creates zero files or directories
            fdir_off = Path(tmp) / "should_not_exist"
            snap_off = AsyncFrameSnapshotter(fdir_off, every_s=0.0)
            self.assertFalse(snap_off.enabled)
            self.assertIsNone(
                snap_off.maybe_capture(_make_bgr_frame(0), tick_idx=0, elapsed_s=0.0, round_num=1, lives_p0=150)
            )
            stats_off = snap_off.close(timeout=1.0)
            self.assertEqual(stats_off["saved_count"], 0)
            self.assertEqual(stats_off["dropped_count"], 0)
            self.assertFalse(fdir_off.exists())

            # 6b. Unwritable path & raising writer_fn never crash live play
            blocker = Path(tmp) / "regular_file"
            blocker.write_text("occupied", encoding="utf-8")
            snap_bad = AsyncFrameSnapshotter(blocker / "nested_frames", every_s=5.0)
            snap_bad.maybe_capture(_make_bgr_frame(1), tick_idx=0, elapsed_s=0.0, round_num=1, lives_p0=150)
            stats_bad = snap_bad.close(timeout=1.0)
            self.assertEqual(stats_bad["saved_count"], 0)
            self.assertGreaterEqual(stats_bad["error_count"], 1)

            def _exploding_writer(_p: Path, _f: np.ndarray, _q: int) -> bool:
                raise OSError("simulated disk full")

            snap_err = AsyncFrameSnapshotter(Path(tmp) / "err_frames", every_s=5.0, writer_fn=_exploding_writer)
            snap_err.maybe_capture(_make_bgr_frame(2), tick_idx=0, elapsed_s=0.0, round_num=1, lives_p0=150)
            stats_err = snap_err.close(timeout=1.0)
            self.assertEqual(stats_err["saved_count"], 0)
            self.assertGreaterEqual(stats_err["error_count"], 1)


class TestMatchLoggerSnapshotIntegration(unittest.TestCase):
    """Verify `MatchTelemetryLogger` + `AsyncFrameSnapshotter` linkage & backward compatibility."""

    def test_1_match_logger_header_frames_dir_and_summary_counts(self) -> None:
        fixed_utc = datetime(2026, 4, 18, 10, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            # Lazy frames_dir bound automatically by MatchTelemetryLogger to <match_stem>_frames
            snap = AsyncFrameSnapshotter(frames_dir=None, every_s=5.0)
            logger = MatchTelemetryLogger(Path(tmp), utc_now=fixed_utc, snapshotter=snap)
            jsonl_path = logger.write_header(
                router_path="logs/portfolio_v1/deploy_router_portfolio_v1.json",
                map_slug="offside",
                map_confidence=0.99,
                player_side="left",
                deterministic=False,
                active_member="s19",
                active_route="offside",
                mode="private",
                control="live",
                arch="v5",
            )
            self.assertIsNotNone(jsonl_path)
            expected_frames_dir = jsonl_path.parent / f"{jsonl_path.stem}_frames"
            self.assertEqual(snap.frames_dir, expected_frames_dir)

            snap.maybe_capture(_make_bgr_frame(0), tick_idx=0, elapsed_s=0.0, round_num=1, lives_p0=150)
            snap.maybe_capture(_make_bgr_frame(1), tick_idx=1, elapsed_s=0.3, round_num=2, lives_p0=150)
            logger.log_tick(
                tick_idx=0, elapsed_s=0.0, round_num=1, cash=650.0, lives_p0=150, lives_p1=150,
                eco=250.0, n_own_towers=0, n_opp_towers=0, n_self_ai_bloons=0, n_self_sent_bloons=0,
                action_str="Wait1", act_type=0, value_est=0.5, nn_ms=4.0, exec_ms=0.0,
                exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s19",
            )
            snap_stats = snap.close(timeout=2.0)
            summary = logger.close(exit_reason="match_ended")
            self.assertIsNotNone(summary)

            recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(recs[0]["frames_dir"], str(expected_frames_dir))
            self.assertEqual(recs[-1]["snapshots_saved"], snap_stats["saved_count"])
            self.assertEqual(recs[-1]["snapshots_dropped"], snap_stats["dropped_count"])
            self.assertEqual(recs[-1]["snapshots_saved"], 4)  # first + round + 2 exit frames

    def test_2_match_logger_backward_compatible_without_snapshotter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = MatchTelemetryLogger(Path(tmp))
            jsonl_path = logger.write_header(
                router_path="r.json",
                map_slug="offside",
                map_confidence=0.95,
                player_side="left",
                deterministic=True,
                active_member="s16",
            )
            logger.close(exit_reason="normal")
            recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertNotIn("frames_dir", recs[0])
            self.assertNotIn("snapshots_saved", recs[-1])
            self.assertNotIn("snapshots_dropped", recs[-1])


class TestRunLivePhaseAHooksAndCLI(unittest.TestCase):
    """Verify Track A2/A3 hooks in `run_live.py` and `--snapshot-every-s` CLI behavior."""

    def test_1_r1_plus_set_map_context_and_live_bg_calibration_hooks(self) -> None:
        specs = load_specs()
        map_profile = load_map_profile("offside")
        vision = OffsideVision(specs, enable_ocr=False)
        vision.set_map_profile(map_profile, player_side="left")

        # 1a. Immediate map confirmation populates executor._bg_pad even before any calibration (R1+ start!)
        executor = LiveExecutor(dry_run=True, player_side="left", hover_verify=True)
        self.assertIsNone(executor._bg_pad)
        sync_executor_map_context(executor, map_profile, clean_bg_bgr=vision.ref_bgr, player_side="left")
        self.assertIsNotNone(executor._bg_pad)

        # 1b. Also verify signature-safe dispatch to a Track-A2-style set_map_context(map_profile, ...)
        seen_calls = []

        class _TrackA2Executor:
            def set_map_context(self, map_profile, clean_bg_bgr=None, player_side=None):
                seen_calls.append((map_profile, clean_bg_bgr is not None, player_side))

        a2_exec = _TrackA2Executor()
        sync_executor_map_context(a2_exec, map_profile, clean_bg_bgr=vision.ref_bgr, player_side="right")
        self.assertEqual(len(seen_calls), 1)
        self.assertIs(seen_calls[0][0], map_profile)
        self.assertTrue(seen_calls[0][1])
        self.assertEqual(seen_calls[0][2], "right")

        # 1c. Live BG calibration runs on first clean foreground R1+ frame (in_pregame=False, towers=0)
        #     and refreshes executor._bg_pad!
        fake_pitch = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (40, 145, 70), dtype=np.uint8)
        self.assertFalse(vision._bg_calibrated_live)
        # Backgrounded frame must NOT calibrate
        self.assertFalse(
            maybe_calibrate_live_background(
                vision,
                executor,
                map_profile,
                left_pitch=fake_pitch,
                right_pitch=None,
                in_pregame=False,
                n_own_towers=0,
                is_foreground_or_offline=False,
                player_side="left",
            )
        )
        self.assertFalse(vision._bg_calibrated_live)

        # Foreground frame with towers > 0 must NOT calibrate
        self.assertFalse(
            maybe_calibrate_live_background(
                vision,
                executor,
                map_profile,
                left_pitch=fake_pitch,
                right_pitch=None,
                in_pregame=False,
                n_own_towers=1,
                is_foreground_or_offline=True,
                player_side="left",
            )
        )
        self.assertFalse(vision._bg_calibrated_live)

        # First clean foreground R1+ frame (in_pregame=False, towers=0) DOES calibrate & refresh executor!
        did_cal = maybe_calibrate_live_background(
            vision,
            executor,
            map_profile,
            left_pitch=fake_pitch,
            right_pitch=None,
            in_pregame=False,
            n_own_towers=0,
            is_foreground_or_offline=True,
            player_side="left",
        )
        self.assertTrue(did_cal)
        self.assertTrue(vision._bg_calibrated_live)
        self.assertIsNotNone(executor._bg_pad)
        # Second call is a no-op because _bg_calibrated_live is already True
        self.assertFalse(
            maybe_calibrate_live_background(
                vision,
                executor,
                map_profile,
                left_pitch=fake_pitch,
                right_pitch=None,
                in_pregame=False,
                n_own_towers=0,
                is_foreground_or_offline=True,
                player_side="left",
            )
        )

        # 1d. Verify mask_track=(not in_pregame) forwarding to Track-A2 vision.calibrate_background
        cal_kwargs = []

        class _TrackA2Vision:
            def __init__(self):
                self._bg_calibrated_live = False
                self.ref_bgr = fake_pitch.copy()

            def calibrate_background(self, pitch_bgr, right_pitch_mirrored_bgr=None, mask_track=False):
                cal_kwargs.append(mask_track)
                self._bg_calibrated_live = True

        a2_vis_r1 = _TrackA2Vision()
        self.assertTrue(
            maybe_calibrate_live_background(
                a2_vis_r1,
                a2_exec,
                map_profile,
                left_pitch=fake_pitch,
                right_pitch=None,
                in_pregame=False,
                n_own_towers=0,
                is_foreground_or_offline=True,
                player_side="left",
            )
        )
        a2_vis_pre = _TrackA2Vision()
        self.assertTrue(
            maybe_calibrate_live_background(
                a2_vis_pre,
                a2_exec,
                map_profile,
                left_pitch=fake_pitch,
                right_pitch=None,
                in_pregame=True,
                n_own_towers=0,
                is_foreground_or_offline=True,
                player_side="left",
            )
        )
        self.assertEqual(cal_kwargs, [True, False])  # R1+ -> mask_track=True; pregame -> mask_track=False

    def test_2_track_a3_confirm_pending_placement_visual_hook(self) -> None:
        specs = load_specs()
        map_profile = load_map_profile("offside")
        vision = OffsideVision(specs, enable_ocr=False)
        vision.set_map_profile(map_profile, player_side="left")
        tracker = LiveStateTracker(specs, practice_mode=True, map_profile=map_profile)
        pitch = vision.ref_bgr.copy()

        # Works cleanly against current tracker signature
        res = call_confirm_pending_placement_visual(tracker, pitch, vision, current_cash=650.0)
        self.assertIsNone(res)

        # Forwards bg_calibrated_live & current_cash cleanly to Track-A3 signature
        captured = []

        class _TrackA3Tracker:
            def confirm_pending_placement_visual(
                self,
                pitch_bgr,
                ref_f32,
                track_mask=None,
                bg_calibrated_live=True,
                current_cash=None,
            ):
                captured.append((track_mask is not None, bg_calibrated_live, current_cash))
                return "ok"

        vision._bg_calibrated_live = True
        out = call_confirm_pending_placement_visual(_TrackA3Tracker(), pitch, vision, current_cash=425.0)
        self.assertEqual(out, "ok")
        self.assertEqual(captured, [(True, True, 425.0)])

    def test_3_offline_cli_snapshot_auto_disable_zero_disable_and_explicit_enable(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["RAYON_NUM_THREADS"] = "4"
        sample_img = str(ROOT / "calibration" / "offside_live_frame.png")

        # 3a. --offline with --log-match-dir but NO --snapshot-every-s -> auto-disabled (0 frame dirs)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable, "-m", "btdb_live.run_live",
                "--offline", sample_img, "--dry-run", "--cpu",
                "--log-match-dir", tmp,
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(res.returncode, 0, f"CLI failed:\n{res.stdout}\n{res.stderr}")
            self.assertEqual(list(Path(tmp).glob("*_frames")), [])

        # 3b. --offline with --snapshot-every-s 0 -> explicitly disabled (0 frame dirs)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable, "-m", "btdb_live.run_live",
                "--offline", sample_img, "--dry-run", "--cpu",
                "--log-match-dir", tmp, "--snapshot-every-s", "0",
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(res.returncode, 0, f"CLI failed:\n{res.stdout}\n{res.stderr}")
            self.assertEqual(list(Path(tmp).glob("*_frames")), [])

        # 3c. --offline with explicit --snapshot-every-s 5.0 -> creates <match_stem>_frames/ + JSONL linkage!
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable, "-m", "btdb_live.run_live",
                "--offline", sample_img, "--dry-run", "--cpu",
                "--log-match-dir", tmp, "--snapshot-every-s", "5.0",
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(res.returncode, 0, f"CLI failed:\n{res.stdout}\n{res.stderr}")
            jsonl_files = sorted(Path(tmp).glob("match_*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            stem = jsonl_files[0].stem
            fdir = Path(tmp) / f"{stem}_frames"
            self.assertTrue(fdir.is_dir(), f"Expected frames dir {fdir}")

            jpgs = sorted(p.name for p in fdir.glob("*.jpg"))
            # Single-frame offline image saves `first` + synchronous `exit`
            self.assertEqual(len(jpgs), 2, f"Expected first + exit JPEGs, got {jpgs}")
            self.assertTrue(any(n.endswith("_first.jpg") for n in jpgs))
            self.assertTrue(any(n.endswith("_exit.jpg") for n in jpgs))

            # Verify saved JPEG matches raw source frame dimensions (no overlay!)
            src_img = cv2.imread(sample_img, cv2.IMREAD_COLOR)
            saved_img = cv2.imread(str(fdir / jpgs[0]), cv2.IMREAD_COLOR)
            self.assertIsNotNone(saved_img)
            self.assertEqual(saved_img.shape, src_img.shape)

            # Verify JSONL header & summary match the exact frames dir and counts
            recs = [json.loads(ln) for ln in jsonl_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(recs[0]["frames_dir"], str(fdir))
            self.assertEqual(recs[-1]["snapshots_saved"], 2)
            self.assertEqual(recs[-1]["snapshots_dropped"], 0)


if __name__ == "__main__":
    unittest.main()
