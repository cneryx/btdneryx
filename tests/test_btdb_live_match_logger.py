"""
CPU-Only Unit & Real-Screenshot Stress Test Suite for `btdb_live/match_logger.py`
and real-frame perception hardening (`map_loader.py`, `vision.py`, `run_live.py`).

Covers strictly on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. `MatchTelemetryLogger` JSONL schema (match header, per-awake-tick records, match summary
     footer, sanitized `match_<utc>_<map>_<side>.jsonl` filename, p50/p99 latency stats,
     rollback/hover-nudge counts, compact action histogram, `< 0.3ms`/tick overhead).
  2. `resolve_match_log_dir` defaults (`logs/live_matches` for live/advisor; disabled cleanly
     during `--offline` unless explicitly passed; `"none"`/`"off"`/`""` disables).
  3. Exception safety: unwritable path, broken stream raising `OSError`, NaN/Inf numeric inputs
     must NEVER raise into live play.
  4. Real-screenshot perception & end-to-end V5 Portfolio v1 router stress test across real
     frames in `calibration/` and `logs/` (left & right player side detection, right-side lives
     OCR, alphabetic OCR rejection, colon-less timer OCR, zero phantom pregame opp towers,
     clean Round-1 bloon detection, finite obs/value & in-bounds actions).
  5. Zero regression on `python -m btdb_live.run_live --offline ... --dry-run --cpu` both with
     telemetry disabled by default and explicitly enabled via `--log-match-dir <tmp>`.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_match_logger.py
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
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.bloon_tracker import TemporalBloonTracker, load_bloon_physics
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, load_specs
from btdb_live.map_loader import auto_detect_map, detect_player_side, load_map_profile
from btdb_live.match_logger import (
    DEFAULT_MATCH_LOG_DIR,
    MatchTelemetryLogger,
    resolve_match_log_dir,
)
from btdb_live.state_tracker import LiveStateTracker
from btdb_live.v5_adapter import V5LiveAgent
from btdb_live.vision import (
    OffsideVision,
    _classify_bloon_hsv,
    build_bloon_hist,
    split_ai_vs_sent_bloons,
)


REQUIRED_HEADER_KEYS = {
    "record_type",
    "schema_version",
    "utc_start",
    "router_path",
    "map_slug",
    "map_confidence",
    "player_side",
    "deterministic",
    "sampling_mode",
    "active_member",
    "active_route",
    "mode",
    "control",
    "arch",
}

REQUIRED_TICK_KEYS = {
    "record_type",
    "tick_idx",
    "elapsed_s",
    "round",
    "cash",
    "lives_p0",
    "lives_p1",
    "eco",
    "n_own_towers",
    "n_opp_towers",
    "n_self_ai_bloons",
    "n_self_sent_bloons",
    "action_str",
    "act_type",
    "value_est",
    "nn_ms",
    "exec_ms",
    "exec_ok",
    "rolled_back",
    "hover_nudged",
    "active_member",
}

REQUIRED_SUMMARY_KEYS = {
    "record_type",
    "utc_end",
    "exit_reason",
    "total_ticks",
    "nn_ms_p50",
    "nn_ms_p99",
    "exec_ms_p50",
    "exec_ms_p99",
    "exec_ok_count",
    "rollback_count",
    "hover_nudge_count",
    "action_histogram",
    "final_round",
    "final_lives_p0",
    "final_lives_p1",
}


class TestMatchTelemetryLogger(unittest.TestCase):
    """Unit tests for `btdb_live/match_logger.py` schema, defaults, overhead, and safety."""

    def test_1_resolve_match_log_dir_defaults(self) -> None:
        # Live / advisor default -> logs/live_matches
        self.assertEqual(resolve_match_log_dir(None, offline=False), DEFAULT_MATCH_LOG_DIR)
        # Offline default -> disabled cleanly
        self.assertIsNone(resolve_match_log_dir(None, offline=True))
        # Explicit disable keywords
        for kw in ("", "none", "None", "off", "FALSE", "disabled"):
            self.assertIsNone(resolve_match_log_dir(kw, offline=False))
            self.assertIsNone(resolve_match_log_dir(kw, offline=True))
        # Explicit path overrides offline default
        self.assertEqual(resolve_match_log_dir("tmp_logs/m", offline=True), Path("tmp_logs/m"))
        self.assertEqual(resolve_match_log_dir("tmp_logs/m", offline=False), Path("tmp_logs/m"))

    def test_2_header_tick_summary_jsonl_schema_and_stats(self) -> None:
        fixed_utc = datetime(2026, 4, 17, 15, 30, 45, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            logger = MatchTelemetryLogger(Path(tmp), flush_every=4, utc_now=fixed_utc)
            self.assertTrue(logger.enabled)
            out_path = logger.write_header(
                router_path="logs/portfolio_v1/deploy_router_portfolio_v1.json",
                map_slug="offside",
                map_confidence=0.9852,
                player_side="right",
                deterministic=False,
                active_member="main_s19_search_v7",
                active_route="offside",
                mode="private",
                control="live",
                arch="v5",
            )
            self.assertIsNotNone(out_path)
            self.assertEqual(out_path.name, "match_20260417T153045Z_offside_right.jsonl")

            # Emit 5 awake ticks covering placements, hover-nudge, rollback, and waits
            ticks_in = [
                (0, 0.3, 1, 650.0, 150, 150, 250.0, 0, 0, 0, 0, "PlaceDart[c70](424,438)", 3, 0.68, 4.0, 40.0, True, False, True),
                (1, 0.6, 1, 450.0, 150, 150, 250.0, 1, 1, 2, 0, "Wait1(dt=1)", 0, 0.66, 5.0, 0.0, False, False, False),
                (2, 1.2, 2, 900.0, 150, 150, 270.0, 1, 1, 3, 1, "PlaceFarm[c12](144,82)", 4, 0.64, 6.0, 55.0, False, True, False),
                (3, 1.5, 2, 900.0, 148, 150, 270.0, 1, 2, 4, 1, "UpgradeP1[s0]", 6, 0.63, 7.0, 25.0, True, False, False),
                (4, 2.4, 3, 1120.0, 148, 130, 310.0, 2, 2, 5, 2, "Wait4(dt=4)", 1, 0.72, 10.0, 0.0, False, False, False),
            ]
            for row in ticks_in:
                (
                    tidx, el, rnd, cash, l0, l1, eco, nowt, nopt, nsai, nssent,
                    astr, atype, val, nn_ms, ex_ms, ex_ok, rb, nudged,
                ) = row
                logger.log_tick(
                    tick_idx=tidx,
                    elapsed_s=el,
                    round_num=rnd,
                    cash=cash,
                    lives_p0=l0,
                    lives_p1=l1,
                    eco=eco,
                    n_own_towers=nowt,
                    n_opp_towers=nopt,
                    n_self_ai_bloons=nsai,
                    n_self_sent_bloons=nssent,
                    action_str=astr,
                    act_type=atype,
                    value_est=val,
                    nn_ms=nn_ms,
                    exec_ms=ex_ms,
                    exec_ok=ex_ok,
                    rolled_back=rb,
                    hover_nudged=nudged,
                    active_member="main_s19_search_v7",
                )

            summary = logger.close(exit_reason="match_ended")
            self.assertIsNotNone(summary)
            # Idempotent second close
            self.assertIsNone(logger.close(exit_reason="ignored"))

            lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 7)  # 1 header + 5 ticks + 1 summary

            hdr = lines[0]
            self.assertTrue(REQUIRED_HEADER_KEYS.issubset(hdr.keys()))
            self.assertEqual(hdr["record_type"], "header")
            self.assertEqual(hdr["map_slug"], "offside")
            self.assertAlmostEqual(hdr["map_confidence"], 0.9852, places=4)
            self.assertEqual(hdr["player_side"], "right")
            self.assertEqual(hdr["sampling_mode"], "stochastic")
            self.assertFalse(hdr["deterministic"])
            self.assertEqual(hdr["active_member"], "main_s19_search_v7")

            for i, rec in enumerate(lines[1:6]):
                self.assertTrue(REQUIRED_TICK_KEYS.issubset(rec.keys()))
                self.assertEqual(rec["record_type"], "tick")
                self.assertEqual(rec["tick_idx"], i)
                self.assertIsInstance(rec["rolled_back"], bool)
                self.assertIsInstance(rec["hover_nudged"], bool)
                self.assertIsInstance(rec["exec_ok"], bool)

            self.assertTrue(lines[1]["hover_nudged"])
            self.assertTrue(lines[3]["rolled_back"])

            foot = lines[-1]
            self.assertTrue(REQUIRED_SUMMARY_KEYS.issubset(foot.keys()))
            self.assertEqual(foot["record_type"], "summary")
            self.assertEqual(foot["exit_reason"], "match_ended")
            self.assertEqual(foot["total_ticks"], 5)
            self.assertAlmostEqual(foot["nn_ms_p50"], 6.0, places=2)
            self.assertGreaterEqual(foot["nn_ms_p99"], 9.5)
            self.assertAlmostEqual(foot["exec_ms_p50"], 25.0, places=2)
            self.assertEqual(foot["exec_ok_count"], 2)
            self.assertEqual(foot["rollback_count"], 1)
            self.assertEqual(foot["hover_nudge_count"], 1)
            self.assertEqual(foot["final_round"], 3)
            self.assertEqual(foot["final_lives_p0"], 148)
            self.assertEqual(foot["final_lives_p1"], 130)
            self.assertEqual(
                foot["action_histogram"],
                {"PlaceDart": 1, "PlaceFarm": 1, "UpgradeP1": 1, "Wait1": 1, "Wait4": 1},
            )

    def test_3_exception_safety_and_non_finite_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 3a. Path whose parent is an existing regular file -> mkdir fails cleanly without raising
            blocker = Path(tmp) / "not_a_dir"
            blocker.write_text("x", encoding="utf-8")
            bad_logger = MatchTelemetryLogger(blocker / "subdir")
            self.assertIsNone(
                bad_logger.write_header(
                    router_path="r.json",
                    map_slug="offside",
                    map_confidence=0.9,
                    player_side="left",
                    deterministic=False,
                    active_member="s16",
                )
            )
            self.assertFalse(bad_logger.enabled)
            # Subsequent log_tick and close must remain completely silent and non-raising
            bad_logger.log_tick(
                tick_idx=0, elapsed_s=0.3, round_num=1, cash=650.0, lives_p0=150, lives_p1=150,
                eco=250.0, n_own_towers=0, n_opp_towers=0, n_self_ai_bloons=0, n_self_sent_bloons=0,
                action_str="Wait1", act_type=0, value_est=0.5, nn_ms=4.0, exec_ms=0.0,
                exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s16",
            )
            self.assertIsNone(bad_logger.close())

            # 3b. Broken file handle raising OSError mid-match must NEVER crash live play
            logger = MatchTelemetryLogger(Path(tmp), flush_every=1)
            logger.write_header(
                router_path="r.json",
                map_slug="mondrian",
                map_confidence=0.95,
                player_side="left",
                deterministic=True,
                active_member="s19",
            )

            class _BrokenStream:
                def writelines(self, _lines):
                    raise OSError("disk full")

                def flush(self):
                    raise OSError("disk full")

                def close(self):
                    raise OSError("close failed")

            if logger._fh is not None:
                logger._fh.close()
            logger._fh = _BrokenStream()  # type: ignore[assignment]
            logger.log_tick(
                tick_idx=0, elapsed_s=float("nan"), round_num=1, cash=float("inf"),
                lives_p0=150, lives_p1=150, eco=250.0, n_own_towers=0, n_opp_towers=0,
                n_self_ai_bloons=0, n_self_sent_bloons=0, action_str="Wait1", act_type=0,
                value_est=float("-inf"), nn_ms=float("nan"), exec_ms=0.0,
                exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s19",
            )
            self.assertFalse(logger.enabled)
            self.assertIsNone(logger.close())

            # 3c. Non-finite numbers on a healthy stream sanitize cleanly to valid JSON (no NaN/Infinity)
            ok_logger = MatchTelemetryLogger(Path(tmp), flush_every=4)
            p_ok = ok_logger.write_header(
                router_path="r.json",
                map_slug="offside",
                map_confidence=float("nan"),
                player_side="left",
                deterministic=False,
                active_member="s16",
            )
            ok_logger.log_tick(
                tick_idx=0, elapsed_s=float("inf"), round_num=1, cash=float("nan"),
                lives_p0=150, lives_p1=150, eco=250.0, n_own_towers=0, n_opp_towers=0,
                n_self_ai_bloons=0, n_self_sent_bloons=0, action_str="Wait1", act_type=0,
                value_est=float("nan"), nn_ms=float("inf"), exec_ms=0.0,
                exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s16",
            )
            ok_logger.close()
            raw_text = p_ok.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            for ln in raw_text.splitlines():
                json.loads(ln)

    def test_4_tick_logging_overhead_under_300us(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = MatchTelemetryLogger(Path(tmp), flush_every=16)
            logger.write_header(
                router_path="logs/portfolio_v1/deploy_router_portfolio_v1.json",
                map_slug="offside",
                map_confidence=0.99,
                player_side="left",
                deterministic=False,
                active_member="main_s16_search_v4",
            )
            n_ticks = 500
            t0 = time.perf_counter()
            for i in range(n_ticks):
                logger.log_tick(
                    tick_idx=i,
                    elapsed_s=i * 0.3,
                    round_num=1 + (i // 40),
                    cash=650.0 + i * 5.0,
                    lives_p0=150,
                    lives_p1=150,
                    eco=250.0,
                    n_own_towers=3,
                    n_opp_towers=2,
                    n_self_ai_bloons=4,
                    n_self_sent_bloons=1,
                    action_str="Wait1(dt=1)",
                    act_type=0,
                    value_est=0.65,
                    nn_ms=4.5,
                    exec_ms=0.0,
                    exec_ok=False,
                    rolled_back=False,
                    hover_nudged=False,
                    active_member="main_s16_search_v4",
                )
            logger.close()
            ms_per_tick = ((time.perf_counter() - t0) * 1000.0) / n_ticks
            self.assertLess(ms_per_tick, 0.30, f"MatchTelemetryLogger overhead {ms_per_tick:.4f}ms/tick >= 0.30ms")


class TestRealScreenshotStressAndOfflineRegression(unittest.TestCase):
    """Real-screenshot perception & V5 router CPU stress test + --offline CLI regression check."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.vision = OffsideVision(cls.specs, enable_ocr=True)
        cls.router_path = ROOT / "logs" / "portfolio_v1" / "deploy_router_portfolio_v1.json"
        cls.agent = V5LiveAgent(
            router_json=str(cls.router_path),
            map_slug="offside",
            device=torch.device("cpu"),
            deterministic=True,
            specs=cls.specs,
        )

    def test_1_real_screenshot_perception_hardening(self) -> None:
        # 1a. Right-side Player 2 detection + right-side lives OCR on logs/private_live_frame.png
        p_right = ROOT / "logs" / "private_live_frame.png"
        if p_right.exists():
            img = cv2.imread(str(p_right))
            self.assertIsNotNone(img)
            side = detect_player_side(img, practice_mode=False)
            self.assertEqual(side, "right", "Player-2 right-side private match must detect side='right'")
            mprof = load_map_profile("offside")
            self.vision.set_map_profile(mprof, player_side=side)
            hud = self.vision.read_hud(img, check_practice=True)
            self.assertFalse(hud.is_practice_mode)
            self.assertTrue(hud.in_pregame)
            self.assertEqual(hud.lives_p0, 150)
            self.assertEqual(hud.lives_p1, 150)
            self.assertEqual(hud.cash, 650.0)
            self.assertEqual(hud.eco, 250.0)

        # 1b. Left-side Player 1 detection + zero phantom opp towers on clean Pregame Private frame
        for rel in ("logs/private_start_frame.png", "logs/audit_all_zones_ui.png"):
            p_left = ROOT / rel
            if not p_left.exists():
                continue
            img = cv2.imread(str(p_left))
            self.assertEqual(detect_player_side(img, practice_mode=False), "left", f"Expected left side on {rel}")
            mprof = load_map_profile("offside")
            self.vision.set_map_profile(mprof, player_side="left")
            hud = self.vision.read_hud(img, check_practice=True)
            self.assertEqual(hud.lives_p0, 150)
            self.assertEqual(hud.lives_p1, 150)
            if rel == "logs/private_start_frame.png":
                rp = self.vision.warp_pitch(img, right_side=True)
                ots = self.vision.extract_opp_towers(rp)
                self.assertEqual(len(ots), 0, f"Clean pregame frame must emit 0 opp towers, got {ots}")

        # 1c. Round-1 green/yellow turf rejection prevents phantom Red bloons on calibration/offside_live_frame.png
        kind_g_r1, _, _ = _classify_bloon_hsv(48.0, 100.0, 215.0, 350.0, 0.1, round_num=1)
        self.assertEqual(kind_g_r1, -1)
        kind_y_r2, _, _ = _classify_bloon_hsv(28.0, 150.0, 220.0, 350.0, 0.1, round_num=2)
        self.assertEqual(kind_y_r2, -1)
        p_off = ROOT / "calibration" / "offside_live_frame.png"
        if p_off.exists():
            img = cv2.imread(str(p_off))
            mprof = load_map_profile("offside")
            self.vision.set_map_profile(mprof, player_side="left")
            lp = self.vision.warp_pitch(img, right_side=False)
            _, b0 = self.vision.extract_bloons(lp, right_side=False, round_num=1, round_elapsed_s=9.0)
            # Only the 2 actual Red bloons entering on the right edge (no pale-green turf slivers!)
            self.assertEqual(len(b0), 2, f"Expected 2 Red bloons on offside_live_frame.png, got {b0}")
            self.assertTrue(all(b.kind == 0 for b in b0))

        # 1d. Colon-less 4-digit timer OCR rescue on calibration/debug_indoor_pools.png ('0130' -> 90.0s)
        p_ip = ROOT / "calibration" / "debug_indoor_pools.png"
        if p_ip.exists():
            img = cv2.imread(str(p_ip))
            mprof = load_map_profile("indoor_pools")
            self.vision.set_map_profile(mprof, player_side="left")
            hud = self.vision.read_hud(img, check_practice=True)
            self.assertEqual(hud.round_num, 4)
            self.assertEqual(hud.cash, 1775.0)
            self.assertEqual(hud.timer_s, 90.0)

    def test_2_end_to_end_real_calibration_screenshots_stress(self) -> None:
        sample_frames = [
            ROOT / "calibration" / "offside_live_frame.png",
            ROOT / "calibration" / "dart_selected_range.png",
            ROOT / "calibration" / "debug_indoor_pools.png",
            ROOT / "calibration" / "debug_now_diag.png",
            ROOT / "calibration" / "debug_offside_160.png",
            ROOT / "logs" / "private_start_frame.png",
            ROOT / "logs" / "private_live_frame.png",
            ROOT / "logs" / "live_practice_overlay.png",
        ]
        existing = [p for p in sample_frames if p.exists()]
        self.assertGreaterEqual(len(existing), 4, "Expected real calibration/logs screenshots for stress test")

        for img_path in existing:
            img = cv2.imread(str(img_path))
            self.assertIsNotNone(img, f"Failed to read {img_path}")
            side = detect_player_side(img, practice_mode=None)
            det = auto_detect_map(img, side=side)
            self.assertIsNotNone(det, f"Expected confident map auto-detection on {img_path.name}")
            slug, score = det
            self.assertGreaterEqual(score, 0.50)

            mprof = load_map_profile(slug, legacy_offside=False)
            self.vision.set_map_profile(mprof, player_side=side)
            hud = self.vision.read_hud(img, check_practice=True)
            tracker = LiveStateTracker(
                self.specs,
                practice_mode=bool(hud.is_practice_mode),
                map_profile=mprof,
                use_v3_obs=False,
            )
            tracker.update_from_hud(hud)

            own_is_right = (side == "right")
            lp = self.vision.warp_pitch(img, right_side=own_is_right)
            rp = None if tracker.practice_mode else self.vision.warp_pitch(img, right_side=(not own_is_right))

            _, raw_b0 = self.vision.extract_bloons(lp, right_side=False, round_num=tracker.round_num, round_elapsed_s=10.0)
            bphys = load_bloon_physics(map_path=mprof.toml_path)
            bt0 = TemporalBloonTracker(self.specs, physics=bphys, is_opponent=False)
            bt0.set_map_profile(mprof)
            h0, b0 = bt0.update(raw_b0, dt=0.30, round_num=tracker.round_num, single_frame_init=True)

            opp_towers = []
            oh_ai = oh_sent = None
            o_ai: list = []
            o_sent: list = []
            if rp is not None:
                _, raw_b1 = self.vision.extract_bloons(rp, right_side=True, round_num=tracker.round_num, round_elapsed_s=10.0)
                bt1 = TemporalBloonTracker(self.specs, physics=bphys, is_opponent=True)
                bt1.set_map_profile(mprof)
                _, b1 = bt1.update(raw_b1, dt=0.30, round_num=tracker.round_num, single_frame_init=True)
                o_ai, o_sent = split_ai_vs_sent_bloons(b1, mprof, tracker.round_num)
                oh_ai, oh_sent = build_bloon_hist(o_ai), build_bloon_hist(o_sent)
                opp_towers = self.vision.extract_opp_towers(rp)
                tracker.update_opp_towers(opp_towers)

            if tracker.practice_mode:
                s_ai, s_sent = list(b0), []
                sh_ai, sh_sent = h0, np.zeros_like(h0)
            else:
                s_ai, s_sent = split_ai_vs_sent_bloons(b0, mprof, tracker.round_num)
                sh_ai, sh_sent = build_bloon_hist(s_ai), build_bloon_hist(s_sent)

            self.agent.set_map(mprof.slug)
            self.agent.reset_match()
            dec, obs_v5, tmask = self.agent.step_live(
                tracker,
                self_ai_hist=sh_ai,
                self_sent_hist=sh_sent,
                opp_ai_hist=oh_ai,
                opp_sent_hist=oh_sent,
                self_ai_bloons=s_ai,
                self_sent_bloons=s_sent,
                opp_ai_bloons=o_ai,
                opp_sent_bloons=o_sent,
                opp_towers=opp_towers,
                map_profile=mprof,
                respect_wait_cadence=False,
                deterministic=True,
            )
            self.assertTrue(np.all(np.isfinite(obs_v5)), f"Non-finite obs on {img_path.name}")
            self.assertTrue(np.isfinite(dec.value_est), f"Non-finite value on {img_path.name}")
            self.assertTrue(0 <= dec.act_type < 52)
            self.assertTrue(bool(tmask[dec.act_type]), f"Illegal action {dec.act_type} on {img_path.name}")
            if dec.tower_xy is not None:
                tx, ty = dec.tower_xy
                self.assertTrue(0.0 <= tx <= MAP_WIDTH and 0.0 <= ty <= MAP_HEIGHT)

    def test_3_offline_cli_dryrun_regression_and_explicit_match_log_dir(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["RAYON_NUM_THREADS"] = "4"

        # 3a. Default --offline dry-run writes ZERO files into logs/live_matches
        default_dir = DEFAULT_MATCH_LOG_DIR
        before = set(default_dir.glob("match_*.jsonl")) if default_dir.exists() else set()
        cmd_default = [
            sys.executable,
            "-m",
            "btdb_live.run_live",
            "--offline",
            str(ROOT / "calibration" / "offside_live_frame.png"),
            "--dry-run",
            "--cpu",
        ]
        res1 = subprocess.run(cmd_default, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(res1.returncode, 0, f"Offline dry-run failed:\n{res1.stdout}\n{res1.stderr}")
        after = set(default_dir.glob("match_*.jsonl")) if default_dir.exists() else set()
        self.assertEqual(before, after, "--offline without --log-match-dir must not write JSONL logs")

        # 3b. Explicit --log-match-dir during --offline emits clean header + tick + summary JSONL
        with tempfile.TemporaryDirectory() as tmp:
            cmd_log = cmd_default + ["--log-match-dir", tmp]
            res2 = subprocess.run(cmd_log, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(res2.returncode, 0, f"Offline dry-run with --log-match-dir failed:\n{res2.stdout}\n{res2.stderr}")
            files = sorted(Path(tmp).glob("match_*.jsonl"))
            self.assertEqual(len(files), 1, f"Expected 1 JSONL file, found {files}")
            self.assertIn("_offside_left.jsonl", files[0].name)
            recs = [json.loads(ln) for ln in files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(recs), 3)
            self.assertEqual(recs[0]["record_type"], "header")
            self.assertEqual(recs[0]["map_slug"], "offside")
            self.assertGreater(recs[0]["map_confidence"], 0.80)
            self.assertTrue(REQUIRED_HEADER_KEYS.issubset(recs[0].keys()))
            self.assertEqual(recs[1]["record_type"], "tick")
            self.assertEqual(recs[1]["tick_idx"], 0)
            self.assertTrue(REQUIRED_TICK_KEYS.issubset(recs[1].keys()))
            self.assertEqual(recs[2]["record_type"], "summary")
            self.assertEqual(recs[2]["total_ticks"], 1)
            self.assertTrue(REQUIRED_SUMMARY_KEYS.issubset(recs[2].keys()))


if __name__ == "__main__":
    unittest.main()
