"""
CPU-Only Unit Test Suite for `scripts/analyze_live_match_logs.py`.

Generates realistic synthetic `match_*.jsonl` fixtures matching `btdb_live/match_logger.py`'s
exact schema:
  1. Clean Win (`offside`, `left`, `s19`): healthy latency, 100% exec reliability, zero OCR glitches.
  2. R13 Loss (`mondrian`, `right`, `s16`): rollback + >300ms latency spike + hover-nudge +
     `value_est` cliff + last-10-ticks death timeline -> `R12-R16 rush/camo/lead`.
  3. Truncated F9-Killed Match (`offside`, `right`, `s18`): missing summary footer + partial
     corrupted final JSONL line + all OCR/perception anomalies (`cash_jump`, `negative_cash`,
     `lives_zero_glitch`, `round_regression`, `zero_bloons_during_leak`, `opp_towers_spike`).
  4. All 5 failure buckets (`R1-R11 early leak`, `R12-R16 rush/camo/lead`,
     `R18-R24 MOAB/BFB/ZOMG`, `R25+ late-game`, `exec/rollback stall`) + steep final life drop.
  5. Empty / nonexistent `--log-dir` graceful exit 0 + explicit file CLI invocation.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_analyze_live_match_logs.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live.match_logger import MatchTelemetryLogger
from scripts.analyze_live_match_logs import (
    analyze_matches,
    parse_match_log,
    render_markdown_report,
)


def _write_clean_win_fixture(log_dir: Path) -> Path:
    """Fixture 1: Clean Private-Battle win on offside/left with s19."""
    logger = MatchTelemetryLogger(
        log_dir,
        flush_every=4,
        utc_now=datetime(2026, 4, 18, 12, 0, 0, tzinfo=timezone.utc),
    )
    out = logger.write_header(
        router_path="logs/portfolio_v1/deploy_router_portfolio_v1.json",
        map_slug="offside",
        map_confidence=0.985,
        player_side="left",
        deterministic=False,
        active_member="s19",
        active_route="offside",
        mode="private",
        control="live",
        arch="v5",
    )
    assert out is not None

    ticks = [
        # tick, el, rnd, cash, l0, l1, eco, own, opp, ai, sent, act_str, atype, val, nn, ex, ok, rb, nudge
        (0, 1.0, 1, 650.0, 150, 150, 250.0, 0, 0, 2, 0, "PlaceDart[c12](210,180)", 3, 0.55, 5.2, 42.0, True, False, False),
        (1, 2.5, 1, 450.0, 150, 150, 250.0, 1, 1, 3, 0, "Wait4(dt=4)", 1, 0.57, 4.8, 0.0, False, False, False),
        (2, 8.0, 2, 1050.0, 150, 150, 270.0, 1, 1, 4, 0, "PlaceFarm[c04](120,80)", 4, 0.60, 5.5, 55.0, True, False, False),
        (3, 18.0, 4, 1400.0, 150, 148, 310.0, 2, 2, 5, 1, "UpgradeP1[s0]", 6, 0.63, 6.0, 31.0, True, False, False),
        (4, 35.0, 7, 2200.0, 150, 130, 390.0, 3, 3, 8, 2, "PlaceDart[c15](260,210)", 3, 0.69, 5.8, 48.0, True, False, False),
        (5, 52.0, 10, 3100.0, 150, 110, 450.0, 4, 4, 10, 3, "SendZebra", 14, 0.78, 6.1, 28.0, True, False, False),
        (6, 75.0, 13, 4200.0, 150, 65, 520.0, 5, 4, 12, 4, "SendRegenRainbow", 16, 0.88, 6.4, 35.0, True, False, False),
        (7, 81.0, 13, 2800.0, 150, 0, 520.0, 5, 4, 6, 2, "Wait1(dt=1)", 0, 0.99, 5.1, 0.0, False, False, False),
    ]
    for row in ticks:
        logger.log_tick(
            tick_idx=row[0], elapsed_s=row[1], round_num=row[2], cash=row[3],
            lives_p0=row[4], lives_p1=row[5], eco=row[6], n_own_towers=row[7],
            n_opp_towers=row[8], n_self_ai_bloons=row[9], n_self_sent_bloons=row[10],
            action_str=row[11], act_type=row[12], value_est=row[13], nn_ms=row[14],
            exec_ms=row[15], exec_ok=row[16], rolled_back=row[17], hover_nudged=row[18],
            active_member="s19",
        )
    logger.close(exit_reason="match_ended")
    return out


def _write_r13_loss_fixture(log_dir: Path) -> Path:
    """Fixture 2: R13 loss on mondrian/right with s16 featuring rollback, >300ms spike, hover-nudge, value cliff."""
    logger = MatchTelemetryLogger(
        log_dir,
        flush_every=4,
        utc_now=datetime(2026, 4, 18, 12, 15, 0, tzinfo=timezone.utc),
    )
    out = logger.write_header(
        router_path="logs/portfolio_v1/deploy_router_portfolio_v1.json",
        map_slug="mondrian",
        map_confidence=0.941,
        player_side="right",
        deterministic=False,
        active_member="s16",
        active_route="mondrian",
        mode="private",
        control="live",
        arch="v5",
    )
    assert out is not None

    ticks = [
        # 14 ticks total so last 10 ticks = tick_idx 4..13
        (0, 1.0, 1, 650.0, 150, 150, 250.0, 0, 0, 1, 0, "PlaceDart[c05](410,320)", 3, 0.56, 6.0, 45.0, True, False, False),
        (1, 4.0, 2, 820.0, 150, 150, 270.0, 1, 1, 2, 0, "Wait4(dt=4)", 1, 0.58, 5.2, 0.0, False, False, False),
        (2, 12.0, 4, 1150.0, 150, 150, 310.0, 1, 2, 4, 0, "PlaceFarm[c18](180,95)", 4, 0.61, 6.8, 72.0, True, False, True),
        (3, 22.0, 6, 1500.0, 150, 150, 350.0, 2, 2, 5, 1, "UpgradeP1[s0]", 6, 0.64, 5.9, 34.0, True, False, False),
        (4, 34.0, 8, 1950.0, 150, 150, 390.0, 2, 3, 6, 1, "Wait4(dt=4)", 1, 0.66, 5.4, 0.0, False, False, False),
        (5, 45.0, 10, 2300.0, 150, 145, 420.0, 3, 3, 7, 2, "PlaceFarm[c18](180,95)", 4, 0.70, 22.0, 343.0, True, False, True),  # 365ms breach + hover nudge
        (6, 52.0, 11, 1800.0, 150, 145, 440.0, 4, 4, 8, 2, "Wait4(dt=4)", 1, 0.71, 6.1, 0.0, False, False, False),
        (7, 58.0, 12, 2400.0, 150, 145, 460.0, 4, 4, 10, 3, "UpgradeP2[s0]", 7, 0.72, 6.5, 40.0, True, False, False),
        (8, 63.0, 12, 2100.0, 150, 145, 460.0, 4, 4, 12, 5, "Wait1(dt=1)", 0, 0.68, 6.0, 0.0, False, False, False),
        (9, 66.0, 13, 2750.0, 150, 145, 480.0, 4, 5, 14, 18, "PlaceDart[c42](310,220)", 3, 0.64, 7.2, 85.0, False, True, False),  # rollback + exec fail
        (10, 67.0, 13, 2750.0, 132, 145, 480.0, 4, 5, 15, 22, "UpgradeP1[s2]", 6, 0.35, 6.9, 38.0, True, False, False),  # value cliff -0.29
        (11, 68.0, 13, 2100.0, 90, 145, 480.0, 4, 5, 14, 20, "UseBoost", 18, 0.18, 6.4, 26.0, True, False, False),
        (12, 69.0, 13, 2150.0, 35, 145, 480.0, 4, 5, 10, 14, "Wait1(dt=1)", 0, 0.06, 5.8, 0.0, False, False, False),
        (13, 70.0, 13, 2200.0, 0, 145, 480.0, 4, 5, 8, 9, "Wait1(dt=1)", 0, 0.01, 5.5, 0.0, False, False, False),
    ]
    for row in ticks:
        logger.log_tick(
            tick_idx=row[0], elapsed_s=row[1], round_num=row[2], cash=row[3],
            lives_p0=row[4], lives_p1=row[5], eco=row[6], n_own_towers=row[7],
            n_opp_towers=row[8], n_self_ai_bloons=row[9], n_self_sent_bloons=row[10],
            action_str=row[11], act_type=row[12], value_est=row[13], nn_ms=row[14],
            exec_ms=row[15], exec_ok=row[16], rolled_back=row[17], hover_nudged=row[18],
            active_member="s16",
        )
    logger.close(exit_reason="match_ended")
    return out


def _write_truncated_ocr_glitch_fixture(log_dir: Path) -> Path:
    """
    Fixture 3: Truncated F9-killed match (no summary footer + partial corrupt final line)
    with OCR/perception glitches: cash_jump, negative_cash, lives_zero_glitch,
    round_regression, zero_bloons_during_leak, and opp_towers_spike.
    """
    out = log_dir / "match_20260418T123000Z_offside_right.jsonl"
    header = {
        "record_type": "header",
        "schema_version": 1,
        "utc_start": "2026-04-18T12:30:00Z",
        "router_path": "logs/portfolio_v1/deploy_router_portfolio_v1.json",
        "map_slug": "offside",
        "map_confidence": 0.972,
        "player_side": "right",
        "deterministic": False,
        "sampling_mode": "stochastic",
        "active_member": "s18",
        "active_route": "offside",
        "mode": "private",
        "control": "live",
        "arch": "v5",
    }
    ticks = [
        # Normal start
        dict(tick_idx=0, elapsed_s=1.0, round=1, cash=650.0, lives_p0=150, lives_p1=150, eco=250.0,
             n_own_towers=1, n_opp_towers=1, n_self_ai_bloons=2, n_self_sent_bloons=0,
             action_str="PlaceDart[c10](420,400)", act_type=3, value_est=0.55, nn_ms=5.0, exec_ms=40.0,
             exec_ok=True, rolled_back=False, hover_nudged=False, active_member="s18"),
        # Cash jump > +$25k (650 -> 42000)
        dict(tick_idx=1, elapsed_s=4.0, round=3, cash=42000.0, lives_p0=150, lives_p1=150, eco=270.0,
             n_own_towers=1, n_opp_towers=1, n_self_ai_bloons=3, n_self_sent_bloons=0,
             action_str="Wait4(dt=4)", act_type=1, value_est=0.58, nn_ms=5.1, exec_ms=0.0,
             exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s18"),
        # Negative cash (-50) + opp_towers_spike (1 -> 6, +5)
        dict(tick_idx=2, elapsed_s=8.0, round=5, cash=-50.0, lives_p0=150, lives_p1=150, eco=290.0,
             n_own_towers=2, n_opp_towers=6, n_self_ai_bloons=2, n_self_sent_bloons=0,
             action_str="Wait4(dt=4)", act_type=1, value_est=0.54, nn_ms=5.4, exec_ms=0.0,
             exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s18"),
        # Transient lives_p0=0 OCR glitch (150 -> 0 -> 150)
        dict(tick_idx=3, elapsed_s=15.0, round=7, cash=1200.0, lives_p0=0, lives_p1=150, eco=320.0,
             n_own_towers=2, n_opp_towers=2, n_self_ai_bloons=0, n_self_sent_bloons=0,
             action_str="Wait1(dt=1)", act_type=0, value_est=0.51, nn_ms=5.2, exec_ms=0.0,
             exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s18"),
        # Recovery from 0 glitch + round regression (R7 -> R3) + zero bloons tick 1 of stretch
        dict(tick_idx=4, elapsed_s=18.0, round=3, cash=1350.0, lives_p0=150, lives_p1=150, eco=330.0,
             n_own_towers=2, n_opp_towers=2, n_self_ai_bloons=0, n_self_sent_bloons=0,
             action_str="Wait1(dt=1)", act_type=0, value_est=0.53, nn_ms=5.3, exec_ms=0.0,
             exec_ok=False, rolled_back=False, hover_nudged=False, active_member="s18"),
        # Real leak (150 -> 132) during zero-bloon stretch (AI=0, sent=0 for consecutive ticks)
        dict(tick_idx=5, elapsed_s=21.0, round=8, cash=1500.0, lives_p0=132, lives_p1=150, eco=350.0,
             n_own_towers=2, n_opp_towers=2, n_self_ai_bloons=0, n_self_sent_bloons=0,
             action_str="UpgradeP1[s0]", act_type=6, value_est=0.49, nn_ms=6.0, exec_ms=33.0,
             exec_ok=True, rolled_back=False, hover_nudged=False, active_member="s18"),
    ]
    lines = [json.dumps(header, separators=(",", ":"))]
    for t in ticks:
        rec = {"record_type": "tick", **t}
        lines.append(json.dumps(rec, separators=(",", ":")))
    # Simulate F9 / crash mid-write: NO summary footer, plus truncated partial JSON line
    lines.append('{"record_type":"tick","tick_idx":6,"elapsed_s":22.5,"roun')
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


class TestAnalyzeLiveMatchLogs(unittest.TestCase):
    def test_1_three_realistic_fixtures_end_to_end_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_win = _write_clean_win_fixture(tmp_dir)
            p_loss = _write_r13_loss_fixture(tmp_dir)
            p_trunc = _write_truncated_ocr_glitch_fixture(tmp_dir)

            out_md = tmp_dir / "out" / "report.md"
            out_json = tmp_dir / "out" / "report.json"

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "analyze_live_match_logs.py"),
                "--log-dir",
                str(tmp_dir),
                "--out-md",
                str(out_md),
                "--out-json",
                str(out_json),
                "--quiet",
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertTrue(out_md.exists())
            self.assertTrue(out_json.exists())

            report = json.loads(out_json.read_text(encoding="utf-8"))
            md = out_md.read_text(encoding="utf-8")

            # --- Overview & robust truncated-log parsing ---
            ov = report["overview"]
            self.assertEqual(ov["total_matches"], 3)
            self.assertEqual(ov["wins"], 1)
            self.assertEqual(ov["losses"], 1)
            self.assertEqual(ov["incomplete"], 1)
            self.assertAlmostEqual(ov["win_rate"], 0.5, places=4)
            self.assertEqual(ov["truncated_matches"], 1)
            self.assertEqual(ov["missing_summary_matches"], 1)
            self.assertEqual(ov["malformed_line_total"], 1)
            self.assertEqual(ov["total_ticks"], 8 + 14 + 6)

            by_file = {m["filename"]: m for m in report["matches"]}
            self.assertEqual(by_file[p_win.name]["outcome"], "win")
            self.assertFalse(by_file[p_win.name]["truncated"])

            self.assertEqual(by_file[p_loss.name]["outcome"], "loss")
            self.assertFalse(by_file[p_loss.name]["truncated"])

            m_trunc = by_file[p_trunc.name]
            self.assertEqual(m_trunc["outcome"], "incomplete")
            self.assertTrue(m_trunc["truncated"])
            self.assertTrue(m_trunc["missing_summary"])
            self.assertTrue(m_trunc["summary_synthesized"])
            self.assertEqual(m_trunc["malformed_line_count"], 1)
            self.assertEqual(m_trunc["total_ticks"], 6)
            self.assertEqual(m_trunc["final_round"], 8)
            self.assertEqual(m_trunc["final_lives_p0"], 132)

            # --- Latency & cadence health ---
            lat = report["latency"]
            self.assertEqual(lat["budget_ms"], 300.0)
            self.assertEqual(lat["budget_breach_count"], 1)
            self.assertAlmostEqual(lat["total_ms"]["max"], 365.0, places=2)
            self.assertGreater(lat["nn_ms"]["p99"], 10.0)
            self.assertGreater(lat["exec_ms"]["max"], 300.0)
            self.assertEqual(lat["top_breach_actions"][0]["action_str"], "PlaceFarm[c18](180,95)")
            self.assertEqual(lat["top_breach_actions"][0]["count"], 1)

            # --- Execution & placement reliability grouped by (map_slug, player_side, action_str) ---
            ex = report["execution_reliability"]
            self.assertEqual(ex["exec_fail_count"], 1)
            self.assertEqual(ex["rollback_count"], 1)
            self.assertEqual(ex["hover_nudge_count"], 2)
            hotspot_keys = {
                (r["map_slug"], r["player_side"], r["action_str"]): r
                for r in ex["hotspots"]
            }
            self.assertIn(("mondrian", "right", "PlaceDart[c42](310,220)"), hotspot_keys)
            rb_row = hotspot_keys[("mondrian", "right", "PlaceDart[c42](310,220)")]
            self.assertEqual(rb_row["rolled_back"], 1)
            self.assertEqual(rb_row["exec_fail"], 1)
            self.assertAlmostEqual(rb_row["rollback_rate"], 1.0, places=4)

            self.assertIn(("mondrian", "right", "PlaceFarm[c18](180,95)"), hotspot_keys)
            nudge_row = hotspot_keys[("mondrian", "right", "PlaceFarm[c18](180,95)")]
            self.assertEqual(nudge_row["hover_nudged"], 2)
            self.assertAlmostEqual(nudge_row["hover_nudge_rate"], 1.0, places=4)

            # --- OCR & perception anomaly detector ---
            ocr_counts = report["ocr_perception"]["counts_by_type"]
            self.assertEqual(ocr_counts.get("cash_jump"), 1)
            self.assertEqual(ocr_counts.get("negative_cash"), 1)
            self.assertEqual(ocr_counts.get("lives_zero_glitch"), 1)
            self.assertEqual(ocr_counts.get("round_regression"), 1)
            self.assertEqual(ocr_counts.get("zero_bloons_during_leak"), 1)
            self.assertEqual(ocr_counts.get("opp_towers_spike"), 1)
            self.assertGreaterEqual(ocr_counts.get("lives_sudden_drop", 0), 1)

            # --- Tactical timeline & death forensics ---
            df = report["death_forensics"]
            self.assertEqual(df["total_losses_analyzed"], 1)
            self.assertEqual(df["failure_bucket_counts"], {"R12-R16 rush/camo/lead": 1})
            case = df["cases"][0]
            self.assertEqual(case["filename"], p_loss.name)
            self.assertEqual(case["death_round"], 13)
            self.assertEqual(len(case["last_10_ticks"]), 10)
            self.assertEqual([t["tick_idx"] for t in case["last_10_ticks"]], list(range(4, 14)))
            self.assertAlmostEqual(case["value_est_cliff"]["window_peak"], 0.72, places=3)
            self.assertAlmostEqual(case["value_est_cliff"]["final"], 0.01, places=3)
            self.assertAlmostEqual(case["value_est_cliff"]["max_single_step_drop"], 0.29, places=3)
            self.assertEqual(case["value_est_cliff"]["cliff_tick_idx"], 10)

            # --- Rollups by map, player_side, and active_member ---
            rollups = report["rollups"]
            self.assertEqual(set(rollups["by_map"].keys()), {"offside", "mondrian"})
            self.assertEqual(rollups["by_map"]["offside"]["matches"], 2)
            self.assertEqual(rollups["by_map"]["mondrian"]["losses"], 1)

            self.assertEqual(set(rollups["by_player_side"].keys()), {"left", "right"})
            self.assertEqual(rollups["by_player_side"]["left"]["wins"], 1)
            self.assertEqual(rollups["by_player_side"]["right"]["matches"], 2)

            self.assertEqual(set(rollups["by_active_member"].keys()), {"s16", "s18", "s19"})
            self.assertEqual(rollups["by_active_member"]["s19"]["wins"], 1)
            self.assertEqual(rollups["by_active_member"]["s16"]["losses"], 1)
            self.assertEqual(rollups["by_active_member"]["s18"]["incomplete"], 1)

            # --- Ranked Top Actionable Fixes & Markdown sections ---
            self.assertGreaterEqual(len(report["actionable_fixes"]), 5)
            self.assertEqual(report["actionable_fixes"][0]["rank"], 1)
            for heading in (
                "# Live Human-Match Diagnostic & Actionable Fix Report",
                "## 1. Top Actionable Fixes",
                "## 2. Latency & Cadence Health",
                "## 3. Execution & Placement Reliability",
                "## 4. OCR & Perception Anomaly Detector",
                "## 5. Tactical Timeline & Death Forensics",
                "## 6. Portfolio Member, Map & Side Rollups",
                "## 7. Per-Match Summary",
            ):
                self.assertIn(heading, md)
            self.assertIn("PlaceDart[c42](310,220)", md)
            self.assertIn("PlaceFarm[c18](180,95)", md)
            self.assertIn("R12-R16 rush/camo/lead", md)
            self.assertIn("zero_bloons_during_leak", md)

    def test_2_all_failure_buckets_steep_drop_and_missing_header_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = [
                # (filename, round_at_death, lives_seq, rollbacks_on_last_3, expected_bucket)
                ("match_20260418T130100Z_offside_left.jsonl", 8, [150, 120, 60, 0], False, "R1-R11 early leak"),
                ("match_20260418T130200Z_offside_left.jsonl", 15, [150, 100, 40, 0], False, "R12-R16 rush/camo/lead"),
                ("match_20260418T130300Z_indoor_pools_right.jsonl", 21, [150, 80, 0], False, "R18-R24 MOAB/BFB/ZOMG"),
                ("match_20260418T130400Z_yellow_brick_left.jsonl", 28, [150, 95, 22], False, "R25+ late-game"),  # steep final drop (150->22)
                ("match_20260418T130500Z_mondrian_right.jsonl", 14, [150, 120, 70, 0], True, "exec/rollback stall"),
            ]
            paths = []
            for idx, (fname, drnd, lseq, stall, _expected) in enumerate(cases):
                p = tmp_dir / fname
                lines = []
                # Deliberately omit header on idx == 0 to verify filename metadata recovery
                if idx != 0:
                    lines.append(
                        json.dumps(
                            {
                                "record_type": "header",
                                "schema_version": 1,
                                "utc_start": "2026-04-18T13:00:00Z",
                                "router_path": "r.json",
                                "map_slug": fname.split("_")[2] if "indoor" not in fname and "yellow" not in fname else ("indoor_pools" if "indoor" in fname else "yellow_brick"),
                                "map_confidence": 0.95,
                                "player_side": "right" if "_right." in fname else "left",
                                "deterministic": False,
                                "sampling_mode": "stochastic",
                                "active_member": "main_c11",
                                "active_route": "default",
                                "mode": "private",
                                "control": "live",
                                "arch": "v5",
                            }
                        )
                    )
                for ti, l0 in enumerate(lseq):
                    is_rb = bool(stall and ti >= 1)
                    lines.append(
                        json.dumps(
                            {
                                "record_type": "tick",
                                "tick_idx": ti,
                                "elapsed_s": 5.0 * (ti + 1),
                                "round": drnd,
                                "cash": 1800.0,
                                "lives_p0": l0,
                                "lives_p1": 150,
                                "eco": 400.0,
                                "n_own_towers": 3,
                                "n_opp_towers": 3,
                                "n_self_ai_bloons": 5,
                                "n_self_sent_bloons": 10,
                                "action_str": f"PlaceDart[c{ti}](200,200)",
                                "act_type": 3,
                                "value_est": max(0.02, 0.7 - 0.2 * ti),
                                "nn_ms": 5.5,
                                "exec_ms": 45.0,
                                "exec_ok": not is_rb,
                                "rolled_back": is_rb,
                                "hover_nudged": False,
                                "active_member": "s17" if idx == 0 else "main_c11",
                            }
                        )
                    )
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                paths.append(p)

            # Verify missing-header recovery directly
            parsed0 = parse_match_log(paths[0])
            self.assertTrue(parsed0["missing_header"])
            self.assertEqual(parsed0["header"]["map_slug"], "offside")
            self.assertEqual(parsed0["header"]["player_side"], "left")
            self.assertEqual(parsed0["header"]["active_member"], "s17")

            report = analyze_matches(paths)
            self.assertEqual(report["overview"]["losses"], 5)
            by_name = {c["filename"]: c for c in report["death_forensics"]["cases"]}
            for fname, _drnd, _lseq, _stall, expected in cases:
                self.assertEqual(by_name[fname]["failure_bucket"], expected, f"Wrong bucket for {fname}")

            # Verify steep final drop case flagged cleanly
            self.assertTrue(by_name["match_20260418T130400Z_yellow_brick_left.jsonl"]["steep_final_drop"])

            md = render_markdown_report(report)
            self.assertIn("exec/rollback stall", md)
            self.assertIn("R18-R24 MOAB/BFB/ZOMG", md)
            self.assertIn("R25+ late-game", md)

    def test_3_empty_or_missing_log_dir_exits_zero_gracefully(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_matches"
            empty_dir.mkdir()
            missing_dir = Path(tmp) / "does_not_exist"
            out_md = Path(tmp) / "empty.md"
            out_json = Path(tmp) / "empty.json"

            for target_dir in (empty_dir, missing_dir):
                cmd = [
                    sys.executable,
                    str(ROOT / "scripts" / "analyze_live_match_logs.py"),
                    "--log-dir",
                    str(target_dir),
                    "--out-md",
                    str(out_md),
                    "--out-json",
                    str(out_json),
                ]
                res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, f"Expected exit 0 on empty/missing dir: {res.stderr}")
                self.assertIn("No match_*.jsonl files found", res.stdout)
                data = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(data["overview"]["total_matches"], 0)
                self.assertEqual(data["actionable_fixes"], [])
                self.assertIn("No `match_*.jsonl` logs found", out_md.read_text(encoding="utf-8"))

    def test_4_explicit_file_arguments_cli(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_win = _write_clean_win_fixture(tmp_dir)
            _write_r13_loss_fixture(tmp_dir)  # should NOT be included when only p_win is passed
            out_json = tmp_dir / "single.json"

            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "analyze_live_match_logs.py"),
                str(p_win),
                "--out-json",
                str(out_json),
                "--quiet",
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["overview"]["total_matches"], 1)
            self.assertEqual(data["overview"]["wins"], 1)
            self.assertEqual(data["overview"]["losses"], 0)
            self.assertEqual(data["actionable_fixes"], [])


if __name__ == "__main__":
    unittest.main()
