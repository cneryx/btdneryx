#!/usr/bin/env python3
"""
Live Human-Match Replay Analyzer & Mistake Diagnoser for `btdb_live`.

Reads `logs/live_matches/match_*.jsonl` (emitted by `btdb_live/match_logger.py`) and produces
a concise Markdown + machine-readable JSON diagnostic report covering:
  1. Robust JSONL parsing (handles truncated / F9-killed logs missing a summary footer or
     having a partial final line, synthesizing fallback summary metrics automatically).
  2. Latency & cadence health (`nn_ms` & `exec_ms` p50/p95/p99/max, `> 300ms` budget breaches,
     and top offending `action_str`s).
  3. Execution & placement reliability (`exec_ok=False`, `rolled_back`, `hover_nudged` rates
     grouped by `(map_slug, player_side, action_str)` to pinpoint bad coordinates or clicks).
  4. OCR & perception anomaly detection (impossible `cash` jumps `> +$25k` or negative,
     `lives_p0` OCR 0-glitches vs real leak timestamps, `round` regressions, zero-bloon
     stretches during active leaks, and suspicious `n_opp_towers` spikes).
  5. Tactical timeline & death forensics (last 10 awake decision ticks before death,
     `value_est` cliff analysis, and automatic failure bucket classification).
  6. Portfolio member, map, and player-side rollups + ranked "Top Actionable Fixes".

Strictly CPU-only stdlib implementation (zero GPU / PyTorch imports).

Usage:
    .\\.venv\\Scripts\\python.exe scripts/analyze_live_match_logs.py
    .\\.venv\\Scripts\\python.exe scripts/analyze_live_match_logs.py --log-dir logs/live_matches --out-md report.md --out-json report.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_LOG_DIR = Path("logs") / "live_matches"
DEFAULT_LATENCY_BUDGET_MS = 300.0
DEFAULT_CASH_JUMP_THRESHOLD = 25000.0

_FILENAME_RE = re.compile(
    r"^match_(?P<utc>\d{8}T\d{6}Z)_(?P<map>[a-z0-9_-]+?)_(?P<side>left|right|unknown)(?:_\d+)?\.jsonl$",
    re.IGNORECASE,
)

WAIT_ACT_TYPES = {0, 1, 2}
WAIT_ACTION_PREFIXES = ("wait", "noop", "sleep", "idle")

FAILURE_BUCKETS = (
    "R1-R11 early leak",
    "R12-R16 rush/camo/lead",
    "R18-R24 MOAB/BFB/ZOMG",
    "R25+ late-game",
    "exec/rollback stall",
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except Exception:
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if isinstance(val, bool):
            return int(val)
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except Exception:
        return default


def _safe_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"1", "true", "yes", "y"}:
            return True
        if s in {"0", "false", "no", "n", ""}:
            return False
    return default


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n == 1:
        return round(float(s[0]), 3)
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return round(float(s[lo] + (s[hi] - s[lo]) * frac), 3)


def _latency_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 3),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "p99": _percentile(values, 99.0),
        "max": round(max(values), 3),
    }


def _action_verb(action_str: str) -> str:
    s = str(action_str or "").strip()
    if not s:
        return "unknown"
    for sep in ("[", "(", " "):
        if sep in s:
            s = s.split(sep, 1)[0]
    return s or "unknown"


def _is_wait_action(act_type: int, action_str: str) -> bool:
    if act_type in WAIT_ACT_TYPES:
        return True
    verb = _action_verb(action_str).lower()
    return any(verb.startswith(p) for p in WAIT_ACTION_PREFIXES)


def _infer_meta_from_filename(path: Path) -> Dict[str, str]:
    m = _FILENAME_RE.match(path.name)
    if not m:
        return {"utc_start": "", "map_slug": "unknown", "player_side": "unknown"}
    raw_utc = m.group("utc")
    try:
        dt = datetime.strptime(raw_utc, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        utc_iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        utc_iso = raw_utc
    return {
        "utc_start": utc_iso,
        "map_slug": m.group("map").lower(),
        "player_side": m.group("side").lower(),
    }


def _build_fallback_summary(ticks: Sequence[Dict[str, Any]], *, truncated: bool) -> Dict[str, Any]:
    nn_vals = [t["nn_ms"] for t in ticks]
    ex_vals = [t["exec_ms"] for t in ticks]
    hist = Counter(_action_verb(t["action_str"]) for t in ticks)
    last = ticks[-1] if ticks else None
    return {
        "record_type": "summary",
        "utc_end": "",
        "exit_reason": "truncated_or_f9_kill" if truncated else "missing_summary",
        "total_ticks": len(ticks),
        "nn_ms_p50": _percentile(nn_vals, 50.0),
        "nn_ms_p99": _percentile(nn_vals, 99.0),
        "exec_ms_p50": _percentile(ex_vals, 50.0),
        "exec_ms_p99": _percentile(ex_vals, 99.0),
        "exec_ok_count": sum(1 for t in ticks if t["exec_ok"]),
        "rollback_count": sum(1 for t in ticks if t["rolled_back"]),
        "hover_nudge_count": sum(1 for t in ticks if t["hover_nudged"]),
        "action_histogram": dict(sorted(hist.items())),
        "final_round": int(last["round"]) if last else 1,
        "final_lives_p0": int(last["lives_p0"]) if last else 150,
        "final_lives_p1": int(last["lives_p1"]) if last else 150,
        "final_cash": float(last["cash"]) if last else 0.0,
        "final_eco": float(last["eco"]) if last else 0.0,
        "elapsed_s": float(last["elapsed_s"]) if last else 0.0,
        "synthesized": True,
    }


def parse_match_log(path: Path) -> Dict[str, Any]:
    """
    Robustly parse one `match_*.jsonl` file.
    Survives truncated/F9-killed files without a summary footer or with a partial last line.
    """
    path = Path(path)
    inferred = _infer_meta_from_filename(path)

    header: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None
    ticks: List[Dict[str, Any]] = []
    malformed_lines: List[Dict[str, Any]] = []
    unknown_records = 0

    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {
            "file": str(path),
            "filename": path.name,
            "read_error": str(exc),
            "header": {
                "record_type": "header",
                "utc_start": inferred["utc_start"],
                "map_slug": inferred["map_slug"],
                "player_side": inferred["player_side"],
                "active_member": "unknown",
                "mode": "unknown",
                "control": "unknown",
                "sampling_mode": "unknown",
            },
            "ticks": [],
            "summary": _build_fallback_summary([], truncated=True),
            "missing_header": True,
            "missing_summary": True,
            "truncated": True,
            "malformed_lines": [],
            "unknown_records": 0,
        }

    for lineno, raw in enumerate(raw_lines, start=1):
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            malformed_lines.append(
                {
                    "line": lineno,
                    "error": str(exc),
                    "snippet": s[:120],
                }
            )
            continue

        if not isinstance(obj, dict):
            malformed_lines.append(
                {
                    "line": lineno,
                    "error": "JSON record is not an object",
                    "snippet": s[:120],
                }
            )
            continue

        rtype = str(obj.get("record_type", "")).strip().lower()
        if rtype == "header":
            if header is None:
                header = dict(obj)
        elif rtype == "tick":
            tick_rec = {
                "tick_idx": _safe_int(obj.get("tick_idx"), len(ticks)),
                "elapsed_s": _safe_float(obj.get("elapsed_s"), 0.0),
                "round": _safe_int(obj.get("round"), 1),
                "cash": _safe_float(obj.get("cash"), 0.0),
                "lives_p0": _safe_int(obj.get("lives_p0"), 0),
                "lives_p1": _safe_int(obj.get("lives_p1"), 0),
                "eco": _safe_float(obj.get("eco"), 0.0),
                "n_own_towers": _safe_int(obj.get("n_own_towers"), 0),
                "n_opp_towers": _safe_int(obj.get("n_opp_towers"), 0),
                "n_self_ai_bloons": _safe_int(obj.get("n_self_ai_bloons"), 0),
                "n_self_sent_bloons": _safe_int(obj.get("n_self_sent_bloons"), 0),
                "action_str": str(obj.get("action_str") or ""),
                "act_type": _safe_int(obj.get("act_type"), 0),
                "value_est": _safe_float(obj.get("value_est"), 0.0),
                "nn_ms": max(0.0, _safe_float(obj.get("nn_ms"), 0.0)),
                "exec_ms": max(0.0, _safe_float(obj.get("exec_ms"), 0.0)),
                "exec_ok": _safe_bool(obj.get("exec_ok"), False),
                "rolled_back": _safe_bool(obj.get("rolled_back"), False),
                "hover_nudged": _safe_bool(obj.get("hover_nudged"), False),
                "active_member": str(obj.get("active_member") or ""),
            }
            ticks.append(tick_rec)
        elif rtype == "summary":
            summary = dict(obj)
            summary["synthesized"] = False
        else:
            unknown_records += 1

    missing_header = header is None
    if header is None:
        tick_member = next((t["active_member"] for t in ticks if t["active_member"]), "unknown")
        header = {
            "record_type": "header",
            "schema_version": 1,
            "utc_start": inferred["utc_start"],
            "router_path": "",
            "map_slug": inferred["map_slug"],
            "map_confidence": 0.0,
            "player_side": inferred["player_side"],
            "deterministic": False,
            "sampling_mode": "unknown",
            "active_member": tick_member,
            "active_route": "",
            "mode": "unknown",
            "control": "live",
            "arch": "unknown",
            "synthesized": True,
        }
    else:
        header.setdefault("map_slug", inferred["map_slug"])
        header.setdefault("player_side", inferred["player_side"])
        header.setdefault("utc_start", inferred["utc_start"])
        if not header.get("active_member"):
            header["active_member"] = next((t["active_member"] for t in ticks if t["active_member"]), "unknown")
        header.setdefault("mode", "unknown")
        header.setdefault("control", "live")
        header.setdefault("sampling_mode", "deterministic" if header.get("deterministic") else "stochastic")
        header["synthesized"] = False

    missing_summary = summary is None
    truncated = bool(missing_summary or malformed_lines)
    if summary is None:
        summary = _build_fallback_summary(ticks, truncated=truncated)

    return {
        "file": str(path),
        "filename": path.name,
        "read_error": None,
        "header": header,
        "ticks": ticks,
        "summary": summary,
        "missing_header": missing_header,
        "missing_summary": missing_summary,
        "truncated": truncated,
        "malformed_lines": malformed_lines,
        "unknown_records": unknown_records,
    }


def _detect_ocr_anomalies(
    ticks: Sequence[Dict[str, Any]],
    *,
    mode: str,
    filename: str,
    cash_jump_threshold: float,
) -> Tuple[List[Dict[str, Any]], set[int], Optional[Dict[str, Any]]]:
    """
    Detect OCR and perception anomalies across ticks.
    Returns (anomalies, glitch_zero_indices, first_real_leak_info).
    """
    anomalies: List[Dict[str, Any]] = []
    n = len(ticks)
    if n == 0:
        return anomalies, set(), None

    # Precompute whether a lives_p0 == 0 tick is followed by any later tick with lives_p0 > 0
    # (which proves the 0 reading was a transient OCR glitch rather than true death).
    has_later_positive_lives = [False] * n
    seen_pos = False
    for i in range(n - 1, -1, -1):
        has_later_positive_lives[i] = seen_pos
        if ticks[i]["lives_p0"] > 0:
            seen_pos = True

    glitch_zero_indices: set[int] = set()
    first_real_leak: Optional[Dict[str, Any]] = None
    zero_bloon_streak = 0

    for i, t in enumerate(ticks):
        bloons_total = t["n_self_ai_bloons"] + t["n_self_sent_bloons"]
        prev_zero_streak = zero_bloon_streak
        if bloons_total == 0:
            zero_bloon_streak += 1
        else:
            zero_bloon_streak = 0

        # 1. Negative cash
        if t["cash"] < 0.0:
            anomalies.append(
                {
                    "type": "negative_cash",
                    "severity": "high",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Negative cash OCR reading: ${t['cash']:,.1f}",
                    "value": t["cash"],
                }
            )

        # 2. Invalid round <= 0
        if t["round"] <= 0:
            anomalies.append(
                {
                    "type": "invalid_round",
                    "severity": "medium",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Non-positive round number: R{t['round']}",
                    "value": t["round"],
                }
            )

        # 3. Practice mode phantom opponent towers or impossible early opp tower count
        if mode == "practice" and t["n_opp_towers"] > 0:
            anomalies.append(
                {
                    "type": "opp_towers_spike",
                    "severity": "medium",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Phantom opponent towers in practice mode: n_opp_towers={t['n_opp_towers']}",
                    "value": t["n_opp_towers"],
                }
            )
        elif t["round"] <= 2 and t["n_opp_towers"] >= 6:
            anomalies.append(
                {
                    "type": "opp_towers_spike",
                    "severity": "medium",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Suspiciously high early opponent towers on R{t['round']}: n_opp_towers={t['n_opp_towers']}",
                    "value": t["n_opp_towers"],
                }
            )

        if i == 0:
            continue

        prev = ticks[i - 1]

        # 4. Sudden impossible cash jump (> +$25k)
        cash_delta = t["cash"] - prev["cash"]
        if cash_delta > cash_jump_threshold:
            anomalies.append(
                {
                    "type": "cash_jump",
                    "severity": "high",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": (
                        f"Impossible single-tick cash jump: ${prev['cash']:,.1f} -> "
                        f"${t['cash']:,.1f} (+${cash_delta:,.1f})"
                    ),
                    "delta": round(cash_delta, 1),
                }
            )

        # 5. Round regression
        if t["round"] < prev["round"]:
            anomalies.append(
                {
                    "type": "round_regression",
                    "severity": "high",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Round regressed R{prev['round']} -> R{t['round']}",
                    "prev_round": prev["round"],
                    "cur_round": t["round"],
                }
            )

        # 6. Suspicious n_opp_towers single-tick spike
        opp_delta = t["n_opp_towers"] - prev["n_opp_towers"]
        if opp_delta >= 4:
            anomalies.append(
                {
                    "type": "opp_towers_spike",
                    "severity": "medium",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": (
                        f"Suspicious n_opp_towers single-tick jump: "
                        f"{prev['n_opp_towers']} -> {t['n_opp_towers']} (+{opp_delta})"
                    ),
                    "delta": opp_delta,
                }
            )

        # 7. lives_p0 drops, transient 0 glitches, and impossible rebounds
        prev_l0 = prev["lives_p0"]
        cur_l0 = t["lives_p0"]
        l0_delta = cur_l0 - prev_l0

        if cur_l0 <= 0 and prev_l0 > 0 and has_later_positive_lives[i]:
            glitch_zero_indices.add(i)
            anomalies.append(
                {
                    "type": "lives_zero_glitch",
                    "severity": "high",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Transient lives_p0=0 OCR glitch ({prev_l0} -> {cur_l0}, recovers later)",
                    "prev_lives": prev_l0,
                    "cur_lives": cur_l0,
                }
            )
        elif cur_l0 <= 0 and prev_l0 <= 0 and has_later_positive_lives[i]:
            glitch_zero_indices.add(i)
        elif l0_delta > 0 and prev_l0 > 0 and (i - 1) not in glitch_zero_indices:
            anomalies.append(
                {
                    "type": "lives_increase_glitch",
                    "severity": "medium",
                    "file": filename,
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "detail": f"Impossible lives_p0 increase ({prev_l0} -> {cur_l0})",
                    "prev_lives": prev_l0,
                    "cur_lives": cur_l0,
                }
            )
        elif l0_delta < 0 and (i - 1) not in glitch_zero_indices:
            # Check if this is a 1-tick partial dip that immediately rebounds to prev_l0
            is_transient_dip = (
                i + 1 < n and ticks[i + 1]["lives_p0"] >= prev_l0 and cur_l0 > 0
            )
            if is_transient_dip:
                anomalies.append(
                    {
                        "type": "lives_dip_glitch",
                        "severity": "medium",
                        "file": filename,
                        "tick_idx": t["tick_idx"],
                        "elapsed_s": t["elapsed_s"],
                        "round": t["round"],
                        "detail": (
                            f"Transient lives_p0 OCR dip ({prev_l0} -> {cur_l0} -> "
                            f"{ticks[i + 1]['lives_p0']})"
                        ),
                        "prev_lives": prev_l0,
                        "cur_lives": cur_l0,
                    }
                )
            else:
                # Real leak!
                drop_amt = prev_l0 - cur_l0
                if first_real_leak is None:
                    first_real_leak = {
                        "tick_idx": t["tick_idx"],
                        "elapsed_s": t["elapsed_s"],
                        "round": t["round"],
                        "prev_lives": prev_l0,
                        "cur_lives": cur_l0,
                        "drop": drop_amt,
                    }
                if drop_amt >= 10 or cur_l0 <= 0:
                    anomalies.append(
                        {
                            "type": "lives_sudden_drop",
                            "severity": "high" if cur_l0 <= 0 or drop_amt >= 30 else "info",
                            "file": filename,
                            "tick_idx": t["tick_idx"],
                            "elapsed_s": t["elapsed_s"],
                            "round": t["round"],
                            "detail": (
                                f"Real leak at t={t['elapsed_s']:.1f}s (R{t['round']}): "
                                f"lives_p0 {prev_l0} -> {cur_l0} (-{drop_amt})"
                            ),
                            "prev_lives": prev_l0,
                            "cur_lives": cur_l0,
                            "drop": drop_amt,
                        }
                    )

                # 8. Zero-bloon stretch during active leak
                if bloons_total == 0 and prev_zero_streak >= 1:
                    anomalies.append(
                        {
                            "type": "zero_bloons_during_leak",
                            "severity": "high",
                            "file": filename,
                            "tick_idx": t["tick_idx"],
                            "elapsed_s": t["elapsed_s"],
                            "round": t["round"],
                            "detail": (
                                f"Active leak (-{drop_amt} lives, {prev_l0}->{cur_l0}) during "
                                f"{zero_bloon_streak}-tick zero-bloon stretch (AI=0, sent=0)"
                            ),
                            "zero_bloon_streak": zero_bloon_streak,
                            "drop": drop_amt,
                        }
                    )

    return anomalies, glitch_zero_indices, first_real_leak


def _classify_outcome_and_death(
    ticks: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
    *,
    mode: str,
    missing_summary: bool,
    glitch_zero_indices: set[int],
    latency_budget_ms: float,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Determine match outcome (`win`, `loss`, `incomplete`) and build death forensics
    (last 10 awake decision ticks before death + value_est cliff + failure bucket).
    """
    exit_reason = str(summary.get("exit_reason") or "").strip().lower()
    final_l0 = _safe_int(summary.get("final_lives_p0"), ticks[-1]["lives_p0"] if ticks else 150)
    final_l1 = _safe_int(summary.get("final_lives_p1"), ticks[-1]["lives_p1"] if ticks else 150)

    if not ticks:
        if final_l0 <= 0 or "loss" in exit_reason or "defeat" in exit_reason:
            return "loss", None
        if "win" in exit_reason or "victory" in exit_reason:
            return "win", None
        return "incomplete", None

    # Find first true (non-glitch) death tick where lives_p0 <= 0
    death_idx: Optional[int] = None
    for i, t in enumerate(ticks):
        if t["lives_p0"] <= 0 and i not in glitch_zero_indices:
            death_idx = i
            break

    # Detect steep final life drop even if logger stopped a tick before 0
    tail_start = max(0, len(ticks) - 6)
    tail_lives = [
        ticks[i]["lives_p0"]
        for i in range(tail_start, len(ticks))
        if i not in glitch_zero_indices
    ]
    steep_final_drop = False
    tail_drop_amount = 0
    if len(tail_lives) >= 2:
        peak_tail = max(tail_lives[:-1])
        end_tail = tail_lives[-1]
        tail_drop_amount = peak_tail - end_tail
        if (tail_drop_amount >= 30 and end_tail <= 30) or (tail_drop_amount >= 50 and end_tail < 100):
            steep_final_drop = True

    is_loss = (
        death_idx is not None
        or final_l0 <= 0
        or steep_final_drop
        or ("loss" in exit_reason)
        or ("defeat" in exit_reason)
    )

    if not is_loss:
        if "win" in exit_reason or "victory" in exit_reason:
            return "win", None
        if mode != "practice" and final_l1 <= 0:
            return "win", None
        if missing_summary or any(
            tok in exit_reason for tok in ("truncat", "kill", "f9", "abort", "interrupt", "error")
        ):
            return "incomplete", None
        if exit_reason in {"match_ended", "normal"} and final_l0 > 0:
            if mode == "practice" or final_l1 < final_l0:
                return "win", None
        return "incomplete", None

    # Loss forensics: last 10 awake ticks up to death_idx (or end of match)
    anchor_idx = death_idx if death_idx is not None else (len(ticks) - 1)
    win_start = max(0, anchor_idx - 9)
    window = ticks[win_start : anchor_idx + 1]

    death_tick = ticks[anchor_idx]
    death_round = int(death_tick["round"])

    # Value estimate cliff inside death window (and compared to earlier peak)
    vals_win = [t["value_est"] for t in window]
    win_val_peak = max(vals_win) if vals_win else 0.0
    win_val_end = vals_win[-1] if vals_win else 0.0
    overall_val_peak = max(t["value_est"] for t in ticks[: anchor_idx + 1])

    max_step_drop = 0.0
    cliff_tick_idx: Optional[int] = None
    cliff_round: Optional[int] = None
    for j in range(1, len(window)):
        dv = window[j - 1]["value_est"] - window[j]["value_est"]
        if dv > max_step_drop:
            max_step_drop = dv
            cliff_tick_idx = window[j]["tick_idx"]
            cliff_round = window[j]["round"]

    # Execution/rollback stall indicators inside the death window
    win_active = [t for t in window if not _is_wait_action(t["act_type"], t["action_str"])]
    win_rollbacks = sum(1 for t in window if t["rolled_back"])
    win_exec_fails = sum(1 for t in win_active if not t["exec_ok"])
    win_hover_nudges = sum(1 for t in window if t["hover_nudged"])
    win_budget_breaches = sum(
        1 for t in window if (t["nn_ms"] + t["exec_ms"]) > latency_budget_ms
    )

    active_fail_rate_win = (win_exec_fails / len(win_active)) if win_active else 0.0

    is_exec_stall = (
        win_rollbacks >= 3
        or win_exec_fails >= 3
        or (win_rollbacks >= 2 and win_exec_fails >= 2)
        or (len(win_active) >= 2 and win_rollbacks >= 2 and active_fail_rate_win >= 0.5)
    )

    if is_exec_stall:
        failure_bucket = "exec/rollback stall"
    elif death_round <= 11:
        failure_bucket = "R1-R11 early leak"
    elif death_round <= 17:
        failure_bucket = "R12-R16 rush/camo/lead"
    elif death_round <= 24:
        failure_bucket = "R18-R24 MOAB/BFB/ZOMG"
    else:
        failure_bucket = "R25+ late-game"

    contributing_factors: List[str] = []
    if win_rollbacks > 0:
        contributing_factors.append(f"rollbacks_in_death_window={win_rollbacks}")
    if win_exec_fails > 0:
        contributing_factors.append(f"exec_fails_in_death_window={win_exec_fails}")
    if win_hover_nudges > 0:
        contributing_factors.append(f"hover_nudges_in_death_window={win_hover_nudges}")
    if win_budget_breaches > 0:
        contributing_factors.append(f"latency_breaches_in_death_window={win_budget_breaches}")
    if death_tick["cash"] >= 1500.0:
        contributing_factors.append(f"unspent_cash_at_death=${death_tick['cash']:,.0f}")
    if max_step_drop >= 0.25:
        contributing_factors.append(
            f"value_cliff=-{max_step_drop:.3f}@tick{cliff_tick_idx}(R{cliff_round})"
        )

    timeline = [
        {
            "tick_idx": t["tick_idx"],
            "elapsed_s": t["elapsed_s"],
            "round": t["round"],
            "cash": t["cash"],
            "lives_p0": t["lives_p0"],
            "lives_p1": t["lives_p1"],
            "eco": t["eco"],
            "n_own_towers": t["n_own_towers"],
            "n_opp_towers": t["n_opp_towers"],
            "n_self_ai_bloons": t["n_self_ai_bloons"],
            "n_self_sent_bloons": t["n_self_sent_bloons"],
            "action_str": t["action_str"],
            "act_type": t["act_type"],
            "value_est": t["value_est"],
            "nn_ms": t["nn_ms"],
            "exec_ms": t["exec_ms"],
            "exec_ok": t["exec_ok"],
            "rolled_back": t["rolled_back"],
            "hover_nudged": t["hover_nudged"],
        }
        for t in window
    ]

    forensics = {
        "death_tick_idx": death_tick["tick_idx"],
        "death_elapsed_s": death_tick["elapsed_s"],
        "death_round": death_round,
        "final_lives_p0": death_tick["lives_p0"],
        "final_cash": death_tick["cash"],
        "steep_final_drop": steep_final_drop,
        "tail_drop_amount": tail_drop_amount,
        "failure_bucket": failure_bucket,
        "contributing_factors": contributing_factors,
        "value_est_cliff": {
            "match_peak": round(overall_val_peak, 4),
            "window_peak": round(win_val_peak, 4),
            "final": round(win_val_end, 4),
            "window_drop": round(win_val_peak - win_val_end, 4),
            "max_single_step_drop": round(max_step_drop, 4),
            "cliff_tick_idx": cliff_tick_idx,
            "cliff_round": cliff_round,
        },
        "window_stats": {
            "ticks": len(window),
            "active_actions": len(win_active),
            "exec_fails": win_exec_fails,
            "rollbacks": win_rollbacks,
            "hover_nudges": win_hover_nudges,
            "budget_breaches": win_budget_breaches,
        },
        "last_10_ticks": timeline,
    }
    return "loss", forensics


def analyze_match(
    parsed: Dict[str, Any],
    *,
    latency_budget_ms: float = DEFAULT_LATENCY_BUDGET_MS,
    cash_jump_threshold: float = DEFAULT_CASH_JUMP_THRESHOLD,
) -> Dict[str, Any]:
    """Run all diagnostic detectors on one parsed match record."""
    header = parsed["header"]
    ticks: List[Dict[str, Any]] = parsed["ticks"]
    summary = parsed["summary"]
    filename = parsed["filename"]

    map_slug = str(header.get("map_slug") or "unknown")
    player_side = str(header.get("player_side") or "unknown")
    mode = str(header.get("mode") or "unknown").lower()
    control = str(header.get("control") or "live").lower()

    # Determine primary active_member from ticks (falling back to header)
    member_counts = Counter(t["active_member"] for t in ticks if t["active_member"])
    if member_counts:
        active_member = member_counts.most_common(1)[0][0]
    else:
        active_member = str(header.get("active_member") or "unknown")

    nn_vals = [t["nn_ms"] for t in ticks]
    ex_vals = [t["exec_ms"] for t in ticks]
    ex_pos_vals = [t["exec_ms"] for t in ticks if t["exec_ms"] > 0.0]
    tot_vals = [t["nn_ms"] + t["exec_ms"] for t in ticks]

    # Budget breaches (> latency_budget_ms)
    breach_ticks = []
    breach_by_action: Dict[str, Dict[str, Any]] = {}
    for t in ticks:
        tot = t["nn_ms"] + t["exec_ms"]
        if tot > latency_budget_ms:
            breach_ticks.append(
                {
                    "tick_idx": t["tick_idx"],
                    "elapsed_s": t["elapsed_s"],
                    "round": t["round"],
                    "action_str": t["action_str"],
                    "nn_ms": t["nn_ms"],
                    "exec_ms": t["exec_ms"],
                    "total_ms": round(tot, 3),
                }
            )
            key = t["action_str"] or "unknown"
            entry = breach_by_action.setdefault(
                key,
                {"action_str": key, "count": 0, "max_total_ms": 0.0, "sum_nn_ms": 0.0, "sum_exec_ms": 0.0},
            )
            entry["count"] += 1
            entry["max_total_ms"] = max(entry["max_total_ms"], round(tot, 3))
            entry["sum_nn_ms"] += t["nn_ms"]
            entry["sum_exec_ms"] += t["exec_ms"]

    top_breach_actions = sorted(
        (
            {
                "action_str": v["action_str"],
                "count": v["count"],
                "max_total_ms": v["max_total_ms"],
                "avg_nn_ms": round(v["sum_nn_ms"] / v["count"], 2),
                "avg_exec_ms": round(v["sum_exec_ms"] / v["count"], 2),
            }
            for v in breach_by_action.values()
        ),
        key=lambda x: (-x["count"], -x["max_total_ms"]),
    )

    # Execution & placement reliability
    active_ticks = [t for t in ticks if not _is_wait_action(t["act_type"], t["action_str"])]
    n_ticks = len(ticks)
    n_active = len(active_ticks)
    exec_ok_active = sum(1 for t in active_ticks if t["exec_ok"])
    rollback_total = sum(1 for t in ticks if t["rolled_back"])
    hover_nudge_total = sum(1 for t in ticks if t["hover_nudged"])

    is_dry_run_only = (
        control in {"dry-run", "advisor", "offline"}
        and exec_ok_active == 0
        and rollback_total == 0
        and hover_nudge_total == 0
        and (not ex_pos_vals)
    )

    exec_fail_active = 0 if is_dry_run_only else (n_active - exec_ok_active)

    action_reliability: Dict[str, Dict[str, Any]] = {}
    for t in ticks:
        is_active = not _is_wait_action(t["act_type"], t["action_str"])
        if not is_active and not t["rolled_back"] and not t["hover_nudged"]:
            continue
        astr = t["action_str"] or "unknown"
        rec = action_reliability.setdefault(
            astr,
            {
                "map_slug": map_slug,
                "player_side": player_side,
                "action_str": astr,
                "attempts": 0,
                "exec_ok": 0,
                "exec_fail": 0,
                "rolled_back": 0,
                "hover_nudged": 0,
                "max_exec_ms": 0.0,
            },
        )
        rec["attempts"] += 1
        if t["exec_ok"]:
            rec["exec_ok"] += 1
        elif is_active and not is_dry_run_only:
            rec["exec_fail"] += 1
        if t["rolled_back"]:
            rec["rolled_back"] += 1
        if t["hover_nudged"]:
            rec["hover_nudged"] += 1
        rec["max_exec_ms"] = max(rec["max_exec_ms"], round(t["exec_ms"], 3))

    # OCR & perception anomalies
    ocr_anomalies, glitch_zero_indices, first_real_leak = _detect_ocr_anomalies(
        ticks,
        mode=mode,
        filename=filename,
        cash_jump_threshold=cash_jump_threshold,
    )

    # Outcome & death forensics
    outcome, death_forensics = _classify_outcome_and_death(
        ticks,
        summary,
        mode=mode,
        missing_summary=parsed["missing_summary"],
        glitch_zero_indices=glitch_zero_indices,
        latency_budget_ms=latency_budget_ms,
    )

    return {
        "file": parsed["file"],
        "filename": filename,
        "read_error": parsed["read_error"],
        "utc_start": header.get("utc_start", ""),
        "map_slug": map_slug,
        "map_confidence": _safe_float(header.get("map_confidence"), 0.0),
        "player_side": player_side,
        "mode": mode,
        "control": control,
        "is_dry_run_only": is_dry_run_only,
        "sampling_mode": str(header.get("sampling_mode") or "unknown"),
        "active_member": active_member,
        "active_route": str(header.get("active_route") or ""),
        "missing_header": parsed["missing_header"],
        "missing_summary": parsed["missing_summary"],
        "truncated": parsed["truncated"],
        "malformed_line_count": len(parsed["malformed_lines"]),
        "malformed_lines": parsed["malformed_lines"],
        "exit_reason": str(summary.get("exit_reason") or "unknown"),
        "summary_synthesized": bool(summary.get("synthesized", False)),
        "outcome": outcome,
        "total_ticks": n_ticks,
        "active_actions": n_active,
        "final_round": _safe_int(summary.get("final_round"), ticks[-1]["round"] if ticks else 1),
        "final_lives_p0": _safe_int(summary.get("final_lives_p0"), ticks[-1]["lives_p0"] if ticks else 150),
        "final_lives_p1": _safe_int(summary.get("final_lives_p1"), ticks[-1]["lives_p1"] if ticks else 150),
        "final_cash": _safe_float(summary.get("final_cash"), ticks[-1]["cash"] if ticks else 0.0),
        "final_eco": _safe_float(summary.get("final_eco"), ticks[-1]["eco"] if ticks else 0.0),
        "elapsed_s": _safe_float(summary.get("elapsed_s"), ticks[-1]["elapsed_s"] if ticks else 0.0),
        "first_real_leak": first_real_leak,
        "latency": {
            "nn_ms": _latency_stats(nn_vals),
            "exec_ms": _latency_stats(ex_vals),
            "exec_ms_nonzero": _latency_stats(ex_pos_vals),
            "total_ms": _latency_stats(tot_vals),
            "budget_ms": latency_budget_ms,
            "budget_breach_count": len(breach_ticks),
            "budget_breach_rate": round(len(breach_ticks) / n_ticks, 4) if n_ticks else 0.0,
            "top_breach_actions": top_breach_actions[:10],
            "breach_ticks": breach_ticks[:20],
        },
        "execution": {
            "active_actions": n_active,
            "exec_ok_count": exec_ok_active,
            "exec_fail_count": exec_fail_active,
            "exec_fail_rate": round(exec_fail_active / n_active, 4) if n_active else 0.0,
            "rollback_count": rollback_total,
            "rollback_rate_all_ticks": round(rollback_total / n_ticks, 4) if n_ticks else 0.0,
            "rollback_rate_active": round(rollback_total / n_active, 4) if n_active else 0.0,
            "hover_nudge_count": hover_nudge_total,
            "hover_nudge_rate_all_ticks": round(hover_nudge_total / n_ticks, 4) if n_ticks else 0.0,
            "hover_nudge_rate_active": round(hover_nudge_total / n_active, 4) if n_active else 0.0,
            "by_action": list(action_reliability.values()),
        },
        "ocr_anomalies": ocr_anomalies,
        "ocr_anomaly_counts": dict(sorted(Counter(a["type"] for a in ocr_anomalies).items())),
        "death_forensics": death_forensics,
    }


def _aggregate_rollup(
    matches: Sequence[Dict[str, Any]],
    parsed_by_file: Dict[str, Dict[str, Any]],
    key_fn,
    *,
    latency_budget_ms: float,
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in matches:
        groups[str(key_fn(m) or "unknown")].append(m)

    out: Dict[str, Dict[str, Any]] = {}
    for k in sorted(groups.keys()):
        ms = groups[k]
        nn_all: List[float] = []
        ex_all: List[float] = []
        ex_nz: List[float] = []
        tot_all: List[float] = []
        for m in ms:
            for t in parsed_by_file[m["file"]]["ticks"]:
                nn_all.append(t["nn_ms"])
                ex_all.append(t["exec_ms"])
                if t["exec_ms"] > 0.0:
                    ex_nz.append(t["exec_ms"])
                tot_all.append(t["nn_ms"] + t["exec_ms"])

        wins = sum(1 for m in ms if m["outcome"] == "win")
        losses = sum(1 for m in ms if m["outcome"] == "loss")
        incomplete = sum(1 for m in ms if m["outcome"] == "incomplete")
        decisive = wins + losses
        tot_ticks = sum(m["total_ticks"] for m in ms)
        tot_active = sum(m["execution"]["active_actions"] for m in ms)
        tot_exec_fail = sum(m["execution"]["exec_fail_count"] for m in ms)
        tot_rb = sum(m["execution"]["rollback_count"] for m in ms)
        tot_nudge = sum(m["execution"]["hover_nudge_count"] for m in ms)
        tot_breaches = sum(m["latency"]["budget_breach_count"] for m in ms)
        tot_anoms = sum(len(m["ocr_anomalies"]) for m in ms)
        buckets = Counter(
            m["death_forensics"]["failure_bucket"]
            for m in ms
            if m["death_forensics"] is not None
        )

        out[k] = {
            "matches": len(ms),
            "wins": wins,
            "losses": losses,
            "incomplete": incomplete,
            "win_rate": round(wins / decisive, 4) if decisive > 0 else None,
            "total_ticks": tot_ticks,
            "active_actions": tot_active,
            "avg_final_round": round(sum(m["final_round"] for m in ms) / len(ms), 2) if ms else 0.0,
            "nn_ms": _latency_stats(nn_all),
            "exec_ms": _latency_stats(ex_all),
            "exec_ms_nonzero": _latency_stats(ex_nz),
            "total_ms": _latency_stats(tot_all),
            "budget_ms": latency_budget_ms,
            "budget_breach_count": tot_breaches,
            "exec_fail_count": tot_exec_fail,
            "exec_fail_rate": round(tot_exec_fail / tot_active, 4) if tot_active else 0.0,
            "rollback_count": tot_rb,
            "rollback_rate_active": round(tot_rb / tot_active, 4) if tot_active else 0.0,
            "hover_nudge_count": tot_nudge,
            "hover_nudge_rate_active": round(tot_nudge / tot_active, 4) if tot_active else 0.0,
            "ocr_anomaly_count": tot_anoms,
            "failure_buckets": dict(sorted(buckets.items())),
        }
    return out


def _build_actionable_fixes(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rank concrete, actionable engineering fixes from all detected issues."""
    fixes: List[Dict[str, Any]] = []
    matches = report["matches"]
    if not matches:
        return fixes

    # 1. Execution & placement hotspots by (map_slug, player_side, action_str)
    for row in report["execution_reliability"]["hotspots"][:5]:
        if row["exec_fail"] > 0 or row["rolled_back"] > 0:
            sev = "P0" if (row["rolled_back"] >= 2 or row["exec_fail_rate"] >= 0.5) else "P1"
            fixes.append(
                {
                    "priority": sev,
                    "category": "execution_placement",
                    "title": (
                        f"Fix failed/rolled-back action `{row['action_str']}` on "
                        f"`{row['map_slug']}` ({row['player_side']} side)"
                    ),
                    "evidence": (
                        f"{row['exec_fail']}/{row['attempts']} exec_ok=False "
                        f"({row['exec_fail_rate']*100:.1f}%), {row['rolled_back']} rollbacks, "
                        f"{row['hover_nudged']} hover-nudges"
                    ),
                    "recommendation": (
                        "Verify map candidate coordinates / UI button hitbox in "
                        f"`btdb_live/maps/{row['map_slug']}.json` and executor click timing for "
                        f"{row['player_side']}-side layout."
                    ),
                }
            )
        elif row["hover_nudged"] > 0:
            fixes.append(
                {
                    "priority": "P2",
                    "category": "hover_nudge",
                    "title": (
                        f"Refine hover-nudged spot `{row['action_str']}` on "
                        f"`{row['map_slug']}` ({row['player_side']} side)"
                    ),
                    "evidence": (
                        f"{row['hover_nudged']}/{row['attempts']} placements required hover-nudge "
                        f"({row['hover_nudge_rate']*100:.1f}%)"
                    ),
                    "recommendation": (
                        "Shift the candidate anchor slightly away from track/border geometry so "
                        "first-try green placement succeeds without nudge latency."
                    ),
                }
            )

    # 2. Latency budget breaches (> 300ms)
    lat = report["latency"]
    if lat["budget_breach_count"] > 0:
        top_offenders = ", ".join(
            f"`{a['action_str']}` (n={a['count']}, max={a['max_total_ms']:.0f}ms)"
            for a in lat["top_breach_actions"][:3]
        )
        sev = "P0" if lat["budget_breach_rate"] >= 0.05 or lat["total_ms"]["p99"] > 500.0 else "P1"
        dominant = (
            "executor click/hover pipeline"
            if lat["exec_ms"]["max"] > lat["nn_ms"]["max"]
            else "NN inference"
        )
        fixes.append(
            {
                "priority": sev,
                "category": "latency",
                "title": (
                    f"Eliminate {lat['budget_breach_count']} tick budget breach(es) "
                    f"(>{lat['budget_ms']:.0f}ms, max={lat['total_ms']['max']:.0f}ms)"
                ),
                "evidence": (
                    f"nn_ms p99={lat['nn_ms']['p99']:.1f}ms (max {lat['nn_ms']['max']:.1f}ms), "
                    f"exec_ms p99={lat['exec_ms']['p99']:.1f}ms (max {lat['exec_ms']['max']:.1f}ms); "
                    f"top offenders: {top_offenders}"
                ),
                "recommendation": (
                    f"Profile {dominant} on the top offending actions; ensure placement hover-retry "
                    "caps stay bounded and GPU/CPU inference is not contended."
                ),
            }
        )

    # 3. OCR & perception anomalies
    anom_counts = report["ocr_perception"]["counts_by_type"]
    if anom_counts.get("cash_jump", 0) > 0 or anom_counts.get("negative_cash", 0) > 0:
        n_cash = anom_counts.get("cash_jump", 0) + anom_counts.get("negative_cash", 0)
        fixes.append(
            {
                "priority": "P0",
                "category": "ocr_cash",
                "title": f"Harden Cash OCR against {n_cash} impossible reading(s)",
                "evidence": (
                    f"cash_jump={anom_counts.get('cash_jump', 0)}, "
                    f"negative_cash={anom_counts.get('negative_cash', 0)}"
                ),
                "recommendation": (
                    "Inspect cash HUD ROI and add temporal median/delta sanity clamp in "
                    "`btdb_live/vision.py` / `state_tracker.py` to reject single-frame digit glitches."
                ),
            }
        )
    if anom_counts.get("lives_zero_glitch", 0) > 0 or anom_counts.get("lives_dip_glitch", 0) > 0:
        n_lg = anom_counts.get("lives_zero_glitch", 0) + anom_counts.get("lives_dip_glitch", 0)
        fixes.append(
            {
                "priority": "P0",
                "category": "ocr_lives",
                "title": f"Fix {n_lg} transient lives_p0 OCR glitch(es)",
                "evidence": (
                    f"lives_zero_glitch={anom_counts.get('lives_zero_glitch', 0)}, "
                    f"lives_dip_glitch={anom_counts.get('lives_dip_glitch', 0)}"
                ),
                "recommendation": (
                    "Verify left/right lives HUD ROI alignment and require 2-frame confirmation "
                    "before trusting a sudden drop to 0 lives."
                ),
            }
        )
    if anom_counts.get("zero_bloons_during_leak", 0) > 0:
        n_zb = anom_counts["zero_bloons_during_leak"]
        fixes.append(
            {
                "priority": "P0",
                "category": "perception_bloons",
                "title": f"Investigate {n_zb} zero-bloon stretch(es) during active leaks",
                "evidence": "Lives decreased while n_self_ai_bloons=0 and n_self_sent_bloons=0 for consecutive ticks.",
                "recommendation": (
                    "Check camo/lead/ceramic/MOAB HSV thresholds and track-mask coverage in "
                    "`btdb_live/vision.py` + `bloon_tracker.py` on the affected map(s)."
                ),
            }
        )
    if anom_counts.get("round_regression", 0) > 0:
        fixes.append(
            {
                "priority": "P1",
                "category": "ocr_round",
                "title": f"Guard against {anom_counts['round_regression']} round OCR regression(s)",
                "evidence": "Observed round number decreasing mid-match.",
                "recommendation": (
                    "Enforce monotonic round tracking in `state_tracker.py` unless a genuine "
                    "new-match reset is detected."
                ),
            }
        )
    if anom_counts.get("opp_towers_spike", 0) > 0:
        fixes.append(
            {
                "priority": "P1",
                "category": "perception_opp_towers",
                "title": f"Suppress {anom_counts['opp_towers_spike']} phantom n_opp_towers spike(s)",
                "evidence": "Sudden impossible single-tick jump or practice-mode opponent tower detections.",
                "recommendation": (
                    "Tighten opponent pitch crop / background subtraction in `extract_opp_towers` "
                    "so animations/projectiles are not counted as towers."
                ),
            }
        )

    # 4. Tactical failure buckets across losses
    bucket_counts = report["death_forensics"]["failure_bucket_counts"]
    for bucket, cnt in sorted(bucket_counts.items(), key=lambda kv: -kv[1]):
        if bucket == "exec/rollback stall":
            rec = "Fix placement/UI execution stalls before tuning policy weights—the agent died while clicks rolled back."
            prio = "P0"
        elif bucket == "R1-R11 early leak":
            rec = "Audit early Dart/Farm placement reliability, bloon-tracker accuracy on R1-R11, and early defense priority."
            prio = "P1"
        elif bucket == "R12-R16 rush/camo/lead":
            rec = "Review R12-R16 camo/lead/regen-rainbow defense timing, unspent cash at death, and bloon send detection."
            prio = "P1"
        elif bucket == "R18-R24 MOAB/BFB/ZOMG":
            rec = "Check MOAB/BFB/ZOMG classification, Ace/Fan-Club/GZ ability readiness, and bank/farm selling before death."
            prio = "P1"
        else:
            rec = "Review late-game R25+ eco/defense scaling and GZ micro/sell-rebuy execution latency."
            prio = "P2"
        fixes.append(
            {
                "priority": prio,
                "category": "tactical_loss",
                "title": f"Address `{bucket}` losses ({cnt} match{'es' if cnt != 1 else ''})",
                "evidence": f"{cnt}/{report['overview']['losses']} logged losses classified as `{bucket}`.",
                "recommendation": rec,
            }
        )

    # 5. Truncated / F9-killed matches
    n_trunc = report["overview"]["truncated_matches"]
    if n_trunc > 0:
        fixes.append(
            {
                "priority": "P2",
                "category": "telemetry_integrity",
                "title": f"Review {n_trunc} truncated / F9-killed match log(s)",
                "evidence": "Missing summary footer or partial final JSONL line (fallback summary metrics synthesized).",
                "recommendation": (
                    "Check if user aborted via F9 due to misclick/stuck loop; inspect final ticks "
                    "of truncated matches in the match table."
                ),
            }
        )

    prio_rank = {"P0": 0, "P1": 1, "P2": 2, "Info": 3}
    fixes.sort(key=lambda f: (prio_rank.get(f["priority"], 9), f["category"], f["title"]))
    for idx, f in enumerate(fixes, start=1):
        f["rank"] = idx
    return fixes


def analyze_matches(
    paths: Sequence[Path],
    *,
    latency_budget_ms: float = DEFAULT_LATENCY_BUDGET_MS,
    cash_jump_threshold: float = DEFAULT_CASH_JUMP_THRESHOLD,
) -> Dict[str, Any]:
    """Parse and analyze a collection of `match_*.jsonl` files into one unified report."""
    parsed_list = [parse_match_log(p) for p in paths]
    parsed_by_file = {p["file"]: p for p in parsed_list}
    matches = [
        analyze_match(
            p,
            latency_budget_ms=latency_budget_ms,
            cash_jump_threshold=cash_jump_threshold,
        )
        for p in parsed_list
    ]

    # Global latency rollup
    nn_all: List[float] = []
    ex_all: List[float] = []
    ex_nz: List[float] = []
    tot_all: List[float] = []
    breach_by_action: Dict[str, Dict[str, Any]] = {}
    total_breaches = 0

    for p in parsed_list:
        for t in p["ticks"]:
            nn_all.append(t["nn_ms"])
            ex_all.append(t["exec_ms"])
            if t["exec_ms"] > 0.0:
                ex_nz.append(t["exec_ms"])
            tot = t["nn_ms"] + t["exec_ms"]
            tot_all.append(tot)
            if tot > latency_budget_ms:
                total_breaches += 1
                key = t["action_str"] or "unknown"
                entry = breach_by_action.setdefault(
                    key,
                    {"action_str": key, "count": 0, "max_total_ms": 0.0, "sum_nn_ms": 0.0, "sum_exec_ms": 0.0},
                )
                entry["count"] += 1
                entry["max_total_ms"] = max(entry["max_total_ms"], round(tot, 3))
                entry["sum_nn_ms"] += t["nn_ms"]
                entry["sum_exec_ms"] += t["exec_ms"]

    top_breach_actions = sorted(
        (
            {
                "action_str": v["action_str"],
                "count": v["count"],
                "max_total_ms": v["max_total_ms"],
                "avg_nn_ms": round(v["sum_nn_ms"] / v["count"], 2),
                "avg_exec_ms": round(v["sum_exec_ms"] / v["count"], 2),
            }
            for v in breach_by_action.values()
        ),
        key=lambda x: (-x["count"], -x["max_total_ms"]),
    )

    # Global execution & placement reliability grouped by (map_slug, player_side, action_str)
    grouped_exec: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for m in matches:
        for row in m["execution"]["by_action"]:
            k = (row["map_slug"], row["player_side"], row["action_str"])
            agg = grouped_exec.setdefault(
                k,
                {
                    "map_slug": k[0],
                    "player_side": k[1],
                    "action_str": k[2],
                    "attempts": 0,
                    "exec_ok": 0,
                    "exec_fail": 0,
                    "rolled_back": 0,
                    "hover_nudged": 0,
                    "max_exec_ms": 0.0,
                },
            )
            agg["attempts"] += row["attempts"]
            agg["exec_ok"] += row["exec_ok"]
            agg["exec_fail"] += row["exec_fail"]
            agg["rolled_back"] += row["rolled_back"]
            agg["hover_nudged"] += row["hover_nudged"]
            agg["max_exec_ms"] = max(agg["max_exec_ms"], row["max_exec_ms"])

    grouped_exec_rows: List[Dict[str, Any]] = []
    for agg in grouped_exec.values():
        att = agg["attempts"]
        agg["exec_fail_rate"] = round(agg["exec_fail"] / att, 4) if att else 0.0
        agg["rollback_rate"] = round(agg["rolled_back"] / att, 4) if att else 0.0
        agg["hover_nudge_rate"] = round(agg["hover_nudged"] / att, 4) if att else 0.0
        grouped_exec_rows.append(agg)

    hotspots = sorted(
        (r for r in grouped_exec_rows if r["exec_fail"] > 0 or r["rolled_back"] > 0 or r["hover_nudged"] > 0),
        key=lambda r: (-(r["rolled_back"] * 3 + r["exec_fail"] * 2 + r["hover_nudged"]), -r["attempts"], r["action_str"]),
    )

    total_ticks = sum(m["total_ticks"] for m in matches)
    total_active = sum(m["execution"]["active_actions"] for m in matches)
    total_exec_ok = sum(m["execution"]["exec_ok_count"] for m in matches)
    total_exec_fail = sum(m["execution"]["exec_fail_count"] for m in matches)
    total_rollbacks = sum(m["execution"]["rollback_count"] for m in matches)
    total_hover_nudges = sum(m["execution"]["hover_nudge_count"] for m in matches)

    # Global OCR anomalies
    all_anomalies: List[Dict[str, Any]] = []
    for m in matches:
        all_anomalies.extend(m["ocr_anomalies"])
    anom_by_type = dict(sorted(Counter(a["type"] for a in all_anomalies).items()))

    # Global death forensics
    loss_cases = []
    bucket_counts: Counter = Counter()
    for m in matches:
        if m["death_forensics"] is not None:
            df = m["death_forensics"]
            bucket_counts[df["failure_bucket"]] += 1
            loss_cases.append(
                {
                    "filename": m["filename"],
                    "map_slug": m["map_slug"],
                    "player_side": m["player_side"],
                    "active_member": m["active_member"],
                    "mode": m["mode"],
                    **df,
                }
            )

    wins = sum(1 for m in matches if m["outcome"] == "win")
    losses = sum(1 for m in matches if m["outcome"] == "loss")
    incomplete = sum(1 for m in matches if m["outcome"] == "incomplete")
    decisive = wins + losses

    report: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "latency_budget_ms": latency_budget_ms,
            "cash_jump_threshold": cash_jump_threshold,
        },
        "overview": {
            "total_matches": len(matches),
            "wins": wins,
            "losses": losses,
            "incomplete": incomplete,
            "win_rate": round(wins / decisive, 4) if decisive > 0 else None,
            "truncated_matches": sum(1 for m in matches if m["truncated"]),
            "missing_summary_matches": sum(1 for m in matches if m["missing_summary"]),
            "malformed_line_total": sum(m["malformed_line_count"] for m in matches),
            "total_ticks": total_ticks,
            "active_actions": total_active,
            "avg_final_round": round(sum(m["final_round"] for m in matches) / len(matches), 2) if matches else 0.0,
        },
        "latency": {
            "nn_ms": _latency_stats(nn_all),
            "exec_ms": _latency_stats(ex_all),
            "exec_ms_nonzero": _latency_stats(ex_nz),
            "total_ms": _latency_stats(tot_all),
            "budget_ms": latency_budget_ms,
            "budget_breach_count": total_breaches,
            "budget_breach_rate": round(total_breaches / total_ticks, 4) if total_ticks else 0.0,
            "top_breach_actions": top_breach_actions[:15],
        },
        "execution_reliability": {
            "active_actions": total_active,
            "exec_ok_count": total_exec_ok,
            "exec_fail_count": total_exec_fail,
            "exec_fail_rate": round(total_exec_fail / total_active, 4) if total_active else 0.0,
            "rollback_count": total_rollbacks,
            "rollback_rate_all_ticks": round(total_rollbacks / total_ticks, 4) if total_ticks else 0.0,
            "rollback_rate_active": round(total_rollbacks / total_active, 4) if total_active else 0.0,
            "hover_nudge_count": total_hover_nudges,
            "hover_nudge_rate_all_ticks": round(total_hover_nudges / total_ticks, 4) if total_ticks else 0.0,
            "hover_nudge_rate_active": round(total_hover_nudges / total_active, 4) if total_active else 0.0,
            "hotspots": hotspots,
            "by_map_side_action": sorted(
                grouped_exec_rows, key=lambda r: (r["map_slug"], r["player_side"], -r["attempts"], r["action_str"])
            ),
        },
        "ocr_perception": {
            "total_anomalies": len(all_anomalies),
            "counts_by_type": anom_by_type,
            "anomalies": all_anomalies,
        },
        "death_forensics": {
            "total_losses_analyzed": len(loss_cases),
            "failure_bucket_counts": dict(sorted(bucket_counts.items())),
            "cases": loss_cases,
        },
        "rollups": {
            "by_map": _aggregate_rollup(
                matches, parsed_by_file, lambda m: m["map_slug"], latency_budget_ms=latency_budget_ms
            ),
            "by_player_side": _aggregate_rollup(
                matches, parsed_by_file, lambda m: m["player_side"], latency_budget_ms=latency_budget_ms
            ),
            "by_active_member": _aggregate_rollup(
                matches, parsed_by_file, lambda m: m["active_member"], latency_budget_ms=latency_budget_ms
            ),
        },
        "matches": matches,
    }
    report["actionable_fixes"] = _build_actionable_fixes(report)
    return report


def _fmt_pct(rate: Optional[float]) -> str:
    if rate is None:
        return "n/a"
    return f"{rate * 100.0:.1f}%"


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a crisp, human-readable Markdown diagnostic report."""
    ov = report["overview"]
    lines: List[str] = []
    lines.append("# Live Human-Match Diagnostic & Actionable Fix Report")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{report['generated_utc']}`")
    lines.append(
        f"- **Matches:** `{ov['total_matches']}` "
        f"(Wins: `{ov['wins']}`, Losses: `{ov['losses']}`, Incomplete/Truncated: `{ov['incomplete']}`, "
        f"Win Rate: `{_fmt_pct(ov['win_rate'])}`)"
    )
    lines.append(
        f"- **Ticks:** `{ov['total_ticks']}` awake ticks (`{ov['active_actions']}` active actions), "
        f"avg final round: `R{ov['avg_final_round']:.1f}`"
    )
    if ov["truncated_matches"] > 0:
        lines.append(
            f"- **Telemetry Integrity:** `{ov['truncated_matches']}` truncated/F9-killed match(es) "
            f"(`{ov['missing_summary_matches']}` missing summary footer, "
            f"`{ov['malformed_line_total']}` malformed JSON line(s)) — fallback metrics synthesized."
        )
    lines.append("")

    if ov["total_matches"] == 0:
        lines.append("_No `match_*.jsonl` logs found. Play logged matches with `btdb_live/run_live.py` and re-run._")
        lines.append("")
        return "\n".join(lines)

    # 1. Ranked Top Actionable Fixes
    lines.append("## 1. Top Actionable Fixes")
    lines.append("")
    fixes = report["actionable_fixes"]
    if not fixes:
        lines.append("- **All clear:** No latency breaches, placement rollbacks, OCR anomalies, or losses detected.")
    else:
        for f in fixes:
            lines.append(f"{f['rank']}. **[{f['priority']}] {f['title']}**")
            lines.append(f"   - *Evidence:* {f['evidence']}")
            lines.append(f"   - *Fix:* {f['recommendation']}")
    lines.append("")

    # 2. Latency & Cadence Health
    lat = report["latency"]
    lines.append("## 2. Latency & Cadence Health")
    lines.append("")
    lines.append("| Metric | Count | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, key in (
        ("`nn_ms`", "nn_ms"),
        ("`exec_ms` (all ticks)", "exec_ms"),
        ("`exec_ms` (nonzero)", "exec_ms_nonzero"),
        ("`nn_ms + exec_ms`", "total_ms"),
    ):
        s = lat[key]
        lines.append(
            f"| {label} | {s['count']} | {s['mean']:.1f} | {s['p50']:.1f} | "
            f"{s['p95']:.1f} | {s['p99']:.1f} | {s['max']:.1f} |"
        )
    lines.append("")
    lines.append(
        f"- **Budget Breaches (`nn_ms + exec_ms > {lat['budget_ms']:.0f}ms`):** "
        f"`{lat['budget_breach_count']}` ({_fmt_pct(lat['budget_breach_rate'])})"
    )
    if lat["top_breach_actions"]:
        lines.append("")
        lines.append("| Offending Action | Breaches | Max Total (ms) | Avg NN (ms) | Avg Exec (ms) |")
        lines.append("|---|---:|---:|---:|---:|")
        for a in lat["top_breach_actions"][:10]:
            lines.append(
                f"| `{a['action_str']}` | {a['count']} | {a['max_total_ms']:.1f} | "
                f"{a['avg_nn_ms']:.1f} | {a['avg_exec_ms']:.1f} |"
            )
    lines.append("")

    # 3. Execution & Placement Reliability
    ex = report["execution_reliability"]
    lines.append("## 3. Execution & Placement Reliability")
    lines.append("")
    lines.append(
        f"- **Active Actions:** `{ex['active_actions']}` | "
        f"**`exec_ok=False`:** `{ex['exec_fail_count']}` ({_fmt_pct(ex['exec_fail_rate'])}) | "
        f"**`rolled_back`:** `{ex['rollback_count']}` ({_fmt_pct(ex['rollback_rate_active'])} of active) | "
        f"**`hover_nudged`:** `{ex['hover_nudge_count']}` ({_fmt_pct(ex['hover_nudge_rate_active'])} of active)"
    )
    lines.append("")
    if ex["hotspots"]:
        lines.append("| Map | Side | Action | Attempts | `exec_ok=False` | Rollbacks | Hover-Nudged | Max Exec (ms) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in ex["hotspots"][:15]:
            lines.append(
                f"| `{r['map_slug']}` | `{r['player_side']}` | `{r['action_str']}` | "
                f"{r['attempts']} | {r['exec_fail']} ({_fmt_pct(r['exec_fail_rate'])}) | "
                f"{r['rolled_back']} ({_fmt_pct(r['rollback_rate'])}) | "
                f"{r['hover_nudged']} ({_fmt_pct(r['hover_nudge_rate'])}) | {r['max_exec_ms']:.1f} |"
            )
    else:
        lines.append("_No failed executions, rollbacks, or hover-nudges recorded._")
    lines.append("")

    # 4. OCR & Perception Anomalies
    ocr = report["ocr_perception"]
    lines.append("## 4. OCR & Perception Anomaly Detector")
    lines.append("")
    if ocr["total_anomalies"] == 0:
        lines.append("_No OCR or perception anomalies detected._")
    else:
        counts_str = ", ".join(f"`{k}`={v}" for k, v in ocr["counts_by_type"].items())
        lines.append(f"- **Total Anomalies:** `{ocr['total_anomalies']}` ({counts_str})")
        lines.append("")
        lines.append("| File | Tick | Time | Round | Type | Severity | Detail |")
        lines.append("|---|---:|---:|---:|---|---|---|")
        for a in ocr["anomalies"][:30]:
            lines.append(
                f"| `{a['file']}` | {a['tick_idx']} | {a['elapsed_s']:.1f}s | "
                f"R{a['round']} | `{a['type']}` | {a['severity']} | {a['detail']} |"
            )
    lines.append("")

    # 5. Tactical Timeline & Death Forensics
    df = report["death_forensics"]
    lines.append("## 5. Tactical Timeline & Death Forensics")
    lines.append("")
    if df["total_losses_analyzed"] == 0:
        lines.append("_No losses recorded._")
    else:
        bstr = ", ".join(f"`{k}`={v}" for k, v in df["failure_bucket_counts"].items())
        lines.append(f"- **Losses Analyzed:** `{df['total_losses_analyzed']}` ({bstr})")
        lines.append("")
        for case in df["cases"]:
            vc = case["value_est_cliff"]
            cf = ", ".join(case["contributing_factors"]) if case["contributing_factors"] else "none"
            lines.append(
                f"### Loss: `{case['filename']}` — `{case['failure_bucket']}` "
                f"(`{case['map_slug']}` / `{case['player_side']}` / `{case['active_member']}`)"
            )
            lines.append(
                f"- **Death:** `R{case['death_round']}` at `t={case['death_elapsed_s']:.1f}s` "
                f"(final lives=`{case['final_lives_p0']}`, cash=`${case['final_cash']:,.0f}`)"
            )
            lines.append(
                f"- **`value_est` Cliff:** window peak `{vc['window_peak']:.3f}` -> final `{vc['final']:.3f}` "
                f"(drop `{vc['window_drop']:.3f}`, max single-step `-{vc['max_single_step_drop']:.3f}`)"
            )
            lines.append(f"- **Contributing Factors:** {cf}")
            lines.append("")
            lines.append(
                "| Tick | t(s) | Rnd | Cash | Lives (P0/P1) | Twr (Own/Opp) | Bloons (AI/Sent) | Action | Val | Flags |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
            for t in case["last_10_ticks"]:
                flags = []
                if not t["exec_ok"] and not _is_wait_action(t["act_type"], t["action_str"]):
                    flags.append("FAIL")
                if t["rolled_back"]:
                    flags.append("RB")
                if t["hover_nudged"]:
                    flags.append("NUDGE")
                if (t["nn_ms"] + t["exec_ms"]) > lat["budget_ms"]:
                    flags.append(f"{t['nn_ms'] + t['exec_ms']:.0f}ms")
                lines.append(
                    f"| {t['tick_idx']} | {t['elapsed_s']:.1f} | R{t['round']} | ${t['cash']:,.0f} | "
                    f"{t['lives_p0']}/{t['lives_p1']} | {t['n_own_towers']}/{t['n_opp_towers']} | "
                    f"{t['n_self_ai_bloons']}/{t['n_self_sent_bloons']} | `{t['action_str']}` | "
                    f"{t['value_est']:.3f} | {','.join(flags) or '-'} |"
                )
            lines.append("")

    # 6. Portfolio Member, Map & Side Rollups
    lines.append("## 6. Portfolio Member, Map & Side Rollups")
    lines.append("")
    for section_title, rollup_key in (
        ("### By Active Member", "by_active_member"),
        ("### By Map", "by_map"),
        ("### By Player Side", "by_player_side"),
    ):
        lines.append(section_title)
        lines.append("")
        lines.append(
            "| Group | Matches | W-L-Inc | Win Rate | Avg Rnd | NN p95 | Exec p95 | "
            "Breaches | Exec Fail | Rollback | Hover Nudge | OCR Anom |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for gname, g in report["rollups"][rollup_key].items():
            lines.append(
                f"| `{gname}` | {g['matches']} | {g['wins']}-{g['losses']}-{g['incomplete']} | "
                f"{_fmt_pct(g['win_rate'])} | R{g['avg_final_round']:.1f} | "
                f"{g['nn_ms']['p95']:.1f}ms | {g['exec_ms']['p95']:.1f}ms | "
                f"{g['budget_breach_count']} | {_fmt_pct(g['exec_fail_rate'])} | "
                f"{_fmt_pct(g['rollback_rate_active'])} | {_fmt_pct(g['hover_nudge_rate_active'])} | "
                f"{g['ocr_anomaly_count']} |"
            )
        lines.append("")

    # 7. Per-Match Summary Table
    lines.append("## 7. Per-Match Summary")
    lines.append("")
    lines.append(
        "| File | Map | Side | Member | Outcome | Final Rnd | Lives (P0/P1) | Ticks | "
        "Breaches | Rollbacks | OCR Anom | Truncated |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for m in report["matches"]:
        lines.append(
            f"| `{m['filename']}` | `{m['map_slug']}` | `{m['player_side']}` | `{m['active_member']}` | "
            f"`{m['outcome']}` | R{m['final_round']} | {m['final_lives_p0']}/{m['final_lives_p1']} | "
            f"{m['total_ticks']} | {m['latency']['budget_breach_count']} | "
            f"{m['execution']['rollback_count']} | {len(m['ocr_anomalies'])} | "
            f"{'YES' if m['truncated'] else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def discover_match_files(inputs: Sequence[str], log_dir: Path) -> List[Path]:
    """Collect sorted unique `match_*.jsonl` files from explicit paths or `--log-dir`."""
    found: List[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and p.is_file():
            seen.add(rp)
            found.append(p)

    if inputs:
        for raw in inputs:
            p = Path(raw)
            if p.is_dir():
                for child in sorted(p.glob("match_*.jsonl")):
                    _add(child)
            elif p.is_file():
                _add(p)
            else:
                # Support glob patterns passed directly
                parent = p.parent if str(p.parent) else Path(".")
                if parent.exists():
                    for child in sorted(parent.glob(p.name)):
                        _add(child)
    else:
        if log_dir.exists() and log_dir.is_dir():
            for child in sorted(log_dir.glob("match_*.jsonl")):
                _add(child)

    found.sort(key=lambda x: x.name)
    return found


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Analyze btdb_live human-match JSONL telemetry logs and diagnose failures."
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help="Optional explicit match_*.jsonl file paths or directories (overrides --log-dir).",
    )
    p.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory containing match_*.jsonl logs (default: {DEFAULT_LOG_DIR}).",
    )
    p.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional output path for the Markdown diagnostic report.",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for the machine-readable JSON report.",
    )
    p.add_argument(
        "--latency-budget-ms",
        type=float,
        default=DEFAULT_LATENCY_BUDGET_MS,
        help=f"Per-tick nn_ms + exec_ms budget threshold in ms (default: {DEFAULT_LATENCY_BUDGET_MS}).",
    )
    p.add_argument(
        "--cash-jump-threshold",
        type=float,
        default=DEFAULT_CASH_JUMP_THRESHOLD,
        help=f"Single-tick positive cash jump OCR anomaly threshold (default: {DEFAULT_CASH_JUMP_THRESHOLD}).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the full Markdown report to stdout.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    files = discover_match_files(args.inputs, args.log_dir)
    if not files:
        target = ", ".join(args.inputs) if args.inputs else str(args.log_dir)
        empty_report = analyze_matches(
            [],
            latency_budget_ms=args.latency_budget_ms,
            cash_jump_threshold=args.cash_jump_threshold,
        )
        md_text = render_markdown_report(empty_report)
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md_text, encoding="utf-8")
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(empty_report, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"[analyze_live_match_logs] No match_*.jsonl files found in {target}. Nothing to analyze.")
        return 0

    report = analyze_matches(
        files,
        latency_budget_ms=args.latency_budget_ms,
        cash_jump_threshold=args.cash_jump_threshold,
    )
    md_text = render_markdown_report(report)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.quiet:
        print(md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
