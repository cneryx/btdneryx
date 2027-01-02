"""
Ultra-low-overhead, exception-safe JSONL human-match telemetry logger for `btdb_live`.

Writes one compact JSONL file per match (`match_<utc>_<map>_<side>.jsonl`) with:
  1. Match header (`record_type="header"`): router/ckpt path, resolved map slug & confidence,
     player side, sampling mode (`stochastic` / `deterministic`), active route & portfolio member.
  2. Per awake decision tick (`record_type="tick"`): `tick_idx`, `elapsed_s`, `round`, `cash`,
     `lives_p0`, `lives_p1`, `eco`, `n_own_towers`, `n_opp_towers`, `n_self_ai_bloons`,
     `n_self_sent_bloons`, `action_str`, `act_type`, `value_est`, `nn_ms`, `exec_ms`,
     `exec_ok`, `rolled_back`, `hover_nudged`, `active_member`.
  3. Match summary footer (`record_type="summary"`): total ticks, p50/p99 `nn_ms` & `exec_ms`,
     rollback count, action histogram, final round & lives.

All I/O is buffered (flushed every `flush_every` ticks and on `close()`) and wrapped in
defensive `try ... except Exception` guards so a telemetry error can NEVER crash live play.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, TextIO, Union

from .config import PROJECT_ROOT


DEFAULT_MATCH_LOG_DIR: Path = PROJECT_ROOT / "logs" / "live_matches"
_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9_-]+")


def resolve_match_log_dir(
    log_match_dir_arg: Optional[str],
    *,
    offline: bool = False,
    default_dir: Path = DEFAULT_MATCH_LOG_DIR,
) -> Optional[Path]:
    """
    Resolve effective telemetry output directory from CLI `--log-match-dir`:
      - `None` (flag omitted): enabled at `default_dir` (`logs/live_matches`) for live/advisor
        runs, and cleanly disabled (`None`) during `--offline` runs/tests.
      - `""` or `"none"`/`"off"`/`"false"`/`"disabled"`: explicitly disabled (`None`).
      - Any other path string: enabled at that directory (even in `--offline` mode).
    """
    if log_match_dir_arg is None:
        return None if offline else Path(default_dir)
    s = str(log_match_dir_arg).strip()
    if (not s) or s.lower() in {"none", "off", "false", "disabled"}:
        return None
    return Path(s)


def _sanitize_slug(val: str, fallback: str = "unknown") -> str:
    tok = _SAFE_TOKEN_RE.sub("_", str(val or "").strip().lower()).strip("_")
    return tok[:48] if tok else fallback


def _safe_float(val: Any, default: float = 0.0, ndigits: int = 4) -> float:
    try:
        f = float(val)
    except Exception:
        return default
    if not math.isfinite(f):
        return default
    return round(f, ndigits)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except Exception:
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


def _action_hist_key(action_str: str) -> str:
    s = str(action_str or "").strip()
    if not s:
        return "unknown"
    # Strip trailing coordinate / candidate / duration details so histogram stays compact
    for sep in ("[", "(", " "):
        if sep in s:
            s = s.split(sep, 1)[0]
    return s or "unknown"


class MatchTelemetryLogger:
    """
    Buffered, exception-safe per-match JSONL telemetry logger.
    When `log_dir is None`, behaves as a zero-overhead no-op sink.
    """

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        *,
        flush_every: int = 16,
        utc_now: Optional[datetime] = None,
        snapshotter: Optional[Any] = None,
    ) -> None:
        self.log_dir: Optional[Path] = Path(log_dir) if log_dir is not None else None
        self.flush_every: int = max(1, int(flush_every))
        self._utc_start: datetime = utc_now if utc_now is not None else datetime.now(timezone.utc)
        self._snapshotter: Optional[Any] = snapshotter
        self._fh: Optional[TextIO] = None
        self._path: Optional[Path] = None
        self._buf: List[str] = []
        self._header_written: bool = False
        self._closed: bool = False
        self._disabled: bool = self.log_dir is None
        self._warned: bool = False

        # Compact running summary accumulators
        self._total_ticks: int = 0
        self._nn_ms_samples: List[float] = []
        self._exec_ms_samples: List[float] = []
        self._exec_ok_count: int = 0
        self._rollback_count: int = 0
        self._hover_nudge_count: int = 0
        self._action_hist: Counter = Counter()
        self._final_round: int = 1
        self._final_lives_p0: int = 150
        self._final_lives_p1: int = 150
        self._final_cash: float = 0.0
        self._final_eco: float = 0.0
        self._final_elapsed_s: float = 0.0
        self._header_meta: Dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return (not self._disabled) and (self.log_dir is not None)

    @property
    def file_path(self) -> Optional[Path]:
        return self._path

    @property
    def match_stem(self) -> Optional[str]:
        return self._path.stem if self._path is not None else None

    @property
    def header_written(self) -> bool:
        return self._header_written

    def attach_snapshotter(self, snapshotter: Optional[Any]) -> None:
        """Attach (or detach) an `AsyncFrameSnapshotter` for header/summary telemetry linkage."""
        self._snapshotter = snapshotter

    def _handle_error(self, context: str, exc: Exception) -> None:
        self._disabled = True
        if not self._warned:
            self._warned = True
            try:
                print(f"[match_logger] WARNING: Telemetry disabled ({context}: {exc})", file=sys.stderr)
            except Exception:
                pass
        try:
            if self._fh is not None:
                self._fh.close()
        except Exception:
            pass
        self._fh = None
        self._buf.clear()

    def _open_file(self, map_slug: str, player_side: str) -> bool:
        if self._disabled or self.log_dir is None:
            return False
        if self._fh is not None:
            return True
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            ts = self._utc_start.strftime("%Y%m%dT%H%M%SZ")
            mslug = _sanitize_slug(map_slug, "unknown")
            pside = _sanitize_slug(player_side, "left")
            base = f"match_{ts}_{mslug}_{pside}"
            cand = self.log_dir / f"{base}.jsonl"
            suffix = 1
            while cand.exists():
                cand = self.log_dir / f"{base}_{suffix}.jsonl"
                suffix += 1
            self._fh = open(cand, "w", encoding="utf-8", buffering=65536)
            self._path = cand
            return True
        except Exception as exc:
            self._handle_error("open", exc)
            return False

    def _enqueue_record(self, rec: Dict[str, Any], *, force_flush: bool = False) -> None:
        if self._disabled or self._fh is None:
            return
        try:
            line = json.dumps(rec, separators=(",", ":"), ensure_ascii=True)
            self._buf.append(line + "\n")
            if force_flush or len(self._buf) >= self.flush_every:
                self._flush_locked()
        except Exception as exc:
            self._handle_error("write", exc)

    def _flush_locked(self) -> None:
        if self._disabled or self._fh is None or not self._buf:
            return
        try:
            self._fh.writelines(self._buf)
            self._buf.clear()
            self._fh.flush()
        except Exception as exc:
            self._handle_error("flush", exc)

    def write_header(
        self,
        *,
        router_path: str,
        map_slug: str,
        map_confidence: float,
        player_side: str,
        deterministic: bool,
        active_member: str,
        active_route: str = "",
        mode: str = "auto",
        control: str = "dry-run",
        arch: str = "v5",
        frames_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[Path]:
        """Open the match JSONL file and write the match header line (idempotent)."""
        if self._disabled or self._closed or self._header_written:
            return self._path
        if not self._open_file(map_slug, player_side):
            return None

        eff_frames_dir: Optional[str] = None
        if frames_dir is not None:
            eff_frames_dir = str(frames_dir)
        elif self._snapshotter is not None and bool(getattr(self._snapshotter, "enabled", False)):
            try:
                snap_dir = getattr(self._snapshotter, "frames_dir", None)
                if snap_dir is None and self._path is not None and hasattr(self._snapshotter, "set_frames_dir"):
                    snap_dir = self._snapshotter.set_frames_dir(self._path.parent / f"{self._path.stem}_frames")
                if snap_dir is not None:
                    eff_frames_dir = str(snap_dir)
            except Exception:
                eff_frames_dir = None

        det_b = bool(deterministic)
        rec: Dict[str, Any] = {
            "record_type": "header",
            "schema_version": 1,
            "utc_start": self._utc_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "router_path": str(router_path or ""),
            "map_slug": str(map_slug or ""),
            "map_confidence": _safe_float(map_confidence, 0.0, ndigits=4),
            "player_side": str(player_side or "left"),
            "deterministic": det_b,
            "sampling_mode": "deterministic" if det_b else "stochastic",
            "active_member": str(active_member or ""),
            "active_route": str(active_route or ""),
            "mode": str(mode or "auto"),
            "control": str(control or "dry-run"),
            "arch": str(arch or "v5"),
        }
        if eff_frames_dir is not None:
            rec["frames_dir"] = eff_frames_dir
        self._header_meta = rec
        self._header_written = True
        self._enqueue_record(rec, force_flush=True)
        return self._path

    def log_tick(
        self,
        *,
        tick_idx: int,
        elapsed_s: float,
        round_num: int,
        cash: float,
        lives_p0: int,
        lives_p1: int,
        eco: float,
        n_own_towers: int,
        n_opp_towers: int,
        n_self_ai_bloons: int,
        n_self_sent_bloons: int,
        action_str: str,
        act_type: int,
        value_est: float,
        nn_ms: float,
        exec_ms: float,
        exec_ok: bool,
        rolled_back: bool,
        hover_nudged: bool,
        active_member: str,
    ) -> None:
        """Append one awake decision-tick record (buffered, exception-safe, <0.3ms)."""
        if self._disabled or self._closed:
            return
        try:
            if not self._header_written:
                self.write_header(
                    router_path="",
                    map_slug="unknown",
                    map_confidence=0.0,
                    player_side="left",
                    deterministic=False,
                    active_member=active_member,
                )
                if self._disabled:
                    return

            f_elapsed = _safe_float(elapsed_s, 0.0, ndigits=3)
            i_round = _safe_int(round_num, 1)
            f_cash = _safe_float(cash, 0.0, ndigits=1)
            i_l0 = _safe_int(lives_p0, 0)
            i_l1 = _safe_int(lives_p1, 0)
            f_eco = _safe_float(eco, 0.0, ndigits=1)
            f_nn = _safe_float(nn_ms, 0.0, ndigits=3)
            f_exec = _safe_float(exec_ms, 0.0, ndigits=3)
            b_exec_ok = bool(exec_ok)
            b_rb = bool(rolled_back)
            b_nudge = bool(hover_nudged)
            s_act = str(action_str or "")

            rec = {
                "record_type": "tick",
                "tick_idx": _safe_int(tick_idx, self._total_ticks),
                "elapsed_s": f_elapsed,
                "round": i_round,
                "cash": f_cash,
                "lives_p0": i_l0,
                "lives_p1": i_l1,
                "eco": f_eco,
                "n_own_towers": _safe_int(n_own_towers, 0),
                "n_opp_towers": _safe_int(n_opp_towers, 0),
                "n_self_ai_bloons": _safe_int(n_self_ai_bloons, 0),
                "n_self_sent_bloons": _safe_int(n_self_sent_bloons, 0),
                "action_str": s_act,
                "act_type": _safe_int(act_type, 0),
                "value_est": _safe_float(value_est, 0.0, ndigits=4),
                "nn_ms": f_nn,
                "exec_ms": f_exec,
                "exec_ok": b_exec_ok,
                "rolled_back": b_rb,
                "hover_nudged": b_nudge,
                "active_member": str(active_member or ""),
            }

            self._total_ticks += 1
            self._nn_ms_samples.append(f_nn)
            self._exec_ms_samples.append(f_exec)
            if b_exec_ok:
                self._exec_ok_count += 1
            if b_rb:
                self._rollback_count += 1
            if b_nudge:
                self._hover_nudge_count += 1
            self._action_hist[_action_hist_key(s_act)] += 1
            self._final_round = i_round
            self._final_lives_p0 = i_l0
            self._final_lives_p1 = i_l1
            self._final_cash = f_cash
            self._final_eco = f_eco
            self._final_elapsed_s = f_elapsed

            self._enqueue_record(rec, force_flush=False)
        except Exception as exc:
            self._handle_error("log_tick", exc)

    def build_summary(
        self,
        *,
        exit_reason: str = "normal",
        snapshots_saved: Optional[int] = None,
        snapshots_dropped: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute the match summary footer dict from accumulated tick metrics."""
        summary: Dict[str, Any] = {
            "record_type": "summary",
            "utc_end": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exit_reason": str(exit_reason or "normal"),
            "total_ticks": int(self._total_ticks),
            "nn_ms_p50": _percentile(self._nn_ms_samples, 50.0),
            "nn_ms_p99": _percentile(self._nn_ms_samples, 99.0),
            "exec_ms_p50": _percentile(self._exec_ms_samples, 50.0),
            "exec_ms_p99": _percentile(self._exec_ms_samples, 99.0),
            "exec_ok_count": int(self._exec_ok_count),
            "rollback_count": int(self._rollback_count),
            "hover_nudge_count": int(self._hover_nudge_count),
            "action_histogram": dict(sorted(self._action_hist.items())),
            "final_round": int(self._final_round),
            "final_lives_p0": int(self._final_lives_p0),
            "final_lives_p1": int(self._final_lives_p1),
            "final_cash": _safe_float(self._final_cash, 0.0, ndigits=1),
            "final_eco": _safe_float(self._final_eco, 0.0, ndigits=1),
            "elapsed_s": _safe_float(self._final_elapsed_s, 0.0, ndigits=3),
        }
        if snapshots_saved is not None or snapshots_dropped is not None:
            summary["snapshots_saved"] = _safe_int(snapshots_saved, 0)
            summary["snapshots_dropped"] = _safe_int(snapshots_dropped, 0)
        elif self._snapshotter is not None and bool(getattr(self._snapshotter, "enabled", False)):
            try:
                summary["snapshots_saved"] = _safe_int(getattr(self._snapshotter, "saved_count", 0), 0)
                summary["snapshots_dropped"] = _safe_int(getattr(self._snapshotter, "dropped_count", 0), 0)
            except Exception:
                pass
        return summary

    def close(
        self,
        *,
        exit_reason: str = "normal",
        snapshots_saved: Optional[int] = None,
        snapshots_dropped: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Flush buffered ticks, write summary footer, and close file handle (idempotent, exception-safe)."""
        if self._closed:
            return None
        self._closed = True
        if self._disabled or not self._header_written or self._fh is None:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:
                pass
            self._fh = None
            return None
        summary: Optional[Dict[str, Any]] = None
        try:
            summary = self.build_summary(
                exit_reason=exit_reason,
                snapshots_saved=snapshots_saved,
                snapshots_dropped=snapshots_dropped,
            )
            self._enqueue_record(summary, force_flush=True)
        except Exception as exc:
            self._handle_error("close", exc)
            summary = None
        finally:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:
                pass
            self._fh = None
        return summary
