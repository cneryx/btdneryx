"""
Async, non-blocking raw-frame snapshot capture for `btdb_live`.

Captures raw clean full-client BGR frames (no HUD overlay burned in, so frames double
directly as offline calibration & regression fixtures) as JPEG `quality=90` into
`<log_dir>/<match_stem>_frames/` (matching `MatchTelemetryLogger`).

Design guarantees:
  - Background daemon writer thread + bounded `queue.Queue(maxsize=32)` with strict
    drop-if-full (`put_nowait`, incrementing `dropped_count`), keeping live `300ms`
    decision-loop I/O overhead at ~0 ms.
  - Periodic + rate-limited event triggers:
      * `first`      : first frame captured after loop starts (unthrottled)
      * `round`      : every round transition `round_num != prev_round` (unthrottled)
      * `rollback`   : execution rollback or failed active action (rate-limited)
      * `lives_drop` : `lives_p0 < prev_lives_p0` (rate-limited)
      * `periodic`   : every `--snapshot-every-s` seconds (default 5.0s; 0 disables)
      * `exit`       : final 2 raw frames ring-buffered & flushed synchronously on `close()`
  - Exception-safe: disk/OpenCV errors warn once and NEVER crash live play.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import re
import sys
import threading
from typing import Any, Callable, Deque, Dict, Optional, Set

import cv2
import numpy as np


DEFAULT_SNAPSHOT_EVERY_S: float = 5.0
DEFAULT_JPEG_QUALITY: int = 90
DEFAULT_MAX_QUEUE: int = 32
DEFAULT_MIN_EVENT_GAP_S: float = 0.6
DEFAULT_EXIT_BUFFER_SIZE: int = 2

_SAFE_REASON_RE = re.compile(r"[^a-z0-9_-]+")


def resolve_snapshot_every_s(
    snapshot_every_s_arg: Optional[float],
    *,
    offline: bool = False,
    default_every_s: float = DEFAULT_SNAPSHOT_EVERY_S,
) -> float:
    """
    Resolve effective periodic snapshot interval from CLI `--snapshot-every-s`:
      - `None` (flag omitted): `default_every_s` (`5.0`) in live/advisor mode, and
        auto-disabled (`0.0`) in `--offline` mode.
      - `<= 0` or non-finite: disabled (`0.0`).
      - Positive float: enabled at that interval (even in `--offline` mode).
    """
    if snapshot_every_s_arg is None:
        return 0.0 if offline else float(default_every_s)
    try:
        val = float(snapshot_every_s_arg)
    except Exception:
        return 0.0
    if (not math.isfinite(val)) or val <= 0.0:
        return 0.0
    return val


def sanitize_reason(reason: str, fallback: str = "snap") -> str:
    """Sanitize snapshot reason token for safe cross-platform filenames."""
    tok = _SAFE_REASON_RE.sub("_", str(reason or "").strip().lower()).strip("_")
    return tok[:32] if tok else fallback


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except Exception:
        return default
    return f if math.isfinite(f) else default


def format_snapshot_filename(
    tick_idx: int,
    round_num: int,
    elapsed_s: float,
    reason: str,
) -> str:
    """
    Format snapshot filename using canonical convention:
      `t{tick_idx:04d}_r{round_num:02d}_{int(round(elapsed_s)):04d}s_{reason}.jpg`
    Example: `t0123_r12_0210s_round.jpg`.
    """
    t = max(0, _safe_int(tick_idx, 0))
    r = max(0, _safe_int(round_num, 0))
    el_i = max(0, int(round(_safe_float(elapsed_s, 0.0))))
    rsn = sanitize_reason(reason)
    return f"t{t:04d}_r{r:02d}_{el_i:04d}s_{rsn}.jpg"


def _default_jpeg_writer(path: Path, frame_bgr: np.ndarray, quality: int) -> bool:
    return bool(
        cv2.imwrite(
            str(path),
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
    )


@dataclass
class _SnapshotItem:
    frame_bgr: np.ndarray
    tick_idx: int
    round_num: int
    elapsed_s: float
    reason: str


@dataclass
class _ExitRingEntry:
    frame_bgr: np.ndarray
    tick_idx: int
    round_num: int
    elapsed_s: float


class AsyncFrameSnapshotter:
    """
    Non-blocking, exception-safe raw BGR frame snapshotter with background JPEG writer.

    When `every_s <= 0.0`, behaves as a zero-overhead disabled no-op sink.
    Supports both immediate `frames_dir` configuration and lazy `set_frames_dir(...)`
    binding so `MatchTelemetryLogger` can assign `<log_dir>/<match_stem>_frames/` once
    the match stem is resolved.
    """

    def __init__(
        self,
        frames_dir: Optional[Path] = None,
        *,
        every_s: float = DEFAULT_SNAPSHOT_EVERY_S,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        max_queue: int = DEFAULT_MAX_QUEUE,
        min_event_gap_s: float = DEFAULT_MIN_EVENT_GAP_S,
        exit_buffer_size: int = DEFAULT_EXIT_BUFFER_SIZE,
        writer_fn: Optional[Callable[[Path, np.ndarray, int], bool]] = None,
    ) -> None:
        eff_every = _safe_float(every_s, 0.0)
        self.every_s: float = eff_every if eff_every > 0.0 else 0.0
        self.jpeg_quality: int = max(1, min(100, _safe_int(jpeg_quality, DEFAULT_JPEG_QUALITY)))
        self.max_queue: int = max(1, _safe_int(max_queue, DEFAULT_MAX_QUEUE))
        self.min_event_gap_s: float = max(0.0, _safe_float(min_event_gap_s, DEFAULT_MIN_EVENT_GAP_S))
        self.exit_buffer_size: int = max(0, _safe_int(exit_buffer_size, DEFAULT_EXIT_BUFFER_SIZE))
        self._writer_fn: Callable[[Path, np.ndarray, int], bool] = (
            writer_fn if writer_fn is not None else _default_jpeg_writer
        )

        self._disabled: bool = self.every_s <= 0.0
        self._closed: bool = False
        self._frames_dir: Optional[Path] = Path(frames_dir) if (frames_dir is not None and not self._disabled) else None

        self._queue: queue.Queue[Optional[_SnapshotItem]] = queue.Queue(maxsize=self.max_queue)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._dir_ready: bool = False
        self._warned: bool = False

        self._saved_count: int = 0
        self._dropped_count: int = 0
        self._error_count: int = 0
        self._used_names: Set[str] = set()

        # Trigger state
        self._seen_first: bool = False
        self._prev_round: Optional[int] = None
        self._prev_lives_p0: Optional[int] = None
        self._last_periodic_s: Optional[float] = None
        self._last_event_s: Dict[str, float] = {}
        self._exit_ring: Deque[_ExitRingEntry] = deque(maxlen=self.exit_buffer_size)

        if (not self._disabled) and (self._frames_dir is not None):
            self._ensure_worker()

    @property
    def enabled(self) -> bool:
        return not self._disabled

    @property
    def frames_dir(self) -> Optional[Path]:
        return self._frames_dir

    @property
    def saved_count(self) -> int:
        with self._lock:
            return int(self._saved_count)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return int(self._dropped_count)

    @property
    def error_count(self) -> int:
        with self._lock:
            return int(self._error_count)

    def set_frames_dir(self, frames_dir: Optional[Path]) -> Optional[Path]:
        """Bind or update the target frames directory (idempotent when disabled)."""
        if self._disabled or self._closed or frames_dir is None:
            return self._frames_dir
        with self._lock:
            self._frames_dir = Path(frames_dir)
            self._dir_ready = False
        self._ensure_worker()
        return self._frames_dir

    def _warn_once(self, context: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            try:
                print(
                    f"[frame_snapshotter] WARNING: Snapshot write error ({context}: {exc})",
                    file=sys.stderr,
                )
            except Exception:
                pass

    def _ensure_worker(self) -> None:
        if self._disabled or self._closed:
            return
        with self._lock:
            if self._worker is not None:
                return
            t = threading.Thread(
                target=self._worker_loop,
                name="btdb-frame-snapshotter",
                daemon=True,
            )
            self._worker = t
            t.start()

    def _ensure_dir(self) -> Optional[Path]:
        with self._lock:
            fdir = self._frames_dir
            ready = self._dir_ready
        if fdir is None:
            return None
        if not ready:
            fdir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self._dir_ready = True
        return fdir

    def _resolve_unique_path(self, fdir: Path, filename: str) -> Path:
        p = Path(filename)
        stem = p.stem
        ext = p.suffix or ".jpg"
        with self._lock:
            cand_name = f"{stem}{ext}"
            suffix = 2
            while cand_name in self._used_names or (fdir / cand_name).exists():
                cand_name = f"{stem}_{suffix}{ext}"
                suffix += 1
            self._used_names.add(cand_name)
            return fdir / cand_name

    def _write_item(self, item: _SnapshotItem) -> bool:
        try:
            fdir = self._ensure_dir()
            if fdir is None:
                return False
            fname = format_snapshot_filename(
                item.tick_idx,
                item.round_num,
                item.elapsed_s,
                item.reason,
            )
            out_path = self._resolve_unique_path(fdir, fname)
            ok = bool(self._writer_fn(out_path, item.frame_bgr, self.jpeg_quality))
            if ok:
                with self._lock:
                    self._saved_count += 1
                return True
            with self._lock:
                self._error_count += 1
            return False
        except Exception as exc:
            with self._lock:
                self._error_count += 1
            self._warn_once("write", exc)
            return False

    def _worker_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if item is None:
                try:
                    self._queue.task_done()
                except Exception:
                    pass
                break
            try:
                self._write_item(item)
            except Exception as exc:
                with self._lock:
                    self._error_count += 1
                self._warn_once("worker", exc)
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass

    def _event_allowed(self, event_name: str, now_s: float) -> bool:
        last_t = self._last_event_s.get(event_name)
        if last_t is None:
            return True
        return (now_s - last_t) >= (self.min_event_gap_s - 1e-6)

    def maybe_capture(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        tick_idx: int,
        elapsed_s: float,
        round_num: int,
        lives_p0: Optional[int] = None,
        rolled_back: bool = False,
        exec_ok: Optional[bool] = None,
        is_active_action: bool = False,
        force_reason: Optional[str] = None,
    ) -> Optional[str]:
        """
        Evaluate periodic & event snapshot triggers and enqueue raw `frame_bgr` non-blockingly.

        Returns the triggered reason string if enqueued, or `None` if disabled, not triggered,
        or dropped because the bounded queue was full.
        """
        if self._disabled or self._closed or frame_bgr is None:
            return None
        try:
            if getattr(frame_bgr, "size", 0) == 0:
                return None

            t_idx = max(0, _safe_int(tick_idx, 0))
            r_num = max(0, _safe_int(round_num, 0))
            el_s = max(0.0, _safe_float(elapsed_s, 0.0))
            l0 = None if lives_p0 is None else _safe_int(lives_p0, 0)

            # Guard against backward clock jumps (e.g. timer re-sync)
            if self._last_periodic_s is not None and el_s < self._last_periodic_s:
                self._last_periodic_s = el_s
            for ev_k, ev_t in list(self._last_event_s.items()):
                if el_s < ev_t:
                    self._last_event_s[ev_k] = el_s

            is_first = not self._seen_first
            is_round_change = (self._prev_round is not None) and (r_num != self._prev_round)
            is_lives_drop = (
                (l0 is not None)
                and (self._prev_lives_p0 is not None)
                and (l0 < self._prev_lives_p0)
            )
            is_rollback = bool(rolled_back) or (bool(is_active_action) and (exec_ok is False))
            is_periodic = (
                (self._last_periodic_s is not None)
                and ((el_s - self._last_periodic_s) >= (self.every_s - 1e-6))
            )

            self._seen_first = True
            self._prev_round = r_num
            if l0 is not None:
                self._prev_lives_p0 = l0

            reason: Optional[str] = None
            if force_reason:
                reason = sanitize_reason(force_reason)
            elif is_first:
                reason = "first"
                self._last_periodic_s = el_s
            elif is_round_change:
                reason = "round"
            elif is_lives_drop and self._event_allowed("lives_drop", el_s):
                reason = "lives_drop"
                self._last_event_s["lives_drop"] = el_s
            elif is_rollback and self._event_allowed("rollback", el_s):
                reason = "rollback"
                self._last_event_s["rollback"] = el_s
            elif is_periodic:
                reason = "periodic"
                self._last_periodic_s = el_s

            # Always copy raw frame once so later caller mutations / overlays cannot corrupt it
            frame_copy = frame_bgr.copy()
            if self.exit_buffer_size > 0:
                self._exit_ring.append(
                    _ExitRingEntry(
                        frame_bgr=frame_copy,
                        tick_idx=t_idx,
                        round_num=r_num,
                        elapsed_s=el_s,
                    )
                )

            if reason is None or self._frames_dir is None:
                return None

            self._ensure_worker()
            item = _SnapshotItem(
                frame_bgr=frame_copy,
                tick_idx=t_idx,
                round_num=r_num,
                elapsed_s=el_s,
                reason=reason,
            )
            try:
                self._queue.put_nowait(item)
                return reason
            except queue.Full:
                with self._lock:
                    self._dropped_count += 1
                return None
        except Exception as exc:
            with self._lock:
                self._error_count += 1
            self._warn_once("maybe_capture", exc)
            return None

    def stats(self) -> Dict[str, Any]:
        """Return current snapshotter summary stats."""
        with self._lock:
            return {
                "saved_count": int(self._saved_count),
                "dropped_count": int(self._dropped_count),
                "error_count": int(self._error_count),
                "frames_dir": str(self._frames_dir) if self._frames_dir is not None else None,
            }

    def close(self, timeout: float = 2.0) -> Dict[str, Any]:
        """
        Drain background queue up to `timeout` seconds, join worker thread, and synchronously
        flush the final `exit_buffer_size` (2) raw frames so Defeat/Victory screens are always saved.
        Idempotent and exception-safe.
        """
        if self._closed:
            return self.stats()
        self._closed = True
        if self._disabled or self._frames_dir is None:
            self._exit_ring.clear()
            return self.stats()

        try:
            self._stop_event.set()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            worker = self._worker
            if worker is not None and worker.is_alive():
                worker.join(timeout=max(0.0, _safe_float(timeout, 2.0)))

            exit_entries = list(self._exit_ring)
            self._exit_ring.clear()
            for entry in exit_entries:
                self._write_item(
                    _SnapshotItem(
                        frame_bgr=entry.frame_bgr,
                        tick_idx=entry.tick_idx,
                        round_num=entry.round_num,
                        elapsed_s=entry.elapsed_s,
                        reason="exit",
                    )
                )
        except Exception as exc:
            with self._lock:
                self._error_count += 1
            self._warn_once("close", exc)

        return self.stats()
