"""
High-speed BTDB1 window discovery & OS screen capture (zero memory reading or injection).

Uses Win32 `FindWindowW` + `GetClientRect` + `ClientToScreen` and `mss` (~2-4ms per frame),
plus offline image/video sources for deterministic testing without BTDB1 open.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mss
import numpy as np


user32 = ctypes.windll.user32

# Make our process DPI-aware so GetClientRect / SetCursorPos use physical pixels cleanly
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


@dataclass(frozen=True)
class ClientRect:
    hwnd: int
    left: int
    top: int
    width: int
    height: int
    is_foreground: bool

    def uv_to_screen(self, u: float, v: float) -> Tuple[int, int]:
        sx = self.left + int(round(u * self.width))
        sy = self.top + int(round(v * self.height))
        return sx, sy

    def offside_to_screen(
        self, x: float, y: float, pitch_uv: Tuple[float, float, float, float]
    ) -> Tuple[int, int]:
        u0, v0, u1, v1 = pitch_uv
        u = u0 + (x / 480.0) * (u1 - u0)
        v = v0 + (y / 640.0) * (v1 - v0)
        return self.uv_to_screen(u, v)


def find_btdb_window(title_substr: str = "Bloons TD Battles") -> int:
    """Find top-level visible window matching `title_substr` (returns hwnd or 0)."""
    exact = user32.FindWindowW(None, title_substr)
    if exact and user32.IsWindowVisible(exact):
        return int(exact)

    found_hwnd = 0
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        nonlocal found_hwnd
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if title_substr.lower() in buf.value.lower():
            found_hwnd = int(hwnd)
            return False
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return found_hwnd


def get_client_rect(hwnd: int) -> Optional[ClientRect]:
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    rc = _RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    w = int(rc.right - rc.left)
    h = int(rc.bottom - rc.top)
    if w < 320 or h < 240:
        return None
    pt = _POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    fg = int(user32.GetForegroundWindow())
    left = int(pt.x)
    top = int(pt.y)
    # BTDB1 renders an exact 16:9 viewport centered inside maximized/ultrawide windows with black bars.
    target_aspect = 16.0 / 9.0
    cur_aspect = w / float(h)
    if cur_aspect > target_aspect + 0.002:
        eff_w = int(round(h * target_aspect))
        left += (w - eff_w) // 2
        w = eff_w
    elif cur_aspect < target_aspect - 0.002:
        eff_h = int(round(w / target_aspect))
        top += (h - eff_h) // 2
        h = eff_h
    return ClientRect(
        hwnd=hwnd,
        left=left,
        top=top,
        width=w,
        height=h,
        is_foreground=(fg == hwnd),
    )


class WindowCapture:
    """Fast `mss`-based capture of the live BTDB1 client area."""

    def __init__(self, title_substr: str = "Bloons TD Battles"):
        self.title_substr = title_substr
        self._sct = mss.mss()
        self._hwnd: int = 0

    def locate(self) -> Optional[ClientRect]:
        if not self._hwnd or not user32.IsWindow(self._hwnd):
            self._hwnd = find_btdb_window(self.title_substr)
        if not self._hwnd:
            return None
        return get_client_rect(self._hwnd)

    def grab(self) -> Tuple[Optional[np.ndarray], Optional[ClientRect]]:
        rect = self.locate()
        if rect is None:
            return None, None
        mon = {
            "left": rect.left,
            "top": rect.top,
            "width": rect.width,
            "height": rect.height,
        }
        raw = self._sct.grab(mon)
        bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()
        return bgr, rect

    def close(self) -> None:
        self._sct.close()


class OfflineFrameSource:
    """Deterministic image or video frame source for offline testing of vision + policy."""

    def __init__(self, path: str | Path, step_s: float = 0.25):
        self.path = Path(path)
        self.step_s = step_s
        self._is_video = self.path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}
        self._img: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 60.0
        self._frame_idx: int = 0

        if self._is_video:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.path}")
            self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 60.0)
        else:
            img = cv2.imread(str(self.path))
            if img is None:
                raise RuntimeError(f"Failed to read image: {self.path}")
            self._img = img

    def grab(self) -> Tuple[Optional[np.ndarray], Optional[ClientRect]]:
        if not self._is_video:
            assert self._img is not None
            h, w = self._img.shape[:2]
            return self._img.copy(), ClientRect(0, 0, 0, w, h, True)

        assert self._cap is not None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._frame_idx)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None, None
        self._frame_idx += max(1, int(round(self._fps * self.step_s)))
        h, w = frame.shape[:2]
        return frame, ClientRect(0, 0, 0, w, h, True)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
