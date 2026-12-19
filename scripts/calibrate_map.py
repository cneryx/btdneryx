"""
Universal Live BTDB1 Practice-Mode Map Calibrator (Steam/PC).

Empirically measures any BTDB1 map directly from live gameplay (~45-60s per map):
  1. Captures a clean 480x640 left-pitch background (`calibration/maps/<slug>_left.png`).
  2. Tracks R1 AI Red bloons (and optional Sent Blue bloons) at ~40-50 FPS to fit exact
     single-lane or multi-lane polyline waypoints (`ai_paths`, `sent_paths`) and `target_rbs`.
  3. Sweeps a held Dart Monkey (slot 1) and optional Water tower (Buccaneer/Sub, slot 2)
     across a 16px grid using background-subtracted outer-ring preview detection (color-
     independent — works on grass, sand, snow, lava, and water maps!) to measure the exact
     ground-truth LAND / TRACK / WATER / BLOCKED terrain mask (`calibration/maps/<slug>_terrain.png`).
  4. Emits a ready-to-use `data/maps/<slug>.toml` and visual verification overlay
     `calibration/maps/<slug>_verify.png`.

Safety:
  - Strictly Practice Mode (zero memory reading or injection, pure OS capture + SendInput).
  - Global F9 or top-left mouse slam (x<=8, y<=8) immediately aborts.

Usage:
  # Enter Practice Mode on any map with Dart in slot 1 and Boat/Sub in slot 2, then run
  # right as pregame starts (or with --countdown 5):
  .venv/Scripts/python.exe scripts/calibrate_map.py --name "Battle Sands" --countdown 3
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from btdb_live.capture import ClientRect, WindowCapture
from btdb_live.config import HUD_UV, LEFT_PITCH_UV, MAP_HEIGHT, MAP_WIDTH, PROJECT_ROOT, UI_UV, VK_CODES
from btdb_live.executor import KillSwitchTriggered, LiveExecutor, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, user32

gdi32 = ctypes.windll.gdi32
SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


_SHARED_DXCAM = None


class FastPatchGrabber:
    """
    Zero-ring-buffer direct Win32 GDI BitBlt(SRCCOPY) patch grabber (15–47ms true cursor-to-screen latency!).
    Avoids `dxcam` video_mode's 50–60ms internal ring-buffer staleness lag that caused jagged boundary teeth!
    Optionally supports `use_dxcam=True` if explicitly requested.
    """

    def __init__(self, width: int, height: int, use_dxcam: bool = False):
        global _SHARED_DXCAM
        self.w = int(width)
        self.h = int(height)
        self._cam = None
        self._latest = None
        self._frame_seq = 0
        self._stop = False
        self._thr = None
        self.src_dc = None
        self.mem_dc = None
        self.hbmp = None
        self.old_obj = None
        if use_dxcam:
            try:
                import dxcam
                import threading

                if _SHARED_DXCAM is None:
                    _SHARED_DXCAM = dxcam.create(output_color="BGR")
                cam = _SHARED_DXCAM
                if not cam.is_capturing:
                    cam.start(target_fps=60, video_mode=True)
                self._cam = cam
                self._latest = cam.get_latest_frame()

                def _pump():
                    while not self._stop:
                        fr = cam.get_latest_frame()
                        if fr is not None:
                            self._latest = fr
                            self._frame_seq += 1

                self._thr = threading.Thread(target=_pump, daemon=True)
                self._thr.start()
                return
            except Exception as e:
                print(f"[GRAB] dxcam unavailable ({e}); falling back to GDI SRCCOPY", flush=True)

        self.src_dc = user32.GetDC(0)
        self.mem_dc = gdi32.CreateCompatibleDC(self.src_dc)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = self.w
        bmi.bmiHeader.biHeight = -self.h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        self.bits_ptr = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(
            self.mem_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(self.bits_ptr), None, 0
        )
        self.old_obj = gdi32.SelectObject(self.mem_dc, self.hbmp)
        arr_type = ctypes.c_uint8 * (self.w * self.h * 4)
        self._buf = np.ctypeslib.as_array(arr_type.from_address(self.bits_ptr.value)).reshape(self.h, self.w, 4)

    def wait_fresh_frames(self, min_frames: int = 4, min_s: float = 0.150, max_s: float = 0.210) -> None:
        """
        Wait `min_s` for BTDB1 OpenGL + DWM composition to publish the new cursor position (under direct GDI BitBlt,
        zero ring-buffer lag -> 75ms comfortably clears worst-case DWM spikes!).
        """
        t0 = time.perf_counter()
        if self._cam is None:
            time.sleep(min_s)
            return
        target_seq = self._frame_seq + min_frames
        time.sleep(min_s)
        while self._frame_seq < target_seq and (time.perf_counter() - t0) < max_s:
            time.sleep(0.002)

    def grab_client_frame(self, rect: ClientRect) -> Optional[np.ndarray]:
        """Slice full BTDB1 client viewport from DXGI if enabled, else return None so caller uses WindowCapture."""
        if self._cam is not None:
            fr = self._latest
            if fr is None:
                fr = self._cam.get_latest_frame()
            if fr is not None:
                H, W = fr.shape[:2]
                x0 = max(0, min(W - 1, int(rect.left)))
                y0 = max(0, min(H - 1, int(rect.top)))
                x1 = max(x0 + 1, min(W, int(rect.left + rect.width)))
                y1 = max(y0 + 1, min(H, int(rect.top + rect.height)))
                return fr[y0:y1, x0:x1].copy()
        return None

    def grab(self, left: int, top: int) -> np.ndarray:
        il, it = int(left), int(top)
        if self._cam is not None:
            fr = self._latest
            if fr is None:
                fr = self._cam.get_latest_frame()
            H, W = fr.shape[:2]
            ir, ib = il + self.w, it + self.h
            if il >= 0 and it >= 0 and ir <= W and ib <= H:
                return fr[it:ib, il:ir].copy()
            cx0, cy0 = max(0, il), max(0, it)
            cx1, cy1 = min(W, ir), min(H, ib)
            sub = fr[cy0:cy1, cx0:cx1]
            return cv2.copyMakeBorder(
                sub, max(0, -it), max(0, ib - H), max(0, -il), max(0, ir - W), cv2.BORDER_REPLICATE
            )
        # Edge-safe GDI BitBlt(SRCCOPY): keep patch center exact even when top/left overhangs desktop 0!
        pad_l = max(0, -il)
        pad_t = max(0, -it)
        src_x = max(0, il)
        src_y = max(0, it)
        copy_w = max(1, self.w - pad_l)
        copy_h = max(1, self.h - pad_t)
        ok = gdi32.BitBlt(self.mem_dc, 0, 0, copy_w, copy_h, self.src_dc, src_x, src_y, SRCCOPY)
        if not ok:
            raise RuntimeError("FastPatchGrabber BitBlt(SRCCOPY) failed (screen locked?)")
        if pad_l == 0 and pad_t == 0:
            return self._buf[:, :, :3].copy()
        sub = self._buf[:copy_h, :copy_w, :3].copy()
        return cv2.copyMakeBorder(sub, pad_t, 0, pad_l, 0, cv2.BORDER_REPLICATE)

    def close(self) -> None:
        self._stop = True
        if self._thr is not None:
            self._thr.join(timeout=0.3)
            self._thr = None
        # Keep _SHARED_DXCAM alive across sweeps/maps to avoid DXGI recreate overhead
        self._cam = None
        if self.old_obj:
            gdi32.SelectObject(self.mem_dc, self.old_obj)
            self.old_obj = None
        if self.hbmp:
            gdi32.DeleteObject(self.hbmp)
            self.hbmp = None
        if self.mem_dc:
            gdi32.DeleteDC(self.mem_dc)
            self.mem_dc = None
        if self.src_dc:
            user32.ReleaseDC(0, self.src_dc)
            self.src_dc = None


MAPS_DATA_DIR = PROJECT_ROOT / "data" / "maps"
MAPS_CALIB_DIR = PROJECT_ROOT / "calibration" / "maps"
MAPS_CACHE_DIR = PROJECT_ROOT / "calibration" / "cache"

# Terrain LUT pixel encodings in calibration/maps/<slug>_terrain.png (240x320, 2px/cell)
TERRAIN_LAND = 0
TERRAIN_TRACK = 85
TERRAIN_WATER = 170
TERRAIN_BLOCKED = 255


def load_map_ckpt(slug: str) -> Tuple[Path, dict]:
    """Load per-map checkpoint JSON from calibration/cache/<slug>/state.json (or empty dict)."""
    cache_dir = MAPS_CACHE_DIR / slug
    state_path = cache_dir / "state.json"
    if state_path.exists():
        try:
            return cache_dir, json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[CKPT] WARNING: Could not read {state_path} ({e}); starting fresh state", flush=True)
    return cache_dir, {}


def save_map_ckpt(cache_dir: Path, state: dict) -> None:
    """Atomically write checkpoint JSON to calibration/cache/<slug>/state.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / "state.json.tmp"
    dst = cache_dir / "state.json"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, dst)


def clear_map_ckpt(slug: str) -> None:
    """Delete any cached checkpoint directory for `slug` (used by --fresh)."""
    cache_dir = MAPS_CACHE_DIR / slug
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"[CKPT] Cleared cache for '{slug}' -> {cache_dir}", flush=True)


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not s:
        raise ValueError(f"Invalid map name: {name!r}")
    return s


def crop_left_pitch_480x640(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    u0, v0, u1, v1 = LEFT_PITCH_UV
    x0, y0 = int(round(u0 * w)), int(round(v0 * h))
    x1, y1 = int(round(u1 * w)), int(round(v1 * h))
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_LINEAR)


def capture_clean_bg(cap: WindowCapture, n_frames: int = 7, delay_s: float = 0.05) -> Tuple[np.ndarray, ClientRect]:
    frames = []
    rect = None
    for _ in range(n_frames):
        frame, rect = cap.grab()
        if frame is not None and rect is not None:
            frames.append(crop_left_pitch_480x640(frame))
        time.sleep(delay_s)
    if not frames or rect is None:
        raise RuntimeError("Failed to capture BTDB1 window. Make sure Battles-Win is open and visible.")
    bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    return bg, rect


def detect_bloon_centroids(
    pitch_bgr: np.ndarray,
    clean_bg: np.ndarray,
    color: str = "red",
    min_area: float = 80.0,
    max_area: float = 6000.0,
) -> List[Tuple[float, float]]:
    diff = cv2.absdiff(pitch_bgr, clean_bg)
    diff_mag = diff.max(axis=2)
    b = pitch_bgr[:, :, 0].astype(np.int16)
    g = pitch_bgr[:, :, 1].astype(np.int16)
    r = pitch_bgr[:, :, 2].astype(np.int16)

    if color == "red":
        mask = (diff_mag > 28) & (r > 125) & ((r - g) > 42) & ((r - b) > 35)
    elif color == "blue":
        mask = (diff_mag > 28) & (b > 125) & ((b - r) > 42) & ((b - g) > 15)
    else:
        mask = diff_mag > 35

    mask_u8 = (mask.astype(np.uint8) * 255)
    # Ignore bottom/top 6px HUD seam artifacts
    mask_u8[:4, :] = 0
    mask_u8[-4:, :] = 0
    # Slight erosion separates closely-spaced bloons around sharp hairpin turns
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.erode(mask_u8, kern, iterations=1)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    pts: List[Tuple[float, float]] = []
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            cx, cy = float(centroids[i, 0]), float(centroids[i, 1])
            pts.append((cx, cy))
    return pts


def _in_hud_occlusion(x: float, y: float) -> bool:
    """Return True if canonical (x, y) lies behind the top-right x3 Boost circle or bottom-right timer HUD."""
    return bool((x > 400.0 and y < 135.0) or (x > 425.0 and y > 545.0))


def _near_hud_occlusion(x: float, y: float) -> bool:
    """Slightly expanded margin around HUD occlusion zones for track re-linking across hidden turns."""
    return bool((x > 380.0 and y < 155.0) or (x > 405.0 and y > 525.0))


def _build_hud_mask_4px(is_water: bool = False) -> np.ndarray:
    """
    Boolean mask on the 120x160 (4px/cell) grid of non-playable HUD overlays.
    - Land (`is_water=False`): ONLY mask the top green lives/name bar (`y < 32px -> gy < 8`).
      NEVER carve rectangular bites around the round x3 Boost button or curved bottom-right timer pill —
      BTDB1 naturally returns blocked/none over the circular buttons, preserving playable grass right up to their curves!
    - Water (`is_water=True`): also mask tight circular HUD regions (`x3` boost & timer pill) so Buccaneer
      doesn't waste probes inside HUD icons or pick up false blue timer pixels.
    """
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)
    m = np.zeros((gh, gw), dtype=bool)
    # Top lives/name bar: y < 32px (gy < 8) on Land, y < 36px (gy < 9) on Water
    m[: (9 if is_water else 8), :] = True
    if is_water:
        yy, xx = np.mgrid[0:gh, 0:gw]
        cx = xx * 4.0 + 2.0
        cy = yy * 4.0 + 2.0
        # Tight circular mask for top-right x3 Monkey Boost button
        m |= ((cx - 455.0) ** 2 + (cy - 72.0) ** 2) <= 56.0 ** 2
        # Tight circular mask for bottom-right timer pill
        m |= ((cx - 462.0) ** 2 + (cy - 606.0) ** 2) <= 52.0 ** 2
    return m


def _build_edge_band_mask_4px() -> np.ndarray:
    """
    Outer playable rim + former rectangular HUD bite regions on the 120x160 (4px) grid.
    Used for both `l3_region` (4px edge sharpness for tight Farm wall-packing) and `--edges-only` patching.
    """
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)
    m = np.zeros((gh, gw), dtype=bool)
    # All 4 outer playable edges (32px band on left/right/bottom, 28px below top lives bar)
    m[:, :8] = True
    m[:, gw - 8 :] = True
    m[gh - 8 :, :] = True
    m[8:15, :] = True
    # Former rectangular x3 Boost & bottom-right Timer HUD bite zones (so curved grass borders are recovered)
    m[8:36, 96:] = True
    m[132:, 102:] = True
    # Never include non-playable top lives bar (gy < 8)
    m[:8, :] = False
    return m


def track_trajectories(
    frame_dets: List[Tuple[float, List[Tuple[float, float]]]],
    max_jump_px: float = 34.0,
    max_gap_s: float = 0.85,
) -> List[List[Tuple[float, float, float]]]:
    """Velocity-consistent nearest-neighbor multi-object tracker returning [(x, y, t), ...] tracks."""
    active: List[List[Tuple[float, float, float]]] = []
    finished: List[List[Tuple[float, float, float]]] = []

    for t, pts in frame_dets:
        # Expire stale tracks (keep alive up to 2.0s if last seen entering the x3 Boost / Timer HUD occlusion!)
        still_active: List[List[Tuple[float, float, float]]] = []
        for tr in active:
            lx, ly, lt = tr[-1]
            eff_gap = 1.9 if _near_hud_occlusion(lx, ly) else max_gap_s
            if t - lt > eff_gap:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if not pts:
            continue

        used_pts = set()
        # Greedy match by distance to velocity-predicted position; penalize sudden 180-deg backtrack
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(active):
            lx, ly, lt = tr[-1]
            dt = max(1e-3, t - lt)
            hud_occl = _near_hud_occlusion(lx, ly) and dt > 0.25
            vx, vy, has_vel = 0.0, 0.0, False
            if len(tr) >= 3:
                px, py, pt = tr[-3]
                pdt = max(1e-3, lt - pt)
                vx = float(np.clip((lx - px) / pdt, -180.0, 180.0))
                vy = float(np.clip((ly - py) / pdt, -180.0, 180.0))
                has_vel = math.hypot(vx, vy) > 20.0
                ex, ey = (lx, ly) if hud_occl else (lx + vx * dt, ly + vy * dt)
            else:
                ex, ey = lx, ly
            eff_max_jump = min(135.0, 110.0 * dt + 24.0) if hud_occl else min(90.0, max(max_jump_px, 140.0 * dt + 14.0))
            for pi, (x, y) in enumerate(pts):
                d = math.hypot(x - ex, y - ey)
                if d > eff_max_jump:
                    continue
                if has_vel and not hud_occl:
                    step_dx, step_dy = x - lx, y - ly
                    step_len = math.hypot(step_dx, step_dy)
                    if step_len > 6.0:
                        cos_a = (step_dx * vx + step_dy * vy) / (step_len * math.hypot(vx, vy) + 1e-6)
                        if cos_a < -0.985:
                            continue  # Reject ~180-deg reverse snap to trailing bloon without breaking sharp hairpins
                pairs.append((d, ti, pi))

        pairs.sort(key=lambda z: z[0])
        matched_tr = set()
        for _, ti, pi in pairs:
            if ti in matched_tr or pi in used_pts:
                continue
            active[ti].append((pts[pi][0], pts[pi][1], t))
            matched_tr.add(ti)
            used_pts.add(pi)

        for pi, (x, y) in enumerate(pts):
            if pi not in used_pts:
                active.append([(x, y, t)])

    finished.extend(active)
    return finished


def path_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.sqrt((d * d).sum(axis=1)).sum())


def resample_polyline(pts: np.ndarray, n_samples: int = 200) -> np.ndarray:
    d = np.diff(pts, axis=0)
    seg = np.sqrt((d * d).sum(axis=1))
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n_samples, axis=0)
    grid = np.linspace(0.0, total, n_samples)
    xs = np.interp(grid, cum, pts[:, 0])
    ys = np.interp(grid, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)


def rdp_simplify(pts: np.ndarray, eps: float = 2.5) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(pts) <= 2:
        return pts
    start = pts[0]
    end = pts[-1]
    vec = end - start
    norm_sq = float(vec[0] * vec[0] + vec[1] * vec[1])
    if norm_sq < 1e-8:
        dists = np.linalg.norm(pts[1:-1] - start, axis=1)
    else:
        rel = pts[1:-1] - start
        t = np.clip((rel[:, 0] * vec[0] + rel[:, 1] * vec[1]) / norm_sq, 0.0, 1.0)
        proj = start + t[:, None] * vec[None, :]
        dists = np.linalg.norm(pts[1:-1] - proj, axis=1)
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = rdp_simplify(pts[: idx + 2], eps)
        right = rdp_simplify(pts[idx + 1 :], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def extend_endpoints_to_border(waypoints: np.ndarray, margin_px: float = 46.0) -> np.ndarray:
    """Snap entrance/exit waypoints cleanly to the 480x640 border if close."""
    out = waypoints.copy()
    for idx in (0, -1):
        x, y = float(out[idx, 0]), float(out[idx, 1])
        dists = [
            (x, 0.0, y),
            (MAP_WIDTH - x, MAP_WIDTH, y),
            (y, x, 0.0),
            (MAP_HEIGHT - y, x, MAP_HEIGHT),
        ]
        best_d, nx, ny = min(dists, key=lambda z: z[0])
        if best_d <= margin_px:
            out[idx, 0] = nx
            out[idx, 1] = ny
    return out


def cluster_and_fit_lanes(
    tracks: List[List[Tuple[float, float, float]]],
    rec_end_t: Optional[float] = None,
    min_len_px: float = 420.0,
    min_dur_s: float = 5.5,
    lane_merge_px: float = 32.0,
    rdp_eps: float = 4.5,
) -> Tuple[List[np.ndarray], float]:
    """Cluster complete bloon trajectories into 1+ distinct lanes and fit clean waypoints + RBS."""
    valid: List[Tuple[np.ndarray, float, float, float]] = []
    for tr in tracks:
        if len(tr) < 25:
            continue
        arr = np.array([(p[0], p[1]) for p in tr], dtype=np.float32)
        dur = tr[-1][2] - tr[0][2]
        plen = path_length(arr)
        if plen >= min_len_px and dur >= min_dur_s:
            valid.append((arr, plen, dur, tr[-1][2]))

    if not valid:
        return [], 0.0

    # Prefer tracks that BOTH entered AND exited the map border BEFORE recording ended
    # (NEVER count a disappearance behind the top-right x3 Boost or bottom-right Timer HUD as a valid exit!)
    if rec_end_t is not None:
        def _valid_border(pt: np.ndarray, m: float = 54.0) -> bool:
            if _in_hud_occlusion(float(pt[0]), float(pt[1])):
                return False
            return bool(pt[0] <= m or pt[0] >= MAP_WIDTH - m or pt[1] <= m or pt[1] >= MAP_HEIGHT - m)

        full_b2b = [
            v for v in valid
            if v[3] < rec_end_t - 0.6 and _valid_border(v[0][0]) and _valid_border(v[0][-1])
        ]
        if full_b2b:
            valid = full_b2b
        else:
            exited = [v for v in valid if v[3] < rec_end_t - 0.6 and _valid_border(v[0][-1])]
            if exited:
                valid = exited

    # Keep tracks within 72% of the 90th-percentile length (filters partial tracks without dropping shorter 2nd lanes!)
    ref_len = float(np.percentile([v[1] for v in valid], 90))
    complete = [v for v in valid if v[1] >= 0.72 * ref_len]
    if not complete:
        complete = valid

    # Resample each complete track to 200 evenly-spaced points for lane clustering
    clusters: List[List[Tuple[np.ndarray, float]]] = []
    for arr, _, dur, _ in complete:
        res = resample_polyline(arr, 200)
        placed = False
        for cl in clusters:
            ref = cl[0][0]
            # Symmetric Chamfer distance handles slight start/end clipping without splitting one lane into two
            dmat = np.linalg.norm(res[:, None, :] - ref[None, :, :], axis=2)
            chamfer = 0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean()))
            if chamfer <= lane_merge_px:
                cl.append((res, dur))
                placed = True
                break
        if not placed:
            clusters.append([(res, dur)])

    # Sort clusters by support count descending; drop 1-track outliers if a strong lane exists
    clusters.sort(key=lambda c: len(c), reverse=True)
    if len(clusters) > 1 and len(clusters[0]) >= 3:
        clusters = [c for c in clusters if len(c) >= 2]

    def _project_arc_s(pt: np.ndarray, lane: np.ndarray) -> float:
        """Project a 2D point onto a polyline and return its exact cumulative arc-length `s`."""
        if len(lane) < 2:
            return 0.0
        a = lane[:-1]
        ab = lane[1:] - a
        seg_lens = np.sqrt((ab * ab).sum(axis=1))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        best_d2 = float("inf")
        best_s = 0.0
        for i in range(len(seg_lens)):
            l2 = float(ab[i, 0] * ab[i, 0] + ab[i, 1] * ab[i, 1])
            if l2 < 1e-8:
                t = 0.0
            else:
                t = float(np.clip(((pt[0] - a[i, 0]) * ab[i, 0] + (pt[1] - a[i, 1]) * ab[i, 1]) / l2, 0.0, 1.0))
            px = a[i, 0] + t * ab[i, 0]
            py = a[i, 1] + t * ab[i, 1]
            d2 = float((pt[0] - px) ** 2 + (pt[1] - py) ** 2)
            if d2 < best_d2:
                best_d2 = d2
                best_s = float(cum[i] + t * seg_lens[i])
        return best_s

    fitted_lanes: List[np.ndarray] = []
    all_speeds: List[float] = []
    all_durs: List[float] = []
    kern = np.ones(5, dtype=np.float32) / 5.0
    for cl in clusters:
        mean_curve = np.median(np.stack([c[0] for c in cl], axis=0), axis=0)
        sm = mean_curve.copy()
        if len(sm) >= 7:
            sm[2:-2, 0] = np.convolve(mean_curve[:, 0], kern, mode="valid")
            sm[2:-2, 1] = np.convolve(mean_curve[:, 1], kern, mode="valid")
        simp = rdp_simplify(sm, eps=rdp_eps)
        simp = extend_endpoints_to_border(simp)
        fitted_lanes.append(simp)
        # Compute bloon speed along the SMOOTH fitted lane via projected endpoint arc-lengths (s_end - s_start) / dur_c
        # so per-frame centroid jitter NEVER inflates speed or underestimates RBS!
        for arr_c, dur_c in cl:
            if dur_c > 0.5:
                s_start = _project_arc_s(arr_c[0], simp)
                s_end = _project_arc_s(arr_c[-1], simp)
                arc_dist = s_end - s_start
                if arc_dist > 150.0:
                    all_speeds.append(arc_dist / dur_c)
            all_durs.append(dur_c)

    if all_speeds and fitted_lanes:
        med_speed = float(np.median(all_speeds))
        med_len = float(np.median([path_length(wp) for wp in fitted_lanes]))
        median_rbs = med_len / max(med_speed, 1e-3)
    else:
        median_rbs = float(np.median(all_durs)) if all_durs else 0.0
    return fitted_lanes, median_rbs


def record_bloon_tracks(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    duration_s: float = 34.0,
    color: str = "red",
    send_blue_after_s: Optional[float] = None,
    min_exited_tracks: int = 6,
) -> Tuple[List[np.ndarray], float]:
    """Capture left pitch at ~40-50 FPS and auto-stop once `min_exited_tracks` complete tracks exit."""
    print(f"[TRACK] Recording {color.upper()} bloons (up to {duration_s:.0f}s, auto-stop on {min_exited_tracks} exits)...", flush=True)
    t0 = time.perf_counter()
    dets: List[Tuple[float, List[Tuple[float, float]]]] = []
    sent_blue = False
    last_check_t = 0.0

    def _near_border(pt: Tuple[float, float], m: float = 30.0) -> bool:
        return pt[0] <= m or pt[0] >= MAP_WIDTH - m or pt[1] <= m or pt[1] >= MAP_HEIGHT - m

    max_dur = float(duration_s)
    while True:
        executor._guard()
        now = time.perf_counter() - t0
        if now >= max_dur:
            break
        if send_blue_after_s is not None and not sent_blue and now >= send_blue_after_s:
            _, rect = cap.grab()
            if rect is not None:
                user32.SetForegroundWindow(rect.hwnd)
                executor._send_key(VK_CODES["w"], hold_s=0.04)
                time.sleep(0.35)
                executor._send_key(VK_CODES["w"], hold_s=0.04)
                sent_blue = True
                print(f"[TRACK] Sent Spaced Blue test bloons at t={now:.1f}s", flush=True)

        frame, _ = cap.grab()
        if frame is not None:
            pitch = crop_left_pitch_480x640(frame)
            pts = detect_bloon_centroids(pitch, clean_bg, color=color)
            dets.append((now, pts))

        # Wait until t>=30s before auto-stopping so Round-2 alternating 2-lane maps (e.g. Indoor Pools)
        # ALWAYS finish multiple complete R1 AND R2 Red bloon tracks on BOTH lanes!
        if now >= 30.0 and (now - last_check_t) >= 1.0:
            last_check_t = now
            tmp_tracks = track_trajectories(dets)
            exited_cnt = 0
            for tr in tmp_tracks:
                if (
                    len(tr) >= 25
                    and tr[-1][2] < now - 0.6
                    and _near_border((tr[0][0], tr[0][1]), 54.0)
                    and (not _in_hud_occlusion(tr[0][0], tr[0][1]))
                    and _near_border((tr[-1][0], tr[-1][1]), 54.0)
                    and (not _in_hud_occlusion(tr[-1][0], tr[-1][1]))
                ):
                    arr = np.array([(p[0], p[1]) for p in tr], dtype=np.float32)
                    if path_length(arr) >= 500.0 and (tr[-1][2] - tr[0][2]) >= 5.5:
                        exited_cnt += 1
            if exited_cnt >= min_exited_tracks:
                print(f"[TRACK] Auto-stopped at t={now:.1f}s ({exited_cnt} complete tracks exited!)", flush=True)
                break
            if exited_cnt < 2 and now >= max_dur - 1.5 and max_dur < 46.0:
                # Extra grace period for ultra-long maps (RBS 23-28s like Battle Park / Battle River!)
                max_dur = min(46.0, max_dur + 8.0)
                print(f"[TRACK] Long map detected ({exited_cnt} exits at t={now:.1f}s); extending recording to {max_dur:.0f}s...", flush=True)
        time.sleep(0.015)

    tracks = track_trajectories(dets)
    rec_end_t = dets[-1][0] if dets else duration_s
    lanes, rbs = cluster_and_fit_lanes(tracks, rec_end_t=rec_end_t)
    print(
        f"[TRACK] Captured {len(dets)} frames -> {len(tracks)} raw tracks -> "
        f"{len(lanes)} lane(s), median RBS={rbs:.2f}s",
        flush=True,
    )
    for i, wp in enumerate(lanes):
        print(f"        Lane {i}: {len(wp)} waypoints, length={path_length(wp):.1f}px", flush=True)
    return lanes, rbs


def _cancel_held_tower(executor: LiveExecutor, rect: Optional[ClientRect] = None) -> None:
    """Drop any held tower on cursor using BTDB1 Steam's Esc hotkey + neutral wall click."""
    executor._guard()
    executor._send_key(VK_CODES["esc"], hold_s=0.045)
    time.sleep(0.06)
    if rect is not None:
        nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
        user32.SetCursorPos(nx, ny)
        time.sleep(0.03)
        user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        time.sleep(0.025)
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.025)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.06)
    else:
        user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        time.sleep(0.025)
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        time.sleep(0.05)


def _select_tower_slot(executor: LiveExecutor, rect: ClientRect, slot_idx: int) -> None:
    """
    Deselect any open tower panel / held tower, guarantee real Win32 foreground focus via
    a left-click inside BTDB1's neutral border wall, then pick up tower slot (1, 2, or 3)
    using BTDB1 Steam's layout-independent keyboard hotkeys ('1', '2', '3')!
    100% immune to 4-col vs 5-col tower dock shifts AND immune to Windows SetForegroundWindow blocks.
    """
    vk = VK_CODES[str(int(slot_idx))]
    user32.SetForegroundWindow(rect.hwnd)
    time.sleep(0.02)
    _cancel_held_tower(executor, rect)
    if user32.GetForegroundWindow() != rect.hwnd:
        nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
        user32.SetCursorPos(nx, ny)
        time.sleep(0.03)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.08)
    executor._send_key(vk, hold_s=0.055)
    time.sleep(0.11)


def classify_hover_patch(patch_bgr: np.ndarray, bg_patch_bgr: np.ndarray, ring_mask: np.ndarray) -> str:
    """
    Exact OpenGL alpha-blend classifier using MEDIAN over the outer range-circle ring [20..38] px
    (robust to passing bloons AND exact on every map color including bright blue water & white snow!):
      - Blocked circle: alpha~0.45 red overlay   -> dr > -2.0 AND (dr - dg) > +24 and (dr - db) > +18
      - Legal circle:   alpha~0.45 black overlay -> median relative luminance drops by >= 18%
      - Out of bounds:  no circle drawn          -> minimal luminance change
    """
    cur = patch_bgr.astype(np.float32)
    bg = bg_patch_bgr.astype(np.float32)
    delta = cur - bg
    db = float(np.median(delta[:, :, 0][ring_mask]))
    dg = float(np.median(delta[:, :, 1][ring_mask]))
    dr = float(np.median(delta[:, :, 2][ring_mask]))

    # Real red blocked circle (alpha~0.45 toward R=255) ALWAYS either raises R sharply (dr > +12)
    # OR keeps R bright (med_cur_r > 85 on near-white snow). On R=0 pure blue water (e.g. Battle River),
    # a LEGAL black circle gives dr=0, dg=-80, db=-110 with med_cur_r=0 — NEVER misclassify that as blocked!
    med_cur_r = float(np.median(cur[:, :, 2][ring_mask]))
    if (dr > 12.0 or med_cur_r > 85.0) and dr > -2.0 and (dr - dg) > 24.0 and (dr - db) > 18.0:
        return "blocked"

    cur_l = 0.114 * cur[:, :, 0] + 0.587 * cur[:, :, 1] + 0.299 * cur[:, :, 2]
    bg_l = 0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]
    # On pure-black backgrounds (e.g. Ink Blot ink puddles bg_l < 25), measure darkening over the
    # bright pixels in the ring (bg_l >= 25) so -45% darkening on nearby paper/rims is never drowned out!
    bright_ring = ring_mask & (bg_l >= 25.0)
    eval_mask = bright_ring if int(bright_ring.sum()) >= 60 else ring_mask
    med_bg_l = float(np.median(bg_l[eval_mask]))
    rel_dark = (float(np.median(cur_l[eval_mask])) - med_bg_l) / max(med_bg_l, 15.0)
    if rel_dark < -0.18:
        return "legal"
    return "none"


def drop_free_exit_spikes(
    cap: WindowCapture,
    executor: LiveExecutor,
    lanes: List[np.ndarray],
    count: int = 2,
    lane_idx: int = 0,
) -> None:
    """Drop free Practice-Mode Red Hot Spikes near track exit (0 footprint, supports multi-lane exits!)."""
    if not lanes:
        return
    wp = lanes[int(lane_idx) % len(lanes)]
    if len(wp) < 2:
        return
    _, rect = cap.grab()
    if rect is None:
        return
    # Place spikes ~45px back from exit along the final segment
    p_end = wp[-1]
    p_prev = wp[-2]
    vec = p_prev - p_end
    vlen = float(np.linalg.norm(vec))
    if vlen > 1e-3:
        frac = min(0.55, 45.0 / vlen)
        tx, ty = float(p_end[0] + vec[0] * frac), float(p_end[1] + vec[1] * frac)
    else:
        tx, ty = float(p_prev[0]), float(p_prev[1])
    tx = float(np.clip(tx, 24.0, MAP_WIDTH - 24.0))
    ty = float(np.clip(ty, 24.0, MAP_HEIGHT - 24.0))

    sp_u, sp_v = UI_UV["spikes"]
    sx_btn, sy_btn = rect.uv_to_screen(sp_u, sp_v)
    sx_dst, sy_dst = rect.offside_to_screen(tx, ty, LEFT_PITCH_UV)
    user32.SetForegroundWindow(rect.hwnd)
    for k in range(count):
        executor._guard()
        user32.SetCursorPos(sx_btn, sy_btn)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.08)
        user32.SetCursorPos(sx_dst + (k * 6 - 3), sy_dst)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.10)
    _cancel_held_tower(executor)
    print(f"[SURVIVE] Dropped {count} free Red Hot Spikes near exit ({tx:.0f}, {ty:.0f})", flush=True)


def _build_track_near_mask_4px(lanes: List[np.ndarray], margin_px: float = 40.0) -> np.ndarray:
    """Boolean mask on the 120x160 (4px/cell) grid of cells within `margin_px` of any track."""
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)
    m = np.zeros((gh, gw), dtype=np.uint8)
    thick = max(2, int(round((margin_px * 2.0) / 4.0)))
    for wp in lanes:
        pts = np.round(wp / 4.0).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [pts], False, 255, thickness=thick)
    return m > 0


def _place_temp_dart(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    upgrades_p2: int = 1,
) -> None:
    """Place a temporary Dart Monkey at canonical (cx, cy) so Practice Mode never leaks to Defeat during 4px sweep."""
    _cancel_held_tower(executor)
    _select_tower_slot(executor, rect, 1)
    sx, sy = rect.offside_to_screen(cx, cy, LEFT_PITCH_UV)
    user32.SetCursorPos(sx, sy)
    time.sleep(0.06)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.03)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.14)
    if upgrades_p2 > 0:
        # Click the newly placed Dart to select it, then upgrade path 2 (Sharp/Razor Shots)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.10)
        for _ in range(upgrades_p2):
            executor._send_key(VK_CODES["period"], hold_s=0.04)
            time.sleep(0.08)
        # Click neutral wall to deselect panel
        nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
        user32.SetCursorPos(nx, ny)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.08)
    print(f"[SURVIVE] Placed temp 0-{upgrades_p2} Dart defender at ({cx:.0f}, {cy:.0f})", flush=True)


_HUD_OCR = None


def _get_hud_ocr():
    """Lazy singleton recognition-only RapidOCR (~5ms per tiny HUD crop)."""
    global _HUD_OCR
    if _HUD_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _HUD_OCR = RapidOCR(use_det=False, use_cls=False)
    return _HUD_OCR


def _grab_full_client(
    rect: ClientRect,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> Optional[np.ndarray]:
    if patch_grab is not None:
        fr = patch_grab.grab_client_frame(rect)
        if fr is not None:
            return fr
    if cap is not None:
        fr, _ = cap.grab()
        if fr is not None:
            return fr
    return None


def _norm_ocr_digits(txt: str) -> str:
    return (
        txt.replace("O", "0")
        .replace("o", "0")
        .replace("Q", "0")
        .replace("I", "1")
        .replace("l", "1")
        .replace("S", "5")
    )


def _is_practice_alive(
    rect: ClientRect,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> bool:
    """
    100% deterministic Practice Mode alive check via the bright white 'PRACTICE MODE' top-right banner
    (white_frac ≈ 0.25 when actively in-game vs 0.000 on Defeat overlay, Main Menu, or Quit modal!).
    """
    fr = _grab_full_client(rect, patch_grab, cap)
    if fr is None:
        return False
    h, w = fr.shape[:2]
    u0, v0, u1, v1 = HUD_UV["practice_banner"]
    crop = fr[int(v0 * h) : int(v1 * h), int(u0 * w) : int(u1 * w)]
    if crop.size == 0:
        return False
    wf = float(np.mean((crop[:, :, 0] > 180) & (crop[:, :, 1] > 180) & (crop[:, :, 2] > 180)))
    return wf >= 0.08


def _read_hud_cash(
    rect: ClientRect,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> Optional[int]:
    """Read live cash integer directly from HUD_UV['cash'] (~5ms via rec-only RapidOCR)."""
    fr = _grab_full_client(rect, patch_grab, cap)
    if fr is None:
        return None
    h, w = fr.shape[:2]
    u0, v0, u1, v1 = HUD_UV["cash"]
    crop = fr[int(v0 * h) : int(v1 * h), int(u0 * w) : int(u1 * w)]
    if crop.size == 0:
        return None
    res, _ = _get_hud_ocr()(crop, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return None
    txt = str(res[0][0]).strip()
    digits = "".join(re.findall(r"\d+", _norm_ocr_digits(txt)))
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _read_sell_button(
    rect: ClientRect,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> Tuple[bool, Optional[int], str]:
    """
    Check if a tower upgrade panel is currently open by reading the bottom-left 'Sell: $xxx' button.
    Returns (is_selected, sell_value_or_None, raw_text).
    Wizard ground-truth sell values (80% sellback):
      0-0 ($425-$450) -> ~$340-$360
      1-0 ($625-$650) -> ~$500-$520
      2-0 Lightning ($1,825-$1,850) -> ~$1,460-$1,480 (>= 1200!)
    """
    fr = _grab_full_client(rect, patch_grab, cap)
    if fr is None:
        return False, None, ""
    h, w = fr.shape[:2]
    crop = fr[int(0.888 * h) : int(0.928 * h), int(0.318 * w) : int(0.422 * w)]
    if crop.size == 0:
        return False, None, ""
    res, _ = _get_hud_ocr()(crop, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return False, None, ""
    txt = str(res[0][0]).strip()
    low = txt.lower()
    is_sel = ("sell" in low) or ("se11" in low) or ("seli" in low) or ("sel:" in low)
    if not is_sel:
        return False, None, txt
    # Extract digits AFTER the word 'sell' so '11' in 'se11' never pollutes the dollar amount
    after = re.split(r"[:$]", txt, maxsplit=1)[-1] if (":" in txt or "$" in txt) else txt
    digits = "".join(re.findall(r"\d+", _norm_ocr_digits(after)))
    val = int(digits) if digits else None
    return True, val, txt


def _deselect_panel(
    rect: ClientRect,
    executor: LiveExecutor,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> None:
    """Click neutral center wall and verify the bottom-left tower panel closed cleanly."""
    nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
    for attempt in range(2):
        user32.SetCursorPos(nx, ny)
        time.sleep(0.04)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.03)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.11)
        is_sel, _, _ = _read_sell_button(rect, patch_grab, cap)
        if not is_sel:
            return
        executor._send_key(VK_CODES["esc"], hold_s=0.045)
        time.sleep(0.08)


def _select_tower_at(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> Tuple[bool, Optional[int]]:
    """Cancel any held tower, click (cx, cy) (with slight vertical offsets if needed), and verify Sell panel appeared."""
    _cancel_held_tower(executor, rect)
    for dy_off in (0.0, 5.0, -4.0):
        sx, sy = rect.offside_to_screen(cx, cy + dy_off, LEFT_PITCH_UV)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.05)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.035)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        time.sleep(0.15)
        is_sel, sell_val, _ = _read_sell_button(rect, patch_grab, cap)
        if is_sel:
            return True, sell_val
    return False, None


def _sell_temp_dart(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> bool:
    """Select and sell the temporary defender at (cx, cy), verifying the Sell panel disappears."""
    is_sel, sell_val = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        print(f"[SURVIVE] Tower at ({cx:.0f}, {cy:.0f}) not selectable (already gone?)", flush=True)
        return False
    # Click the red Sell button directly first (100% immune to keyboard focus quirks), fallback to Backspace
    sx_btn, sy_btn = rect.uv_to_screen(*UI_UV["panel_sell"])
    user32.SetCursorPos(sx_btn, sy_btn)
    time.sleep(0.05)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.035)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.16)
    still_sel, _, _ = _read_sell_button(rect, patch_grab, cap)
    if still_sel:
        executor._send_key(VK_CODES["backspace"], hold_s=0.05)
        time.sleep(0.18)
        still_sel, _, _ = _read_sell_button(rect, patch_grab, cap)
    gone = not still_sel
    print(f"[SURVIVE] Sold temp defender at ({cx:.0f}, {cy:.0f}) (sell=${sell_val}, gone={gone})", flush=True)
    return gone


def _buy_path1_step_selected(
    rect: ClientRect,
    executor: LiveExecutor,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
    target_sell_min: int,
    expected_cost_drop: int,
) -> Tuple[bool, Optional[int], Optional[int]]:
    """
    With a Wizard ALREADY selected, buy one Path-1 upgrade via ',' hotkey, falling back to clicking
    UI_UV['panel_upg_p1'] directly if neither sell_value nor cash confirmed the purchase.
    Returns (confirmed, cash_after, sell_after).
    """
    cash_before = _read_hud_cash(rect, patch_grab, cap)
    # 1. Try ',' hotkey first
    executor._send_key(VK_CODES["comma"], hold_s=0.05)
    time.sleep(0.16)
    _, sell_after, _ = _read_sell_button(rect, patch_grab, cap)
    cash_after = _read_hud_cash(rect, patch_grab, cap)
    ok_sell = sell_after is not None and sell_after >= target_sell_min
    ok_cash = (
        cash_before is not None
        and cash_after is not None
        and (cash_before - cash_after) >= expected_cost_drop
    )
    if ok_sell or ok_cash:
        return True, cash_after, sell_after

    # 2. Direct click fallback on Path-1 upgrade button
    px, py = rect.uv_to_screen(*UI_UV["panel_upg_p1"])
    user32.SetCursorPos(px, py)
    time.sleep(0.05)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.035)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.16)
    _, sell_after, _ = _read_sell_button(rect, patch_grab, cap)
    cash_after = _read_hud_cash(rect, patch_grab, cap)
    ok_sell = sell_after is not None and sell_after >= target_sell_min
    ok_cash = (
        cash_before is not None
        and cash_after is not None
        and (cash_before - cash_after) >= expected_cost_drop
    )
    return (ok_sell or ok_cash), cash_after, sell_after


def _place_temp_defender(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    slot_idx: int = 3,
    upg_p1: int = 1,
    upg_p2: int = 0,
    patch_grab: Optional[FastPatchGrabber] = None,
    cap: Optional[WindowCapture] = None,
) -> Tuple[bool, Optional[int]]:
    """
    Place a temporary Wizard (slot 3) at (cx, cy), VERIFY placement via 'Sell: $xxx' OCR,
    and apply exact verified Path-1 upgrades (1-0 Intense Magic, optionally 2-0 Lightning).
    Returns (placed_ok, confirmed_sell_val).
    """
    _cancel_held_tower(executor, rect)
    _select_tower_slot(executor, rect, slot_idx)
    sx, sy = rect.offside_to_screen(cx, cy, LEFT_PITCH_UV)
    user32.SetCursorPos(sx, sy)
    time.sleep(0.07)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.035)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.16)

    is_sel, sell_val = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        print(f"[SURVIVE] Placement at ({cx:.0f}, {cy:.0f}) failed (tower not selectable)", flush=True)
        _deselect_panel(rect, executor, patch_grab, cap)
        return False, None

    # Upgrade to 1-0 Intense Magic ($200 -> sell >= $460)
    if upg_p1 >= 1 and (sell_val is None or sell_val < 460):
        ok1, _, s1 = _buy_path1_step_selected(rect, executor, patch_grab, cap, target_sell_min=460, expected_cost_drop=130)
        if s1 is not None:
            sell_val = s1

    # Optionally upgrade to 2-0 Lightning ($1,200 -> sell >= $1,200)
    if upg_p1 >= 2 and (sell_val is None or sell_val < 1200):
        ok2, _, s2 = _buy_path1_step_selected(rect, executor, patch_grab, cap, target_sell_min=1200, expected_cost_drop=800)
        if s2 is not None:
            sell_val = s2

    _deselect_panel(rect, executor, patch_grab, cap)
    tier_str = "2-0" if (sell_val is not None and sell_val >= 1200) else ("1-0" if (sell_val is not None and sell_val >= 460) else "0-0")
    print(f"[SURVIVE] Placed temp slot-{slot_idx} Wizard at ({cx:.0f}, {cy:.0f}) -> verified {tier_str} (sell=${sell_val})", flush=True)
    return True, sell_val


def _upgrade_wizard_to_lightning(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
    min_cash: int = 1450,
) -> Tuple[bool, bool]:
    """
    Cash-verified & sell-value-verified 2-0 Lightning upgrade!
    - First reads live cash via HUD OCR (0 mouse moves, ~5ms). If cash < min_cash (default $1,450,
      preserving >= $250 so Dart stays affordable!), returns (False, False) immediately without
      interrupting the sweep!
    - When cash >= min_cash, selects Wizard (verifying 'Sell:' panel appeared!), buys Path 1 ONLY
      (never Path 2!), and confirms 2-0 Lightning strictly via (sell >= $1,200 OR cash dropped >= $800).
    Returns (confirmed_2_0, interrupted_held_tower).
    """
    cash_before = _read_hud_cash(rect, patch_grab, cap)
    if cash_before is None or cash_before < min_cash:
        return False, False

    is_sel, sell_before = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        print(f"[SURVIVE] 2-0 check (cash=${cash_before}): failed to select Wizard at ({cx:.0f}, {cy:.0f})", flush=True)
        _deselect_panel(rect, executor, patch_grab, cap)
        return False, True

    if sell_before is not None and sell_before >= 1200:
        _deselect_panel(rect, executor, patch_grab, cap)
        print(f"[SURVIVE] Wizard at ({cx:.0f}, {cy:.0f}) ALREADY 2-0 Lightning (sell=${sell_before})!", flush=True)
        return True, True

    # If still 0-0 (sell < $460), buy 1-0 Intense Magic ($200) first
    if sell_before is not None and sell_before < 460:
        _, cash_mid, sell_mid = _buy_path1_step_selected(
            rect, executor, patch_grab, cap, target_sell_min=460, expected_cost_drop=130
        )
        if sell_mid is not None:
            sell_before = sell_mid
        if cash_mid is not None and cash_mid < min_cash:
            _deselect_panel(rect, executor, patch_grab, cap)
            print(f"[SURVIVE] Upgraded 0-0 -> 1-0 (sell=${sell_before}, cash=${cash_mid}); waiting for ${min_cash} for 2-0", flush=True)
            return False, True

    confirmed, cash_after, sell_after = _buy_path1_step_selected(
        rect, executor, patch_grab, cap, target_sell_min=1200, expected_cost_drop=800
    )
    _deselect_panel(rect, executor, patch_grab, cap)
    print(
        f"[SURVIVE] 2-0 Lightning upgrade: cash ${cash_before} -> ${cash_after}, "
        f"sell ${sell_before} -> ${sell_after} | confirmed={confirmed}",
        flush=True,
    )
    return confirmed, True


def _buy_path2_step_selected(
    rect: ClientRect,
    executor: LiveExecutor,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
    target_sell_min: int,
    expected_cost_drop: int,
) -> Tuple[bool, Optional[int], Optional[int]]:
    """
    With a tower ALREADY selected, buy one Path-2 upgrade via '.' hotkey, falling back to clicking
    UI_UV['panel_upg_p2'] directly if neither sell_value nor cash confirmed the purchase.
    Returns (confirmed, cash_after, sell_after).
    """
    cash_before = _read_hud_cash(rect, patch_grab, cap)
    executor._send_key(VK_CODES["period"], hold_s=0.05)
    time.sleep(0.16)
    _, sell_after, _ = _read_sell_button(rect, patch_grab, cap)
    cash_after = _read_hud_cash(rect, patch_grab, cap)
    ok_sell = sell_after is not None and sell_after >= target_sell_min
    ok_cash = (
        cash_before is not None
        and cash_after is not None
        and (cash_before - cash_after) >= expected_cost_drop
    )
    if ok_sell or ok_cash:
        return True, cash_after, sell_after

    px, py = rect.uv_to_screen(*UI_UV["panel_upg_p2"])
    user32.SetCursorPos(px, py)
    time.sleep(0.05)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.035)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.16)
    _, sell_after, _ = _read_sell_button(rect, patch_grab, cap)
    cash_after = _read_hud_cash(rect, patch_grab, cap)
    ok_sell = sell_after is not None and sell_after >= target_sell_min
    ok_cash = (
        cash_before is not None
        and cash_after is not None
        and (cash_before - cash_after) >= expected_cost_drop
    )
    return (ok_sell or ok_cash), cash_after, sell_after


def _upgrade_wizard_to_fireball(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
    min_cash: int = 500,
) -> Tuple[bool, bool]:
    """
    Upgrade a 1-0 Wizard to 1-1 Fireball (+$250, sell >= $740) for massive early AoE group popping
    on short / 2-lane maps before saving $1,200 for Lightning!
    """
    cash_before = _read_hud_cash(rect, patch_grab, cap)
    if cash_before is None or cash_before < min_cash:
        return False, False
    is_sel, sell_before = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        _deselect_panel(rect, executor, patch_grab, cap)
        return False, True
    if sell_before is not None and sell_before >= 740:
        _deselect_panel(rect, executor, patch_grab, cap)
        return True, True
    confirmed, cash_after, sell_after = _buy_path2_step_selected(
        rect, executor, patch_grab, cap, target_sell_min=740, expected_cost_drop=150
    )
    _deselect_panel(rect, executor, patch_grab, cap)
    print(
        f"[SURVIVE] 1-1 Fireball upgrade at ({cx:.0f},{cy:.0f}): cash ${cash_before} -> ${cash_after}, "
        f"sell ${sell_before} -> ${sell_after} | confirmed={confirmed}",
        flush=True,
    )
    return confirmed, True


def _upgrade_wizard_to_2_2(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
    min_cash: int = 1000,
) -> Tuple[bool, bool]:
    """
    Upgrade an ALREADY 2-0 Lightning Wizard to 2-2 (Fireball $250 + Monkey Sense Camo $500 = $750,
    sell >= $2,000) once cash >= min_cash (reserves >= $250 for Dart).
    Returns (confirmed_2_2, interrupted_held_tower).
    """
    cash_before = _read_hud_cash(rect, patch_grab, cap)
    if cash_before is None or cash_before < min_cash:
        return False, False

    is_sel, sell_before = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        _deselect_panel(rect, executor, patch_grab, cap)
        return False, True

    if sell_before is not None and sell_before >= 2000:
        _deselect_panel(rect, executor, patch_grab, cap)
        return True, True

    cur_sell = sell_before
    # Step 1: 2-1 Fireball ($250 -> sell >= $1,660)
    if cur_sell is None or cur_sell < 1660:
        _, _, s1 = _buy_path2_step_selected(rect, executor, patch_grab, cap, target_sell_min=1660, expected_cost_drop=150)
        if s1 is not None:
            cur_sell = s1
    # Step 2: 2-2 Monkey Sense Camo ($500 -> sell >= $2,000)
    confirmed, cash_after, s2 = _buy_path2_step_selected(rect, executor, patch_grab, cap, target_sell_min=2000, expected_cost_drop=350)
    if s2 is not None:
        cur_sell = s2
    confirmed = bool(confirmed or (cur_sell is not None and cur_sell >= 2000))
    _deselect_panel(rect, executor, patch_grab, cap)
    print(
        f"[SURVIVE] 2-2 Camo+Fireball upgrade: cash ${cash_before} -> ${cash_after}, "
        f"sell ${sell_before} -> ${cur_sell} | confirmed={confirmed}",
        flush=True,
    )
    return confirmed, True


def _place_bonus_triple_dart(
    rect: ClientRect,
    executor: LiveExecutor,
    cx: float,
    cy: float,
    patch_grab: Optional[FastPatchGrabber],
    cap: Optional[WindowCapture],
) -> bool:
    """Place a verified 0-3 Triple Darts ($910 -> sell ~$728) at an already-swept spot for R12-R18+ insurance."""
    _cancel_held_tower(executor, rect)
    _select_tower_slot(executor, rect, 1)
    sx, sy = rect.offside_to_screen(cx, cy, LEFT_PITCH_UV)
    user32.SetCursorPos(sx, sy)
    time.sleep(0.07)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.035)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.16)

    is_sel, sell_v = _select_tower_at(rect, executor, cx, cy, patch_grab, cap)
    if not is_sel:
        _deselect_panel(rect, executor, patch_grab, cap)
        return False
    # 0-1 ($140 -> sell ~$272), 0-2 ($170 -> sell ~$408), 0-3 ($400 -> sell ~$728)
    for tgt_sell, drop in ((240, 80), (370, 100), (650, 260)):
        if sell_v is None or sell_v < tgt_sell:
            _, _, sv = _buy_path2_step_selected(rect, executor, patch_grab, cap, target_sell_min=tgt_sell, expected_cost_drop=drop)
            if sv is not None:
                sell_v = sv
    _deselect_panel(rect, executor, patch_grab, cap)
    print(f"[SURVIVE] Placed bonus 0-3 Triple Darts at ({cx:.0f}, {cy:.0f}) -> verified sell=${sell_v}", flush=True)
    return True


def _pick_relocate_spots(
    probed: np.ndarray,
    lanes: List[np.ndarray],
    avoid_xy: Tuple[float, float],
    min_sep_px: float = 90.0,
    max_candidates: int = 5,
    deep_interior: bool = False,
) -> List[Tuple[float, float]]:
    """
    Return top already-swept legal interior land spots >= 90px away from `avoid_xy`.
    When `deep_interior=True` (for mid-L3 bonus Triple Darts), requires `min_track_d >= 58px` and a
    7x7 all-legal neighborhood so ZERO L3 boundary cells exist within 40px of the placed tower!
    """
    gh, gw = probed.shape
    t_pts = np.vstack([resample_polyline(wp, 200) for wp in lanes]) if lanes else np.array([[240.0, 320.0]])
    ax, ay = avoid_xy
    scored: List[Tuple[float, float, float]] = []
    track_ds = (58.0,) if deep_interior else (48.0, 40.0, 30.0)
    rad = 3 if deep_interior else 2
    for min_track_d in track_ds:
        for gy in range(8, gh - 8, 2):
            cy = gy * 4 + 2.0
            if cy < 52.0 or cy > 588.0:
                continue
            for gx in range(8, gw - 8, 2):
                if probed[gy, gx] != 1:
                    continue
                if not np.all(probed[gy - rad : gy + rad + 1, gx - rad : gx + rad + 1] == 1):
                    continue
                cx = gx * 4 + 2.0
                if cx < 52.0 or cx > 428.0:
                    continue
                if math.hypot(cx - ax, cy - ay) < min_sep_px:
                    continue
                d2 = ((t_pts[:, 0] - cx) ** 2 + (t_pts[:, 1] - cy) ** 2)
                if float(np.sqrt(d2.min())) < min_track_d:
                    continue
                cov = float((d2 <= 145.0 ** 2).sum())
                if cov <= 0.0:
                    continue
                scored.append((cov, cx, cy))
        if scored:
            break
    scored.sort(key=lambda z: -z[0])
    chosen: List[Tuple[float, float]] = []
    for _, cx, cy in scored:
        if all(math.hypot(cx - ox, cy - oy) >= 28.0 for ox, oy in chosen):
            chosen.append((cx, cy))
            if len(chosen) >= max_candidates:
                break
    return chosen


def _pick_defender_spots(
    probed: np.ndarray,
    lanes: List[np.ndarray],
    max_candidates: int = 6,
) -> List[Tuple[float, float]]:
    """
    Return top HIGHEST TRACK-COVERAGE legal L0 interior spots with generous clearance (>=48px from track)
    so larger-footprint towers like Wizard (r=18px) ALWAYS place cleanly!
    """
    gh, gw = probed.shape
    t_pts = np.vstack([resample_polyline(wp, 200) for wp in lanes]) if lanes else np.array([[240.0, 320.0]])
    scored: List[Tuple[float, float, float]] = []
    for min_track_d, need_nbrs in ((48.0, True), (42.0, False), (30.0, False)):
        for gy in range(4, gh, 8):
            cy = gy * 4 + 2.0
            if cy < 60.0 or cy > 580.0:
                continue
            for gx in range(4, gw, 8):
                if probed[gy, gx] != 1:
                    continue
                if need_nbrs:
                    ok_n = 0
                    for dgy, dgx in ((-8, 0), (8, 0), (0, -8), (0, 8)):
                        ny, nx = gy + dgy, gx + dgx
                        if 0 <= ny < gh and 0 <= nx < gw and probed[ny, nx] == 1:
                            ok_n += 1
                    if ok_n < 3:
                        continue
                cx = gx * 4 + 2.0
                if cx < 34.0 or cx > 446.0:
                    continue
                d2 = ((t_pts[:, 0] - cx) ** 2 + (t_pts[:, 1] - cy) ** 2)
                min_d = float(np.sqrt(d2.min()))
                if min_d < min_track_d:
                    continue
                cov = float((d2 <= 145.0 ** 2).sum())
                if cov <= 0.0:
                    continue
                scored.append((cov, cx, cy))
        if scored:
            break
    scored.sort(key=lambda z: -z[0])
    chosen: List[Tuple[float, float]] = []
    for _, cx, cy in scored:
        if all(math.hypot(cx - ox, cy - oy) >= 32.0 for ox, oy in chosen):
            chosen.append((cx, cy))
            if len(chosen) >= max_candidates:
                break
    return chosen


def compute_top_dart_spots(
    land_4px: np.ndarray,
    lanes: List[np.ndarray],
    n_spots: int = 24,
    min_sep_px: float = 36.0,
) -> List[Tuple[float, float]]:
    """
    Pareto-optimal geometric spot selector over the 4px legal land mask:
      scores every legal spot near the track by multi-segment coverage (r=100,125,150) +
      collinear straightaway alignment (Juggernaut) + entrance/exit value, with greedy NMS.
    """
    if not lanes:
        return []
    # Sample track densely every ~4px
    samples = []
    tangents = []
    fracs = []
    for wp in lanes:
        res = resample_polyline(wp, 300)
        diffs = np.diff(res, axis=0, append=res[-1:] + (res[-1:] - res[-2:-1]))
        norms = np.linalg.norm(diffs, axis=1, keepdims=True).clip(min=1e-5)
        samples.append(res)
        tangents.append(diffs / norms)
        fracs.append(np.linspace(0.0, 1.0, len(res)))
    t_pts = np.vstack(samples).astype(np.float32)       # (M, 2)
    t_tan = np.vstack(tangents).astype(np.float32)      # (M, 2)
    t_frac = np.concatenate(fracs).astype(np.float32)   # (M,)

    # Candidate points = solid legal 4px cells (>=5 legal cells in 3x3 neighborhood to reject isolated specks).
    # Prefer within 48px of track; on sparse-land maps (e.g. Hydro Dam), automatically expand to 105px -> 165px -> all land!
    solid_land = cv2.filter2D(land_4px.astype(np.uint8), -1, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT) >= 5
    base_land = land_4px & solid_land
    cands = np.zeros((0, 2), dtype=np.float32)
    for margin_px in (48.0, 105.0, 165.0, None):
        mask = base_land if margin_px is None else (_build_track_near_mask_4px(lanes, margin_px=margin_px) & base_land)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        pts_m = np.stack([xs * 4.0 + 2.0, ys * 4.0 + 2.0], axis=1).astype(np.float32)
        keep = (pts_m[:, 0] >= 18.0) & (pts_m[:, 0] <= 462.0) & (pts_m[:, 1] >= 36.0) & (pts_m[:, 1] <= 618.0)
        pts_m = pts_m[keep]
        cands = pts_m
        # Need enough spatially separated candidates to fill n_spots (at least ~350 cells for 48px band)
        if len(cands) >= max(350, n_spots * 14):
            break
    if len(cands) == 0:
        return []

    # Pairwise distances (N, M)
    diff = t_pts[None, :, :] - cands[:, None, :]        # (N, M, 2)
    dist2 = (diff * diff).sum(axis=2)                   # (N, M)
    cov100 = (dist2 <= 100.0 ** 2).sum(axis=1).astype(np.float32)
    cov125 = (dist2 <= 125.0 ** 2).sum(axis=1).astype(np.float32)
    cov150 = (dist2 <= 150.0 ** 2).sum(axis=1).astype(np.float32)

    # Collinear Juggernaut straightaway score: points along track within r=150 whose tangent aligns with ray from cand
    dist = np.sqrt(dist2).clip(min=1.0)
    ray = diff / dist[:, :, None]
    align = np.abs((ray * t_tan[None, :, :]).sum(axis=2))
    jug_score = ((dist2 <= 155.0 ** 2) & (align >= 0.92)).sum(axis=1).astype(np.float32)

    # Multi-bucket selection: 2 entrance, 2 exit, 6 Juggernaut straightaway, rest max multi-segment coverage
    min_idx = dist2.argmin(axis=1)
    nearest_frac = t_frac[min_idx]
    cov_score = cov100 * 1.4 + cov125 * 1.0 + cov150 * 0.6

    chosen: List[Tuple[float, float]] = []

    def _pick_from(score_arr: np.ndarray, mask: np.ndarray, k: int) -> None:
        order = np.argsort(-score_arr)
        picked = 0
        for idx in order:
            if picked >= k or len(chosen) >= n_spots:
                break
            if not mask[idx]:
                continue
            cx, cy = float(cands[idx, 0]), float(cands[idx, 1])
            if all(math.hypot(cx - ox, cy - oy) >= min_sep_px for ox, oy in chosen):
                chosen.append((cx, cy))
                picked += 1

    _pick_from(cov_score, nearest_frac <= 0.16, 2)
    _pick_from(cov_score, nearest_frac >= 0.80, 2)
    _pick_from(jug_score + 0.3 * cov_score, np.ones(len(cands), dtype=bool), 6)
    _pick_from(cov_score, np.ones(len(cands), dtype=bool), n_spots)
    return chosen


def refine_spots_1px_live(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    spots: List[Tuple[float, float]],
    lanes: List[np.ndarray],
    slot_idx: int = 1,
    settle_s: float = 0.150,
    land_4px: Optional[np.ndarray] = None,
    ckpt_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[float, float]], bool]:
    """
    Live 1px pixel-hugging hill-climb for each top candidate spot with incremental checkpoint/resume:
    marches each spot inward toward the nearest track segment in 1px steps until the red transition,
    then steps back a 2px safety margin (and verifies inside `land_4px` if provided) so 24/24 spots
    are guaranteed cleanly legal in both the 2px terrain LUT and live gameplay!
    Returns (refined_spots, completed_all).
    """
    if not spots or not lanes:
        return spots, True

    # Resume from checkpoint if already partially or fully refined!
    state: dict = {}
    refined: List[Tuple[float, float]] = []
    if ckpt_dir is not None:
        state_path = ckpt_dir / "state.json"
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception:
                state = {}
        if state.get("refine_done") and state.get("top_spots_refined"):
            cached_pts = [(float(p[0]), float(p[1])) for p in state["top_spots_refined"]]
            print(f"[CKPT] Loaded {len(cached_pts)} already-refined 1px Dart spots from cache!", flush=True)
            return cached_pts, True
        if state.get("top_spots_refined"):
            refined = [(float(p[0]), float(p[1])) for p in state["top_spots_refined"]]
            print(f"[CKPT] Resuming 1px refinement from spot {len(refined)}/{len(spots)}!", flush=True)

    _, rect = cap.grab()
    if rect is None:
        return (refined + list(spots[len(refined) :])), False
    t_pts = np.vstack([resample_polyline(wp, 300) for wp in lanes]).astype(np.float32)

    u0, v0, u1, v1 = LEFT_PITCH_UV
    scale_x = ((u1 - u0) * rect.width) / MAP_WIDTH
    scale_y = ((v1 - v0) * rect.height) / MAP_HEIGHT
    r_can = 52
    patch_sz = 2 * r_can + 1
    yy, xx = np.ogrid[-r_can : r_can + 1, -r_can : r_can + 1]
    ring_mask = (xx * xx + yy * yy >= 38 * 38) & (xx * xx + yy * yy <= 50 * 50)
    bg_pad = cv2.copyMakeBorder(clean_bg, r_can, r_can, r_can, r_can, cv2.BORDER_REPLICATE)
    half_sw = int(round(r_can * scale_x))
    half_sh = int(round(r_can * scale_y))
    patch_grab = FastPatchGrabber(2 * half_sw + 1, 2 * half_sh + 1)
    hud_sx, hud_sy = rect.uv_to_screen(0.65, 0.25)
    base_hud_l = float(patch_grab.grab(hud_sx - half_sw, hud_sy - half_sh)[half_sh - 6 : half_sh + 7, half_sw - 12 : half_sw + 13].mean())

    def _flush_refine(done: bool) -> None:
        if ckpt_dir is None:
            return
        state["top_spots_refined"] = [[float(p[0]), float(p[1])] for p in refined]
        state["refine_done"] = bool(done)
        save_map_ckpt(ckpt_dir, state)

    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    t0 = time.perf_counter()
    completed = True
    try:
        _cancel_held_tower(executor)
        _select_tower_slot(executor, rect, slot_idx)

        def _in_land_mask(cx: float, cy: float) -> bool:
            if land_4px is None:
                return True
            gh_m, gw_m = land_4px.shape
            gx = int(round(cx)) // 4
            gy = int(round(cy)) // 4
            return bool(0 <= gy < gh_m and 0 <= gx < gw_m and land_4px[gy, gx])

        none_streak = 0

        def _is_legal(cx: float, cy: float) -> bool:
            nonlocal none_streak
            executor._guard()
            icx, icy = int(round(cx)), int(round(cy))
            if icx < 8 or icx >= int(MAP_WIDTH) - 8 or icy < 8 or icy >= int(MAP_HEIGHT) - 8:
                return False
            sx, sy = rect.offside_to_screen(float(icx), float(icy), LEFT_PITCH_UV)
            user32.SetCursorPos(sx, sy)
            user32.mouse_event(0x0001, 1, 0, 0, 0)
            user32.mouse_event(0x0001, -1, 0, 0, 0)
            patch_grab.wait_fresh_frames(min_frames=4, min_s=settle_s, max_s=max(0.210, settle_s + 0.060))
            sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
            patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
            bg_patch = bg_pad[icy : icy + patch_sz, icx : icx + patch_sz]
            st = classify_hover_patch(patch, bg_patch, ring_mask)
            if st == "none":
                patch_grab.wait_fresh_frames(min_frames=3, min_s=0.055, max_s=0.100)
                sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
                patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
                st = classify_hover_patch(patch, bg_patch, ring_mask)
            if st == "none":
                none_streak += 1
                if none_streak >= 2:
                    print(f"[1PX] Held tower lost (none_streak={none_streak}) — re-selecting slot {slot_idx}!", flush=True)
                    _select_tower_slot(executor, rect, slot_idx)
                    none_streak = 0
                    user32.SetCursorPos(sx, sy)
                    user32.mouse_event(0x0001, 1, 0, 0, 0)
                    user32.mouse_event(0x0001, -1, 0, 0, 0)
                    patch_grab.wait_fresh_frames(min_frames=4, min_s=settle_s, max_s=max(0.210, settle_s + 0.060))
                    sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
                    patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
                    st = classify_hover_patch(patch, bg_patch, ring_mask)
            else:
                none_streak = 0
            return st == "legal"

        start_i = len(refined)
        for s_idx in range(start_i, len(spots)):
            if s_idx > start_i and (s_idx - start_i) % 6 == 0:
                if not _is_practice_alive(rect, patch_grab, cap):
                    print(f"[1PX] WARNING: Practice Mode ended at spot {s_idx}/{len(spots)}; checkpointing and stopping!", flush=True)
                    completed = False
                    break
                _flush_refine(done=False)

            x0, y0 = spots[s_idx]
            dists = np.linalg.norm(t_pts - np.array([x0, y0], dtype=np.float32), axis=1)
            nearest = t_pts[int(np.argmin(dists))]
            vec = nearest - np.array([x0, y0], dtype=np.float32)
            vlen = float(np.linalg.norm(vec))
            if vlen < 1e-3:
                refined.append((x0, y0))
                continue
            ux, uy = float(vec[0] / vlen), float(vec[1] / vlen)
            best_x, best_y = round(x0), round(y0)
            if _is_legal(best_x, best_y):
                hit_red = False
                for step in range(1, 7):
                    nx, ny = round(x0 + ux * step), round(y0 + uy * step)
                    if (nx, ny) == (best_x, best_y):
                        continue
                    if _is_legal(nx, ny):
                        best_x, best_y = nx, ny
                    else:
                        hit_red = True
                        break
                if hit_red:
                    safe_x = round(best_x - ux * 2.0)
                    safe_y = round(best_y - uy * 2.0)
                    if _in_land_mask(safe_x, safe_y) and _is_legal(safe_x, safe_y):
                        best_x, best_y = safe_x, safe_y
                    elif not _in_land_mask(best_x, best_y):
                        best_x, best_y = round(x0), round(y0)
                elif not _in_land_mask(best_x, best_y):
                    for back in range(1, 7):
                        bx, by = round(best_x - ux * back), round(best_y - uy * back)
                        if _in_land_mask(bx, by) and _is_legal(bx, by):
                            best_x, best_y = bx, by
                            break
                    else:
                        best_x, best_y = round(x0), round(y0)
            else:
                for step in range(1, 9):
                    nx, ny = round(x0 - ux * step), round(y0 - uy * step)
                    if _is_legal(nx, ny):
                        safe_x = round(x0 - ux * (step + 2))
                        safe_y = round(y0 - uy * (step + 2))
                        if _in_land_mask(safe_x, safe_y) and _is_legal(safe_x, safe_y):
                            best_x, best_y = safe_x, safe_y
                        elif _in_land_mask(nx, ny):
                            best_x, best_y = nx, ny
                        break
            refined.append((float(best_x), float(best_y)))
        completed = completed and (len(refined) == len(spots))
    finally:
        _flush_refine(done=completed)
        winmm.timeEndPeriod(1)
        patch_grab.close()
        _cancel_held_tower(executor)

    print(f"[1PX] Refined {len(refined)}/{len(spots)} top Dart spots (2px safe margin, done={completed}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return refined, completed


def sweep_quadtree_4px(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    slot_idx: int,
    lanes: List[np.ndarray],
    exclude_mask_4px: Optional[np.ndarray] = None,
    settle_s: float = 0.150,
    label: str = "Dart",
    use_temp_defender: bool = False,
    defender_slot: int = 3,
    defender_upgrades_p2: int = 1,
    land_mask_for_defender: Optional[np.ndarray] = None,
    ckpt_dir: Optional[Path] = None,
    ckpt_key: str = "land",
    edges_only: bool = False,
) -> Tuple[np.ndarray, bool]:
    """
    Adaptive 4-level coarse-to-fine quadtree sweep (32px -> 16px -> 8px -> 4px) on the 120x160 (4px) grid
    covering the FULL playable border [x in 6..474, y in 34..634], with stage-by-stage AND incremental checkpoint/resume!
    When `edges_only=True`, preserves cached interior cells and re-sweeps ONLY the outer rim + curved HUD zones (~90s).
    Returns (legal_4px[160, 120], completed_alive).
    """
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)  # 120 x 160
    is_water_sweep = bool(ckpt_key == "water" or slot_idx == 2)
    # Pre-exclude non-playable HUD overlays + track centerline (+ Land on Water sweeps!) for 2x-5x faster sweeps!
    hud_mask_4px = _build_hud_mask_4px(is_water=is_water_sweep)
    track_core_4px = _build_track_near_mask_4px(lanes, margin_px=(8.0 if is_water_sweep else 10.0)) if lanes else np.zeros((gh, gw), dtype=bool)
    eff_exclude = hud_mask_4px | track_core_4px
    if exclude_mask_4px is not None:
        eff_exclude = eff_exclude | exclude_mask_4px

    # -1 = unprobed, 0 = blocked/none, 1 = legal
    probed = np.full((gh, gw), -1, dtype=np.int8)
    probed[eff_exclude] = 0

    stage_order = {"none": 0, "L0": 1, "L1": 2, "L2": 3, "L3": 4, "done": 5}
    ckpt_state: dict = {}
    stage_done = "none"
    stale_patch_spots: List[Tuple[float, float]] = []
    npy_path = (ckpt_dir / f"probed_{ckpt_key}.npy") if ckpt_dir is not None else None

    if ckpt_dir is not None:
        state_path = ckpt_dir / "state.json"
        if state_path.exists():
            try:
                ckpt_state = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception:
                ckpt_state = {}
        stage_done = str(ckpt_state.get(f"{ckpt_key}_stage", "none"))
        if npy_path is not None and npy_path.exists():
            try:
                loaded = np.load(str(npy_path))
                if loaded.shape == (gh, gw):
                    probed = loaded.astype(np.int8)
                    probed[eff_exclude] = 0
                    if edges_only and not is_water_sweep:
                        edge_band = _build_edge_band_mask_4px() & (~eff_exclude)
                        probed[edge_band] = -1
                        stage_done = "none"
                        print(
                            f"[EDGES] Reset {int(edge_band.sum())} outer-rim/HUD-edge cells to -1 "
                            f"(preserving {int((probed != -1).sum())} cached interior cells)!",
                            flush=True,
                        )
                    elif stage_done == "done":
                        final_mask = probed == 1
                        final_clean = cv2.medianBlur(final_mask.astype(np.uint8) * 255, 3) > 127
                        if is_water_sweep:
                            final_clean[hud_mask_4px] = False
                            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(final_clean.astype(np.uint8) * 255)
                            for ci in range(1, n_cc):
                                if int(cc_stats[ci, cv2.CC_STAT_AREA]) < 16:
                                    final_clean[cc_lbl == ci] = False
                        print(
                            f"[CKPT] Loaded completed {label} 4px mask from cache "
                            f"({100.0 * final_clean.mean():.1f}% legal) — skipping sweep!",
                            flush=True,
                        )
                        return final_clean, True
                    # Reset cells around the prior dead match's occluded defender spots so this fresh match re-measures them!
                    if not edges_only:
                        prev_occ = ckpt_state.get(f"{ckpt_key}_occluded", [])
                        for pt in prev_occ:
                            ox, oy = float(pt[0]), float(pt[1])
                            stale_patch_spots.append((ox, oy))
                            for gy_i in range(gh):
                                cy_i = gy_i * 4 + 2.0
                                if abs(cy_i - oy) > 34.0:
                                    continue
                                for gx_i in range(gw):
                                    cx_i = gx_i * 4 + 2.0
                                    if (cx_i - ox) ** 2 + (cy_i - oy) ** 2 <= 34.0 ** 2:
                                        if not eff_exclude[gy_i, gx_i]:
                                            probed[gy_i, gx_i] = -1
                        probed_cnt = int((probed != -1).sum())
                        print(
                            f"[CKPT] Resuming {label} sweep from stage='{stage_done}' "
                            f"({probed_cnt}/{gh * gw} cells cached, {len(stale_patch_spots)} prior occluded spot(s) reset)!",
                            flush=True,
                        )
            except Exception as e:
                print(f"[CKPT] WARNING: Failed loading {npy_path} ({e}); restarting {label} sweep", flush=True)
                stage_done = "none"

    _, rect = cap.grab()
    if rect is None:
        raise RuntimeError("BTDB1 window unavailable during quadtree sweep")

    u0, v0, u1, v1 = LEFT_PITCH_UV
    scale_x = ((u1 - u0) * rect.width) / MAP_WIDTH
    scale_y = ((v1 - v0) * rect.height) / MAP_HEIGHT
    r_can = 52
    patch_sz = 2 * r_can + 1
    yy, xx = np.ogrid[-r_can : r_can + 1, -r_can : r_can + 1]
    ring_mask = (xx * xx + yy * yy >= 38 * 38) & (xx * xx + yy * yy <= 50 * 50)
    center_mask = (xx * xx + yy * yy <= 10 * 10)
    bg_pad = cv2.copyMakeBorder(clean_bg, r_can, r_can, r_can, r_can, cv2.BORDER_REPLICATE)
    half_sw = int(round(r_can * scale_x))
    half_sh = int(round(r_can * scale_y))
    patch_grab = FastPatchGrabber(2 * half_sw + 1, 2 * half_sh + 1)
    # Sample baseline brightness on the right-side yellow "DO NOT CROSS" tape (never changes with lives/towers,
    # ONLY dims on Defeat/Surrender modal!)
    hud_sx, hud_sy = rect.uv_to_screen(0.65, 0.25)
    base_hud_l = float(patch_grab.grab(hud_sx - half_sw, hud_sy - half_sh)[half_sh - 6 : half_sh + 7, half_sw - 12 : half_sw + 13].mean())

    track_near = _build_track_near_mask_4px(lanes, margin_px=24.0)
    edge_l3_band = _build_edge_band_mask_4px()
    track_l3_band = (_build_track_near_mask_4px(lanes, margin_px=56.0) | edge_l3_band) if lanes else edge_l3_band

    def _fill_from_lattice(ys_s: np.ndarray, xs_s: np.ndarray) -> np.ndarray:
        """Build dense 120x160 exact nearest-neighbor estimate from arbitrary sorted lattice axes."""
        ys_arr = np.asarray(ys_s, dtype=np.int32)
        xs_arr = np.asarray(xs_s, dtype=np.int32)
        coarse = np.zeros((len(ys_arr), len(xs_arr)), dtype=np.uint8)
        for iy, gy in enumerate(ys_arr):
            for ix, gx in enumerate(xs_arr):
                coarse[iy, ix] = 1 if probed[gy, gx] == 1 else 0
        gy_all = np.arange(gh, dtype=np.int32)
        gx_all = np.arange(gw, dtype=np.int32)
        iy_r = np.clip(np.searchsorted(ys_arr, gy_all, side="left"), 0, len(ys_arr) - 1)
        iy_l = np.clip(iy_r - 1, 0, len(ys_arr) - 1)
        iy_best = np.where(np.abs(gy_all - ys_arr[iy_l]) <= np.abs(ys_arr[iy_r] - gy_all), iy_l, iy_r)
        ix_r = np.clip(np.searchsorted(xs_arr, gx_all, side="left"), 0, len(xs_arr) - 1)
        ix_l = np.clip(ix_r - 1, 0, len(xs_arr) - 1)
        ix_best = np.where(np.abs(gx_all - xs_arr[ix_l]) <= np.abs(xs_arr[ix_r] - gx_all), ix_l, ix_r)
        return coarse[np.ix_(iy_best, ix_best)]

    def _next_dyadic_axis(ax: np.ndarray) -> np.ndarray:
        out = set(int(v) for v in ax)
        for i in range(len(ax) - 1):
            out.add((int(ax[i]) + int(ax[i + 1])) // 2)
        return np.array(sorted(out), dtype=np.int32)

    def _subdivide_dyadic_boundary(
        ys_c: np.ndarray,
        xs_c: np.ndarray,
        extra_mask: Optional[np.ndarray] = None,
        region_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
        """
        True nested dyadic quadtree subdivision over arbitrary sorted border-anchored axes `(ys_c, xs_c)`:
        - Covers the FULL playable pitch from `gx=0..gw-2 (x=2..474)` and `gy=8..gh-2 (y=34..634)`.
        - Every coarse probe is REUSED (never re-probed).
        - Pure squares (all 4 corners identically 0 or 1, with NO -1 unprobed corners) fill directly with 0 probes.
        - Mixed squares inside `region_mask` (track corridor + all 4 outer rims + curved HUD zones) subdivide cleanly!
        """
        pts_set = set()
        ys_next_set = set(int(v) for v in ys_c)
        xs_next_set = set(int(v) for v in xs_c)

        def _in_bounds(gy: int, gx: int) -> bool:
            return 8 <= gy <= gh - 1 and 0 <= gx <= gw - 1

        # Pass 1: edge-aware dyadic subdivision!
        pure_fills: List[Tuple[int, int, int]] = []
        for iy in range(len(ys_c) - 1):
            y0, y1 = int(ys_c[iy]), int(ys_c[iy + 1])
            ym = (y0 + y1) // 2
            ys_next_set.add(ym)
            for ix in range(len(xs_c) - 1):
                x0, x1 = int(xs_c[ix]), int(xs_c[ix + 1])
                xm = (x0 + x1) // 2
                xs_next_set.add(xm)
                p00, p01, p10, p11 = int(probed[y0, x0]), int(probed[y0, x1]), int(probed[y1, x0]), int(probed[y1, x1])
                c00 = 1 if p00 == 1 else 0
                c01 = 1 if p01 == 1 else 0
                c10 = 1 if p10 == 1 else 0
                c11 = 1 if p11 == 1 else 0
                has_unprobed = (p00 == -1 or p01 == -1 or p10 == -1 or p11 == -1)
                mixed = ((c00 + c01 + c10 + c11) not in (0, 4)) or has_unprobed
                force = bool(extra_mask is not None and extra_mask[ym, xm])
                in_reg = True if (region_mask is None or has_unprobed) else bool(region_mask[ym, xm])
                # NEVER pure_fill any edge of a mixed or unprobed-corner square!
                probe_all = (mixed and in_reg) or force
                if has_unprobed:
                    for cy_u, cx_u in ((y0, x0), (y0, x1), (y1, x0), (y1, x1)):
                        if _in_bounds(cy_u, cx_u) and probed[cy_u, cx_u] == -1:
                            pts_set.add((cy_u, cx_u))
                edges = (
                    (y0, xm, c00),
                    (y1, xm, c10),
                    (ym, x0, c00),
                    (ym, x1, c01),
                    (ym, xm, c00),
                )
                for py, px, val in edges:
                    if probe_all and _in_bounds(py, px) and probed[py, px] == -1:
                        pts_set.add((py, px))
                    elif not probe_all and 0 <= py < gh and 0 <= px < gw and probed[py, px] == -1:
                        pure_fills.append((py, px, val))

        # Pass 2: propagate pure interior values only for points NOT claimed by a mixed neighbor
        for py, px, val in pure_fills:
            if (py, px) not in pts_set and probed[py, px] == -1:
                probed[py, px] = val

        ys_next = np.array(sorted(ys_next_set), dtype=np.int32)
        xs_next = np.array(sorted(xs_next_set), dtype=np.int32)
        return list(pts_set), ys_next, xs_next

    def_spot: Optional[Tuple[float, float]] = None
    def_spot_2: Optional[Tuple[float, float]] = None
    wiz_is_1_1 = False
    wiz_is_2_0 = False
    wiz_is_2_2 = False
    wiz2_is_1_1 = False
    wiz2_is_2_0 = False
    bonus_dart_spots: List[Tuple[float, float]] = []
    spikes_left_in_sweep = 2 if use_temp_defender else 0
    probe_reserve = 500 if slot_idx == 2 else 250
    cur_stage_ckpt = stage_done

    def _flush_sweep_ckpt(stage_name_out: Optional[str] = None) -> None:
        nonlocal cur_stage_ckpt
        if stage_name_out is not None:
            cur_stage_ckpt = stage_name_out
        if ckpt_dir is None or npy_path is None:
            return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = ckpt_dir / f"probed_{ckpt_key}.tmp.npy"
        np.save(str(tmp_npy), probed)
        os.replace(tmp_npy, npy_path)
        occ: List[List[float]] = []
        if def_spot is not None:
            occ.append([float(def_spot[0]), float(def_spot[1])])
        if def_spot_2 is not None:
            occ.append([float(def_spot_2[0]), float(def_spot_2[1])])
        # Do NOT re-append stale_patch_spots here: their cells were ALREADY reset to -1 on load,
        # so any unprobed cells remain -1 in probed_*.npy while already-reprobed cells stay saved forever!
        # Re-read state.json before writing so we never clobber keys written by caller
        st_path = ckpt_dir / "state.json"
        if st_path.exists():
            try:
                ckpt_state.update(json.loads(st_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        ckpt_state[f"{ckpt_key}_stage"] = cur_stage_ckpt
        ckpt_state[f"{ckpt_key}_occluded"] = [] if cur_stage_ckpt == "done" else occ
        save_map_ckpt(ckpt_dir, ckpt_state)

    def _place_initial_wizard_if_ready(force_now: bool = False) -> bool:
        """Place 1-0 Wizard on best legal interior spot covering lane 0 (reserving cash for probe tower!)."""
        nonlocal def_spot, wiz_is_1_1, wiz_is_2_0, wiz_is_2_2, spikes_left_in_sweep
        if not use_temp_defender or def_spot is not None:
            return False
        if not force_now:
            cash_now = _read_hud_cash(rect, patch_grab, cap)
            if cash_now is None or cash_now < (700 + probe_reserve):
                return False
        def_src = land_mask_for_defender.astype(np.int8) if land_mask_for_defender is not None else probed
        target_lanes = [lanes[0]] if lanes else lanes
        cands = _pick_defender_spots(def_src, target_lanes, max_candidates=6)
        placed_any = False
        for cand in cands:
            ok_p, sell_v = _place_temp_defender(
                rect, executor, cand[0], cand[1], slot_idx=defender_slot, upg_p1=1, upg_p2=0, patch_grab=patch_grab, cap=cap
            )
            if ok_p:
                def_spot = cand
                wiz_is_1_1 = bool(sell_v is not None and sell_v >= 740)
                wiz_is_2_0 = bool(sell_v is not None and sell_v >= 1200)
                wiz_is_2_2 = bool(sell_v is not None and sell_v >= 2000)
                placed_any = True
                break
        if spikes_left_in_sweep > 0:
            drop_free_exit_spikes(cap, executor, lanes, count=1, lane_idx=1)
            spikes_left_in_sweep -= 1
        _select_tower_slot(executor, rect, slot_idx)
        return placed_any

    def _maybe_upgrade_defense(allow_bonus_dart: bool = False) -> None:
        nonlocal def_spot_2, wiz_is_1_1, wiz_is_2_0, wiz_is_2_2, wiz2_is_1_1, wiz2_is_2_0, spikes_left_in_sweep
        if not use_temp_defender:
            return
        if def_spot is None:
            _place_initial_wizard_if_ready(force_now=False)
            return
        # 1. Immediate 1-1 Fireball (+$250) on Wizard #1 so grouped R3-R6 bloons never leak on short maps!
        if not wiz_is_1_1 and not wiz_is_2_0:
            confirmed, interrupted = _upgrade_wizard_to_fireball(
                rect, executor, def_spot[0], def_spot[1], patch_grab, cap, min_cash=(250 + probe_reserve)
            )
            if confirmed:
                wiz_is_1_1 = True
            if interrupted:
                _select_tower_slot(executor, rect, slot_idx)
            return
        # 2. On multi-lane maps (e.g. Indoor Pools), place Wizard #2 covering lanes[1] BEFORE saving for Lightning!
        if len(lanes) >= 2 and def_spot_2 is None:
            cash_now = _read_hud_cash(rect, patch_grab, cap)
            if cash_now is not None and cash_now >= (700 + probe_reserve):
                def_src = land_mask_for_defender.astype(np.int8) if land_mask_for_defender is not None else probed
                cands2 = _pick_defender_spots(def_src, [lanes[1]], max_candidates=6)
                placed2 = False
                for c2 in cands2:
                    if math.hypot(c2[0] - def_spot[0], c2[1] - def_spot[1]) < 60.0:
                        continue
                    ok2, sv2 = _place_temp_defender(
                        rect, executor, c2[0], c2[1], slot_idx=defender_slot, upg_p1=1, upg_p2=0, patch_grab=patch_grab, cap=cap
                    )
                    if ok2:
                        def_spot_2 = c2
                        wiz2_is_1_1 = bool(sv2 is not None and sv2 >= 740)
                        wiz2_is_2_0 = bool(sv2 is not None and sv2 >= 1200)
                        placed2 = True
                        print(f"[SURVIVE] Placed Lane-1 Wizard #2 at ({c2[0]:.0f}, {c2[1]:.0f}) (sell=${sv2})", flush=True)
                        break
                if placed2:
                    _select_tower_slot(executor, rect, slot_idx)
                    return
        if def_spot_2 is not None and not wiz2_is_1_1 and not wiz2_is_2_0:
            confirmed, interrupted = _upgrade_wizard_to_fireball(
                rect, executor, def_spot_2[0], def_spot_2[1], patch_grab, cap, min_cash=(250 + probe_reserve)
            )
            if confirmed:
                wiz2_is_1_1 = True
            if interrupted:
                _select_tower_slot(executor, rect, slot_idx)
            return
        # 3. Upgrade Wizard #1 -> 2-1 Lightning ($1,200) -> 2-2 Camo ($500)
        if not wiz_is_2_0:
            confirmed, interrupted = _upgrade_wizard_to_lightning(
                rect, executor, def_spot[0], def_spot[1], patch_grab, cap, min_cash=(1200 + probe_reserve)
            )
            if confirmed:
                wiz_is_2_0 = True
            if interrupted:
                _select_tower_slot(executor, rect, slot_idx)
            return
        if not wiz_is_2_2:
            confirmed, interrupted = _upgrade_wizard_to_2_2(
                rect, executor, def_spot[0], def_spot[1], patch_grab, cap, min_cash=(750 + probe_reserve)
            )
            if confirmed:
                wiz_is_2_2 = True
            if interrupted:
                _select_tower_slot(executor, rect, slot_idx)
            return
        # 4. On 2-lane maps, upgrade Wizard #2 -> 2-1 Lightning too!
        if def_spot_2 is not None and not wiz2_is_2_0:
            confirmed, interrupted = _upgrade_wizard_to_lightning(
                rect, executor, def_spot_2[0], def_spot_2[1], patch_grab, cap, min_cash=(1200 + probe_reserve)
            )
            if confirmed:
                wiz2_is_2_0 = True
            if interrupted:
                _select_tower_slot(executor, rect, slot_idx)
            return
        # 5. Spend excess cash on up to 3x bonus 0-3 Triple Darts on deep-interior spots
        if allow_bonus_dart and len(bonus_dart_spots) < 3:
            cash_now = _read_hud_cash(rect, patch_grab, cap)
            if cash_now is not None and cash_now >= (910 + probe_reserve):
                cands = _pick_relocate_spots(probed, lanes, def_spot, min_sep_px=90.0, max_candidates=8, deep_interior=True)
                placed = False
                for rc in cands:
                    if def_spot_2 is not None and math.hypot(rc[0] - def_spot_2[0], rc[1] - def_spot_2[1]) < 46.0:
                        continue
                    if any(math.hypot(rc[0] - bx, rc[1] - by) < 46.0 for bx, by in bonus_dart_spots):
                        continue
                    if _place_bonus_triple_dart(rect, executor, rc[0], rc[1], patch_grab, cap):
                        bonus_dart_spots.append(rc)
                        placed = True
                        break
                if placed:
                    _select_tower_slot(executor, rect, slot_idx)

    def _probe_batch(
        coords: List[Tuple[int, int]],
        stage_name: str,
        allow_bonus_dart: bool = False,
        flush_every: int = 0,
        allow_defense: bool = True,
    ) -> bool:
        if not coords:
            return True
        coords_by_row: Dict[int, List[int]] = {}
        for gy, gx in coords:
            coords_by_row.setdefault(gy, []).append(gx)
        ordered: List[Tuple[int, int]] = []
        for r_idx, gy in enumerate(sorted(coords_by_row.keys())):
            cols = sorted(coords_by_row[gy], reverse=(r_idx % 2 == 1))
            for gx in cols:
                ordered.append((gy, gx))

        t0 = time.perf_counter()
        none_streak = 0
        legal_cnt = 0
        for idx, (gy, gx) in enumerate(ordered):
            executor._guard()
            if idx % 30 == 29:
                # Reset Windows idle/screensaver timer with a 0px relative mouse event!
                user32.mouse_event(0x0001, 0, 0, 0, 0)
                if not _is_practice_alive(rect, patch_grab, cap):
                    print(f"[SWEEP] WARNING: Practice Mode ended (Defeat/menu) during {stage_name} at {idx}/{len(ordered)}; checkpointing safely!", flush=True)
                    _flush_sweep_ckpt()
                    return False
            if allow_defense and idx % 60 == 59:
                # Fast 5ms HUD-cash check every ~10s: 1-0 Wiz -> 2-0 Lightning -> 2-2 Camo -> up to 3x 0-3 Triple Darts!
                _maybe_upgrade_defense(allow_bonus_dart=allow_bonus_dart)

            if flush_every > 0 and idx > 0 and idx % flush_every == 0:
                _flush_sweep_ckpt()

            cx = gx * 4 + 2
            cy = gy * 4 + 2
            # Never overwrite a cell occluded by one of our already-placed bonus Triple Darts (40px safe margin!)
            if bonus_dart_spots and any((cx - bx) ** 2 + (cy - by) ** 2 <= 40.0 ** 2 for bx, by in bonus_dart_spots):
                continue

            sx, sy = rect.offside_to_screen(float(cx), float(cy), LEFT_PITCH_UV)
            user32.SetCursorPos(sx, sy)
            user32.mouse_event(0x0001, 1, 0, 0, 0)
            user32.mouse_event(0x0001, -1, 0, 0, 0)
            patch_grab.wait_fresh_frames(min_frames=4, min_s=settle_s, max_s=max(0.210, settle_s + 0.060))
            sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
            patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
            bg_patch = bg_pad[cy : cy + patch_sz, cx : cx + patch_sz]
            # Confirm held-tower sprite itself arrived at (cx, cy) (r<=10px diff > 16) before classifying!
            c_diff = float(np.abs(patch.astype(np.float32) - bg_patch.astype(np.float32))[center_mask].mean())
            if c_diff < 16.0:
                patch_grab.wait_fresh_frames(min_frames=3, min_s=0.045, max_s=0.090)
                sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
                patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
            status = classify_hover_patch(patch, bg_patch, ring_mask)
            if status == "none":
                # Retry once after 0.055s in case the hover circle was still arriving
                patch_grab.wait_fresh_frames(min_frames=3, min_s=0.055, max_s=0.100)
                sub_bgr = patch_grab.grab(sx - half_sw, sy - half_sh)
                patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
                status = classify_hover_patch(patch, bg_patch, ring_mask)
            if status == "legal":
                probed[gy, gx] = 1
                legal_cnt += 1
                none_streak = 0
            elif status == "blocked":
                probed[gy, gx] = 0
                none_streak = 0
            else:
                probed[gy, gx] = 0
                none_streak += 1
                if none_streak == 10:
                    _select_tower_slot(executor, rect, slot_idx)
                    none_streak = 0

        print(
            f"[SWEEP] {label} {stage_name}: {len(ordered)} pts in {time.perf_counter() - t0:.1f}s "
            f"-> {legal_cnt} legal",
            flush=True,
        )
        return True

    # Before Buccaneer (Water) sweep, guarantee we can actually afford a $450 Buccaneer!
    if is_water_sweep:
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < 25.0:
            c_now = _read_hud_cash(rect, patch_grab, cap)
            if c_now is not None and c_now >= 480:
                break
            if not _is_practice_alive(rect, patch_grab, cap):
                break
            print(f"[SWEEP] Waiting for $480 cash before Buccaneer sweep (cash=${c_now})...", flush=True)
            time.sleep(2.5)

    _cancel_held_tower(executor)
    _select_tower_slot(executor, rect, slot_idx)
    t_total = time.perf_counter()

    # Request 1ms Windows timer resolution so frame-synced settle is exact with zero lag!
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    def_spot = None
    alive = True
    est = np.zeros((gh, gw), dtype=np.uint8)
    try:
        # Border-anchored dyadic axes covering FULL playable bounds: x in [2..474] (gx=0..118), y in [34..634] (gy=8..158)!
        ys0 = np.array(sorted(set(range(8, gh, 8)) | {gh - 2}), dtype=np.int32)
        xs0 = np.array(sorted(set(range(0, gw, 8)) | {1, gw - 2}), dtype=np.int32)
        # Level 0: Coarse 32px lattice anchored to all 4 playable walls (reused by L1, L2, L3!)
        if stage_order.get(stage_done, 0) < stage_order["L0"]:
            l0 = [(int(gy), int(gx)) for gy in ys0 for gx in xs0 if probed[gy, gx] == -1]
            alive = _probe_batch(l0, "L0(32px)")
            est = _fill_from_lattice(ys0, xs0)
            if alive:
                _flush_sweep_ckpt("L0")
                _place_initial_wizard_if_ready(force_now=True)
        else:
            est = _fill_from_lattice(ys0, xs0)
            # On resumed game (unless already at L3/DefPatch-only!), place Wizard right away if cash >= $950
            if stage_order.get(stage_done, 0) < stage_order["L3"]:
                _place_initial_wizard_if_ready(force_now=False)

        # Level 1 (16px): nested dyadic boundary of L0 (+ track corridor on Land ONLY;
        # on Water, if L0 found <4 legal cells like a narrow river, scan all non-excluded L1 cells!)
        if alive and stage_order.get(stage_done, 0) < stage_order["L1"]:
            if is_water_sweep:
                l0_legal = int((probed[np.ix_(ys0, xs0)] == 1).sum())
                l1_extra = (~eff_exclude) if l0_legal < 4 else None
                if l1_extra is not None:
                    print(f"[SWEEP] Water L0 found only {l0_legal} legal cell(s) — expanding L1(16px) to all non-excluded cells!", flush=True)
            else:
                l1_extra = None if edges_only else track_near
            l1, ys1, xs1 = _subdivide_dyadic_boundary(ys0, xs0, extra_mask=l1_extra)
            alive = _probe_batch(l1, "L1(16px)", flush_every=120)
            est = _fill_from_lattice(ys1, xs1)
            if alive:
                _flush_sweep_ckpt("L1")
                if use_temp_defender:
                    if spikes_left_in_sweep > 0:
                        drop_free_exit_spikes(cap, executor, lanes, count=1)
                        spikes_left_in_sweep -= 1
                    _maybe_upgrade_defense(allow_bonus_dart=False)
                    _select_tower_slot(executor, rect, slot_idx)
        else:
            ys1, xs1 = _next_dyadic_axis(ys0), _next_dyadic_axis(xs0)
            if alive:
                est = _fill_from_lattice(ys1, xs1)

        # Level 2 (8px): nested dyadic boundary of L1 all the way to the outer walls!
        if alive and stage_order.get(stage_done, 0) < stage_order["L2"]:
            l2, ys2, xs2 = _subdivide_dyadic_boundary(ys1, xs1, extra_mask=None)
            alive = _probe_batch(l2, "L2(8px)", flush_every=100)
            est = _fill_from_lattice(ys2, xs2)
            if alive:
                _flush_sweep_ckpt("L2")
                _maybe_upgrade_defense(allow_bonus_dart=False)
        else:
            ys2, xs2 = _next_dyadic_axis(ys1), _next_dyadic_axis(xs1)
            if alive:
                est = _fill_from_lattice(ys2, xs2)

        # Level 3 (4px): exact 4px boundary along track corridor + ALL 4 outer walls + curved HUD edges!
        if alive and stage_order.get(stage_done, 0) < stage_order["L3"]:
            l3_region = None if is_water_sweep else (edge_l3_band if edges_only else track_l3_band)
            l3, ys3, xs3 = _subdivide_dyadic_boundary(ys2, xs2, extra_mask=None, region_mask=l3_region)
            alive = _probe_batch(l3, "L3(4px)", allow_bonus_dart=(use_temp_defender and not edges_only), flush_every=80)
            est = _fill_from_lattice(ys3, xs3)
            if alive:
                _flush_sweep_ckpt("L3")
        else:
            ys3, xs3 = _next_dyadic_axis(ys2), _next_dyadic_axis(xs2)
            if alive:
                est = _fill_from_lattice(ys3, xs3)

        # In edges_only mode, our temp Wizard sits strictly inside the already-known interior (~edge_band_4px),
        # so it NEVER occludes any edge cell — skip relocating/selling it!
        if edges_only:
            def_spot = None
            def_spot_2 = None

        # Relocate 2-2 Lightning+Camo Wizard to a FAR-AWAY already-swept spot BEFORE selling the original Wizard
        # and run DefPatch(4px) over ONLY unprobed (-1) cells + newly sold def_spot / def_spot_2!
        sold_centers: List[Tuple[float, float]] = []
        reloc_placed: Optional[Tuple[float, float]] = None
        if def_spot is not None:
            dx0, dy0 = def_spot
            reloc_is_2_0 = False
            if alive:
                cash_now = _read_hud_cash(rect, patch_grab, cap)
                init_p1 = 2 if (cash_now is not None and cash_now >= 2250) else 1
                reloc_cands = _pick_relocate_spots(probed, lanes, (dx0, dy0), min_sep_px=90.0, max_candidates=8)
                for rc in reloc_cands:
                    if def_spot_2 is not None and math.hypot(rc[0] - def_spot_2[0], rc[1] - def_spot_2[1]) < 46.0:
                        continue
                    if any(math.hypot(rc[0] - bx, rc[1] - by) < 42.0 for bx, by in bonus_dart_spots):
                        continue
                    ok_r, sell_r = _place_temp_defender(
                        rect, executor, rc[0], rc[1], slot_idx=defender_slot, upg_p1=init_p1, upg_p2=0, patch_grab=patch_grab, cap=cap
                    )
                    if ok_r:
                        reloc_placed = rc
                        reloc_is_2_0 = bool(sell_r is not None and sell_r >= 1200)
                        print(f"[SURVIVE] Relocated Wizard ({'2-0' if reloc_is_2_0 else '1-0'}) to already-swept ({rc[0]:.0f}, {rc[1]:.0f}) (cash was ${cash_now})", flush=True)
                        break
            sold_ok = _sell_temp_dart(rect, executor, dx0, dy0, patch_grab=patch_grab, cap=cap)
            reloc_is_2_2 = False
            if alive and reloc_placed is not None:
                if not reloc_is_2_0:
                    ok20, _ = _upgrade_wizard_to_lightning(
                        rect, executor, reloc_placed[0], reloc_placed[1], patch_grab, cap, min_cash=1400
                    )
                    reloc_is_2_0 = ok20
                if reloc_is_2_0:
                    ok22, _ = _upgrade_wizard_to_2_2(
                        rect, executor, reloc_placed[0], reloc_placed[1], patch_grab, cap, min_cash=1000
                    )
                    reloc_is_2_2 = ok22
            if sold_ok:
                sold_centers.append((dx0, dy0))
                def_spot = reloc_placed
                wiz_is_1_1 = bool(reloc_placed is not None)
                wiz_is_2_0 = bool(reloc_is_2_0)
                wiz_is_2_2 = bool(reloc_is_2_2)
            else:
                if not _is_practice_alive(rect, patch_grab, cap):
                    print(f"[SWEEP] WARNING: Practice Mode ended before DefPatch; deferring DefPatch for ({dx0:.0f}, {dy0:.0f}) to resume!", flush=True)
                    alive = False

        if def_spot_2 is not None:
            dx2, dy2 = def_spot_2
            sold2 = _sell_temp_dart(rect, executor, dx2, dy2, patch_grab=patch_grab, cap=cap)
            if sold2:
                sold_centers.append((dx2, dy2))
                def_spot_2 = None
            elif not _is_practice_alive(rect, patch_grab, cap):
                alive = False

        # Collect ONLY remaining unprobed (-1) cells from sold/stale patches OR any prior partial DefPatch!
        if alive:
            for px0, py0 in sold_centers:
                for gy in range(0, gh):
                    cy = gy * 4 + 2.0
                    if abs(cy - py0) > 32.0:
                        continue
                    for gx in range(0, gw):
                        cx = gx * 4 + 2.0
                        if (cx - px0) ** 2 + (cy - py0) ** 2 <= 32.0 ** 2:
                            if eff_exclude[gy, gx]:
                                continue
                            probed[gy, gx] = -1
            patch_set = set()
            for gy in range(8, gh - 1):
                cy = gy * 4 + 2.0
                for gx in range(1, gw - 1):
                    if probed[gy, gx] != -1:
                        continue
                    cx = gx * 4 + 2.0
                    if reloc_placed is not None and (cx - reloc_placed[0]) ** 2 + (cy - reloc_placed[1]) ** 2 <= 34.0 ** 2:
                        continue
                    patch_set.add((gy, gx))
            if patch_set:
                _select_tower_slot(executor, rect, slot_idx)
                alive = _probe_batch(list(patch_set), "DefPatch(4px)", flush_every=60, allow_defense=False)
            if alive:
                stale_patch_spots.clear()

        if alive:
            # Propagate remaining interior cells into probed so cached .npy is 100% dense for instant load!
            dense_bool = np.where(probed == -1, est > 0, probed == 1)
            probed[:] = np.where(dense_bool, 1, 0).astype(np.int8)
            _flush_sweep_ckpt("done")
    finally:
        if not alive:
            _flush_sweep_ckpt()
        winmm.timeEndPeriod(1)
        patch_grab.close()
        _cancel_held_tower(executor)

    # Propagate remaining interior cells from exact dyadic fill (note top/left 4px rim uses est)
    final_mask = np.where(probed == -1, est > 0, probed == 1)
    # Remove isolated 1-cell (4x4px) noise spikes via 3x3 median filter
    final_clean = cv2.medianBlur(final_mask.astype(np.uint8) * 255, 3) > 127
    if is_water_sweep:
        # Exclude non-playable HUD overlays and strip tiny isolated <16-cell water specks
        final_clean[hud_mask_4px] = False
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(final_clean.astype(np.uint8) * 255)
        for ci in range(1, n_cc):
            if int(cc_stats[ci, cv2.CC_STAT_AREA]) < 16:
                final_clean[cc_lbl == ci] = False
    print(
        f"[SWEEP] {label} 4px quadtree complete in {time.perf_counter() - t_total:.1f}s "
        f"({100.0 * final_clean.mean():.1f}% legal, alive={alive})",
        flush=True,
    )
    return final_clean, alive


def rasterize_terrain_lut_4px(
    land_4px: np.ndarray,
    water_4px: np.ndarray,
    lanes: List[np.ndarray],
    track_half_w: float = 16.0,
    sent_lanes: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Upsample 120x160 (4px) exact land/water masks to 240x320 (2px) uint8 terrain LUT."""
    lut_w, lut_h = int(MAP_WIDTH // 2), int(MAP_HEIGHT // 2)
    land_lut = cv2.resize(land_4px.astype(np.uint8) * 255, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127
    water_lut = cv2.resize(water_4px.astype(np.uint8) * 255, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127
    # Guard: never allow Land or Water inside non-playable/clickable HUD widgets:
    # - Top lives bar (y < 32px -> row < 16; water y < 36px -> row < 18)
    # - Clickable top-right x3 Monkey Boost button circle (center (450, 72), r=44px)
    # - Clickable bottom-right timer pill circle (center (464, 608), r=44px)
    # Preserves 100% of playable curved grass right up to the circular HUD rims!
    land_lut[:16, :] = False
    water_lut[:18, :] = False
    yy_l, xx_l = np.mgrid[0:lut_h, 0:lut_w]
    cx_l = xx_l * 2.0 + 1.0
    cy_l = yy_l * 2.0 + 1.0
    click_hud = (
        (((cx_l - 450.0) ** 2 + (cy_l - 72.0) ** 2) <= 44.0 ** 2)
        | (((cx_l - 464.0) ** 2 + (cy_l - 608.0) ** 2) <= 44.0 ** 2)
    )
    land_lut[click_hud] = False
    water_lut[click_hud] = False

    lut = np.full((lut_h, lut_w), TERRAIN_BLOCKED, dtype=np.uint8)
    lut[land_lut] = TERRAIN_LAND
    lut[water_lut] = TERRAIN_WATER

    track_mask = np.zeros((lut_h, lut_w), dtype=np.uint8)
    thick = max(2, int(round(track_half_w)))
    all_lanes = list(lanes) + (list(sent_lanes) if sent_lanes else [])
    for wp in all_lanes:
        pts_lut = np.round(wp / 2.0).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(track_mask, [pts_lut], isClosed=False, color=255, thickness=thick)
    # Preserve every empirically measured legal land/water pixel; only mark non-legal track corridor as TRACK!
    lut[(track_mask > 0) & (~land_lut) & (~water_lut)] = TERRAIN_TRACK
    return lut


def sweep_placement_grid(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    slot_idx: int,
    grid_step: int = 20,
    only_cells: Optional[np.ndarray] = None,
    settle_s: float = 0.005,
    label: str = "Dart",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Glides held tower across the 480x640 pitch on a `grid_step` lattice using fast cursor-patch
    mss grabs (~12ms/cell => ~14s full map!) and returns (xs, ys, legal_mask[H, W]).
    """
    xs = np.arange(grid_step, int(MAP_WIDTH) - grid_step + 1, grid_step, dtype=np.int32)
    ys = np.arange(grid_step, int(MAP_HEIGHT) - grid_step + 1, grid_step, dtype=np.int32)
    gw, gh = len(xs), len(ys)
    legal = np.zeros((gh, gw), dtype=bool)

    _, rect = cap.grab()
    if rect is None:
        raise RuntimeError("BTDB1 window unavailable during sweep")

    u0, v0, u1, v1 = LEFT_PITCH_UV
    pitch_px_w = (u1 - u0) * rect.width
    pitch_px_h = (v1 - v0) * rect.height
    scale_x = pitch_px_w / MAP_WIDTH
    scale_y = pitch_px_h / MAP_HEIGHT

    r_can = 40  # canonical patch half-size (81x81)
    patch_sz = 2 * r_can + 1
    yy, xx = np.ogrid[-r_can : r_can + 1, -r_can : r_can + 1]
    dist2 = xx * xx + yy * yy
    ring_mask = (dist2 >= 20 * 20) & (dist2 <= 38 * 38)

    cells: List[Tuple[int, int]] = []
    for gy in range(gh):
        row = range(gw) if (gy % 2 == 0) else range(gw - 1, -1, -1)
        for gx in row:
            if only_cells is not None and not only_cells[gy, gx]:
                continue
            cells.append((gy, gx))

    if not cells:
        return xs, ys, legal

    print(f"[SWEEP] Probing {len(cells)} cells with slot {slot_idx} ({label})...", flush=True)
    _cancel_held_tower(executor)
    _select_tower_slot(executor, rect, slot_idx)

    # Pre-pad clean_bg so boundary patches never go out of bounds
    bg_pad = cv2.copyMakeBorder(clean_bg, r_can, r_can, r_can, r_can, cv2.BORDER_REPLICATE)
    half_sw = int(round(r_can * scale_x))
    half_sh = int(round(r_can * scale_y))

    t0 = time.perf_counter()
    none_streak = 0
    for gy, gx in cells:
        executor._guard()
        cx, cy = int(xs[gx]), int(ys[gy])
        sx, sy = rect.offside_to_screen(float(cx), float(cy), LEFT_PITCH_UV)
        user32.SetCursorPos(sx, sy)
        time.sleep(settle_s)
        mon = {
            "left": sx - half_sw,
            "top": sy - half_sh,
            "width": 2 * half_sw + 1,
            "height": 2 * half_sh + 1,
        }
        raw = cap._sct.grab(mon)
        sub_bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
        patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
        bg_patch = bg_pad[cy : cy + patch_sz, cx : cx + patch_sz]
        status = classify_hover_patch(patch, bg_patch, ring_mask)
        if status == "legal":
            legal[gy, gx] = True
            none_streak = 0
        elif status == "blocked":
            none_streak = 0
        else:
            none_streak += 1
            if none_streak == 30:
                _select_tower_slot(executor, rect, slot_idx)
                none_streak = 0

    _cancel_held_tower(executor)
    elapsed = time.perf_counter() - t0
    print(
        f"[SWEEP] {label} done in {elapsed:.1f}s -> {int(legal.sum())}/{len(cells)} legal cells",
        flush=True,
    )
    return xs, ys, legal


def rasterize_terrain_lut(
    xs: np.ndarray,
    ys: np.ndarray,
    land_grid: np.ndarray,
    water_grid: np.ndarray,
    lanes: List[np.ndarray],
    track_half_w: float = 16.0,
) -> np.ndarray:
    """
    Build 240x320 (2px/cell) uint8 terrain LUT:
      0 = LAND, 85 = TRACK, 170 = WATER, 255 = BLOCKED.
    """
    lut_w, lut_h = int(MAP_WIDTH // 2), int(MAP_HEIGHT // 2)
    # Nearest-neighbor upsample of measured 16px land/water grids onto full 480x640 then 240x320
    full_land = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
    full_water = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
    step = int(xs[1] - xs[0]) if len(xs) > 1 else 16
    half = step // 2
    for gy, y in enumerate(ys):
        y0, y1 = max(0, int(y) - half), min(int(MAP_HEIGHT), int(y) + half)
        for gx, x in enumerate(xs):
            x0, x1 = max(0, int(x) - half), min(int(MAP_WIDTH), int(x) + half)
            if land_grid[gy, gx]:
                full_land[y0:y1, x0:x1] = 255
            if water_grid[gy, gx]:
                full_water[y0:y1, x0:x1] = 255

    land_lut = cv2.resize(full_land, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127
    water_lut = cv2.resize(full_water, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127

    lut = np.full((lut_h, lut_w), TERRAIN_BLOCKED, dtype=np.uint8)
    lut[land_lut] = TERRAIN_LAND
    lut[water_lut] = TERRAIN_WATER

    # Stamp empirical track corridor
    track_mask = np.zeros((lut_h, lut_w), dtype=np.uint8)
    thick = max(2, int(round(track_half_w)))  # in 2px LUT coords, radius = track_half_w/2 => thickness = track_half_w
    for wp in lanes:
        pts_lut = np.round(wp / 2.0).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(track_mask, [pts_lut], isClosed=False, color=255, thickness=thick)
    # Preserve every empirically measured legal land/water pixel; only mark non-legal track corridor as TRACK!
    lut[(track_mask > 0) & (~land_lut) & (~water_lut)] = TERRAIN_TRACK
    return lut


def write_map_toml(
    out_path: Path,
    name: str,
    slug: str,
    ai_lanes: List[np.ndarray],
    sent_lanes: List[np.ndarray],
    target_rbs: float,
    xs: np.ndarray,
    ys: np.ndarray,
    land_grid: np.ndarray,
    water_grid: np.ndarray,
    terrain_rel_path: str,
    priority_spots: Optional[List[Tuple[float, float]]] = None,
) -> None:
    playable = land_grid | water_grid
    if np.any(playable):
        py_idx, px_idx = np.where(playable)
        min_x = float(max(12, xs[px_idx.min()] - 8))
        max_x = float(min(int(MAP_WIDTH) - 12, xs[px_idx.max()] + 8))
        min_y = float(max(12, ys[py_idx.min()] - 8))
        max_y = float(min(int(MAP_HEIGHT) - 12, ys[py_idx.max()] + 8))
    else:
        min_x, max_x, min_y, max_y = 24.0, 456.0, 32.0, 608.0

    def fmt_lane(wp: np.ndarray) -> str:
        inner = ",\n".join(f"    [{p[0]:.1f}, {p[1]:.1f}]" for p in wp)
        return f"[\n{inner},\n]"

    lines = [
        f"# Empirically calibrated BTDB1 {name} map (live Practice Mode measurement).",
        f'name = "{name}"',
        f'slug = "{slug}"',
        f"width = {MAP_WIDTH:.1f}",
        f"height = {MAP_HEIGHT:.1f}",
        f"target_rbs = {target_rbs:.2f}",
        f"min_x = {min_x:.1f}",
        f"max_x = {max_x:.1f}",
        f"min_y = {min_y:.1f}",
        f"max_y = {max_y:.1f}",
        "track_collision_half_width = 16.0",
        "lut_cell_size = 2.0",
        "rl_grid_step = 8.0",
        f'terrain_lut = "{terrain_rel_path}"',
        "",
        "# Primary AI track (backward-compatible single-lane field)",
        f"ai_path = {fmt_lane(ai_lanes[0])}",
        "",
        f"sent_path = {fmt_lane(sent_lanes[0])}",
        "",
        "# Full multi-lane paths (1+ lanes)",
        "ai_paths = [",
    ]
    for wp in ai_lanes:
        lines.append("  " + fmt_lane(wp).replace("\n", "\n  ") + ",")
    lines.append("]")
    lines.append("sent_paths = [")
    for wp in sent_lanes:
        lines.append("  " + fmt_lane(wp).replace("\n", "\n  ") + ",")
    lines.append("]")
    if priority_spots:
        lines.append("")
        lines.append("# Top 1px-refined high-elo Dart placement spots (Pareto coverage + straightaways)")
        lines.append("priority_spots = [")
        for (px, py) in priority_spots:
            lines.append(f"    [{px:.1f}, {py:.1f}],")
        lines.append("]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_verify_image(
    clean_bg: np.ndarray,
    terrain_lut: np.ndarray,
    ai_lanes: List[np.ndarray],
    sent_lanes: List[np.ndarray],
    name: str,
    target_rbs: float,
    out_path: Path,
    priority_spots: Optional[List[Tuple[float, float]]] = None,
) -> None:
    overlay = clean_bg.copy()
    lut_up = cv2.resize(terrain_lut, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_NEAREST)
    tint = np.zeros_like(overlay)
    tint[lut_up == TERRAIN_LAND] = (40, 220, 40)      # Green = valid Land
    tint[lut_up == TERRAIN_WATER] = (230, 140, 20)    # Blue = valid Water
    tint[lut_up == TERRAIN_TRACK] = (0, 210, 255)     # Yellow = Track
    tint[lut_up == TERRAIN_BLOCKED] = (30, 30, 220)   # Red = Blocked/Obstacle
    blended = cv2.addWeighted(overlay, 0.58, tint, 0.42, 0)

    # Determine if sent_lanes differs from ai_lanes (distinct split path or reversed direction)
    sent_distinct = len(sent_lanes) != len(ai_lanes) or any(
        wp_a.shape != wp_s.shape or float(np.max(np.abs(wp_a - wp_s))) > 3.0
        for wp_a, wp_s in zip(ai_lanes, sent_lanes)
    )

    # Cyan = AI lanes (with yellow waypoint dots)
    for i, wp in enumerate(ai_lanes):
        pts = np.round(wp).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(blended, [pts], False, (255, 255, 0), 2, cv2.LINE_AA)
        for p in wp:
            cv2.circle(blended, (int(round(p[0])), int(round(p[1]))), 3, (0, 255, 255), -1)

    # Orange dashed = Sent lanes whenever distinct from AI lanes!
    if sent_distinct:
        for wp in sent_lanes:
            dense = resample_polyline(wp, max(30, int(path_length(wp) / 8.0)))
            for k in range(0, len(dense) - 1, 2):
                p0 = (int(round(dense[k, 0])), int(round(dense[k, 1])))
                p1 = (int(round(dense[k + 1, 0])), int(round(dense[k + 1, 1])))
                cv2.line(blended, p0, p1, (0, 140, 255), 3, cv2.LINE_AA)
            for p in wp:
                cv2.circle(blended, (int(round(p[0])), int(round(p[1]))), 4, (0, 140, 255), -1)
            # Draw orange arrow near start of sent lane to show direction
            if len(dense) >= 6:
                a0 = (int(round(dense[2, 0])), int(round(dense[2, 1])))
                a1 = (int(round(dense[5, 0])), int(round(dense[5, 1])))
                cv2.arrowedLine(blended, a0, a1, (0, 140, 255), 3, cv2.LINE_AA, tipLength=0.45)

    if priority_spots:
        for idx, (px, py) in enumerate(priority_spots):
            cv2.circle(blended, (int(round(px)), int(round(py))), 5, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(blended, (int(round(px)), int(round(py))), 5, (255, 255, 255), 1, cv2.LINE_AA)

    panel = np.hstack([clean_bg, blended])
    header = np.zeros((34, panel.shape[1], 3), dtype=np.uint8)
    legend = (
        f"{name} | RBS={target_rbs:.2f}s | AI={len(ai_lanes)} Sent={len(sent_lanes)} | Cyan=AI Orange=Sent"
        if sent_distinct
        else f"{name} | RBS={target_rbs:.2f}s | AI lanes={len(ai_lanes)} | Green=Land Blue=Water Yellow=Track Red=Blocked"
    )
    cv2.putText(
        header,
        legend,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    panel = np.vstack([header, panel])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live BTDB1 Practice-Mode Map Calibrator")
    ap.add_argument("--name", required=True, help="Human map name, e.g. 'Battle Sands' or 'Offside'")
    ap.add_argument("--countdown", type=float, default=3.0, help="Seconds before starting capture")
    ap.add_argument("--track-seconds", type=float, default=34.0, help="Seconds to record R1 AI Red bloons")
    ap.add_argument("--record-sent", action="store_true", help="Also send & trace Spaced Blue bloons for sent_path")
    ap.add_argument("--sent-seconds", type=float, default=20.0, help="Seconds to record Sent Blue bloons")
    ap.add_argument("--grid-step", type=int, default=16, help="Placement sweep grid step in 480x640 px")
    ap.add_argument("--dart-slot", type=int, default=1, help="Hotkey slot (1-3) for Dart Monkey (land probe)")
    ap.add_argument("--water-slot", type=int, default=2, help="Hotkey slot (1-3) for Boat/Sub (0 to skip water probe)")
    ap.add_argument("--skip-sweep", action="store_true", help="Skip placement sweep (track + bg only)")
    ap.add_argument("--skip-track", action="store_true", help="Skip bloon track recording (bg + sweep only)")
    args = ap.parse_args()

    slug = slugify(args.name)
    MAPS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_CALIB_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== BTDB1 Live Map Calibrator: {args.name} ({slug}) ===", flush=True)
    print(f"Ensure Practice Mode is open on {args.name} (Dart=slot {args.dart_slot}, Water=slot {args.water_slot}).")
    print(f"Starting in {args.countdown:.0f}s... (Press F9 or slam mouse to top-left corner to abort)", flush=True)
    time.sleep(max(0.0, args.countdown))

    cap = WindowCapture()
    executor = LiveExecutor(dry_run=False)

    try:
        # 1. Clean empty background
        clean_bg, rect = capture_clean_bg(cap)
        bg_path = MAPS_CALIB_DIR / f"{slug}_left.png"
        cv2.imwrite(str(bg_path), clean_bg)
        print(f"[BG] Saved clean 480x640 background -> {bg_path}", flush=True)

        # 2. Record R1 AI Red bloon track(s)
        ai_lanes: List[np.ndarray] = []
        sent_lanes: List[np.ndarray] = []
        target_rbs = 15.0
        if not args.skip_track:
            ai_lanes, target_rbs = record_bloon_tracks(
                cap, clean_bg, executor, duration_s=args.track_seconds, color="red"
            )
            if not ai_lanes:
                raise RuntimeError("No complete AI Red bloon track detected! Make sure R1 bloons walked across the map.")
            if args.record_sent:
                sent_lanes, _ = record_bloon_tracks(
                    cap,
                    clean_bg,
                    executor,
                    duration_s=args.sent_seconds,
                    color="blue",
                    send_blue_after_s=0.5,
                )
            if not sent_lanes:
                sent_lanes = [wp.copy() for wp in ai_lanes]
        else:
            ai_lanes = [np.array([[480.0, 320.0], [0.0, 320.0]], dtype=np.float32)]
            sent_lanes = [ai_lanes[0].copy()]

        # 3. Sweep Dart (Land) + Boat/Sub (Water) placement grids
        if not args.skip_sweep:
            xs, ys, land_grid = sweep_placement_grid(
                cap, clean_bg, executor, slot_idx=args.dart_slot, grid_step=args.grid_step, label="Dart (Land)"
            )
            if args.water_slot > 0:
                water_candidates = ~land_grid
                _, _, water_grid = sweep_placement_grid(
                    cap,
                    clean_bg,
                    executor,
                    slot_idx=args.water_slot,
                    grid_step=args.grid_step,
                    only_cells=water_candidates,
                    label="Water (Boat/Sub)",
                )
            else:
                water_grid = np.zeros_like(land_grid)
        else:
            xs = np.arange(args.grid_step, int(MAP_WIDTH) - args.grid_step + 1, args.grid_step, dtype=np.int32)
            ys = np.arange(args.grid_step, int(MAP_HEIGHT) - args.grid_step + 1, args.grid_step, dtype=np.int32)
            land_grid = np.ones((len(ys), len(xs)), dtype=bool)
            water_grid = np.zeros_like(land_grid)

        # 4. Save terrain LUT, TOML, and verification image
        terrain_lut = rasterize_terrain_lut(xs, ys, land_grid, water_grid, ai_lanes)
        terrain_path = MAPS_CALIB_DIR / f"{slug}_terrain.png"
        cv2.imwrite(str(terrain_path), terrain_lut)

        toml_path = MAPS_DATA_DIR / f"{slug}.toml"
        rel_terrain = f"calibration/maps/{slug}_terrain.png"
        write_map_toml(
            toml_path,
            args.name,
            slug,
            ai_lanes,
            sent_lanes,
            target_rbs,
            xs,
            ys,
            land_grid,
            water_grid,
            rel_terrain,
        )

        verify_path = MAPS_CALIB_DIR / f"{slug}_verify.png"
        render_verify_image(clean_bg, terrain_lut, ai_lanes, sent_lanes, args.name, target_rbs, verify_path)

        land_pct = 100.0 * float((terrain_lut == TERRAIN_LAND).mean())
        water_pct = 100.0 * float((terrain_lut == TERRAIN_WATER).mean())
        print(f"\n=== DONE calibrating {args.name} ===", flush=True)
        print(f"  TOML:       {toml_path}")
        print(f"  Clean BG:   {bg_path}")
        print(f"  Terrain:    {terrain_path} (land={land_pct:.1f}%, water={water_pct:.1f}%)")
        print(f"  Verify PNG: {verify_path}")
    except KillSwitchTriggered as e:
        print(f"\n[ABORTED] {e}", flush=True)
    finally:
        cap.close()


if __name__ == "__main__":
    main()
