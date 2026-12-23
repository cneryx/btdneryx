"""
Empirical Live BTDB1 v6.24 Sandbox Mode Calibration for Monkey Ace (1-3 ODS).

Captures high-FPS (~50-60 Hz) zero-bloon sequences of a single 1-3 Monkey Ace placed at
canonical Offside center (240, 320) across all 3 flight paths (O Path, 8 Path, inf Path),
clears the field immediately (~22s live time), and performs offline trajectory + ODS dart
kinematics analysis.

Safety:
  - Strictly Sandbox Mode ONLY (`_is_sandbox_ingame()` verified before every action).
  - Global `F9` or top-left corner (`x <= 8, y <= 8`) kill switch active throughout.
  - Pure OS screen capture (`mss`) + Win32 `SendInput`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from btdb_live.capture import ClientRect, WindowCapture
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, PROJECT_ROOT, RIGHT_PITCH_UV, load_specs
from btdb_live.executor import KillSwitchTriggered, LiveExecutor
from scripts.calibrate_sandbox_maps import _is_sandbox_ingame, rp_canonical_to_screen
from scripts.sandbox_verify_spots import (
    OUT_DIR,
    SB_BLOON_UV,
    SB_CTRL_UV,
    SB_PANEL_BOX_UV,
    SandboxPanelReader,
    SandboxSpotVerifier,
    SpotCandidate,
)

# Padded ROI around RIGHT_PITCH_UV (0.5191, 0.0047, 0.8513, 0.8213) so we capture
# plane & darts even if they cross the center brick wall (x_right < 0) or goal edge (x_right > 480)!
ROI_UV: Tuple[float, float, float, float] = (0.4600, 0.0000, 0.9200, 0.8600)
# Downscaled canonical working resolution for fast, crisp tracking:
# 1.0x canonical pixel = 1 pixel in pitch; padded ROI keeps exact isotropic pitch scale!
PAD_L_CAN = 90
PAD_R_CAN = 90
PAD_T_CAN = 12
PAD_B_CAN = 40
WORK_W = int(MAP_WIDTH) + PAD_L_CAN + PAD_R_CAN   # 660
WORK_H = int(MAP_HEIGHT) + PAD_T_CAN + PAD_B_CAN  # 692


class ExactAceVerifier(SandboxSpotVerifier):
    def _hover_verify_spot(self, rect: ClientRect, cx: float, cy: float) -> Tuple[float, float]:
        sx, sy = rp_canonical_to_screen(rect, cx, cy)
        self.executor._move(sx, sy)
        time.sleep(0.12)
        return cx, cy


def compute_roi_monitor(rect: ClientRect) -> Tuple[dict, Tuple[float, float, float, float]]:
    """Compute mss monitor dict covering canonical [-PAD_L..480+PAD_R] x [-PAD_T..640+PAD_B] on right pitch."""
    u0, v0, u1, v1 = RIGHT_PITCH_UV
    pw = (u1 - u0) * rect.width
    ph = (v1 - v0) * rect.height
    sx_per_can = pw / MAP_WIDTH
    sy_per_can = ph / MAP_HEIGHT

    left = rect.left + int(round(u0 * rect.width - PAD_L_CAN * sx_per_can))
    top = rect.top + int(round(v0 * rect.height - PAD_T_CAN * sy_per_can))
    width = int(round(WORK_W * sx_per_can))
    height = int(round(WORK_H * sy_per_can))
    mon = {"left": left, "top": top, "width": width, "height": height}
    return mon, (sx_per_can, sy_per_can, float(left), float(top))


def grab_work_frame(cap: WindowCapture, mon: dict) -> np.ndarray:
    """Grab padded right-pitch ROI and resize to exact (WORK_W, WORK_H) canonical-pixel scale (unflipped right pitch)."""
    raw = cap._sct.grab(mon)
    bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
    return cv2.resize(bgr, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)


def work_to_coords(wx: float, wy: float) -> Tuple[float, float, float]:
    """Convert unflipped work-frame coords to (x_right, x_canon, y_canon)."""
    x_right = wx - PAD_L_CAN
    x_canon = MAP_WIDTH - x_right
    y_canon = wy - PAD_T_CAN
    return x_right, x_canon, y_canon


def fit_circle_kasa(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float, float, float]:
    """Algebraic least-squares circle fit. Returns (cx, cy, radius, rms_residual)."""
    A = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
    b = xs * xs + ys * ys
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r = math.sqrt(max(0.0, c + cx * cx + cy * cy))
    dists = np.hypot(xs - cx, ys - cy)
    rms = float(np.sqrt(np.mean((dists - r) ** 2)))
    return cx, cy, r, rms


def track_plane_sequence(
    frames: List[np.ndarray],
    timestamps: List[float],
    bg_with_pad: np.ndarray,
    pad_xy_right: Tuple[float, float] = (240.0, 320.0),
) -> List[Dict[str, float]]:
    """
    Track the 1-3 ODS Monkey Ace stealth bomber across `frames`.
    Uses BOTH the unmistakable sky-blue cockpit glass (dead-center on fuselage, unique color on
    Offside!) AND the dark-charcoal stealth body + red wing stripes (~5,000-11,000 px^2 on 480x640),
    cleanly excluding the slow lime-green ZOMG crawling near the entrance and yellow pineapples.
    """
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    banner_y = PAD_T_CAN + 26
    left_ui_x = max(0, PAD_L_CAN - 46)

    pts: List[Dict[str, float]] = []
    prev_wxy: Optional[Tuple[float, float]] = None

    for idx, (fr, ts) in enumerate(zip(frames, timestamps)):
        diff = cv2.absdiff(fr, bg_with_pad).max(axis=2)
        b = fr[:, :, 0].astype(np.int16)
        g = fr[:, :, 1].astype(np.int16)
        r = fr[:, :, 2].astype(np.int16)
        mx = np.maximum(np.maximum(b, g), r)
        mn = np.minimum(np.minimum(b, g), r)
        sat = mx - mn

        # 1. Identify ZOMG lime-green hull and dilate slightly so black ZOMG stripes aren't confused with plane
        zomg_green = ((diff > 28) & (g > r + 18) & (g > b + 35) & (g > 110)).astype(np.uint8) * 255
        zomg_green[:banner_y, :] = 0
        zomg_green[:, :left_ui_x] = 0
        # Keep only large green clusters (>150px) near the ZOMG (ignore pineapple green crown < 140px)
        nl_z, lab_z, st_z, _ = cv2.connectedComponentsWithStats(zomg_green, connectivity=8)
        zomg_mask = np.zeros_like(zomg_green)
        for zi in range(1, nl_z):
            if st_z[zi, cv2.CC_STAT_AREA] >= 160:
                zomg_mask[lab_z == zi] = 255
        if zomg_mask.any():
            zomg_mask = cv2.dilate(zomg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1)

        # 2. Primary dead-center anchor: bright sky-blue cockpit glass on the 1-3 ODS stealth bomber
        #    (B > 175, G > 155, B - R > 22, area 45..450 px^2, surrounded by dark charcoal fuselage!)
        cockpit = ((diff > 30) & (b > 175) & (g > 155) & ((b - r) > 22) & ((b - g) > -10)).astype(np.uint8) * 255
        cockpit[:banner_y, :] = 0
        cockpit[:, :left_ui_x] = 0
        cockpit = cv2.morphologyEx(cockpit, cv2.MORPH_CLOSE, k3)

        # 3. Full stealth bomber body: dark charcoal + red wing stripes (outside pineapple yellow)
        is_charcoal = (mx < 142) & (sat < 36)
        is_wing_red = (r > 155) & ((r - g) > 75) & ((r - b) > 65)
        body = ((diff > 26) & (is_charcoal | is_wing_red)).astype(np.uint8) * 255
        body[:banner_y, :] = 0
        body[:, :left_ui_x] = 0
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, k3)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k9)

        # Find best cockpit candidate corroborated by dark stealth body pixels right around it!
        best = None
        nl_c, _, st_c, cen_c = cv2.connectedComponentsWithStats(cockpit, connectivity=8)
        best_c_score = -1e9
        for ci in range(1, nl_c):
            carea = float(st_c[ci, cv2.CC_STAT_AREA])
            if not (25.0 <= carea <= 600.0):
                continue
            cx_w, cy_w = float(cen_c[ci, 0]), float(cen_c[ci, 1])
            # Count dark stealth body pixels in a 70x70 neighborhood around cockpit
            x0, x1 = max(0, int(cx_w) - 38), min(WORK_W, int(cx_w) + 39)
            y0, y1 = max(0, int(cy_w) - 38), min(WORK_H, int(cy_w) + 39)
            local_body = int((body[y0:y1, x0:x1] > 0).sum())
            if local_body < 800:
                continue
            if prev_wxy is not None:
                d = math.hypot(cx_w - prev_wxy[0], cy_w - prev_wxy[1])
                if d > 85.0:
                    continue
                score = local_body - 25.0 * d
            else:
                score = local_body
            if score > best_c_score:
                best_c_score = score
                best = (cx_w, cy_w, float(local_body))

        # Fallback to full stealth body centroid if cockpit is partially clipped by top banner
        if best is None:
            body_noz = body.copy()
            body_noz[zomg_mask > 0] = 0
            nl_b, _, st_b, cen_b = cv2.connectedComponentsWithStats(body_noz, connectivity=8)
            best_b_score = -1e9
            for bi in range(1, nl_b):
                barea = float(st_b[bi, cv2.CC_STAT_AREA])
                bw = float(st_b[bi, cv2.CC_STAT_WIDTH])
                bh = float(st_b[bi, cv2.CC_STAT_HEIGHT])
                if not (1400.0 <= barea <= 14500.0):
                    continue
                if max(bw, bh) > 180.0:
                    continue
                bx_w, by_w = float(cen_b[bi, 0]), float(cen_b[bi, 1])
                if prev_wxy is not None:
                    d = math.hypot(bx_w - prev_wxy[0], by_w - prev_wxy[1])
                    if d > 85.0:
                        continue
                    score = barea - 30.0 * d
                else:
                    score = barea
                if score > best_b_score:
                    best_b_score = score
                    best = (bx_w, by_w, barea)

        if best is not None:
            wx, wy, area = best
            prev_wxy = (wx, wy)
            xr, xc, yc = work_to_coords(wx, wy)
            pts.append(
                {
                    "frame_idx": idx,
                    "t": ts,
                    "wx": wx,
                    "wy": wy,
                    "x_right": xr,
                    "x_canon": xc,
                    "y_canon": yc,
                    "area": area,
                }
            )
    return pts


def compute_speed_stats(pts: List[Dict[str, float]]) -> Dict[str, float]:
    """Compute instantaneous plane speed using 3-frame central differences to suppress 1px quantization noise."""
    if len(pts) < 5:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    speeds = []
    for i in range(2, len(pts) - 2):
        dt = pts[i + 2]["t"] - pts[i - 2]["t"]
        if 0.02 <= dt <= 0.25:
            dx = pts[i + 2]["x_canon"] - pts[i - 2]["x_canon"]
            dy = pts[i + 2]["y_canon"] - pts[i - 2]["y_canon"]
            sp = math.hypot(dx, dy) / dt
            if 30.0 <= sp <= 400.0:
                speeds.append(sp)
    arr = np.array(speeds, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "samples": int(len(arr)),
    }


def signed_rotation_dir(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float) -> Tuple[str, float]:
    """
    In screen Y-down coordinates:
      - cross = (x0-cx)*(y1-cy) - (y0-cy)*(x1-cx) > 0 corresponds to CLOCKWISE (CW)
      - cross < 0 corresponds to COUNTER-CLOCKWISE (CCW)
    """
    ang = np.unwrap(np.arctan2(ys - cy, xs - cx))
    d_ang = float(ang[-1] - ang[0])
    return ("CW" if d_ang > 0 else "CCW"), d_ang


def analyze_circle_path(pts: List[Dict[str, float]], pad_canon: Tuple[float, float]) -> Dict[str, object]:
    xr = np.array([p["x_right"] for p in pts])
    xc = np.array([p["x_canon"] for p in pts])
    yc = np.array([p["y_canon"] for p in pts])
    ts = np.array([p["t"] for p in pts])

    cx_c, cy_c, r_c, rms_c = fit_circle_kasa(xc, yc)
    cx_r, cy_r, r_r, _ = fit_circle_kasa(xr, yc)
    dir_canon, dang_c = signed_rotation_dir(xc, yc, cx_c, cy_c)
    dir_right, _ = signed_rotation_dir(xr, yc, cx_r, cy_r)
    dt_tot = float(ts[-1] - ts[0])
    omega = abs(dang_c) / max(dt_tot, 1e-6)
    period_s = (2.0 * math.pi) / max(omega, 1e-6)
    v_ang = omega * r_c
    sp_stats = compute_speed_stats(pts)

    return {
        "n_points": len(pts),
        "duration_s": round(dt_tot, 3),
        "center_canon": [round(cx_c, 2), round(cy_c, 2)],
        "center_offset_from_pad": [round(cx_c - pad_canon[0], 2), round(cy_c - pad_canon[1], 2)],
        "radius_px": round(r_c, 2),
        "radial_rms_px": round(rms_c, 2),
        "omega_rad_s": round(omega, 4),
        "period_s": round(period_s, 3),
        "flight_speed_from_omega_r": round(v_ang, 2),
        "flight_speed_finite_diff": sp_stats,
        "rotation_dir_canon_ydown": dir_canon,
        "rotation_dir_right_pitch_ydown": dir_right,
        "bounds_canon": {
            "x_min": round(float(xc.min()), 1),
            "x_max": round(float(xc.max()), 1),
            "y_min": round(float(yc.min()), 1),
            "y_max": round(float(yc.max()), 1),
        },
        "out_of_pitch_bounds": bool(xc.min() < 0 or xc.max() > MAP_WIDTH or yc.min() < 0 or yc.max() > MAP_HEIGHT),
    }


def analyze_two_lobe_path(
    pts: List[Dict[str, float]],
    pad_canon: Tuple[float, float],
    axis: str,  # "vertical" for 8 Path, "horizontal" for inf Path
) -> Dict[str, object]:
    xr = np.array([p["x_right"] for p in pts])
    xc = np.array([p["x_canon"] for p in pts])
    yc = np.array([p["y_canon"] for p in pts])
    ts = np.array([p["t"] for p in pts])
    px, py = pad_canon

    if axis == "vertical":
        # Split into top lobe (y < py - 10) and bottom lobe (y > py + 10)
        m1 = yc < (py - 12.0)
        m2 = yc > (py + 12.0)
        l1_name, l2_name = "top_lobe", "bottom_lobe"
    else:
        # Split into left lobe (x_canon < px - 10) and right lobe (x_canon > px + 10)
        m1 = xc < (px - 12.0)
        m2 = xc > (px + 12.0)
        l1_name, l2_name = "left_lobe", "right_lobe"

    def _fit_lobe(mask: np.ndarray) -> Dict[str, object]:
        idxs = np.where(mask)[0]
        if len(idxs) < 8:
            return {"n_points": int(len(idxs))}
        lx, ly, lxr = xc[idxs], yc[idxs], xr[idxs]
        cx, cy, r, rms = fit_circle_kasa(lx, ly)
        # Measure half-spans rx, ry to check circularity vs elliptical/lemniscate
        rx = 0.5 * float(lx.max() - lx.min())
        ry = 0.5 * float(ly.max() - ly.min())
        # Compute rotation direction using longest contiguous visit inside this lobe
        splits = np.where(np.diff(idxs) > 1)[0] + 1
        runs = np.split(idxs, splits)
        longest = max(runs, key=len)
        dir_c, _ = signed_rotation_dir(xc[longest], yc[longest], cx, cy)
        cx_r = MAP_WIDTH - cx
        dir_r, _ = signed_rotation_dir(xr[longest], yc[longest], cx_r, cy)
        return {
            "n_points": int(len(idxs)),
            "circle_center_canon": [round(cx, 2), round(cy, 2)],
            "circle_offset_from_pad": [round(cx - px, 2), round(cy - py, 2)],
            "circle_radius_px": round(r, 2),
            "circle_rms_px": round(rms, 2),
            "bbox_half_rx": round(rx, 2),
            "bbox_half_ry": round(ry, 2),
            "aspect_rx_over_ry": round(rx / max(ry, 1e-6), 3),
            "rotation_dir_canon_ydown": dir_c,
            "rotation_dir_right_pitch_ydown": dir_r,
        }

    return {
        "n_points": len(pts),
        "duration_s": round(float(ts[-1] - ts[0]), 3),
        "pad_canon": [px, py],
        "bounds_canon": {
            "x_min": round(float(xc.min()), 1),
            "x_max": round(float(xc.max()), 1),
            "y_min": round(float(yc.min()), 1),
            "y_max": round(float(yc.max()), 1),
            "dx_min": round(float(xc.min() - px), 1),
            "dx_max": round(float(xc.max() - px), 1),
            "dy_min": round(float(yc.min() - py), 1),
            "dy_max": round(float(yc.max() - py), 1),
        },
        l1_name: _fit_lobe(m1),
        l2_name: _fit_lobe(m2),
        "flight_speed_finite_diff": compute_speed_stats(pts),
        "out_of_pitch_bounds": bool(xc.min() < 0 or xc.max() > MAP_WIDTH or yc.min() < 0 or yc.max() > MAP_HEIGHT),
    }


def analyze_ods_darts(
    frames: List[np.ndarray],
    timestamps: List[float],
    plane_pts: List[Dict[str, float]],
    bg_with_pad: np.ndarray,
    proof_out_path: Path,
) -> Dict[str, object]:
    """
    Detect ODS radial dart volleys (16 darts/volley) around the tracked plane on Circle/Fig8 path,
    measure exact volley interval, dart speed (px/s), max dart travel distance, lifetime,
    and whether darts despawn at pitch walls (`x=0` / `x=480` / `y=0` / `y=640`).
    """
    plane_by_frame = {int(p["frame_idx"]): p for p in plane_pts}
    banner_y = PAD_T_CAN + 26
    left_ui_x = max(0, PAD_L_CAN - 46)

    # For every frame, find small moving ODS dart blobs outside a 72px radius around the stealth plane
    # (real 1-3 ODS stealth wingspan is ~135px, so darts emerge around r = 65..125px!)
    per_frame_blobs: List[List[Tuple[float, float, float]]] = []
    near_ring_counts: List[int] = []  # darts within [65..135] px of plane -> sharp spike right after volley emission!

    for idx, fr in enumerate(frames):
        p = plane_by_frame.get(idx)
        if p is None:
            per_frame_blobs.append([])
            near_ring_counts.append(0)
            continue
        pwx, pwy = p["wx"], p["wy"]
        diff = cv2.absdiff(fr, bg_with_pad).max(axis=2)
        mask = (diff > 32).astype(np.uint8) * 255
        mask[:banner_y, :] = 0
        mask[:, :left_ui_x] = 0
        # Exclude stealth plane body
        cv2.circle(mask, (int(round(pwx)), int(round(pwy))), 64, 0, -1)
        # Exclude pure-red confetti
        b, g, r = fr[:, :, 0].astype(np.int16), fr[:, :, 1].astype(np.int16), fr[:, :, 2].astype(np.int16)
        confetti = (r > 165) & (g < 75) & (b < 75)
        mask[confetti] = 0

        nl, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = []
        near_cnt = 0
        for i in range(1, nl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            bw = float(stats[i, cv2.CC_STAT_WIDTH])
            bh = float(stats[i, cv2.CC_STAT_HEIGHT])
            # Real ODS dart on 480x640 is ~26-38px long x 8-14px wide -> area ~90..480 px^2
            if not (45.0 <= area <= 520.0):
                continue
            if max(bw, bh) < 12.0 or max(bw, bh) > 48.0:
                continue
            wx, wy = float(centroids[i, 0]), float(centroids[i, 1])
            d = math.hypot(wx - pwx, wy - pwy)
            blobs.append((wx, wy, area))
            if 64.0 <= d <= 145.0:
                near_cnt += 1
        per_frame_blobs.append(blobs)
        near_ring_counts.append(near_cnt)

    # Detect volley onset frames: local rises in near_ring_counts >= 6 spaced >= 0.45s apart
    volley_frames: List[int] = []
    last_vt = -999.0
    for idx in range(1, len(near_ring_counts) - 2):
        if near_ring_counts[idx] >= 6 and near_ring_counts[idx - 1] <= 4:
            if timestamps[idx] - last_vt >= 0.45:
                volley_frames.append(idx)
                last_vt = timestamps[idx]

    # Fallback: local maxima of near_ring_counts
    if len(volley_frames) < 4:
        volley_frames = []
        last_vt = -999.0
        for idx in range(1, len(near_ring_counts) - 1):
            c = near_ring_counts[idx]
            if c >= 7 and c >= near_ring_counts[idx - 1] and c >= near_ring_counts[idx + 1]:
                if timestamps[idx] - last_vt >= 0.45:
                    volley_frames.append(idx)
                    last_vt = timestamps[idx]

    intervals = [
        timestamps[volley_frames[i + 1]] - timestamps[volley_frames[i]]
        for i in range(len(volley_frames) - 1)
    ]

    # Track individual radial rays for each clean volley
    ray_speeds: List[float] = []
    ray_max_dists_open: List[float] = []
    ray_max_dists_all: List[float] = []
    ray_lifetimes_open: List[float] = []
    dart_counts_per_volley: List[int] = []
    dart_beyond_left_wall = 0    # x_right < 0 (crossed center brick wall!)
    dart_beyond_right_edge = 0   # x_right > 480 (crossed goal edge!)
    dart_beyond_top = 0          # y_canon < 0
    dart_beyond_bottom = 0       # y_canon > 640
    min_dart_xr, max_dart_xr = 999.0, -999.0
    min_dart_yc, max_dart_yc = 999.0, -999.0

    best_proof_volley: Optional[Tuple[int, float, float, List[Tuple[int, List[Tuple[float, float]]]]]] = None

    for vf in volley_frames:
        # Emission likely happened at vf - 1 (just before darts cleared the 34px plane radius)
        ef = max(0, vf - 1)
        ep = plane_by_frame.get(ef) or plane_by_frame.get(vf)
        if ep is None:
            continue
        ex, ey = ep["wx"], ep["wy"]
        t_emit = timestamps[ef]

        # Collect blobs in frames [vf .. vf + 45] (~0.8s window) that radiate outward from (ex, ey)
        # Bin rays into 16 angular sectors around (ex, ey) (22.5 deg each, aligned to peak angular histogram)
        init_angles = []
        for wx, wy, _ in per_frame_blobs[vf]:
            d = math.hypot(wx - ex, wy - ey)
            if 55.0 <= d <= 165.0:
                init_angles.append(math.atan2(wy - ey, wx - ex))
        if len(init_angles) < 6:
            continue

        # Track each initial ray across subsequent frames
        tracks: List[List[Tuple[float, float, float, float]]] = []  # (t, wx, wy, ang)
        for wx, wy, _ in per_frame_blobs[vf]:
            d = math.hypot(wx - ex, wy - ey)
            if 55.0 <= d <= 165.0:
                ang = math.atan2(wy - ey, wx - ex)
                if any(abs(math.atan2(math.sin(ang - t[0][3]), math.cos(ang - t[0][3]))) < math.radians(10.0) for t in tracks):
                    continue
                tracks.append([(timestamps[vf], wx, wy, ang)])

        proof_frames: List[Tuple[int, List[Tuple[float, float]]]] = []
        for step in range(0, 50):
            fi = vf + step
            if fi >= len(frames):
                break
            dt_f = timestamps[fi] - t_emit
            if dt_f > 1.25:
                break
            cur_blobs = per_frame_blobs[fi]
            matched_pts_this_frame: List[Tuple[float, float]] = []
            if step == 0:
                matched_pts_this_frame = [(tr[0][1], tr[0][2]) for tr in tracks]
            else:
                for tr in tracks:
                    lt, lwx, lwy, ang = tr[-1]
                    dt_s = timestamps[fi] - lt
                    if dt_s <= 0 or dt_s > 0.12:
                        continue
                    # Predict radial advance (expected ~450-1050 px/s)
                    lr = math.hypot(lwx - ex, lwy - ey)
                    cand = None
                    cand_err = 1e9
                    for bwx, bwy, _ in cur_blobs:
                        br = math.hypot(bwx - ex, bwy - ey)
                        dr = br - lr
                        if dr < 150.0 * dt_s or dr > 1250.0 * dt_s:
                            continue
                        bang = math.atan2(bwy - ey, bwx - ex)
                        da = abs(math.atan2(math.sin(bang - ang), math.cos(bang - ang)))
                        if da > math.radians(8.5):
                            continue
                        # Perpendicular distance from ray
                        perp = br * math.sin(da)
                        if perp <= 10.0 and perp < cand_err:
                            cand_err = perp
                            cand = (timestamps[fi], bwx, bwy, ang)
                    if cand is not None:
                        tr.append(cand)
                        matched_pts_this_frame.append((cand[1], cand[2]))
            if matched_pts_this_frame:
                proof_frames.append((step, matched_pts_this_frame))

        # Keep valid tracks with >= 4 consecutive detections
        good_tracks = [tr for tr in tracks if len(tr) >= 4]
        dart_counts_per_volley.append(len(good_tracks))
        if best_proof_volley is None or len(good_tracks) > len(best_proof_volley[3][0][1]) if best_proof_volley and best_proof_volley[3] else True:
            if len(good_tracks) >= 10:
                best_proof_volley = (vf, ex, ey, proof_frames)

        for tr in good_tracks:
            ts_tr = np.array([p[0] - t_emit for p in tr], dtype=np.float64)
            rs_tr = np.array([math.hypot(p[1] - ex, p[2] - ey) for p in tr], dtype=np.float64)
            # Linear regression r(t) = v * t + r0
            if ts_tr[-1] - ts_tr[0] >= 0.06:
                slope, intercept = np.polyfit(ts_tr, rs_tr, 1)
                if 250.0 <= slope <= 1200.0:
                    ray_speeds.append(float(slope))
                    max_r = float(rs_tr[-1])
                    ray_max_dists_all.append(max_r)
                    # Check final dart position vs pitch boundaries
                    end_xr, _, end_yc = work_to_coords(tr[-1][1], tr[-1][2])
                    min_dart_xr = min(min_dart_xr, end_xr)
                    max_dart_xr = max(max_dart_xr, end_xr)
                    min_dart_yc = min(min_dart_yc, end_yc)
                    max_dart_yc = max(max_dart_yc, end_yc)
                    if end_xr < -4.0:
                        dart_beyond_left_wall += 1
                    if end_xr > MAP_WIDTH + 4.0:
                        dart_beyond_right_edge += 1
                    if end_yc < -4.0:
                        dart_beyond_top += 1
                    if end_yc > MAP_HEIGHT + 4.0:
                        dart_beyond_bottom += 1
                    # Open-interior disappearance (did NOT vanish right near a pitch edge or ROI edge)
                    if 24.0 <= end_xr <= MAP_WIDTH - 24.0 and 45.0 <= end_yc <= MAP_HEIGHT - 24.0:
                        ray_max_dists_open.append(max_r)
                        # True lifetime estimate from intercept: t_zero = -intercept / slope
                        ray_lifetimes_open.append(float(max_r / slope))

    # Render multi-frame volley proof image
    vis = bg_with_pad.copy()
    # Draw exact right-pitch boundary box (x_right in [0..480], y_canon in [0..640])
    cv2.rectangle(vis, (PAD_L_CAN, PAD_T_CAN), (PAD_L_CAN + int(MAP_WIDTH), PAD_T_CAN + int(MAP_HEIGHT)), (0, 255, 255), 2)
    cv2.putText(vis, "CENTER WALL (x_r=0 / x_c=480)", (PAD_L_CAN + 4, PAD_T_CAN + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if best_proof_volley is not None:
        vf, ex, ey, pframes = best_proof_volley
        cv2.drawMarker(vis, (int(round(ex)), int(round(ey))), (255, 255, 255), cv2.MARKER_STAR, 18, 2)
        max_step = max((s for s, _ in pframes), default=1)
        for step, pts_s in pframes:
            frac = step / max(1, max_step)
            # Color gradient: bright cyan -> yellow -> red over time
            col = (int(255 * (1.0 - frac)), int(255 * (1.0 - 0.5 * frac)), int(255 * frac))
            for bx, by in pts_s:
                cv2.circle(vis, (int(round(bx)), int(round(by))), 3, col, -1)
    cv2.imwrite(str(proof_out_path), vis)

    return {
        "n_volleys_detected": len(volley_frames),
        "volley_intervals_s": [round(x, 4) for x in intervals],
        "ods_cooldown_median_s": round(float(np.median(intervals)), 4) if intervals else None,
        "ods_cooldown_mean_s": round(float(np.mean(intervals)), 4) if intervals else None,
        "tracked_rays_per_volley": dart_counts_per_volley,
        "max_rays_in_single_volley": max(dart_counts_per_volley, default=0),
        "n_speed_rays": len(ray_speeds),
        "dart_speed_median_px_s": round(float(np.median(ray_speeds)), 1) if ray_speeds else None,
        "dart_speed_mean_px_s": round(float(np.mean(ray_speeds)), 1) if ray_speeds else None,
        "dart_speed_p10_p90": [
            round(float(np.percentile(ray_speeds, 10)), 1),
            round(float(np.percentile(ray_speeds, 90)), 1),
        ] if ray_speeds else [],
        "open_ray_max_dist_median_px": round(float(np.median(ray_max_dists_open)), 1) if ray_max_dists_open else None,
        "open_ray_max_dist_p90_px": round(float(np.percentile(ray_max_dists_open, 90)), 1) if ray_max_dists_open else None,
        "all_ray_max_dist_p90_px": round(float(np.percentile(ray_max_dists_all, 90)), 1) if ray_max_dists_all else None,
        "all_ray_max_dist_max_px": round(float(np.max(ray_max_dists_all)), 1) if ray_max_dists_all else None,
        "open_ray_lifetime_median_s": round(float(np.median(ray_lifetimes_open)), 3) if ray_lifetimes_open else None,
        "open_ray_lifetime_p90_s": round(float(np.percentile(ray_lifetimes_open, 90)), 3) if ray_lifetimes_open else None,
        "boundary_crossings": {
            "beyond_center_wall_xr_lt_0": dart_beyond_left_wall,
            "beyond_right_goal_xr_gt_480": dart_beyond_right_edge,
            "beyond_top_y_lt_0": dart_beyond_top,
            "beyond_bottom_y_gt_640": dart_beyond_bottom,
            "min_dart_x_right": round(min_dart_xr, 1) if min_dart_xr < 900 else None,
            "max_dart_x_right": round(max_dart_xr, 1) if max_dart_xr > -900 else None,
            "min_dart_y_canon": round(min_dart_yc, 1) if min_dart_yc < 900 else None,
            "max_dart_y_canon": round(max_dart_yc, 1) if max_dart_yc > -900 else None,
        },
        "proof_image": str(proof_out_path),
    }


def render_flight_paths_plot(
    empty_bg_work: np.ndarray,
    pad_canon: Tuple[float, float],
    trajs: Dict[str, List[Dict[str, float]]],
    stats: Dict[str, Dict[str, object]],
    out_path: Path,
) -> None:
    """Plot all 3 measured Ace trajectories + fitted circles overlaid on canonical 480x640 Offside pitch."""
    # Flip empty_bg_work horizontally so canonical X goes 0 (goal left) -> 480 (center wall right)
    # Crop just the canonical pitch with a 60px margin on left/right so OOB loops remain visible!
    margin = 60
    pitch_flipped = cv2.flip(empty_bg_work, 1)
    # In empty_bg_work: pitch x_right in [PAD_L_CAN .. PAD_L_CAN+480] -> after flip, x_canon=0 is at WORK_W - (PAD_L_CAN+480) = PAD_R_CAN!
    x0 = PAD_R_CAN - margin
    y0 = PAD_T_CAN
    vis = pitch_flipped[y0 : y0 + int(MAP_HEIGHT), x0 : x0 + int(MAP_WIDTH) + 2 * margin].copy()

    def c2p(xc: float, yc: float) -> Tuple[int, int]:
        return int(round(xc + margin)), int(round(yc))

    # Draw pitch borders (0..480 x 0..640) and Offside track
    cv2.rectangle(vis, c2p(0, 0), c2p(MAP_WIDTH, MAP_HEIGHT), (0, 255, 255), 2)
    specs = load_specs()
    poly = np.array([c2p(float(p[0]), float(p[1])) for p in specs.track_pts], dtype=np.int32)
    cv2.polylines(vis, [poly.reshape((-1, 1, 2))], False, (180, 220, 180), 2, cv2.LINE_AA)

    colors = {
        "circle": (255, 255, 0),   # Cyan
        "fig8": (0, 165, 255),     # Orange
        "figinf": (255, 80, 255),  # Magenta
    }

    for mode, pts in trajs.items():
        col = colors[mode]
        arr = np.array([c2p(p["x_canon"], p["y_canon"]) for p in pts], dtype=np.int32)
        if len(arr) >= 2:
            cv2.polylines(vis, [arr.reshape((-1, 1, 2))], False, col, 2, cv2.LINE_AA)
            for k in range(0, len(arr), max(1, len(arr) // 35)):
                cv2.circle(vis, tuple(arr[k]), 2, (255, 255, 255), -1)

    # Overlay fitted circles (dashed/thin) for Circle, Fig8 lobes, FigInf lobes
    st_c = stats["circle"]
    cc = st_c["center_canon"]
    cv2.circle(vis, c2p(cc[0], cc[1]), int(round(st_c["radius_px"])), (255, 255, 255), 1, cv2.LINE_AA)

    for mode, lkeys in [("fig8", ("top_lobe", "bottom_lobe")), ("figinf", ("left_lobe", "right_lobe"))]:
        for lk in lkeys:
            lb = stats[mode].get(lk, {})
            if "circle_center_canon" in lb:
                lc = lb["circle_center_canon"]
                cv2.circle(vis, c2p(lc[0], lc[1]), int(round(lb["circle_radius_px"])), (230, 230, 230), 1, cv2.LINE_AA)
                cv2.drawMarker(vis, c2p(lc[0], lc[1]), colors[mode], cv2.MARKER_CROSS, 10, 1)

    # Draw Ace pad marker at (240, 320)
    cv2.drawMarker(vis, c2p(pad_canon[0], pad_canon[1]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 3)
    cv2.putText(vis, "ACE PAD (240,320)", (c2p(pad_canon[0], pad_canon[1])[0] - 62, c2p(pad_canon[0], pad_canon[1])[1] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, "ACE PAD (240,320)", (c2p(pad_canon[0], pad_canon[1])[0] - 62, c2p(pad_canon[0], pad_canon[1])[1] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    # Summary legend box
    c_r = stats["circle"]["radius_px"]
    c_v = stats["circle"]["flight_speed_from_omega_r"]
    f8_r1 = stats["fig8"]["top_lobe"].get("circle_radius_px", 0)
    f8_r2 = stats["fig8"]["bottom_lobe"].get("circle_radius_px", 0)
    fi_r1 = stats["figinf"]["left_lobe"].get("circle_radius_px", 0)
    fi_r2 = stats["figinf"]["right_lobe"].get("circle_radius_px", 0)
    cv2.rectangle(vis, (8, 8), (vis.shape[1] - 8, 66), (18, 18, 18), -1)
    cv2.putText(vis, f"BTDB1 v6.24 MEASURED ACE PATHS @ (240,320) | Cyan=O (R={c_r}px, v={c_v}px/s)",
                (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, f"Orange=8 Path (R_top={f8_r1}, R_bot={f8_r2}) | Magenta=Inf Path (R_L={fi_r1}, R_R={fi_r2})",
                (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 160, 255), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), vis)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-cache", action="store_true", help="Re-run offline analysis from cached frames without touching mouse.")
    parser.add_argument("--record-s", type=float, default=9.0, help="Seconds per flight path capture.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "_ace_capture_cache.npz"
    pad_canon = (240.0, 320.0)
    record_s = args.record_s

    captured_seqs: Dict[str, Tuple[List[np.ndarray], List[float], str]] = {}
    empty_bg_work: Optional[np.ndarray] = None
    bg_with_pad: Optional[np.ndarray] = None
    sell_verified: Optional[int] = 4160

    if args.from_cache and cache_path.exists():
        z = np.load(str(cache_path), allow_pickle=True)
        empty_bg_work = z["empty_bg_work"]
        sell_verified = int(z["sell_verified"])
        for mode in ("circle", "fig8", "figinf"):
            frs = list(z[f"frames_{mode}"])
            tss = list(z[f"ts_{mode}"])
            lbl = str(z[f"lbl_{mode}"])
            captured_seqs[mode] = (frs, tss, lbl)
            print(f"[CACHE] Loaded {mode}: {len(frs)} frames ({tss[-1]:.2f}s)", flush=True)
    else:
        cap = WindowCapture()
        executor = LiveExecutor(dry_run=False, click_delay_s=0.025, player_side="right")
        reader = SandboxPanelReader()
        verifier = ExactAceVerifier(cap=cap, executor=executor, reader=reader, hover_verify=True, out_dir=OUT_DIR)
        try:
            # 1. Verify Offside Sandbox active & clear field cleanly
            fr, rc = verifier._grab_verified_sandbox()
            verifier.clear_field()
            time.sleep(0.20)
            fr, rc = verifier._grab_verified_sandbox()
            mon, scale_info = compute_roi_monitor(rc)
            print(f"[CAPTURE] ROI monitor={mon} scale_xy=({scale_info[0]:.3f}, {scale_info[1]:.3f})", flush=True)

            # Capture clean empty-pitch background reference (median of 8 frames)
            bg_stack = [grab_work_frame(cap, mon) for _ in range(8)]
            empty_bg_work = np.median(np.stack(bg_stack, axis=0), axis=0).astype(np.uint8)

            # 2. Place ONE 1-3 Monkey Ace at canonical (240, 320), verify Sell=$4160
            spot = SpotCandidate("ace_ods", "ace_center_calib", "Center (240,320)", pad_canon[0], pad_canon[1], "ace", 1, 3, False)
            (px, py), rc = verifier.place_and_upgrade(spot)
            fr, rc = verifier.ensure_selected(rc, px, py)
            sell_verified = reader.read_sell_price(fr)
            print(f"[PLACE] 1-3 Ace placed at ({px:.1f},{py:.1f}) | Verified Sell=${sell_verified}", flush=True)

            # 3. Record 9.0s high-FPS sequence for EACH of the 3 flight paths with 1 slow ZOMG decoy!
            rc = verifier._ensure_tab("bloons")
            verifier.ensure_selected(rc, px, py)

            for mode in ("circle", "fig8", "figinf"):
                executor._guard()
                verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.14)
                verifier.ensure_selected(rc, px, py)
                lbl = verifier.set_target_mode(px, py, mode, tower_key="ace")
                verifier._click_uv(rc, SB_BLOON_UV["zomg"], settle_s=0.04)
                verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.04)
                time.sleep(0.80)
                frames: List[np.ndarray] = []
                ts_list: List[float] = []
                t0 = time.perf_counter()
                while True:
                    executor._guard()
                    now = time.perf_counter()
                    if now - t0 >= record_s:
                        break
                    frames.append(grab_work_frame(cap, mon))
                    ts_list.append(now - t0)
                fps = len(frames) / max(ts_list[-1] - ts_list[0], 1e-6)
                print(f"[REC] {mode:6s} (verified={lbl:17s}): {len(frames)} frames in {ts_list[-1]:.2f}s ({fps:.1f} fps)", flush=True)
                captured_seqs[mode] = (frames, ts_list, lbl)
                cv2.imwrite(str(OUT_DIR / f"ace_sample_{mode}.png"), frames[len(frames) // 2])
                verifier.ensure_selected(rc, px, py)

            # 4. Clear towers & bloons cleanly immediately so user gets clean Sandbox back!
            verifier.clear_field()
            print("[LIVE-DONE] Cleared Sandbox field cleanly — mouse is free! Caching & analyzing...", flush=True)
        finally:
            cap.close()

        np.savez(
            str(cache_path),
            empty_bg_work=empty_bg_work,
            sell_verified=np.int32(sell_verified or 0),
            frames_circle=np.stack(captured_seqs["circle"][0], axis=0),
            ts_circle=np.array(captured_seqs["circle"][1], dtype=np.float64),
            lbl_circle=captured_seqs["circle"][2],
            frames_fig8=np.stack(captured_seqs["fig8"][0], axis=0),
            ts_fig8=np.array(captured_seqs["fig8"][1], dtype=np.float64),
            lbl_fig8=captured_seqs["fig8"][2],
            frames_figinf=np.stack(captured_seqs["figinf"][0], axis=0),
            ts_figinf=np.array(captured_seqs["figinf"][1], dtype=np.float64),
            lbl_figinf=captured_seqs["figinf"][2],
        )

    # Build stationary-pad background `bg_with_pad` from median of 24 subsampled frames across all 3 sequences
    # Wait: since the ZOMG crawls slowly near the entry, also blend empty_bg_work outside the stationary runway pad!
    pad_samples = []
    for mode in ("circle", "fig8", "figinf"):
        frs = captured_seqs[mode][0]
        step = max(1, len(frs) // 10)
        pad_samples.extend(frs[::step][:10])
    med_all = np.median(np.stack(pad_samples, axis=0), axis=0).astype(np.uint8)
    assert empty_bg_work is not None
    bg_with_pad = empty_bg_work.copy()
    # Stamp ONLY the stationary runway pad region (canonical 240+-55, 320+-32) from med_all onto clean empty_bg_work!
    pw_x = PAD_L_CAN + int(pad_canon[0])
    pw_y = PAD_T_CAN + int(pad_canon[1])
    bg_with_pad[pw_y - 34 : pw_y + 34, pw_x - 58 : pw_x + 58] = med_all[pw_y - 34 : pw_y + 34, pw_x - 58 : pw_x + 58]

    # Track plane trajectories & compute exact geometry
    trajs: Dict[str, List[Dict[str, float]]] = {}
    stats: Dict[str, Dict[str, object]] = {}

    for mode in ("circle", "fig8", "figinf"):
        frs, tss, lbl = captured_seqs[mode]
        pts = track_plane_sequence(frs, tss, bg_with_pad, pad_xy_right=(240.0, 320.0))
        trajs[mode] = pts
        if mode == "circle":
            stats[mode] = analyze_circle_path(pts, pad_canon)
        elif mode == "fig8":
            stats[mode] = analyze_two_lobe_path(pts, pad_canon, axis="vertical")
        else:
            stats[mode] = analyze_two_lobe_path(pts, pad_canon, axis="horizontal")
        stats[mode]["verified_icon"] = lbl
        stats[mode]["captured_frames"] = len(frs)

    # Analyze ODS darts on Circle & Fig8 (aggregate/report both!)
    darts_circle = analyze_ods_darts(
        captured_seqs["circle"][0],
        captured_seqs["circle"][1],
        trajs["circle"],
        bg_with_pad,
        OUT_DIR / "ace_darts_proof_circle.png",
    )
    darts_fig8 = analyze_ods_darts(
        captured_seqs["fig8"][0],
        captured_seqs["fig8"][1],
        trajs["fig8"],
        bg_with_pad,
        OUT_DIR / "ace_darts_proof_fig8.png",
    )

    # Visual proof overlay of all 3 trajectories
    plot_path = OUT_DIR / "ace_flight_paths_measured.png"
    assert empty_bg_work is not None
    render_flight_paths_plot(empty_bg_work, pad_canon, trajs, stats, plot_path)

    report = {
        "pad_canon": list(pad_canon),
        "upgrade": "1-3",
        "sell_price_verified": sell_verified,
        "paths": stats,
        "ods_darts": {
            "circle": darts_circle,
            "fig8": darts_fig8,
        },
        "plot_path": str(plot_path),
    }
    json_path = OUT_DIR / "ace_flight_paths_measured.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== MEASURED ACE FLIGHT PATHS & ODS DARTS SUMMARY ===")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {json_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
