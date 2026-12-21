"""
Autonomous Multi-Map Live BTDB1 Sandbox-Mode Batch Calibrator.

Uses Sandbox Mode (zero leaks, infinite cash, zero defenders/relocations, zero x3/timer HUD
occlusion on the right pitch) to empirically calibrate all BTDB1 maps with exact 4px adaptive
quadtree LAND / WATER / TRACK / BLOCKED terrain LUTs, 1px-refined Pareto Dart spots, and
high-contrast multi-lane bloon tracking converted to exact Red Bloon Seconds (RBS).

Safety:
  - Strictly Sandbox Mode (never opens Arena / live matchmaking).
  - Pure OS screen capture + SendInput (zero memory reading or injection).
  - Global F9 or top-left mouse slam (x<=8, y<=8) immediately aborts.

Usage:
  # Read-only parity check on Offside (does NOT overwrite data/maps/offside.toml or calibration/maps/offside_*.png):
  .venv/Scripts/python.exe -u scripts/calibrate_sandbox_maps.py --parity-check "Offside"

  # Calibrate all remaining uncalibrated maps:
  .venv/Scripts/python.exe -u scripts/calibrate_sandbox_maps.py --all-remaining

  # Calibrate specific maps:
  .venv/Scripts/python.exe -u scripts/calibrate_sandbox_maps.py --maps "Dreadbloon,Vortex,Hot Tub"
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import tomli

from btdb_live.capture import ClientRect, WindowCapture
from btdb_live.config import (
    DATA_DIR,
    MAP_HEIGHT,
    MAP_WIDTH,
    PROJECT_ROOT,
    RIGHT_PITCH_UV,
    VK_CODES,
)
from btdb_live.executor import KillSwitchTriggered, LiveExecutor, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, user32
from scripts.btdb_ui import click_uv
from scripts.calibrate_map import (
    MAPS_CALIB_DIR,
    MAPS_CACHE_DIR,
    MAPS_DATA_DIR,
    TERRAIN_BLOCKED,
    TERRAIN_LAND,
    TERRAIN_TRACK,
    TERRAIN_WATER,
    FastPatchGrabber,
    _build_edge_band_mask_4px,
    _build_track_near_mask_4px,
    classify_hover_patch,
    clear_map_ckpt,
    cluster_and_fit_lanes,
    compute_top_dart_spots,
    load_map_ckpt,
    path_length,
    render_verify_image,
    resample_polyline,
    save_map_ckpt,
    slugify,
    track_trajectories,
    write_map_toml,
)

# Exact 66-map Sandbox carousel order matching calibration/sandbox_carousel_66.png (00..65)
SANDBOX_MAPS: List[str] = [
    "Dreadbloon",         # 00
    "Vortex",             # 01
    "Hot Tub",            # 02
    "Zen Garden",         # 03 [DONE]
    "Inlets",             # 04
    "Ghostly Coast",      # 05
    "Wizard's Keep",      # 06
    "Super Monkey Lane",  # 07
    "Wattle Resorts",     # 08
    "Area 52",            # 09
    "Roadblock",          # 10
    "Riverside",          # 11
    "Space Station",      # 12
    "Mountain Pass",      # 13
    "Industrial Zone",    # 14
    "Frozen River",       # 15
    "Shallow River",      # 16
    "Moon Landing",       # 17
    "Shapes",             # 18
    "Pinball Wizard",     # 19
    "Treasure Hunt",      # 20
    "Glacier Melt",       # 21
    "Shipwreck",          # 22
    "Farmyard",           # 23
    "Shipyard",           # 24
    "Marsh",              # 25
    "In Ruins",           # 26
    "Dungeon",            # 27
    "Celtic Knot",        # 28
    "Bottomless Pit",     # 29
    "Off Piste",          # 30
    "Sprinkler",          # 31
    "Baggage Claim",      # 32
    "The Rift",           # 33
    "Mayan Temple",       # 34
    "Leaky Pipes",        # 35
    "Circuit Board",      # 36
    "Lily Pads",          # 37
    "Cards",              # 38
    "Race Track",         # 39
    "Mine",               # 40
    "Park",               # 41
    "Temple",             # 42
    "Yin Yang",           # 43 [DONE]
    "Hydro Dam",          # 44 [DONE]
    "Battle Park",        # 45 [DONE]
    "Battle River",       # 46 [DONE]
    "Battle Sands",       # 47
    "Yellow Brick Road",  # 48 [DONE]
    "Swamp",              # 49
    "Patch",              # 50
    "Snowfall",           # 51
    "Water Hazard",       # 52
    "Indoor Pools",       # 53 [DONE]
    "A Game",             # 54 [DONE]
    "Ice Flow",           # 55
    "Offside",            # 56 [DONE]
    "Snowy Castle",       # 57 [DONE]
    "Interchange",        # 58
    "Concrete Alley",     # 59 [DONE]
    "Swan Lake",          # 60
    "Mondrian",           # 61
    "Bloon Circles",      # 62
    "Ink Blot",           # 63 [DONE]
    "Blastapopoulos",     # 64
    "Bloonarius",         # 65
]

# Already calibrated maps (never overwrite!)
DONE_SLUGS = {
    "zen_garden",
    "yin_yang",
    "hydro_dam",
    "battle_park",
    "battle_river",
    "yellow_brick_road",
    "indoor_pools",
    "a_game",
    "offside",
    "snowy_castle",
    "concrete_alley",
    "ink_blot",
}

MAP_NAME_TO_IDX: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(SANDBOX_MAPS)}
MAP_SLUG_TO_IDX: Dict[str, int] = {slugify(name): idx for idx, name in enumerate(SANDBOX_MAPS)}

# Known Sandbox carousel UI UVs (verified on 2498x1405 live client capture)
CAROUSEL_THUMB_UV = (0.4000, 0.0774, 0.5997, 0.2992)
CAROUSEL_LEFT_ARROW_UV = (0.422, 0.175)
CAROUSEL_RIGHT_ARROW_UV = (0.578, 0.175)
CAROUSEL_CONFIRM_UV = (0.880, 0.900)

# Exact full-client Sandbox in-game left-panel UVs (verified on 2498x1405 live captures)
SB_UV: Dict[str, Tuple[float, float]] = {
    "tower_dart": (0.215, 0.095),
    "tower_bucc": (0.215, 0.325),
    "tab_toggle": (0.440, 0.565),
    "clear_towers": (0.312, 0.785),
    "clear_bloons": (0.370, 0.785),
    "round_play": (0.425, 0.092),
    "round_box": (0.350, 0.092),
    "bloon_red": (0.198, 0.218),
    "bloon_blue": (0.258, 0.218),
    "bloon_green": (0.318, 0.218),
    "bloon_yellow": (0.378, 0.218),
    "bloon_pink": (0.435, 0.218),
    "bloon_black": (0.198, 0.325),
    "bloon_white": (0.258, 0.325),
    "quit_btn": (0.495, 0.960),
    "quit_yes": (0.620, 0.680),
    "neutral_wall": (0.500, 0.280),
}

# Maps known to possibly have distinct alternate lanes on Round 2+ (we also test multi-send automatically!)
BLOON_SPEED_MULTS: Dict[str, float] = {}


def _load_bloon_speeds() -> Dict[str, float]:
    global BLOON_SPEED_MULTS
    if not BLOON_SPEED_MULTS:
        with open(DATA_DIR / "bloons.toml", "rb") as f:
            data = tomli.load(f)
        BLOON_SPEED_MULTS = {str(b["id"]).lower(): float(b["speed_mult"]) for b in data["bloons"]}
    return BLOON_SPEED_MULTS


def _norm_thumb_vec(img_bgr: np.ndarray) -> np.ndarray:
    v = img_bgr[35:138, 30:210].astype(np.float32).ravel()
    v -= v.mean()
    return v / (float(np.linalg.norm(v)) + 1e-8)


class CarouselMatcher:
    """Instant (<1ms) thumbnail template matcher against calibration/sandbox_carousel_66.png."""

    def __init__(self, sheet_path: Path = MAPS_CALIB_DIR.parent / "sandbox_carousel_66.png"):
        sheet = cv2.imread(str(sheet_path))
        if sheet is None:
            raise FileNotFoundError(f"Carousel contact sheet not found: {sheet_path}")
        sh, sw = sheet.shape[:2]
        self.th = sh // 11
        self.tw = sw // 6
        vecs = []
        for i in range(66):
            r, c = divmod(i, 6)
            tile = sheet[r * self.th : (r + 1) * self.th, c * self.tw : (c + 1) * self.tw]
            vecs.append(_norm_thumb_vec(tile))
        self.T = np.stack(vecs, axis=0)

    def match(self, frame_bgr: np.ndarray) -> Tuple[int, float]:
        h, w = frame_bgr.shape[:2]
        u0, v0, u1, v1 = CAROUSEL_THUMB_UV
        crop = frame_bgr[int(round(v0 * h)) : int(round(v1 * h)), int(round(u0 * w)) : int(round(u1 * w))]
        if crop.size == 0:
            return -1, -1.0
        crop_r = cv2.resize(crop, (self.tw, self.th), interpolation=cv2.INTER_AREA)
        scores = self.T @ _norm_thumb_vec(crop_r)
        best_i = int(scores.argmax())
        return best_i, float(scores[best_i])


def crop_right_pitch_flipped(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop Sandbox RIGHT_PITCH_UV and horizontally flip to canonical 480x640 left-pitch orientation."""
    h, w = frame_bgr.shape[:2]
    u0, v0, u1, v1 = RIGHT_PITCH_UV
    x0, y0 = int(round(u0 * w)), int(round(v0 * h))
    x1, y1 = int(round(u1 * w)), int(round(v1 * h))
    crop = frame_bgr[y0:y1, x0:x1]
    flipped = cv2.flip(crop, 1)
    return cv2.resize(flipped, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_LINEAR)


def rp_canonical_to_screen(rect: ClientRect, cx: float, cy: float) -> Tuple[int, int]:
    """Map canonical (480x640) coordinates to live screen coordinates on the mirrored right Sandbox pitch."""
    return rect.offside_to_screen(MAP_WIDTH - float(cx), float(cy), RIGHT_PITCH_UV)


def _is_sandbox_ingame(frame_bgr: Optional[np.ndarray]) -> bool:
    """Check in-game Sandbox: 'SANDBOX MODE' red bar + blue left panel (distinct from dark-purple Map Select!)."""
    if frame_bgr is None:
        return False
    h, w = frame_bgr.shape[:2]
    bar = frame_bgr[int(0.006 * h) : int(0.042 * h), int(0.650 * w) : int(0.840 * w)]
    if bar.size == 0:
        return False
    b, g, r = bar[:, :, 0], bar[:, :, 1], bar[:, :, 2]
    white_frac = float(np.mean((r > 200) & (g > 200) & (b > 200)))
    red_bg_frac = float(np.mean((r > 100) & (r > g.astype(np.int16) + 40) & (r > b.astype(np.int16) + 40)))
    if not (white_frac >= 0.08 and red_bg_frac >= 0.30):
        return False
    # Map Select has a dark-purple empty area at v=0.45..0.75 (B~50, G~0, R~30);
    # In-game Sandbox has the bright blue/navy left tower panel at u=0.16..0.46, v=0.45..0.75 AND stone wall at u=0.10..0.90, v=0.84..0.88!
    wall = frame_bgr[int(0.84 * h) : int(0.88 * h), int(0.55 * w) : int(0.80 * w)].mean(axis=(0, 1))
    # Stone wall is warm tan/beige (R > 160, G > 140, B > 100), whereas Map Select bottom is dark purple (R<60, G<30)
    return bool(wall[2] > 140 and wall[1] > 120)


def _is_sandbox_map_select(frame_bgr: Optional[np.ndarray], matcher: CarouselMatcher) -> Tuple[bool, int, float]:
    """Fast visual check for Sandbox map-select screen (no OCR needed)."""
    if frame_bgr is None:
        return False, -1, -1.0
    h, w = frame_bgr.shape[:2]
    # Dark purple center area (v=0.45..0.52 & v=0.65..0.75) + blue top-left / red top-right VS banner
    tl = frame_bgr[int(0.10 * h) : int(0.30 * h), int(0.05 * w) : int(0.11 * w)].mean(axis=(0, 1))
    tr = frame_bgr[int(0.10 * h) : int(0.30 * h), int(0.85 * w) : int(0.95 * w)].mean(axis=(0, 1))
    mid = frame_bgr[int(0.65 * h) : int(0.75 * h), int(0.20 * w) : int(0.80 * w)].mean(axis=(0, 1))
    if not (tl[0] > tl[2] + 50 and tr[2] > tr[0] + 50 and mid[1] < 45 and mid[2] < 80):
        return False, -1, -1.0
    idx, score = matcher.match(frame_bgr)
    return (score >= 0.72), idx, score


def _get_ocr():
    from rapidocr_onnxruntime import RapidOCR

    if not hasattr(_get_ocr, "_inst"):
        _get_ocr._inst = RapidOCR()
    return _get_ocr._inst


def _ocr_read(frame_bgr: np.ndarray) -> Tuple[str, List]:
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    res, _ = _get_ocr()(small)
    if not res:
        return "", []
    text = " ".join(r[1] for r in res).lower()
    return text, res


def navigate_to_sandbox_map_select(
    cap: WindowCapture,
    matcher: CarouselMatcher,
    executor: LiveExecutor,
) -> None:
    """Navigate cleanly from anywhere (in-game Sandbox, Menu, Promo Popup, Store, Battle School) to Sandbox Map Select."""
    for attempt in range(22):
        executor._guard()
        fr, rc = cap.grab()
        if fr is None or rc is None:
            time.sleep(0.4)
            continue
        is_sel, idx, sc = _is_sandbox_map_select(fr, matcher)
        if is_sel:
            return
        if _is_sandbox_ingame(fr):
            print("[NAV] In-game Sandbox -> Quit -> Yes...", flush=True)
            click_uv(*SB_UV["quit_btn"], settle_s=0.6)
            click_uv(*SB_UV["quit_yes"], settle_s=1.8)
            continue
        raw_txt, res = _ocr_read(fr)
        txt = raw_txt.replace(" ", "")
        if "selectmap" in txt or ("sandbox" in txt and "confirm" in txt):
            time.sleep(0.4)
            continue
        if "surrender" in txt or ("quit?" in txt and "yes" in txt) or ("leave" in txt and "yes" in txt):
            click_uv(*SB_UV["quit_yes"], settle_s=1.8)
        elif "leavethegame" in txt or ("quitbloons" in txt and "no" in txt):
            click_uv(0.38, 0.68, settle_s=1.2)
        elif "enjoyingbloons" in txt or "getit" in txt or "moregames" in txt:
            print("[NAV] Dismissing promo popup...", flush=True)
            click_uv(0.22, 0.91, settle_s=1.2)
        elif "defeat" in txt or ("home" in txt and "upgrades" in txt):
            click_uv(0.25, 0.90, settle_s=2.0)
        elif "sandbox" in txt and ("practice" in txt or "tutorial" in txt or "battleschool" in txt):
            # Click OCR bounding box of "sandbox" if present
            clicked = False
            h2, w2 = fr.shape[0] // 2, fr.shape[1] // 2
            for box, label, _ in res:
                if "sandbox" in str(label).lower():
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    u = (sum(xs) / 4.0) / w2
                    v = (sum(ys) / 4.0) / h2
                    print(f"[NAV] Battle School -> Sandbox ({u:.3f},{v:.3f})...", flush=True)
                    click_uv(u, v, settle_s=1.6)
                    clicked = True
                    break
            if not clicked:
                click_uv(0.49, 0.54, settle_s=1.6)
        elif "quickplay" in txt or "socialplay" in txt or "battlestv" in txt:
            print("[NAV] Main Menu -> Quick Play...", flush=True)
            click_uv(0.50, 0.47, settle_s=1.4)
        elif "battleschool" in txt or "assaultmode" in txt or "battlearenas" in txt:
            print("[NAV] Quick Play -> Battle School...", flush=True)
            click_uv(0.49, 0.80, settle_s=1.4)
        elif "back" in txt:
            print(f"[NAV] Submenu/Store ({raw_txt[:50]!r}) -> Back...", flush=True)
            click_uv(0.11, 0.90, settle_s=1.3)
        else:
            print(f"[NAV] Waiting (attempt {attempt+1}, OCR={raw_txt[:60]!r})...", flush=True)
            time.sleep(0.8)
    raise RuntimeError("Failed to navigate to Sandbox map select!")


def select_sandbox_map(
    cap: WindowCapture,
    matcher: CarouselMatcher,
    executor: LiveExecutor,
    target_idx: int,
    target_name: str,
) -> None:
    """Select `target_idx` in Sandbox carousel using shortest-path thumbnail template matching."""
    n = len(SANDBOX_MAPS)
    for attempt in range(42):
        executor._guard()
        fr, _ = cap.grab()
        if fr is None:
            time.sleep(0.15)
            continue
        cur_idx, cur_sc = matcher.match(fr)
        if cur_idx == target_idx and cur_sc >= 0.85:
            print(f"[CAROUSEL] Matched [{target_idx:02d}] '{target_name}' (corr={cur_sc:.4f}) in {attempt} steps", flush=True)
            return
        if cur_sc < 0.55:
            # Mid-transition blur; wait briefly
            time.sleep(0.12)
            continue
        fwd = (target_idx - cur_idx) % n
        bwd = (cur_idx - target_idx) % n
        arrow_uv = CAROUSEL_RIGHT_ARROW_UV if fwd <= bwd else CAROUSEL_LEFT_ARROW_UV
        click_uv(arrow_uv[0], arrow_uv[1], settle_s=0.14)
    raise RuntimeError(f"Could not select map [{target_idx:02d}] '{target_name}' in carousel!")


def wait_for_sandbox_ingame(cap: WindowCapture, executor: LiveExecutor, timeout_s: float = 16.0) -> None:
    """Wait until LOADING screen finishes, SANDBOX MODE banner is active, and right pitch is stable."""
    t0 = time.perf_counter()
    prev_rp = None
    stable_cnt = 0
    while time.perf_counter() - t0 < timeout_s:
        executor._guard()
        fr, _ = cap.grab()
        if _is_sandbox_ingame(fr):
            rp = crop_right_pitch_flipped(fr)
            if prev_rp is not None:
                med_diff = float(np.median(cv2.absdiff(rp, prev_rp)))
                if med_diff < 2.5:
                    stable_cnt += 1
                    if stable_cnt >= 2:
                        time.sleep(0.25)
                        return
                else:
                    stable_cnt = 0
            prev_rp = rp
        else:
            prev_rp = None
            stable_cnt = 0
        time.sleep(0.22)
    raise RuntimeError("Timed out waiting for Sandbox Mode match to finish loading!")


def enter_sandbox_map(
    cap: WindowCapture,
    matcher: CarouselMatcher,
    executor: LiveExecutor,
    map_name: str,
) -> None:
    idx = MAP_NAME_TO_IDX.get(map_name.lower(), MAP_SLUG_TO_IDX.get(slugify(map_name), -1))
    if idx < 0:
        raise ValueError(f"Unknown map name: {map_name!r}")
    navigate_to_sandbox_map_select(cap, matcher, executor)
    select_sandbox_map(cap, matcher, executor, idx, map_name)
    click_uv(*CAROUSEL_CONFIRM_UV, settle_s=1.0)
    wait_for_sandbox_ingame(cap, executor, timeout_s=18.0)


def _current_left_tab(frame_bgr: np.ndarray) -> str:
    """Detect whether left Sandbox panel is currently on 'towers' or 'bloons' tab (no blind toggling!)."""
    h, w = frame_bgr.shape[:2]
    # In Bloons tab, (u=0.185..0.215, v=0.075..0.125) is bright sky-blue Camo checkbox box.
    # In Towers tab, that exact region is dark navy panel + Dart Monkey brown icon.
    roi = frame_bgr[int(0.070 * h) : int(0.115 * h), int(0.175 * w) : int(0.210 * w)]
    if roi.size == 0:
        return "towers"
    mean_b, mean_g, mean_r = roi.mean(axis=(0, 1))
    # Sky blue box has B > 200, G > 170, R > 140 (mean brightness > 180)
    if mean_b > 175 and mean_g > 155 and mean_b > mean_r + 10:
        return "bloons"
    return "towers"


def ensure_left_tab(cap: WindowCapture, executor: LiveExecutor, desired: str) -> None:
    for _ in range(4):
        executor._guard()
        fr, _ = cap.grab()
        if fr is not None and _current_left_tab(fr) == desired:
            return
        click_uv(*SB_UV["tab_toggle"], settle_s=0.35)


def _quick_click_uv(rect: ClientRect, uv: Tuple[float, float], settle_s: float = 0.04) -> None:
    sx, sy = rect.uv_to_screen(uv[0], uv[1])
    user32.SetCursorPos(sx, sy)
    time.sleep(0.02)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.025)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    if settle_s > 0:
        time.sleep(settle_s)


def _cancel_held_sandbox_tower(executor: LiveExecutor, rect: Optional[ClientRect] = None) -> None:
    executor._guard()
    executor._send_key(VK_CODES["esc"], hold_s=0.04)
    time.sleep(0.05)
    if rect is not None:
        nx, ny = rect.uv_to_screen(*SB_UV["neutral_wall"])
        user32.SetCursorPos(nx, ny)
        time.sleep(0.02)
        user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        time.sleep(0.02)
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        time.sleep(0.04)


def _pickup_sandbox_tower(cap: WindowCapture, executor: LiveExecutor, rect: ClientRect, tower_key: str) -> None:
    ensure_left_tab(cap, executor, "towers")
    _cancel_held_sandbox_tower(executor, rect)
    user32.SetForegroundWindow(rect.hwnd)
    time.sleep(0.03)
    _quick_click_uv(rect, SB_UV[tower_key], settle_s=0.14)


def capture_sandbox_bg(cap: WindowCapture, n_frames: int = 8, delay_s: float = 0.045) -> Tuple[np.ndarray, np.ndarray, ClientRect]:
    """Capture clean flipped 480x640 background + per-pixel ambient-motion noise mask."""
    frames = []
    rect = None
    for _ in range(n_frames):
        fr, rect = cap.grab()
        if fr is not None and rect is not None:
            frames.append(crop_right_pitch_flipped(fr))
        time.sleep(delay_s)
    if not frames or rect is None:
        raise RuntimeError("Failed to capture Sandbox right pitch background!")
    stack = np.stack(frames, axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)
    # Ambient motion amplitude (confetti, ripples, lava bubbles, snow)
    noise = (stack.max(axis=0).astype(np.int16) - stack.min(axis=0).astype(np.int16)).max(axis=2).astype(np.uint8)
    return bg, noise, rect


def pick_best_bloon_color(clean_bg: np.ndarray) -> str:
    """
    Pick highest-contrast Sandbox bloon color vs `clean_bg` for rock-solid tracking on every map
    (grass, sand, snow, water, ink, and bright red/orange lava like Hot Tub / Blastapopoulos!).
    Default prefers 'blue' (1.4x speed, high contrast on green/brown/gray/orange/red).
    Falls back to 'red' (1.0x) on predominantly blue/ice/water maps, or 'green' (1.8x) if both clash!
    """
    b = clean_bg[:, :, 0].astype(np.float32)
    g = clean_bg[:, :, 1].astype(np.float32)
    r = clean_bg[:, :, 2].astype(np.float32)
    blue_clash = float(np.mean((b > 110) & ((b - r) > 35) & ((b - g) > 10)))
    red_clash = float(np.mean((r > 110) & ((r - g) > 35) & ((r - b) > 30)))
    green_clash = float(np.mean((g > 110) & ((g - r) > 30) & ((g - b) > 25)))
    # Prefer blue (1.4x faster + great on lava/grass/sand/snow/gray) unless >18% of background is blue
    scores = [
        ("blue", blue_clash + 0.00),
        ("red", red_clash + 0.04),
        ("green", green_clash + 0.06),
    ]
    scores.sort(key=lambda z: z[1])
    chosen = scores[0][0]
    print(
        f"[COLOR] BG clash blue={blue_clash:.3f} red={red_clash:.3f} green={green_clash:.3f} -> using {chosen.upper()}",
        flush=True,
    )
    return chosen


def detect_sandbox_bloons(
    pitch_bgr: np.ndarray,
    clean_bg: np.ndarray,
    bg_noise: np.ndarray,
    color: str = "blue",
    min_area: float = 70.0,
    max_area: float = 6000.0,
) -> List[Tuple[float, float]]:
    diff = cv2.absdiff(pitch_bgr, clean_bg).max(axis=2)
    thresh = np.maximum(26, bg_noise.astype(np.int16) + 12)
    moving = diff > thresh

    b = pitch_bgr[:, :, 0].astype(np.int16)
    g = pitch_bgr[:, :, 1].astype(np.int16)
    r = pitch_bgr[:, :, 2].astype(np.int16)
    if color == "blue":
        col_m = (b > 115) & ((b - r) > 38) & ((b - g) > 10)
    elif color == "red":
        col_m = (r > 115) & ((r - g) > 38) & ((r - b) > 30)
    elif color == "green":
        col_m = (g > 115) & ((g - r) > 32) & ((g - b) > 28)
    else:
        col_m = np.ones_like(moving, dtype=bool)

    mask_u8 = ((moving & col_m).astype(np.uint8)) * 255
    # Mask top SANDBOX MODE banner (y < 24px) & 4px bottom/side seams
    mask_u8[:24, :] = 0
    mask_u8[-4:, :] = 0
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.erode(mask_u8, kern, iterations=1)
    nl, _, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    pts: List[Tuple[float, float]] = []
    for i in range(1, nl):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            pts.append((float(centroids[i, 0]), float(centroids[i, 1])))
    return pts


def _build_sandbox_hud_mask_4px(is_water: bool = False) -> np.ndarray:
    """Sandbox right pitch has ONLY the top 'SANDBOX MODE' bar (y < 32px land, y < 36px water) — zero x3/timer pills!"""
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)
    m = np.zeros((gh, gw), dtype=bool)
    m[: (9 if is_water else 8), :] = True
    return m


def _rasterize_sandbox_lut_4px(
    land_4px: np.ndarray,
    water_4px: np.ndarray,
    lanes: List[np.ndarray],
    track_half_w: float = 16.0,
    sent_lanes: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Upsample 120x160 (4px) exact Sandbox land/water masks to 240x320 (2px) uint8 terrain LUT (no x3/timer masks!)."""
    lut_w, lut_h = int(MAP_WIDTH // 2), int(MAP_HEIGHT // 2)
    land_lut = cv2.resize(land_4px.astype(np.uint8) * 255, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127
    water_lut = cv2.resize(water_4px.astype(np.uint8) * 255, (lut_w, lut_h), interpolation=cv2.INTER_NEAREST) > 127
    land_lut[:16, :] = False
    water_lut[:18, :] = False

    lut = np.full((lut_h, lut_w), TERRAIN_BLOCKED, dtype=np.uint8)
    lut[land_lut] = TERRAIN_LAND
    lut[water_lut] = TERRAIN_WATER

    track_mask = np.zeros((lut_h, lut_w), dtype=np.uint8)
    thick = max(2, int(round(track_half_w)))
    all_lanes = list(lanes) + (list(sent_lanes) if sent_lanes else [])
    for wp in all_lanes:
        pts_lut = np.round(wp / 2.0).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(track_mask, [pts_lut], isClosed=False, color=255, thickness=thick)
    lut[(track_mask > 0) & (~land_lut) & (~water_lut)] = TERRAIN_TRACK
    return lut


def record_sandbox_tracks(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    bg_noise: np.ndarray,
    executor: LiveExecutor,
    rect: ClientRect,
    color: str = "blue",
    n_bloons: int = 4,
    spacing_s: float = 1.25,
    max_wait_s: float = 38.0,
) -> Tuple[List[np.ndarray], float]:
    """
    Send `n_bloons` isolated bloons in Sandbox Mode (spaced `spacing_s` apart so multi-lane maps
    alternate across every lane!) and track them with background-noise-masked color detection.
    Converts measured travel duration to exact Red Bloon Seconds (RBS) using data/bloons.toml!
    """
    speeds = _load_bloon_speeds()
    speed_mult = speeds.get(color, 1.0)
    bloon_uv = SB_UV[f"bloon_{color}"]

    ensure_left_tab(cap, executor, "bloons")
    _quick_click_uv(rect, SB_UV["clear_bloons"], settle_s=0.20)

    print(
        f"[TRACK] Sending {n_bloons}x {color.upper()} (x{speed_mult}) bloons spaced {spacing_s:.2f}s "
        f"(max {max_wait_s:.0f}s)...",
        flush=True,
    )
    dets: List[Tuple[float, List[Tuple[float, float]]]] = []
    t0 = time.perf_counter()
    sent_count = 0
    last_check_t = 0.0
    next_send_t = 0.0

    # Dilate noise mask slightly for moving confetti/ripples
    noise_dil = cv2.dilate(bg_noise, np.ones((3, 3), dtype=np.uint8), iterations=1)

    while True:
        executor._guard()
        now = time.perf_counter() - t0
        if now >= max_wait_s:
            break
        if sent_count < n_bloons and now >= next_send_t:
            _quick_click_uv(rect, bloon_uv, settle_s=0.0)
            sent_count += 1
            next_send_t = now + spacing_s
            continue

        fr, _ = cap.grab()
        if fr is not None:
            pitch = crop_right_pitch_flipped(fr)
            pts = detect_sandbox_bloons(pitch, clean_bg, noise_dil, color=color)
            dets.append((now, pts))

        # Auto-stop once all sent bloons have exited cleanly (and after minimum time for longest lanes)
        if sent_count >= n_bloons and now >= next_send_t + 3.0 and (now - last_check_t) >= 0.8:
            last_check_t = now
            trs = track_trajectories(dets, max_jump_px=42.0, max_gap_s=0.95)
            # Check if there are any active bloons still visible recently
            recent_pts = sum(len(d[1]) for d in dets[-5:])
            done_cnt = 0
            for tr in trs:
                if len(tr) >= 18 and tr[-1][2] < now - 0.8:
                    arr = np.array([(p[0], p[1]) for p in tr], dtype=np.float32)
                    if path_length(arr) >= 380.0 and (tr[-1][2] - tr[0][2]) >= 2.5:
                        done_cnt += 1
            if done_cnt >= max(2, n_bloons - 1) and recent_pts == 0:
                print(f"[TRACK] Auto-stopped at t={now:.1f}s ({done_cnt} complete tracks, screen clear!)", flush=True)
                break
        time.sleep(0.015)

    # Clear any remaining bloons cleanly
    _quick_click_uv(rect, SB_UV["clear_bloons"], settle_s=0.15)

    # Note: convert min_dur_s by speed_mult so fast Green/Blue bloons on short maps (like Indoor Pools 7.91 RBS / 1.4 = 5.6s!)
    # are NEVER filtered out!
    min_dur_s = max(2.2, 4.2 / max(speed_mult, 1.0))
    trs = track_trajectories(dets, max_jump_px=42.0, max_gap_s=0.95)
    rec_end_t = dets[-1][0] if dets else max_wait_s
    lanes, raw_dt = cluster_and_fit_lanes(
        trs,
        rec_end_t=rec_end_t,
        min_len_px=380.0,
        min_dur_s=min_dur_s,
        lane_merge_px=32.0,
        rdp_eps=4.5,
    )
    target_rbs = raw_dt * speed_mult
    print(
        f"[TRACK] {len(dets)} frames -> {len(trs)} raw tracks -> {len(lanes)} lane(s) | "
        f"raw_dt={raw_dt:.2f}s * {speed_mult} = RBS {target_rbs:.2f}s",
        flush=True,
    )
    for i, wp in enumerate(lanes):
        print(f"        Lane {i}: {len(wp)} pts, len={path_length(wp):.1f}px", flush=True)
    return lanes, target_rbs


def _make_dxcam_grabber(width: int, height: int) -> FastPatchGrabber:
    return FastPatchGrabber(width, height, use_dxcam=True)


def _capture_tower_template(
    pg: FastPatchGrabber,
    rect: ClientRect,
    bg_pad: np.ndarray,
    ring_mask: np.ndarray,
    r_can: int,
    patch_sz: int,
    half_sw: int,
    half_sh: int,
    tower_key: str,
    lanes: List[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Move the held tower to an open spot (prefer center (240,320) or any interior point),
    wait until the hover ring appears, and capture a 25x25 circular-masked opaque sprite template
    (r=10px center disk — zero background pixels, matches legal/blocked/water/lava equally!).
    """
    r_t = 12
    yy_t, xx_t = np.ogrid[-r_t : r_t + 1, -r_t : r_t + 1]
    tpl_mask = ((xx_t * xx_t + yy_t * yy_t) <= 10 * 10).astype(np.uint8) * 255
    for cx, cy in ((240, 320), (140, 140), (340, 480), (100, 120)):
        sx, sy = rp_canonical_to_screen(rect, cx, cy)
        user32.SetCursorPos(sx, sy)
        user32.mouse_event(0x0001, 1, 0, 0, 0)
        user32.mouse_event(0x0001, -1, 0, 0, 0)
        t0 = time.perf_counter()
        bg_p = bg_pad[cy : cy + patch_sz, cx : cx + patch_sz]
        while time.perf_counter() - t0 < 0.45:
            sub_f = cv2.flip(pg.grab(sx - half_sw, sy - half_sh), 1)
            patch = cv2.resize(sub_f, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
            st = classify_hover_patch(patch, bg_p, ring_mask)
            if st in ("legal", "blocked"):
                time.sleep(0.03)
                sub_f = cv2.flip(pg.grab(sx - half_sw, sy - half_sh), 1)
                patch = cv2.resize(sub_f, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
                tpl = patch[r_can - r_t : r_can + r_t + 1, r_can - r_t : r_can + r_t + 1].copy()
                return tpl, tpl_mask
            time.sleep(0.015)
    print(f"[TPL] WARNING: Could not capture template for {tower_key}; falling back to fixed settle", flush=True)
    return None, None


def _tpl_hover_classify(
    pg: FastPatchGrabber,
    rect: ClientRect,
    cx: int,
    cy: int,
    half_sw: int,
    half_sh: int,
    patch_sz: int,
    bg_pad: np.ndarray,
    ring_mask: np.ndarray,
    r_can: int,
    tpl: Optional[np.ndarray],
    tpl_mask: Optional[np.ndarray],
    max_wait_s: float = 0.210,
    min_wait_s: float = 0.020,
    jump_dist: float = 0.0,
) -> str:
    """
    Template-verified exact-arrival hover classifier powered by 60Hz `dxcam` (0.01ms grab!).
    Waits until the circular-masked opaque tower sprite center lands within ±2px of patch center
    (corr >= 0.85) — immune to stale frames AND OS/OpenGL jitter spikes!
    """
    sx, sy = rp_canonical_to_screen(rect, cx, cy)
    user32.SetCursorPos(sx, sy)
    user32.mouse_event(0x0001, 1, 0, 0, 0)
    user32.mouse_event(0x0001, -1, 0, 0, 0)

    bg_p = bg_pad[cy : cy + patch_sz, cx : cx + patch_sz]
    t0 = time.perf_counter()

    if tpl is None or tpl_mask is None:
        time.sleep(0.095 if jump_dist < 100.0 else 0.130)
        sub_f = cv2.flip(pg.grab(sx - half_sw, sy - half_sh), 1)
        patch = cv2.resize(sub_f, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
        return classify_hover_patch(patch, bg_p, ring_mask)

    r_t = tpl.shape[0] // 2
    search_pad = 8
    time.sleep(min_wait_s)
    last_st = "none"
    eff_max = max_wait_s if jump_dist < 120.0 else max(max_wait_s, 0.260)
    while True:
        sub_f = cv2.flip(pg.grab(sx - half_sw, sy - half_sh), 1)
        patch = cv2.resize(sub_f, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
        roi = patch[r_can - r_t - search_pad : r_can + r_t + search_pad + 1, r_can - r_t - search_pad : r_can + r_t + search_pad + 1]
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
        _, mv, _, ml = cv2.minMaxLoc(res)
        dx, dy = ml[0] - search_pad, ml[1] - search_pad
        if np.isfinite(mv) and mv >= 0.85 and abs(dx) <= 2 and abs(dy) <= 2:
            st = classify_hover_patch(patch, bg_p, ring_mask)
            last_st = st
            if st != "none":
                return st
        if (time.perf_counter() - t0) >= eff_max:
            last_st = classify_hover_patch(patch, bg_p, ring_mask)
            return last_st
        time.sleep(0.002)


def sweep_sandbox_quadtree_4px(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    rect: ClientRect,
    tower_key: str,
    lanes: List[np.ndarray],
    exclude_mask_4px: Optional[np.ndarray] = None,
    settle_s: float = 0.080,
    label: str = "Dart (Land)",
    is_water_sweep: bool = False,
    ckpt_dir: Optional[Path] = None,
    ckpt_key: str = "land",
    check_pond_l1: bool = True,
    l3_track_margin_px: float = 44.0,
) -> Tuple[np.ndarray, bool]:
    """
    Ultra-fast TRUE adaptive quadtree (32->16->8->4px) on the mirrored right Sandbox pitch,
    powered by 60Hz `dxcam` (0.01ms grab) + atomic swap-arrival detection (zero blind sleep!).
    Returns (legal_4px[160, 120], found_any_legal).
    """
    gw, gh = int(MAP_WIDTH // 4), int(MAP_HEIGHT // 4)  # 120 x 160
    hud_mask_4px = _build_sandbox_hud_mask_4px(is_water=is_water_sweep)
    track_core_4px = _build_track_near_mask_4px(lanes, margin_px=(8.0 if is_water_sweep else 10.0)) if lanes else np.zeros((gh, gw), dtype=bool)
    eff_exclude = hud_mask_4px | track_core_4px
    if exclude_mask_4px is not None:
        eff_exclude = eff_exclude | exclude_mask_4px

    probed = np.full((gh, gw), -1, dtype=np.int8)
    probed[eff_exclude] = 0

    npy_path = (ckpt_dir / f"probed_{ckpt_key}.npy") if ckpt_dir is not None else None
    ckpt_state: dict = {}
    if ckpt_dir is not None:
        st_path = ckpt_dir / "state.json"
        if st_path.exists():
            try:
                ckpt_state = json.loads(st_path.read_text(encoding="utf-8"))
            except Exception:
                ckpt_state = {}
        if ckpt_state.get(f"{ckpt_key}_stage") == "done" and npy_path is not None and npy_path.exists():
            try:
                loaded = np.load(str(npy_path))
                if loaded.shape == (gh, gw):
                    final_clean = cv2.medianBlur((loaded == 1).astype(np.uint8) * 255, 3) > 127
                    if is_water_sweep:
                        final_clean[hud_mask_4px] = False
                        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(final_clean.astype(np.uint8) * 255)
                        for ci in range(1, n_cc):
                            if int(cc_stats[ci, cv2.CC_STAT_AREA]) < 12:
                                final_clean[cc_lbl == ci] = False
                    print(
                        f"[CKPT] Loaded completed {label} 4px mask ({100.0 * final_clean.mean():.1f}% legal)!",
                        flush=True,
                    )
                    return final_clean, bool(final_clean.any())
            except Exception:
                pass

    u0, v0, u1, v1 = RIGHT_PITCH_UV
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
    pg = _make_dxcam_grabber(2 * half_sw + 1, 2 * half_sh + 1)

    track_l3 = _build_track_near_mask_4px(lanes, margin_px=l3_track_margin_px) if (lanes and l3_track_margin_px > 0) else np.zeros((gh, gw), dtype=bool)

    def _probe_batch(coords: List[Tuple[int, int]], stage_name: str, tpl, tpl_mask) -> int:
        if not coords:
            return 0
        # Serpentine ordering minimizes cursor jump distance!
        by_row: Dict[int, List[int]] = {}
        for gy, gx in coords:
            by_row.setdefault(gy, []).append(gx)
        ordered: List[Tuple[int, int]] = []
        for r_idx, gy in enumerate(sorted(by_row.keys())):
            for gx in sorted(by_row[gy], reverse=(r_idx % 2 == 1)):
                ordered.append((gy, gx))

        t0 = time.perf_counter()
        none_streak = 0
        legal_cnt = 0
        prev_cx, prev_cy = -999, -999
        for idx, (gy, gx) in enumerate(ordered):
            executor._guard()
            if idx % 80 == 79:
                user32.mouse_event(0x0001, 0, 0, 0, 0)
            cx = gx * 4 + 2
            cy = gy * 4 + 2
            jd = math.hypot(cx - prev_cx, cy - prev_cy)
            prev_cx, prev_cy = cx, cy
            st = _tpl_hover_classify(
                pg, rect, cx, cy, half_sw, half_sh, patch_sz, bg_pad, ring_mask, r_can,
                tpl=tpl, tpl_mask=tpl_mask,
                max_wait_s=0.200, min_wait_s=0.020, jump_dist=jd,
            )
            if st == "legal":
                probed[gy, gx] = 1
                legal_cnt += 1
                none_streak = 0
            elif st == "blocked":
                probed[gy, gx] = 0
                none_streak = 0
            else:
                probed[gy, gx] = 0
                # Only count 'none' toward dropped-tower streak when well INSIDE the playable interior!
                # (Never trigger spurious Esc + re-pickup on outer rim cells where BTDB1 omits the hover ring.)
                if 28 <= cx <= 452 and 52 <= cy <= 612:
                    none_streak += 1
                    if none_streak == 12:
                        print(f"[SWEEP] Interior none_streak=12 at ({cx},{cy}) -> re-picking {tower_key}", flush=True)
                        _pickup_sandbox_tower(cap, executor, rect, tower_key)
                        time.sleep(0.10)
                        none_streak = 0
        dt = time.perf_counter() - t0
        print(
            f"[SWEEP] {label} {stage_name}: {len(ordered)} pts in {dt:.1f}s ({dt/max(1,len(ordered))*1000:.1f}ms/pt) -> {legal_cnt} legal",
            flush=True,
        )
        return legal_cnt

    def _fill_from_probed_nn() -> np.ndarray:
        """Exact nearest-neighbor fill from all already-probed cells using OpenCV distanceTransform!"""
        known = (probed != -1)
        if not np.any(known):
            return np.zeros((gh, gw), dtype=bool)
        if np.all(known):
            return (probed == 1)
        # cv2.distanceTransformWithLabels finds exact nearest known cell in <0.5ms!
        src = (~known).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        # Map 1-indexed label back to flattened known coordinate
        ky, kx = np.where(known)
        vals = (probed[ky, kx] == 1)
        # distanceTransformWithLabels numbers zero pixels in raster order (1..N_known)
        lut_lbl = np.zeros(len(ky) + 1, dtype=bool)
        lut_lbl[1:] = vals
        return lut_lbl[labels]

    def _corner_val(gy: int, gx: int) -> int:
        if gy < 8 or gy >= gh or gx < 0 or gx >= gw:
            return 0
        v = int(probed[gy, gx])
        return 1 if v == 1 else 0

    def _in_safe_bounds(gy: int, gx: int) -> bool:
        # Keep held tower strictly inside playable arena (cx in [10..470], cy in [38..630])
        # so BTDB1 NEVER auto-drops the held tower on the outer border seam (cx=2 or cx=478)!
        return 9 <= gy <= gh - 3 and 2 <= gx <= gw - 3

    def _next_level_squares_and_pts(
        squares: List[Tuple[int, int, int]],
        min_sz: int,
        region_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int]]]:
        """TRUE quadtree subdivision: split ONLY mixed squares down to `min_sz` (zero sliver explosions!)."""
        nxt_sq: List[Tuple[int, int, int]] = []
        pts: set = set()
        for y0, x0, sz in squares:
            if sz <= min_sz:
                continue
            y1, x1 = min(gh - 1, y0 + sz), min(gw - 1, x0 + sz)
            c = (_corner_val(y0, x0), _corner_val(y0, x1), _corner_val(y1, x0), _corner_val(y1, x1))
            if sum(c) in (0, 4):
                continue
            ym, xm = y0 + sz // 2, x0 + sz // 2
            if region_mask is not None and (ym >= gh or xm >= gw or not region_mask[ym, xm]):
                continue
            h_sz = sz // 2
            children = [(y0, x0, h_sz), (y0, x0 + h_sz, h_sz), (y0 + h_sz, x0, h_sz), (y0 + h_sz, x0 + h_sz, h_sz)]
            for cy0, cx0, csz in children:
                if cy0 >= gh or cx0 >= gw:
                    continue
                nxt_sq.append((cy0, cx0, csz))
                cy1, cx1 = min(gh - 1, cy0 + csz), min(gw - 1, cx0 + csz)
                for py, px in ((cy0, cx0), (cy0, cx1), (cy1, cx0), (cy1, cx1)):
                    if _in_safe_bounds(py, px) and probed[py, px] == -1:
                        pts.add((py, px))
        return nxt_sq, list(pts)

    _pickup_sandbox_tower(cap, executor, rect, tower_key)
    time.sleep(0.15)  # Let dxcam pump grab fresh frames after pickup
    tpl, tpl_mask = _capture_tower_template(pg, rect, bg_pad, ring_mask, r_can, patch_sz, half_sw, half_sh, tower_key, lanes)
    t_total = time.perf_counter()
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    try:
        # Clean uniform 8-cell (32px) lattice inside safe arena bounds (cx in [10..470], cy in [38..630])
        ys0 = list(range(9, gh - 2, 8))
        xs0 = list(range(2, gw - 2, 8))
        if ys0[-1] != gh - 3:
            ys0.append(gh - 3)
        if xs0[-1] != gw - 3:
            xs0.append(gw - 3)
        l0_pts = [(gy, gx) for gy in ys0 for gx in xs0 if probed[gy, gx] == -1 and _in_safe_bounds(gy, gx)]
        l0_legal = _probe_batch(l0_pts, "L0(32px)", tpl, tpl_mask)

        # Fast-skip confirmed dry maps on Water sweep!
        if is_water_sweep and l0_legal == 0:
            # Dilate excluded Land mask by 1 cell (4px) for the pond-check scan ONLY so Buccaneer never
            # falsely triggers on a 4px grass edge sliver left between 8px Land and the track!
            if exclude_mask_4px is not None:
                excl_pond = eff_exclude | (cv2.dilate(exclude_mask_4px.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0)
            else:
                excl_pond = eff_exclude
            non_land_frac = float((~excl_pond).mean())
            if check_pond_l1 and non_land_frac > 0.04:
                print(f"[SWEEP] Water L0=0 but {100*non_land_frac:.1f}% non-land -> L1(16px) pond check!", flush=True)
                pond_pts = [
                    (gy, gx)
                    for gy in range(9, gh - 2, 4)
                    for gx in range(2, gw - 2, 4)
                    if probed[gy, gx] == -1 and (not excl_pond[gy, gx]) and _in_safe_bounds(gy, gx)
                ]
                l1_legal = _probe_batch(pond_pts, "L1-PondCheck(16px)", tpl, tpl_mask)
                if l1_legal == 0:
                    probed[:] = 0
                    if ckpt_dir is not None and npy_path is not None:
                        np.save(str(npy_path), probed)
                        ckpt_state[f"{ckpt_key}_stage"] = "done"
                        save_map_ckpt(ckpt_dir, ckpt_state)
                    print(f"[SWEEP] {label}: Confirmed DRY (0 water) in {time.perf_counter()-t_total:.1f}s!", flush=True)
                    return np.zeros((gh, gw), dtype=bool), False
                # Pond found! Clear any false edge-sliver flags and build 16px square list around legal water cells
                squares_l1 = [(y, x, 4) for y in range(9, gh - 3, 4) for x in range(2, gw - 3, 4)]
                sq_l2, l2_pts = _next_level_squares_and_pts(squares_l1, min_sz=2)
                _probe_batch(l2_pts, "L2(8px)", tpl, tpl_mask)
                if l3_track_margin_px > 0:
                    _, l3_pts = _next_level_squares_and_pts(sq_l2, min_sz=1)
                    _probe_batch(l3_pts, "L3(4px)", tpl, tpl_mask)
            else:
                probed[:] = 0
                if ckpt_dir is not None and npy_path is not None:
                    np.save(str(npy_path), probed)
                    ckpt_state[f"{ckpt_key}_stage"] = "done"
                    save_map_ckpt(ckpt_dir, ckpt_state)
                print(f"[SWEEP] {label}: Confirmed DRY (0 water) in {time.perf_counter()-t_total:.1f}s!", flush=True)
                return np.zeros((gh, gw), dtype=bool), False
        else:
            # Build clean L0 squares of size 8 (32px)
            squares_l0 = [(y, x, 8) for y in range(9, gh - 3, 8) for x in range(2, gw - 3, 8)]
            if is_water_sweep and l0_legal < 4:
                # Tiny water map (narrow river): probe all remaining non-excluded 16px cells first!
                extra_l1 = [(gy, gx) for gy in range(9, gh - 2, 4) for gx in range(2, gw - 2, 4) if probed[gy, gx] == -1 and _in_safe_bounds(gy, gx)]
                _probe_batch(extra_l1, "L1-Wide(16px)", tpl, tpl_mask)
                sq_l1 = [(y, x, 4) for y in range(9, gh - 3, 4) for x in range(2, gw - 3, 4)]
            else:
                sq_l1, l1_pts = _next_level_squares_and_pts(squares_l0, min_sz=4)
                _probe_batch(l1_pts, "L1(16px)", tpl, tpl_mask)
            sq_l2, l2_pts = _next_level_squares_and_pts(sq_l1, min_sz=2)
            _probe_batch(l2_pts, "L2(8px)", tpl, tpl_mask)
            if l3_track_margin_px > 0:
                l3_reg = None if is_water_sweep else track_l3
                _, l3_pts = _next_level_squares_and_pts(sq_l2, min_sz=1, region_mask=l3_reg)
                _probe_batch(l3_pts, "L3(4px)", tpl, tpl_mask)

        dense_bool = _fill_from_probed_nn()
        probed[:] = np.where(dense_bool, 1, 0).astype(np.int8)
        if ckpt_dir is not None and npy_path is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tmp_npy = ckpt_dir / f"probed_{ckpt_key}.tmp.npy"
            np.save(str(tmp_npy), probed)
            os.replace(tmp_npy, npy_path)
            st_path = ckpt_dir / "state.json"
            if st_path.exists():
                try:
                    ckpt_state.update(json.loads(st_path.read_text(encoding="utf-8")))
                except Exception:
                    pass
            ckpt_state[f"{ckpt_key}_stage"] = "done"
            save_map_ckpt(ckpt_dir, ckpt_state)
    finally:
        winmm.timeEndPeriod(1)
        pg.close()
        _cancel_held_sandbox_tower(executor, rect)

    final_clean = cv2.medianBlur((probed == 1).astype(np.uint8) * 255, 3) > 127
    if is_water_sweep:
        final_clean[hud_mask_4px] = False
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(final_clean.astype(np.uint8) * 255)
        for ci in range(1, n_cc):
            if int(cc_stats[ci, cv2.CC_STAT_AREA]) < 12:
                final_clean[cc_lbl == ci] = False
    print(
        f"[SWEEP] {label} 4px complete in {time.perf_counter()-t_total:.1f}s ({100.0*final_clean.mean():.1f}% legal)",
        flush=True,
    )
    return final_clean, bool(final_clean.any())


def refine_spots_1px_sandbox(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    executor: LiveExecutor,
    rect: ClientRect,
    spots: List[Tuple[float, float]],
    lanes: List[np.ndarray],
    land_4px: np.ndarray,
    settle_s: float = 0.085,
) -> List[Tuple[float, float]]:
    """Live 1px track-hugging hill-climb on mirrored right Sandbox pitch (dxcam + atomic arrival)."""
    if not spots or not lanes:
        return spots
    t_pts = np.vstack([resample_polyline(wp, 300) for wp in lanes]).astype(np.float32)
    u0, v0, u1, v1 = RIGHT_PITCH_UV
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
    pg = _make_dxcam_grabber(2 * half_sw + 1, 2 * half_sh + 1)
    refined: List[Tuple[float, float]] = []
    winmm = ctypes.windll.winmm
    winmm.timeBeginPeriod(1)
    t0 = time.perf_counter()
    try:
        _pickup_sandbox_tower(cap, executor, rect, "tower_dart")
        time.sleep(0.12)
        tpl, tpl_mask = _capture_tower_template(pg, rect, bg_pad, ring_mask, r_can, patch_sz, half_sw, half_sh, "tower_dart", lanes)
        gh_m, gw_m = land_4px.shape

        def _in_land(cx: float, cy: float) -> bool:
            gx, gy = int(round(cx)) // 4, int(round(cy)) // 4
            return bool(0 <= gy < gh_m and 0 <= gx < gw_m and land_4px[gy, gx])

        def _is_legal(cx: float, cy: float) -> bool:
            executor._guard()
            icx, icy = int(round(cx)), int(round(cy))
            if icx < 8 or icx >= int(MAP_WIDTH) - 8 or icy < 34 or icy >= int(MAP_HEIGHT) - 8:
                return False
            st = _tpl_hover_classify(
                pg, rect, icx, icy, half_sw, half_sh, patch_sz, bg_pad, ring_mask, r_can,
                tpl=tpl, tpl_mask=tpl_mask, max_wait_s=0.200, min_wait_s=0.020, jump_dist=20.0,
            )
            return st == "legal"

        for x0, y0 in spots:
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
                    sx_p, sy_p = round(best_x - ux * 2.0), round(best_y - uy * 2.0)
                    if _in_land(sx_p, sy_p) and _is_legal(sx_p, sy_p):
                        best_x, best_y = sx_p, sy_p
                    elif not _in_land(best_x, best_y):
                        best_x, best_y = round(x0), round(y0)
                elif not _in_land(best_x, best_y):
                    best_x, best_y = round(x0), round(y0)
            else:
                for step in range(1, 9):
                    nx, ny = round(x0 - ux * step), round(y0 - uy * step)
                    if _is_legal(nx, ny):
                        sx_p, sy_p = round(x0 - ux * (step + 2)), round(y0 - uy * (step + 2))
                        if _in_land(sx_p, sy_p) and _is_legal(sx_p, sy_p):
                            best_x, best_y = sx_p, sy_p
                        elif _in_land(nx, ny):
                            best_x, best_y = nx, ny
                        break
            refined.append((float(best_x), float(best_y)))
    finally:
        winmm.timeEndPeriod(1)
        pg.close()
        _cancel_held_sandbox_tower(executor, rect)
    print(f"[1PX] Refined {len(refined)}/{len(spots)} spots in {time.perf_counter()-t0:.1f}s", flush=True)
    return refined


def _lane_chamfer_px(a: np.ndarray, b: np.ndarray) -> float:
    ra = resample_polyline(a, 120)
    rb = resample_polyline(b, 120)
    dmat = np.linalg.norm(ra[:, None, :] - rb[None, :, :], axis=2)
    return 0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean()))


def _lanes_differ(lanes_a: List[np.ndarray], lanes_b: List[np.ndarray], chamfer_thresh: float = 28.0, dir_thresh: float = 80.0) -> bool:
    if len(lanes_a) != len(lanes_b):
        return True
    for la in lanes_a:
        matched = False
        for lb in lanes_b:
            if _lane_chamfer_px(la, lb) <= chamfer_thresh:
                d_start = float(np.linalg.norm(la[0] - lb[0]))
                if d_start <= dir_thresh:
                    matched = True
                    break
        if not matched:
            return True
    return False


def record_natural_round_tracks(
    cap: WindowCapture,
    clean_bg: np.ndarray,
    bg_noise: np.ndarray,
    executor: LiveExecutor,
    rect: ClientRect,
    est_rbs: float = 15.0,
    max_wait_s: float = 34.0,
) -> Tuple[List[np.ndarray], float]:
    """
    Click Sandbox 'Set Round: 1' Play button (`round_play`), skip the 2.2s 'ROUND 1' red banner flash,
    and track natural Red bloons to compare against individual bloon-send (`sent_paths`) lanes!
    """
    ensure_left_tab(cap, executor, "bloons")
    _quick_click_uv(rect, SB_UV["clear_bloons"], settle_s=0.20)
    # Check if background is heavily red/lava (skip strict red-only if so)
    r = clean_bg[:, :, 2].astype(np.float32)
    g = clean_bg[:, :, 1].astype(np.float32)
    b = clean_bg[:, :, 0].astype(np.float32)
    red_clash = float(np.mean((r > 110) & ((r - g) > 35) & ((r - b) > 30)))
    det_color = "any" if red_clash > 0.20 else "red"

    eff_max = min(max_wait_s, max(18.0, est_rbs + 12.0))
    print(f"[TRACK-NAT] Clicking Set Round Play (color={det_color.upper()}, max={eff_max:.0f}s)...", flush=True)
    _quick_click_uv(rect, SB_UV["round_play"], settle_s=0.05)

    dets: List[Tuple[float, List[Tuple[float, float]]]] = []
    t0 = time.perf_counter()
    noise_dil = cv2.dilate(bg_noise, np.ones((3, 3), dtype=np.uint8), iterations=1)
    seen_any = False
    clear_since = None

    while True:
        executor._guard()
        now = time.perf_counter() - t0
        if now >= eff_max:
            break
        if now >= 2.2:  # Skip 'ROUND 1' banner flash
            fr, _ = cap.grab()
            if fr is not None:
                pts = detect_sandbox_bloons(crop_right_pitch_flipped(fr), clean_bg, noise_dil, color=det_color)
                dets.append((now, pts))
                if pts:
                    seen_any = True
                    clear_since = None
                elif seen_any and now >= 7.0:
                    if clear_since is None:
                        clear_since = now
                    elif (now - clear_since) >= 1.8:
                        print(f"[TRACK-NAT] Auto-stopped at t={now:.1f}s (all natural bloons exited!)", flush=True)
                        break
        time.sleep(0.015)

    _quick_click_uv(rect, SB_UV["clear_bloons"], settle_s=0.15)
    trs = track_trajectories(dets, max_jump_px=42.0, max_gap_s=0.95)
    rec_end_t = dets[-1][0] if dets else eff_max
    lanes, nat_dt = cluster_and_fit_lanes(
        trs, rec_end_t=rec_end_t, min_len_px=360.0, min_dur_s=4.0, lane_merge_px=32.0, rdp_eps=4.5
    )
    print(f"[TRACK-NAT] {len(dets)} frames -> {len(lanes)} natural lane(s) (raw_dt={nat_dt:.2f}s)", flush=True)
    for i, wp in enumerate(lanes):
        print(f"            Nat Lane {i}: {len(wp)} pts, start=({wp[0,0]:.0f},{wp[0,1]:.0f}), end=({wp[-1,0]:.0f},{wp[-1,1]:.0f}), len={path_length(wp):.1f}px", flush=True)
    return lanes, nat_dt


def run_parity_check(cap: WindowCapture, matcher: CarouselMatcher, executor: LiveExecutor, map_name: str, l3_margin_px: float = 44.0, track_only: bool = False) -> None:
    """Read-only parity check (does NOT overwrite data/maps/<slug>.toml or calibration/maps/<slug>_*.png!)."""
    slug = slugify(map_name)
    t0_all = time.perf_counter()
    enter_sandbox_map(cap, matcher, executor, map_name)
    clean_bg, bg_noise, rect = capture_sandbox_bg(cap)

    ref_bg_path = MAPS_CALIB_DIR / f"{slug}_left.png"
    ref_lut_path = MAPS_CALIB_DIR / f"{slug}_terrain.png"
    if ref_bg_path.exists():
        ref_bg = cv2.imread(str(ref_bg_path))
        mid_c = float(
            cv2.matchTemplate(
                clean_bg[150:550, 80:400].astype(np.float32),
                ref_bg[150:550, 80:400].astype(np.float32),
                cv2.TM_CCOEFF_NORMED,
            )[0, 0]
        )
        print(f"[PARITY] {map_name} BG mid_corr={mid_c:.4f}", flush=True)

    color = pick_best_bloon_color(clean_bg)
    sent_lanes, target_rbs = record_sandbox_tracks(cap, clean_bg, bg_noise, executor, rect, color=color, n_bloons=4)
    nat_lanes, nat_dt = record_natural_round_tracks(cap, clean_bg, bg_noise, executor, rect, est_rbs=target_rbs)
    diff_paths = _lanes_differ(nat_lanes, sent_lanes) if nat_lanes else False
    print(f"[PARITY] {map_name} natural vs sent differ={diff_paths} (nat={len(nat_lanes)}, nat_rbs={nat_dt:.2f}s, sent={len(sent_lanes)}, sent_rbs={target_rbs:.2f}s)", flush=True)
    if nat_lanes:
        ai_lanes = nat_lanes if diff_paths else sent_lanes
    else:
        ai_lanes = sent_lanes
    if track_only:
        return
    land_4px, _ = sweep_sandbox_quadtree_4px(
        cap, clean_bg, executor, rect, "tower_dart", ai_lanes, label="Dart (Land)", is_water_sweep=False, ckpt_dir=None, l3_track_margin_px=l3_margin_px
    )
    water_4px, has_water = sweep_sandbox_quadtree_4px(
        cap,
        clean_bg,
        executor,
        rect,
        "tower_bucc",
        ai_lanes,
        exclude_mask_4px=land_4px,
        label="Buccaneer (Water)",
        is_water_sweep=True,
        ckpt_dir=None,
    )
    lut_sb = _rasterize_sandbox_lut_4px(land_4px, water_4px, ai_lanes)

    if ref_lut_path.exists():
        ref_lut = cv2.imread(str(ref_lut_path), cv2.IMREAD_GRAYSCALE)
        # Mask out Practice Mode's x3 Boost circle (450, 72, r=52) & timer pill (464, 608, r=52)
        yy, xx = np.mgrid[0:320, 0:240]
        cx, cy = xx * 2.0 + 1.0, yy * 2.0 + 1.0
        eval_m = (cy >= 32.0) & (((cx - 450) ** 2 + (cy - 72) ** 2) > 54 ** 2) & (((cx - 464) ** 2 + (cy - 608) ** 2) > 54 ** 2)
        sb_land = (lut_sb == TERRAIN_LAND) & eval_m
        rf_land = (ref_lut == TERRAIN_LAND) & eval_m
        inter = int((sb_land & rf_land).sum())
        union = int((sb_land | rf_land).sum())
        iou = inter / max(1, union)
        acc = float(((sb_land == rf_land) & eval_m).sum()) / float(eval_m.sum())
        print(f"[PARITY] {map_name} LAND IoU={iou*100:.2f}% | Pixel Acc={acc*100:.2f}% | water={has_water} | total={time.perf_counter()-t0_all:.1f}s", flush=True)
        # Save visual diff image
        vis = clean_bg.copy()
        lut_up = cv2.resize(lut_sb, (480, 640), interpolation=cv2.INTER_NEAREST)
        ref_up = cv2.resize(ref_lut, (480, 640), interpolation=cv2.INTER_NEAREST)
        ev_up = cv2.resize(eval_m.astype(np.uint8), (480, 640), interpolation=cv2.INTER_NEAREST) > 0
        fp = (lut_up == TERRAIN_LAND) & (ref_up != TERRAIN_LAND) & ev_up
        fn = (lut_up != TERRAIN_LAND) & (ref_up == TERRAIN_LAND) & ev_up
        vis[fp] = (0, 0, 255)   # red = Sandbox land, Practice not
        vis[fn] = (255, 0, 0)   # blue = Practice land, Sandbox not
        for wp in ai_lanes:
            cv2.polylines(vis, [np.round(wp).astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 2)
        cv2.imwrite(str(MAPS_CALIB_DIR.parent / f"_parity_{slug}.png"), vis)


def calibrate_sandbox_map(
    cap: WindowCapture,
    matcher: CarouselMatcher,
    executor: LiveExecutor,
    map_name: str,
    fresh: bool = False,
    n_bloons: int = 4,
    settle_s: float = 0.080,
    l3_margin_px: float = 44.0,
) -> dict:
    """Calibrate one map end-to-end in Sandbox Mode with checkpoint/resume."""
    slug = slugify(map_name)
    if fresh:
        clear_map_ckpt(slug)
    cache_dir, state = load_map_ckpt(slug)
    MAPS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_CALIB_DIR.mkdir(parents=True, exist_ok=True)
    bg_path = MAPS_CALIB_DIR / f"{slug}_left.png"
    ckpt_bg_path = cache_dir / "bg.png"

    t0_map = time.perf_counter()
    print(f"\n============================================================", flush=True)
    print(f"SANDBOX CALIBRATING: {map_name} ({slug})", flush=True)
    print(f"============================================================", flush=True)

    enter_sandbox_map(cap, matcher, executor, map_name)
    clean_bg, bg_noise, rect = capture_sandbox_bg(cap)

    if state.get("track_done") and ckpt_bg_path.exists() and state.get("ai_lanes"):
        clean_bg = cv2.imread(str(ckpt_bg_path))
        ai_lanes = [np.array(wp, dtype=np.float32) for wp in state["ai_lanes"]]
        sent_lanes = [np.array(wp, dtype=np.float32) for wp in state.get("sent_lanes", state["ai_lanes"])]
        target_rbs = float(state["target_rbs"])
        cv2.imwrite(str(bg_path), clean_bg)
        print(f"[CKPT] Loaded BG + {len(ai_lanes)} lane(s) (RBS={target_rbs:.2f}s)", flush=True)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(bg_path), clean_bg)
        cv2.imwrite(str(ckpt_bg_path), clean_bg)
        color = pick_best_bloon_color(clean_bg)
        sent_lanes, target_rbs = record_sandbox_tracks(
            cap, clean_bg, bg_noise, executor, rect, color=color, n_bloons=n_bloons
        )
        # Fallback: if chosen color failed to yield a complete lane, try alternate color!
        if not sent_lanes:
            for alt in ("red", "blue", "green"):
                if alt == color:
                    continue
                print(f"[TRACK] Retrying {map_name} with fallback color {alt.upper()}...", flush=True)
                sent_lanes, target_rbs = record_sandbox_tracks(
                    cap, clean_bg, bg_noise, executor, rect, color=alt, n_bloons=n_bloons
                )
                if sent_lanes:
                    color = alt
                    break
        # Also record natural Set Round 1 bloons to detect distinct natural vs opponent-sent paths!
        nat_lanes, nat_dt = record_natural_round_tracks(
            cap, clean_bg, bg_noise, executor, rect, est_rbs=(target_rbs if sent_lanes else 18.0)
        )
        if sent_lanes and nat_lanes:
            if _lanes_differ(nat_lanes, sent_lanes):
                print(f"[TRACK] DISTINCT natural vs sent paths detected! AI={len(nat_lanes)} (RBS={nat_dt:.2f}s), Sent={len(sent_lanes)} (RBS={target_rbs:.2f}s)", flush=True)
                ai_lanes = nat_lanes
                if 5.0 <= nat_dt <= 45.0:
                    target_rbs = nat_dt
            else:
                ai_lanes = sent_lanes
                sent_lanes = [wp.copy() for wp in ai_lanes]
        elif nat_lanes and not sent_lanes:
            ai_lanes = nat_lanes
            sent_lanes = [wp.copy() for wp in nat_lanes]
            target_rbs = nat_dt if (5.0 <= nat_dt <= 45.0) else max(6.0, path_length(ai_lanes[0]) / 94.77)
        elif sent_lanes:
            ai_lanes = sent_lanes
            sent_lanes = [wp.copy() for wp in ai_lanes]
        else:
            raise RuntimeError(f"Failed to detect any complete bloon track on {map_name}!")
        state.update(
            {
                "map_name": map_name,
                "slug": slug,
                "track_done": True,
                "target_rbs": float(target_rbs),
                "bloon_color": color,
                "ai_lanes": [wp.tolist() for wp in ai_lanes],
                "sent_lanes": [wp.tolist() for wp in sent_lanes],
            }
        )
        save_map_ckpt(cache_dir, state)

    # 2. Land sweep (Dart Monkey)
    land_4px, _ = sweep_sandbox_quadtree_4px(
        cap,
        clean_bg,
        executor,
        rect,
        tower_key="tower_dart",
        lanes=ai_lanes,
        settle_s=settle_s,
        label="Dart (Land)",
        is_water_sweep=False,
        ckpt_dir=cache_dir,
        ckpt_key="land",
        l3_track_margin_px=l3_margin_px,
    )

    # 3. Water sweep (Buccaneer — auto-skips in ~5s on dry maps, checks L1(16px) for hidden ponds!)
    water_4px, has_water = sweep_sandbox_quadtree_4px(
        cap,
        clean_bg,
        executor,
        rect,
        tower_key="tower_bucc",
        lanes=ai_lanes,
        exclude_mask_4px=land_4px,
        settle_s=settle_s,
        label="Buccaneer (Water)",
        is_water_sweep=True,
        ckpt_dir=cache_dir,
        ckpt_key="water",
        check_pond_l1=True,
    )

    # 4. Top-24 Pareto Dart spots + live 1px track-hugging refinement
    _, state = load_map_ckpt(slug)
    if state.get("refine_done") and state.get("top_spots_refined"):
        top_spots = [(float(p[0]), float(p[1])) for p in state["top_spots_refined"]]
    else:
        raw_spots = compute_top_dart_spots(land_4px, ai_lanes, n_spots=24)
        top_spots = refine_spots_1px_sandbox(
            cap, clean_bg, executor, rect, raw_spots, ai_lanes, land_4px=land_4px, settle_s=settle_s
        )
        state["top_spots_raw"] = [[float(p[0]), float(p[1])] for p in raw_spots]
        state["top_spots_refined"] = [[float(p[0]), float(p[1])] for p in top_spots]
        state["refine_done"] = True
        state["has_water"] = bool(has_water)
        save_map_ckpt(cache_dir, state)

    # 5. Rasterize terrain LUT, write TOML, render verify PNG
    terrain_lut = _rasterize_sandbox_lut_4px(land_4px, water_4px, ai_lanes)
    terrain_path = MAPS_CALIB_DIR / f"{slug}_terrain.png"
    cv2.imwrite(str(terrain_path), terrain_lut)

    xs_4 = np.arange(2, 480, 4, dtype=np.int32)
    ys_4 = np.arange(2, 640, 4, dtype=np.int32)
    toml_path = MAPS_DATA_DIR / f"{slug}.toml"
    write_map_toml(
        toml_path,
        map_name,
        slug,
        ai_lanes,
        sent_lanes,
        target_rbs,
        xs_4,
        ys_4,
        land_4px,
        water_4px,
        f"calibration/maps/{slug}_terrain.png",
        priority_spots=top_spots,
    )
    verify_path = MAPS_CALIB_DIR / f"{slug}_verify.png"
    render_verify_image(
        clean_bg, terrain_lut, ai_lanes, sent_lanes, map_name, target_rbs, verify_path, priority_spots=top_spots
    )

    land_pct = 100.0 * float((terrain_lut == TERRAIN_LAND).mean())
    water_pct = 100.0 * float((terrain_lut == TERRAIN_WATER).mean())
    elapsed = time.perf_counter() - t0_map
    print(
        f"[DONE] {map_name} ({slug}) in {elapsed:.1f}s | RBS={target_rbs:.2f}s | "
        f"lanes={len(ai_lanes)} | land={land_pct:.1f}% | water={water_pct:.1f}% -> {verify_path.name}",
        flush=True,
    )
    return {
        "name": map_name,
        "slug": slug,
        "rbs": target_rbs,
        "lanes": len(ai_lanes),
        "land_pct": land_pct,
        "water_pct": water_pct,
        "elapsed_s": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BTDB1 Live Sandbox-Mode Batch Map Calibrator")
    ap.add_argument("--maps", default="", help="Comma-separated map names")
    ap.add_argument("--all-remaining", action="store_true", help="Calibrate all 54 uncalibrated maps")
    ap.add_argument("--parity-check", default="", help="Read-only parity check on an existing map (e.g. 'Offside')")
    ap.add_argument("--fresh", action="store_true", help="Clear cached checkpoint for target maps")
    ap.add_argument("--skip-existing", action="store_true", help="Skip maps whose TOML already exists")
    ap.add_argument("--n-bloons", type=int, default=4, help="Number of spaced bloons per track measurement")
    ap.add_argument("--settle-s", type=float, default=0.080, help="Hover settle time in seconds")
    ap.add_argument("--l3-margin", type=float, default=0.0, help="Track corridor margin (px) for 4px L3 refinement (0 = fast 8px L2 + 1px Dart refinement)")
    ap.add_argument("--track-only", action="store_true", help="With --parity-check, only compare sent vs natural tracks")
    args = ap.parse_args()

    matcher = CarouselMatcher()
    cap = WindowCapture()
    executor = LiveExecutor(dry_run=False)

    # Keep Windows awake throughout batch runs
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002
    _stop_awake = threading.Event()

    def _keep_awake() -> None:
        while not _stop_awake.wait(20.0):
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
            )
            ctypes.windll.user32.mouse_event(0x0001, 0, 0, 0, 0)

    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    _awake_thr = threading.Thread(target=_keep_awake, daemon=True)
    _awake_thr.start()

    try:
        if args.parity_check:
            run_parity_check(cap, matcher, executor, args.parity_check.strip(), l3_margin_px=args.l3_margin, track_only=args.track_only)
            return

        if args.all_remaining:
            targets = [m for m in SANDBOX_MAPS if slugify(m) not in DONE_SLUGS]
        elif args.maps:
            targets = [m.strip() for m in args.maps.split(",") if m.strip()]
        else:
            ap.error("Specify --maps, --all-remaining, or --parity-check")

        results = []
        failed = []
        for idx, m in enumerate(targets, 1):
            slug = slugify(m)
            if slug in DONE_SLUGS:
                print(f"[PROTECT] Skipping already-calibrated map '{m}' ({slug})", flush=True)
                continue
            if args.skip_existing and (MAPS_DATA_DIR / f"{slug}.toml").exists():
                print(f"[SKIP] {m} ({slug}.toml exists)", flush=True)
                continue
            print(f"\n>>> Progress: [{idx}/{len(targets)}] {m}", flush=True)
            for try_i in range(2):
                try:
                    info = calibrate_sandbox_map(
                        cap, matcher, executor, m, fresh=args.fresh, n_bloons=args.n_bloons, settle_s=args.settle_s, l3_margin_px=args.l3_margin
                    )
                    results.append(info)
                    break
                except KillSwitchTriggered:
                    raise
                except Exception as e:
                    print(f"[ERROR] {m} attempt {try_i+1} failed: {e}", flush=True)
                    if try_i == 1:
                        failed.append((m, str(e)))
                    time.sleep(1.5)

        print(f"\n=== BATCH SUMMARY: {len(results)} calibrated, {len(failed)} failed ===", flush=True)
        for f_name, f_err in failed:
            print(f"  FAILED: {f_name}: {f_err}", flush=True)
    except KillSwitchTriggered as e:
        print(f"\n[ABORTED] {e}", flush=True)
    finally:
        _stop_awake.set()
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        cap.close()


if __name__ == "__main__":
    main()
