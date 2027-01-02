"""
Standard OS keyboard/mouse action executor for BTDB1 Steam (Practice Mode & Consenting Private Battles).

Zero memory reading, injection, or game modification — strictly standard Win32 input (`user32.SendInput`).
Includes hard safety guardrails:
  - Global `F9` emergency kill switch
  - Top-left screen corner (`x <= 8, y <= 8`) mouse-slam kill switch
  - Automatic pause whenever BTDB1 is not the foreground window
  - Complete `--dry-run` read-only advisor mode
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .capture import ClientRect
from .config import LEFT_PITCH_UV, LiveGameSpecs, MAP_HEIGHT, MAP_WIDTH, RIGHT_PITCH_UV, UI_UV, VK_CODES
from .map_loader import _resolve_bg_path, build_hud_free_mask
from .state_tracker import KIND_ACE, KIND_DART, KIND_FARM, TrackedTower


# Named Win32 / BTDB1 input settle delays (seconds).
# Keeps safe non-zero OS/OpenGL settle floors (>= 5ms; >= 1 full 60Hz frame on panel select & key
# holds so BTDB1 Steam OpenGL/DirectInput never drops `,`/`.`/`Backspace`/`Tab`) while keeping every
# action comfortably inside the 300ms V5 live decision cadence (`V5_DECISION_DT = 0.30s`):
#   - Normal single actions (place, upgrade, sell, bank_collect, abilities, sends): < 200ms
#   - Multi-tab target/Ace toggles & worst-case hover-verify blocked probe:         < 300ms
DEFAULT_CLICK_DELAY_S: float = 0.006
MOUSE_MOVE_SETTLE_S: float = 0.006
MOUSE_PRE_CLICK_SETTLE_S: float = 0.005
MOUSE_CLICK_HOLD_S: float = 0.007
KEY_HOLD_S: float = 0.018
KEY_POST_DELAY_S: float = 0.012
PLACE_PRE_KEY_SETTLE_S: float = 0.006
PLACE_POST_KEY_SETTLE_S: float = 0.010
PLACE_NO_VERIFY_SETTLE_S: float = 0.006
PANEL_SELECT_SETTLE_S: float = 0.045
DESELECT_SETTLE_S: float = 0.020
FARMER_SELECT_SETTLE_S: float = 0.055
FARMER_DRAG_HOLD_S: float = 0.040
FARMER_DRAG_SETTLE_S: float = 0.040
SEND_PAGE_FLIP_SETTLE_S: float = 0.024
HOVER_VERIFY_SETTLE_S: float = 0.016
HOVER_VERIFY_MAX_PROBES: int = 7

# Hover-Verify ring & self-occlusion geometry (canonical 480x640 pixels).
# Default towers (Dart / Ace / Farmer) sample r=[18..30]; Banana Farm's ~60x60 brown wooden crate
# extends to diagonal r≈42px while its translucent range circle reaches r≈115px, so KIND_FARM
# samples outside the crate at r=[40..56] to avoid false "blocked" readings from the wooden crate.
HOVER_RING_INNER_R: int = 18
HOVER_RING_OUTER_R: int = 30
HOVER_DEFAULT_PATCH_R: int = 32
HOVER_FARM_RING_INNER_R: int = 40
HOVER_FARM_RING_OUTER_R: int = 56
HOVER_FARM_PATCH_R: int = 58
HOVER_CURSOR_MASK_W: int = 16
HOVER_CURSOR_MASK_H: int = 24
MIN_HOVER_MASK_PIXELS: int = 24

# Exact center of the green Recycle Trash Can shown when a tower/farmer is held on cursor
# (verified pixel-exact on `t0074_r03_0040s_periodic.jpg`). When no tower is held, this sits
# on empty center divider wall directly above the match timer capsule (safe no-op click).
CANCEL_TRASH_UV: Tuple[float, float] = (0.496, 0.672)


user32 = ctypes.windll.user32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MAPVK_VK_TO_VSC = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


# Exact Private Battle (Left Side) bottom-right Bloon Send bar layout,
# verified pixel-by-pixel from live host capture `logs/private_live_overlay.png` (1600x900):
# Cols 0..3 left-to-right at u = 0.618, 0.665, 0.712, 0.760 | Top row v = 0.880, Bottom row v = 0.955
# Camo & Regen toggles sit to the RIGHT of the send bar at u = 0.838.
PRIVATE_SEND_UI_UV: List[Tuple[float, float]] = [
    (0.618, 0.880), (0.618, 0.955),  # Col 0: Top=GroupedReds,    Bottom=SpacedBlues
    (0.665, 0.880), (0.665, 0.955),  # Col 1: Top=GroupedBlues,   Bottom=SpacedPinks
    (0.712, 0.880), (0.712, 0.955),  # Col 2: Top=GroupedGreens,  Bottom=SpacedBlacks
    (0.760, 0.880), (0.760, 0.955),  # Col 3: Top=GroupedYellows, Bottom=SpacedWhites
]
CAMO_MOD_UV: Tuple[float, float] = (0.838, 0.880)
REGROW_MOD_UV: Tuple[float, float] = (0.838, 0.955)

# Exact Private Battle (Right Side) bottom-left Bloon Send bar layout,
# verified pixel-by-pixel from `logs/private_live_frame.png` (1600x900) & `t0045`/`t0881` (2498x1405):
# The Right-side send bar is NOT mirrored (`1.0 - u` is backwards — it clicked Camo when clicking
# `send_prev` and reversed cols 0..3!). It is rigidly translated left by `-0.4336`, preserving
# exact left-to-right order:
# Cols 0..3 left-to-right at u = 0.1852, 0.2340, 0.2828, 0.3317 | Top row v = 0.885, Bottom row v = 0.958
# Camo & Regen toggles sit to the RIGHT of the send bar at u = 0.4077.
PRIVATE_SEND_UI_UV_RIGHT: List[Tuple[float, float]] = [
    (0.1852, 0.885), (0.1852, 0.958),  # Col 0: Top=GroupedReds,    Bottom=SpacedBlues
    (0.2340, 0.885), (0.2340, 0.958),  # Col 1: Top=GroupedBlues,   Bottom=SpacedPinks
    (0.2828, 0.885), (0.2828, 0.958),  # Col 2: Top=GroupedGreens,  Bottom=SpacedBlacks
    (0.3317, 0.885), (0.3317, 0.958),  # Col 3: Top=GroupedYellows, Bottom=SpacedWhites
]
CAMO_MOD_UV_RIGHT: Tuple[float, float] = (0.4077, 0.885)
REGROW_MOD_UV_RIGHT: Tuple[float, float] = (0.4077, 0.958)

# Distinct internal kind id for Monkey Farmer hover-verify nudge cache (never collides with Dart/Farm/Ace 0..2)
_KIND_FARMER_CACHE: int = 3


def get_send_ui_uvs(
    player_side: str,
) -> Tuple[
    List[Tuple[float, float]],
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
]:
    """
    Return side-aware `(slots_uv, prev_uv, next_uv, camo_uv, regrow_uv)` for the Bloon Send bar.
    Right side uses the exact rigidly translated left-to-right coordinates (never `1.0 - u` mirroring).
    """
    if player_side == "right":
        return (
            PRIVATE_SEND_UI_UV_RIGHT,
            UI_UV["send_prev_right"],
            UI_UV["send_next_right"],
            CAMO_MOD_UV_RIGHT,
            REGROW_MOD_UV_RIGHT,
        )
    return (
        PRIVATE_SEND_UI_UV,
        UI_UV["send_prev"],
        UI_UV["send_next"],
        CAMO_MOD_UV,
        REGROW_MOD_UV,
    )


def get_deselect_uv(player_side: str) -> Tuple[float, float]:
    """Return safe opponent-half canvas UV that reliably dismisses any selected-tower panel."""
    return UI_UV["deselect_on_right"] if player_side == "right" else UI_UV["deselect_on_left"]


def get_ability_uv(
    slot_idx: int,
    player_side: str = "left",
    old_school: bool = False,
    ability_name: Optional[str] = None,
) -> Tuple[float, float]:
    """
    Return exact side-aware UV for an activated ability button (strictly left-to-right on BOTH sides).
    When `old_school=True` (3-tower layout), `ability_name='smfc'` uses the Dart slot (col 0) and
    `ability_name='gz'` uses the Ace slot (col 2), skipping Monkey Farmer under Farm (col 1).
    """
    is_right = player_side == "right"
    if old_school and ability_name in ("smfc", "gz"):
        if ability_name == "smfc":
            return UI_UV["ability_smfc_os_right"] if is_right else UI_UV["ability_smfc_os"]
        return UI_UV["ability_gz_os_right"] if is_right else UI_UV["ability_gz_os"]
    idx = max(0, min(3, int(slot_idx)))
    return UI_UV[f"ability_{idx}_right"] if is_right else UI_UV[f"ability_{idx}"]


def get_farmer_uv(
    player_side: str = "left",
    old_school: bool = False,
    num_towers: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Return exact side-aware UV for the Monkey Farmer button (directly under Banana Farm = col 1).
    Supports both 4-tower (default Battle Arena / Private) and 3-tower (`old_school=True` or `num_towers=3`).
    """
    is_right = player_side == "right"
    use_3tower = (num_towers == 3) if num_towers is not None else bool(old_school)
    if use_3tower:
        return UI_UV["farmer_right_os"] if is_right else UI_UV["farmer_left_os"]
    return UI_UV["farmer_right"] if is_right else UI_UV["farmer_left"]


# Exact live BTDB1 Private Battle Page-1 send-bar page/slot overrides, visually verified
# pixel-by-pixel on live R13 Page-1 capture (`t0554_r13_0242s_lives_drop.jpg`):
#   Page 1 layout (cols 0..3 left-to-right, top/bottom):
#     - Slot 0 (Col 0 Top): GroupedPinks ($90, send_idx=8)
#     - Slot 1 (Col 0 Bot): SpacedLeads ($90, send_idx=9; CamoLeads=12 + Camo)
#     - Slot 2 (Col 1 Top): GroupedWhites ($125, send_idx=10)
#     - Slot 3 (Col 1 Bot): SpacedZebras ($125 — not in our 24-action set)
#     - Slot 4 (Col 2 Top): GroupedBlacks ($150, send_idx=11)
#     - Slot 5 (Col 2 Bot): SpacedRainbows ($150 — not in our 24-action set)
#     - Slot 6 (Col 3 Top): GroupedZebras ($220, send_idx=13)
#     - Slot 7 (Col 3 Bot): GroupedRainbows ($550, send_idx=14/15/23)
SEND_UI_PAGE_SLOT_OVERRIDES: Dict[int, Tuple[int, int]] = {
    11: (1, 4),  # GroupedBlacks ($150)
    12: (1, 1),  # CamoLeads -> SpacedLeads ($90) + Camo mod
    13: (1, 6),  # GroupedZebras ($220)
    14: (1, 7),  # RegrowRainbows -> GroupedRainbows ($550) + Regrow mod
    15: (1, 7),  # CamoRegrowRainbows -> GroupedRainbows ($550) + Camo + Regrow
    23: (1, 7),  # GroupedRainbows ($550, no mods)
}


def resolve_send_ui_page_slot(send_idx: int, round_num: Optional[int] = None) -> Tuple[int, int]:
    """
    Return `(target_page, slot_idx)` in the BTDB1 Private Battle send bar for `send_idx` (0..23).

    Visually verified on live R22 captures (`t0881_r22_0447s_round.jpg`): BTDB1 Steam Assault Mode
    keeps fixed static Page 0/1/2 button positions across all rounds (early bloons do NOT disappear
    or shift columns left). `round_num` is accepted optionally for forward compatibility.
    """
    _ = round_num
    idx = int(send_idx)
    if idx in SEND_UI_PAGE_SLOT_OVERRIDES:
        return SEND_UI_PAGE_SLOT_OVERRIDES[idx]
    n_slots = len(PRIVATE_SEND_UI_UV)
    return min(2, idx // n_slots), idx % n_slots


def resolve_send_ui_spec(
    send_idx: int,
    specs: LiveGameSpecs,
    round_num: Optional[int] = None,
) -> Tuple[int, int, bool, bool]:
    """Return `(page, slot, camo, regrow)` for `send_idx` (0..23) using `specs.all_sends`."""
    idx = int(send_idx)
    page, slot = resolve_send_ui_page_slot(idx, round_num=round_num)
    all_sends = getattr(specs, "all_sends", specs.sends)
    spec = all_sends[idx]
    return page, slot, bool(spec.camo), bool(spec.regrow)


class KillSwitchTriggered(Exception):
    """Raised immediately when user presses F9 or moves mouse to top-left corner."""


# Expanding 2px-step spiral offsets (canonical 480x640 pixels) for closed-loop live Hover-Verify-Nudge
_NUDGE_SPIRAL: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0),
    (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0),
    (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0),
    (4.0, 2.0), (-4.0, 2.0), (2.0, 4.0), (-2.0, 4.0),
    (4.0, -2.0), (-4.0, -2.0), (2.0, -4.0), (-2.0, -4.0),
    (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (0.0, -6.0),
)


def build_hover_bg_valid_mask(pad_r: int = 32) -> np.ndarray:
    """
    Build the `(MAP_HEIGHT + 2*pad_r, MAP_WIDTH + 2*pad_r)` boolean validity mask aligned with
    `LiveExecutor._bg_pad`:
      - Outer `pad_r`-pixel out-of-playfield padding is strictly `False` (never contaminates hover
        verification with `BORDER_REPLICATE` artifacts or window bezel / divider / bottom HUD).
      - Interior `[pad_r : pad_r + MAP_HEIGHT, pad_r : pad_r + MAP_WIDTH]` uses `build_hud_free_mask`
        to exclude top lives/sandbox banners, top-right boost/round/pregame circles, top-left
        mirrored spectator widget, bottom-right timer capsule, and outer wall seams.
    """
    r = max(0, int(pad_r))
    h, w = int(MAP_HEIGHT), int(MAP_WIDTH)
    valid_pad = np.zeros((h + 2 * r, w + 2 * r), dtype=np.bool_)
    valid_pad[r : r + h, r : r + w] = build_hud_free_mask(w, h)
    return valid_pad


def build_hover_ring_mask(
    r_can: int = HOVER_DEFAULT_PATCH_R,
    player_side: str = "left",
    inner_r: int = HOVER_RING_INNER_R,
    outer_r: int = HOVER_RING_OUTER_R,
) -> np.ndarray:
    """
    Build the `(2*r_can+1, 2*r_can+1)` boolean range-ring annulus mask excluding:
      - Center tower sprite (`r < inner_r`) and exterior (`r > outer_r`),
      - Windows arrow cursor tail self-occlusion (down-right on left pitch; horizontally mirrored
        to down-left on right pitch after `cv2.flip(sub_bgr, 1)`).
    """
    r = int(r_can)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    r2 = xx * xx + yy * yy
    mask = (r2 >= inner_r * inner_r) & (r2 <= outer_r * outer_r)
    if player_side == "right":
        cursor_mask = (xx >= -HOVER_CURSOR_MASK_W) & (xx <= 0) & (yy >= 0) & (yy <= HOVER_CURSOR_MASK_H)
    else:
        cursor_mask = (xx >= 0) & (xx <= HOVER_CURSOR_MASK_W) & (yy >= 0) & (yy <= HOVER_CURSOR_MASK_H)
    return mask & (~cursor_mask)


def _hover_ring_params(kind: Optional[int] = None) -> Tuple[int, int, int]:
    """Return `(patch_r, inner_r, outer_r)` in canonical 480x640 px for tower `kind`."""
    if kind == KIND_FARM:
        return HOVER_FARM_PATCH_R, HOVER_FARM_RING_INNER_R, HOVER_FARM_RING_OUTER_R
    return HOVER_DEFAULT_PATCH_R, HOVER_RING_INNER_R, HOVER_RING_OUTER_R


def classify_hover_ring(
    patch_bgr: np.ndarray,
    bg_patch_bgr: np.ndarray,
    ring_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> str:
    """Exact OpenGL alpha-blend classifier (RED=blocked, DARK-GRAY=legal, NONE=no circle)."""
    eff_mask = ring_mask if valid_mask is None else (ring_mask & valid_mask)
    if int(np.count_nonzero(eff_mask)) < MIN_HOVER_MASK_PIXELS:
        return "none"
    cur = patch_bgr.astype(np.float32)
    bg = bg_patch_bgr.astype(np.float32)
    delta = cur - bg
    db = float(np.median(delta[:, :, 0][eff_mask]))
    dg = float(np.median(delta[:, :, 1][eff_mask]))
    dr = float(np.median(delta[:, :, 2][eff_mask]))
    med_cur_r = float(np.median(cur[:, :, 2][eff_mask]))
    if (dr > 12.0 or med_cur_r > 85.0) and dr > -2.0 and (dr - dg) > 24.0 and (dr - db) > 18.0:
        return "blocked"
    cur_l = 0.114 * cur[:, :, 0] + 0.587 * cur[:, :, 1] + 0.299 * cur[:, :, 2]
    bg_l = 0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]
    med_bg_l = float(np.median(bg_l[eff_mask]))
    rel_dark = (float(np.median(cur_l[eff_mask])) - med_bg_l) / max(med_bg_l, 15.0)
    if rel_dark < -0.18:
        return "legal"
    return "none"


def _compute_own_deselect_xy(map_profile: Any) -> Optional[Tuple[float, float]]:
    """
    Compute a guaranteed-empty own-playfield track midpoint (`frac = 0.50` of `ai_paths[0]`) in
    canonical `[0..480] x [0..640]` coordinates, clamped to `[30..450] x [60..580]` to stay well
    clear of the top HUD and bottom timer capsule. Returns `None` if `ai_paths` is missing/empty.
    """
    ai_paths = getattr(map_profile, "ai_paths", None)
    if not ai_paths:
        return None
    try:
        wp = np.asarray(ai_paths[0], dtype=np.float64)
    except Exception:
        return None
    if wp.ndim != 2 or wp.shape[0] == 0 or wp.shape[1] < 2:
        return None
    if wp.shape[0] == 1:
        px, py = float(wp[0, 0]), float(wp[0, 1])
    else:
        diffs = np.diff(wp[:, :2], axis=0)
        segs = np.sqrt((diffs * diffs).sum(axis=1))
        total = float(segs.sum())
        if total <= 1e-6:
            px, py = float(wp[0, 0]), float(wp[0, 1])
        else:
            cum = np.concatenate(([0.0], np.cumsum(segs)))
            target = 0.50 * total
            idx = int(np.searchsorted(cum, target, side="right")) - 1
            idx = max(0, min(len(segs) - 1, idx))
            seg_len = max(float(segs[idx]), 1e-6)
            t = (target - float(cum[idx])) / seg_len
            pt = wp[idx, :2] + (wp[idx + 1, :2] - wp[idx, :2]) * t
            px, py = float(pt[0]), float(pt[1])
    dx = float(np.clip(px, 30.0, 450.0))
    dy = float(np.clip(py, 60.0, 580.0))
    return (dx, dy)


class LiveExecutor:
    """Translates 63-action plans into clean OS clicks/hotkeys with Left/Right mirroring & Hover-Verify-Nudge."""

    def __init__(
        self,
        dry_run: bool = True,
        click_delay_s: float = DEFAULT_CLICK_DELAY_S,
        old_school: bool = False,
        player_side: str = "left",
        hover_verify: bool = False,
    ):
        self.dry_run = dry_run
        self.click_delay_s = click_delay_s
        self.old_school = old_school
        self.player_side = player_side  # "left" or "right"
        self.hover_verify = hover_verify
        self._last_banana_sweep_t: float = 0.0
        self._banana_sweep_cursor: int = 0
        self._send_page: int = 0
        self._tower_panel_open: bool = False
        self._own_deselect_xy: Optional[Tuple[float, float]] = None
        self.ability_order: List[str] = []
        self._killed: bool = False
        # Per-map, per-spot cached (dx, dy) canonical nudge learned automatically from Hover-Verify-Nudge
        self._nudge_cache: Dict[Tuple[str, int, int, int], Tuple[float, float]] = {}
        self._bg_pad: Optional[np.ndarray] = None
        self._map_slug: str = "offside"
        # Pad `_bg_pad` / `_bg_valid_pad` to fit both default (`r=32`) and KIND_FARM (`r=58`) patches
        self._hover_r_can: int = HOVER_FARM_PATCH_R
        self._bg_valid_pad: np.ndarray = build_hover_bg_valid_mask(self._hover_r_can)
        self._hover_ring_mask: np.ndarray = build_hover_ring_mask(HOVER_DEFAULT_PATCH_R, self.player_side)

    def set_map_context(
        self,
        map_slug: Union[str, Any],
        clean_bg_bgr: Optional[np.ndarray] = None,
        player_side: Optional[str] = None,
    ) -> None:
        """
        Configure map slug, playfield side, guaranteed-empty own-playfield track deselect point,
        and scrubbed `_bg_pad` / `_bg_valid_pad` for `--hover-verify`.

        Accepts either a map slug `str` or a `LiveMapProfile`-like object (reading `.slug`,
        `.ai_paths`, and optional `.bg_path` / `.ref_path`). When `clean_bg_bgr` is `None`,
        gracefully auto-loads the map's clean `*_left.png` reference image so `--hover-verify`
        is never silently bypassed. Calling a second time after `vision.calibrate_background(...)`
        cleanly refreshes `_bg_pad` with zero stale state.
        """
        profile_bg_path: Optional[Path] = None
        if isinstance(map_slug, str):
            resolved_slug = map_slug.strip().lower().replace(" ", "_") or "offside"
            self._own_deselect_xy = None
        else:
            raw_slug = getattr(map_slug, "slug", None) or getattr(map_slug, "name", None) or "offside"
            resolved_slug = str(raw_slug).strip().lower().replace(" ", "_") or "offside"
            self._own_deselect_xy = _compute_own_deselect_xy(map_slug)
            for attr in ("bg_path", "ref_path"):
                cand = getattr(map_slug, attr, None)
                if cand is not None:
                    p = Path(cand)
                    if p.exists():
                        profile_bg_path = p
                        break

        map_changed = resolved_slug != self._map_slug
        self._map_slug = resolved_slug
        if player_side is not None:
            self.player_side = player_side

        r = self._hover_r_can
        self._hover_ring_mask = build_hover_ring_mask(HOVER_DEFAULT_PATCH_R, self.player_side)
        self._bg_valid_pad = build_hover_bg_valid_mask(r)

        bg: Optional[np.ndarray] = clean_bg_bgr
        if bg is None and (self._bg_pad is None or map_changed or profile_bg_path is not None):
            bg_path = profile_bg_path if profile_bg_path is not None else _resolve_bg_path(resolved_slug)
            if bg_path is not None and bg_path.exists():
                loaded = cv2.imread(str(bg_path))
                if loaded is not None:
                    bg = loaded

        if bg is not None and bg.size > 0:
            if bg.shape[:2] != (int(MAP_HEIGHT), int(MAP_WIDTH)):
                bg = cv2.resize(bg, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
            bg_pad = cv2.copyMakeBorder(bg.copy(), r, r, r, r, cv2.BORDER_REPLICATE)
            # Physically scrub HUD overlays & out-of-playfield padding from `_bg_pad`
            bg_pad[~self._bg_valid_pad] = 0
            self._bg_pad = bg_pad
        elif map_changed:
            self._bg_pad = None
        elif self._bg_pad is not None:
            self._bg_pad[~self._bg_valid_pad] = 0

    def build_hover_patch_mask(
        self,
        cx: float,
        cy: float,
        kind: Optional[int] = None,
    ) -> np.ndarray:
        """
        Return the effective `(2*r_sub+1, 2*r_sub+1)` boolean mask for `classify_hover_ring` at
        canonical `(cx, cy)`, intersecting the kind-aware cursor-masked range ring with
        `_bg_valid_pad` so out-of-playfield regions, HUD overlays, and cursor/center self-occlusion
        are completely excluded.
        """
        r_sub, inner_r, outer_r = _hover_ring_params(kind)
        patch_sz = 2 * r_sub + 1
        pad_off = self._hover_r_can - r_sub
        icx = int(np.clip(round(cx), 0, int(MAP_WIDTH) - 1))
        icy = int(np.clip(round(cy), 0, int(MAP_HEIGHT) - 1))
        ring_mask = build_hover_ring_mask(r_sub, self.player_side, inner_r=inner_r, outer_r=outer_r)
        valid_patch = self._bg_valid_pad[
            icy + pad_off : icy + pad_off + patch_sz,
            icx + pad_off : icx + pad_off + patch_sz,
        ]
        return ring_mask & valid_patch

    def check_kill_switch(self) -> bool:
        """Return True if F9 is pressed or mouse is in top-left corner (x<=8, y<=8)."""
        if self._killed:
            return True
        if user32.GetAsyncKeyState(VK_CODES["f9"]) & 0x8000:
            self._killed = True
            return True
        pt = _POINT()
        if user32.GetCursorPos(ctypes.byref(pt)):
            if pt.x <= 8 and pt.y <= 8:
                self._killed = True
                return True
        return False

    def _guard(self) -> None:
        if self.check_kill_switch():
            raise KillSwitchTriggered("Emergency kill switch triggered (F9 or top-left corner)")

    def _send_key(self, vk: int, hold_s: float = KEY_HOLD_S) -> None:
        """Send a Win32 hardware-scancode keystroke (required by BTDB1 Steam OpenGL/DirectInput)."""
        self._guard()
        if self.dry_run:
            return
        sc = int(user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC))
        down = _INPUT(type=INPUT_KEYBOARD)
        down.union.ki = _KEYBDINPUT(wVk=vk, wScan=sc, dwFlags=KEYEVENTF_SCANCODE, time=0, dwExtraInfo=None)
        up = _INPUT(type=INPUT_KEYBOARD)
        up.union.ki = _KEYBDINPUT(wVk=vk, wScan=sc, dwFlags=KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=None)
        user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
        time.sleep(hold_s)
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
        time.sleep(max(self.click_delay_s, KEY_POST_DELAY_S))

    def _move(self, sx: int, sy: int) -> None:
        self._guard()
        if self.dry_run:
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(MOUSE_MOVE_SETTLE_S)

    def _click(self, sx: int, sy: int, right: bool = False) -> None:
        self._guard()
        if self.dry_run:
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(MOUSE_PRE_CLICK_SETTLE_S)
        down_flag = MOUSEEVENTF_RIGHTDOWN if right else MOUSEEVENTF_LEFTDOWN
        up_flag = MOUSEEVENTF_RIGHTUP if right else MOUSEEVENTF_LEFTUP
        down = _INPUT(type=INPUT_MOUSE)
        down.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=down_flag, time=0, dwExtraInfo=None)
        up = _INPUT(type=INPUT_MOUSE)
        up.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=up_flag, time=0, dwExtraInfo=None)
        user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
        time.sleep(MOUSE_CLICK_HOLD_S)
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
        time.sleep(self.click_delay_s)

    def _mouse_down(self, sx: int, sy: int, right: bool = False) -> None:
        self._guard()
        if self.dry_run:
            return
        if type(self)._click is not LiveExecutor._click:
            # Recording/mock subclass overrides `_click`/`_move` to avoid Win32 OS input.
            self._move(int(sx), int(sy))
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(MOUSE_PRE_CLICK_SETTLE_S)
        down_flag = MOUSEEVENTF_RIGHTDOWN if right else MOUSEEVENTF_LEFTDOWN
        down = _INPUT(type=INPUT_MOUSE)
        down.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=down_flag, time=0, dwExtraInfo=None)
        user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))

    def _mouse_up(self, sx: int, sy: int, right: bool = False) -> None:
        self._guard()
        if self.dry_run:
            return
        if type(self)._click is not LiveExecutor._click:
            self._move(int(sx), int(sy))
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(MOUSE_PRE_CLICK_SETTLE_S)
        up_flag = MOUSEEVENTF_RIGHTUP if right else MOUSEEVENTF_LEFTUP
        up = _INPUT(type=INPUT_MOUSE)
        up.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=up_flag, time=0, dwExtraInfo=None)
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))
        time.sleep(self.click_delay_s)

    def _ui_uv(self, uv: Tuple[float, float], mirror_on_right: bool = False) -> Tuple[float, float]:
        if mirror_on_right and self.player_side == "right":
            return (1.0 - uv[0], uv[1])
        return uv

    def _click_uv(self, rect: ClientRect, uv: Tuple[float, float], mirror_on_right: bool = False) -> None:
        u, v = self._ui_uv(uv, mirror_on_right=mirror_on_right)
        sx, sy = rect.uv_to_screen(u, v)
        self._click(sx, sy)

    def _to_screen(self, rect: ClientRect, x: float, y: float) -> Tuple[int, int]:
        """Convert canonical left-facing (x, y) in [0..480]x[0..640] to screen coords (mirrors if right side)."""
        if self.player_side == "right":
            return rect.offside_to_screen(MAP_WIDTH - x, y, RIGHT_PITCH_UV)
        return rect.offside_to_screen(x, y, LEFT_PITCH_UV)

    def _click_offside(self, rect: ClientRect, x: float, y: float) -> None:
        sx, sy = self._to_screen(rect, x, y)
        self._click(sx, sy)

    def _deselect(self, rect: ClientRect) -> None:
        # In BTDB1 Steam, clicking the opponent's half-pitch is ignored; only clicking an empty
        # non-tower spot inside our own playfield (the bloon track midpoint, where no tower can
        # ever be placed) reliably dismisses an open selected-tower panel.
        if self._own_deselect_xy is not None:
            sx, sy = self._to_screen(rect, self._own_deselect_xy[0], self._own_deselect_xy[1])
            self._click(sx, sy)
        else:
            self._click_uv(rect, get_deselect_uv(self.player_side))
        time.sleep(DESELECT_SETTLE_S)
        self._tower_panel_open = False

    def _cancel_held_tower(self, rect: ClientRect) -> None:
        """
        Reliably cancel a held tower/farmer in BTDB1 Steam: right-click the neutral center divider
        AND left-click the green Recycle Trash Can (`CANCEL_TRASH_UV`), then deselect.
        When no tower is held, `CANCEL_TRASH_UV` is empty center divider wall (safe no-op).
        """
        nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
        self._click(nx, ny, right=True)
        self._click_uv(rect, CANCEL_TRASH_UV)
        self._deselect(rect)

    def _probe_hover_status(
        self,
        rect: ClientRect,
        cap_sct,
        cx: float,
        cy: float,
        kind: Optional[int] = None,
    ) -> str:
        """
        Capture a patch centered on canonical `(cx, cy)` and classify the held tower's OpenGL hover
        ring (`"legal"`, `"blocked"`, or `"none"`) using `build_hover_patch_mask` + `classify_hover_ring`.
        """
        if cap_sct is None or self._bg_pad is None:
            return "none"
        cx = float(np.clip(cx, 8.0, MAP_WIDTH - 9.0))
        cy = float(np.clip(cy, 8.0, MAP_HEIGHT - 9.0))
        pitch_uv = RIGHT_PITCH_UV if self.player_side == "right" else LEFT_PITCH_UV
        u0, v0, u1, v1 = pitch_uv
        scale_x = ((u1 - u0) * rect.width) / MAP_WIDTH
        scale_y = ((v1 - v0) * rect.height) / MAP_HEIGHT
        r_sub, _inner_r, _outer_r = _hover_ring_params(kind)
        patch_sz = 2 * r_sub + 1
        pad_off = self._hover_r_can - r_sub
        half_sw = max(4, int(round(r_sub * scale_x)))
        half_sh = max(4, int(round(r_sub * scale_y)))
        sx, sy = self._to_screen(rect, cx, cy)
        mon = {
            "left": sx - half_sw,
            "top": sy - half_sh,
            "width": 2 * half_sw + 1,
            "height": 2 * half_sh + 1,
        }
        raw = cap_sct.grab(mon)
        sub_bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
        if self.player_side == "right":
            sub_bgr = cv2.flip(sub_bgr, 1)
        patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
        icx, icy = int(round(cx)), int(round(cy))
        bg_patch = self._bg_pad[
            icy + pad_off : icy + pad_off + patch_sz,
            icx + pad_off : icx + pad_off + patch_sz,
        ]
        eff_mask = self.build_hover_patch_mask(cx, cy, kind=kind)
        return classify_hover_ring(patch, bg_patch, eff_mask)

    def _hover_verify_and_nudge(
        self,
        rect: ClientRect,
        cap_sct,
        x: float,
        y: float,
        kind: int,
        settle_s: float = HOVER_VERIFY_SETTLE_S,
        max_probes: Optional[int] = HOVER_VERIFY_MAX_PROBES,
        reject_on_none: bool = False,
    ) -> Optional[Tuple[float, float]]:
        """
        Closed-loop live Hover-Verify-Nudge:
        Checks if the currently held tower's OpenGL range preview at `(x, y)` is GRAY (legal) or RED (blocked).
        Applies `_bg_valid_pad` (playfield bounds + HUD-free mask) and side-aware cursor exclusion so HUD
        overlays, out-of-playfield borders, and cursor/center self-occlusion never contaminate verification.
        If RED, runs a fast expanding 2px spiral search (bounded by `max_probes`) and caches the winning
        `(dx, dy)` offset per map spot!
        Returns canonical `(placed_x, placed_y)` if legal, or `None` if every probed spiral offset stayed RED
        (or if `reject_on_none=True` and status is `"none"`).
        """
        if cap_sct is None or self._bg_pad is None:
            return (x, y)

        cache_key = (self._map_slug, kind, int(round(x)), int(round(y)))
        cached = self._nudge_cache.get(cache_key)
        offsets: List[Tuple[float, float]] = []
        if cached is not None:
            offsets.append(cached)
        for off in _NUDGE_SPIRAL:
            if off != cached:
                offsets.append(off)
        if max_probes is not None:
            offsets = offsets[: max(1, int(max_probes))]

        for dx, dy in offsets:
            cx = float(np.clip(x + dx, 8.0, MAP_WIDTH - 9.0))
            cy = float(np.clip(y + dy, 8.0, MAP_HEIGHT - 9.0))
            sx, sy = self._to_screen(rect, cx, cy)
            self._move(sx, sy)
            time.sleep(settle_s)
            status = self._probe_hover_status(rect, cap_sct, cx, cy, kind=kind)
            if status == "legal":
                if (dx, dy) != (0.0, 0.0):
                    self._nudge_cache[cache_key] = (dx, dy)
                return (cx, cy)
            if status == "none":
                if reject_on_none:
                    return None
                # Tower wasn't held or HUD obscured -> fall back to original coordinate without wasting spiral steps
                return (x, y)
        return None

    def execute_plan(self, plan: dict, rect: ClientRect, cap_sct=None) -> bool:
        """Execute an action plan dict produced by `LiveStateTracker.apply_action_optimistic`."""
        self._guard()
        ptype = plan.get("type", "noop")
        if ptype == "noop":
            return False
        if self.dry_run or not rect.is_foreground:
            return False

        if ptype == "place":
            kind = int(plan["kind"])
            hk = {KIND_DART: VK_CODES["1"], KIND_FARM: VK_CODES["2"], KIND_ACE: VK_CODES["3"]}[kind]
            px, py = float(plan["x"]), float(plan["y"])
            sx, sy = self._to_screen(rect, px, py)
            self._move(sx, sy)
            time.sleep(PLACE_PRE_KEY_SETTLE_S)
            self._send_key(hk)
            time.sleep(PLACE_POST_KEY_SETTLE_S)

            plan["hover_nudged"] = False
            if self.hover_verify and cap_sct is not None and self._bg_pad is not None:
                orig_px, orig_py = px, py
                verified = self._hover_verify_and_nudge(rect, cap_sct, px, py, kind)
                if verified is None:
                    self._cancel_held_tower(rect)
                    return False
                px, py = verified
                plan["hover_nudged"] = (abs(px - orig_px) > 1e-3) or (abs(py - orig_py) > 1e-3)
                plan["x"], plan["y"] = px, py
                sx, sy = self._to_screen(rect, px, py)
            else:
                time.sleep(PLACE_NO_VERIFY_SETTLE_S)

            self._click(sx, sy)
            # Right-click neutral divider cleanly cancels if placement was blocked & deselects tower
            nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
            self._click(nx, ny, right=True)
            self._deselect(rect)
            return True

        if ptype == "place_farmer":
            return self.place_farmer(
                rect,
                float(plan["x"]),
                float(plan["y"]),
                cap_sct=cap_sct,
                num_towers=plan.get("num_towers"),
            )

        if ptype == "upgrade":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            self._tower_panel_open = True
            time.sleep(PANEL_SELECT_SETTLE_S)
            vk = VK_CODES["comma"] if int(plan["path"]) == 0 else VK_CODES["period"]
            self._send_key(vk)
            if plan.get("auto_last", False):
                # Replicate simulator's auto-Last on Juggernaut (First -> Last = 1 Tab press)
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "sell":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            self._tower_panel_open = True
            time.sleep(PANEL_SELECT_SETTLE_S)
            self._send_key(VK_CODES["backspace"])
            self._deselect(rect)
            return True

        if ptype == "collect_bank":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            self._tower_panel_open = True
            time.sleep(PANEL_SELECT_SETTLE_S)
            # Selected-tower upgrade/collect panel is NOT mirrored on Right side (stays on bottom-right!)
            self._click_uv(rect, UI_UV["panel_upg_p2"])
            self._deselect(rect)
            return True

        if ptype == "cycle_ace":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            self._tower_panel_open = True
            time.sleep(PANEL_SELECT_SETTLE_S)
            for _ in range(int(plan.get("tabs", 1))):
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "toggle_target":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            self._tower_panel_open = True
            time.sleep(PANEL_SELECT_SETTLE_S)
            for _ in range(int(plan.get("tabs", 1))):
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "ability_smfc":
            if self._tower_panel_open:
                self._deselect(rect)
            slot_idx = 0 if self.old_school else self.resolve_ability_slot("smfc", plan)
            uv = get_ability_uv(
                slot_idx,
                player_side=self.player_side,
                old_school=self.old_school,
                ability_name="smfc",
            )
            self._click_uv(rect, uv)
            return True

        if ptype == "ability_gz":
            if self._tower_panel_open:
                self._deselect(rect)
            slot_idx = 2 if self.old_school else self.resolve_ability_slot("gz", plan)
            uv = get_ability_uv(
                slot_idx,
                player_side=self.player_side,
                old_school=self.old_school,
                ability_name="gz",
            )
            self._click_uv(rect, uv)
            return True

        if ptype == "tower_boost":
            self._click_uv(rect, UI_UV["tower_boost"])
            return True

        if ptype == "bloon_boost":
            self._click_uv(rect, UI_UV["bloon_boost"])
            return True

        if ptype == "spikes":
            self._click_uv(rect, UI_UV["spikes"])
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            return True

        if ptype == "send":
            # Private Battle bloon send via exact side-aware (non-mirrored!) send button clicks,
            # page arrows, and Camo/Regen toggles. Dismiss any open tower panel first so it never
            # covers the send bar.
            if self._tower_panel_open:
                self._deselect(rect)
            spec = plan["spec"]
            send_idx = int(plan["send_idx"])
            target_page, slot_idx = resolve_send_ui_page_slot(send_idx, round_num=plan.get("round_num"))
            slots_uv, prev_uv, next_uv, camo_uv, regrow_uv = get_send_ui_uvs(self.player_side)
            while self._send_page < target_page:
                self._click_uv(rect, next_uv)
                time.sleep(SEND_PAGE_FLIP_SETTLE_S)
                self._send_page += 1
            while self._send_page > target_page:
                self._click_uv(rect, prev_uv)
                time.sleep(SEND_PAGE_FLIP_SETTLE_S)
                self._send_page -= 1
            if spec.camo:
                self._click_uv(rect, camo_uv)
            if spec.regrow:
                self._click_uv(rect, regrow_uv)
            self._click_uv(rect, slots_uv[slot_idx])
            if spec.camo:
                self._click_uv(rect, camo_uv)
            if spec.regrow:
                self._click_uv(rect, regrow_uv)
            return True

        return False

    def place_farmer(
        self,
        rect: ClientRect,
        x: float,
        y: float,
        cap_sct=None,
        num_towers: Optional[int] = None,
    ) -> bool:
        """
        Place a Monkey Farmer at canonical `(x, y)` using the exact side-aware Farmer icon under Farm.
        Always calls `_deselect(rect)` first so the bottom tray is guaranteed uncovered even if
        `_tower_panel_open` drifted. When `self.hover_verify` and background reference are available,
        verifies the Farmer is held on cursor (falling back to click-and-drag if click-to-pickup sees
        `"none"`) and NEVER returns `True` unless hover verification confirms a `"legal"` drop.
        Returns `True` on placement, or `False` if skipped (`dry_run` / unfocused) or unverified/rejected.
        """
        self._guard()
        if self.dry_run or not rect.is_foreground:
            return False

        # Always deselect first so the bottom tray is guaranteed uncovered even if `_tower_panel_open` drifted.
        self._deselect(rect)

        farmer_uv = get_farmer_uv(
            player_side=self.player_side,
            old_school=self.old_school,
            num_towers=num_towers,
        )
        self._click_uv(rect, farmer_uv)
        time.sleep(FARMER_SELECT_SETTLE_S)

        px, py = float(x), float(y)
        sx, sy = self._to_screen(rect, px, py)
        self._move(sx, sy)

        if self.hover_verify and cap_sct is not None and self._bg_pad is not None:
            time.sleep(HOVER_VERIFY_SETTLE_S)
            status = self._probe_hover_status(rect, cap_sct, px, py, kind=_KIND_FARMER_CACHE)
            if status == "none":
                # Click-to-pickup didn't pick up the Farmer on BTDB1 Steam: try click-and-drag fallback.
                fx_s, fy_s = rect.uv_to_screen(*farmer_uv)
                self._mouse_down(fx_s, fy_s, right=False)
                time.sleep(FARMER_DRAG_HOLD_S)
                for step_i in range(1, 5):
                    frac = step_i / 4.0
                    mx = int(round(fx_s + (sx - fx_s) * frac))
                    my = int(round(fy_s + (sy - fy_s) * frac))
                    self._move(mx, my)
                time.sleep(FARMER_DRAG_SETTLE_S)
                drag_status = self._probe_hover_status(rect, cap_sct, px, py, kind=_KIND_FARMER_CACHE)
                nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
                if drag_status == "legal":
                    self._mouse_up(sx, sy, right=False)
                    time.sleep(HOVER_VERIFY_SETTLE_S)
                    self._click(nx, ny, right=True)
                    self._deselect(rect)
                    return True
                # Still "none" or "blocked" -> release safely on neutral_wall, hit Trash Can & NEVER register a ghost Farmer!
                self._mouse_up(nx, ny, right=False)
                self._cancel_held_tower(rect)
                return False

            verified = self._hover_verify_and_nudge(
                rect,
                cap_sct,
                px,
                py,
                _KIND_FARMER_CACHE,
                reject_on_none=True,
            )
            if verified is None:
                self._cancel_held_tower(rect)
                return False
            px, py = verified
            sx, sy = self._to_screen(rect, px, py)
        else:
            time.sleep(PLACE_NO_VERIFY_SETTLE_S)

        self._click(sx, sy)
        nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
        self._click(nx, ny, right=True)
        self._deselect(rect)
        return True

    def set_ability_order(self, order: Sequence[str]) -> None:
        """Update cached BTDB1 activated-ability tray order (e.g. `['smfc', 'gz']` or `['gz', 'smfc']`)."""
        self.ability_order = [str(x) for x in order if str(x) in ("smfc", "gz")]

    def resolve_ability_slot(self, ability_name: str, plan: Optional[dict] = None) -> int:
        """Resolve exact 0-based ability tray slot (`0..3`) for `ability_name`, with safe fallback to `0`."""
        if plan is not None:
            if "ability_order" in plan and plan["ability_order"] is not None:
                self.set_ability_order(plan["ability_order"])
            if "ability_slot" in plan and plan["ability_slot"] is not None:
                return max(0, min(3, int(plan["ability_slot"])))
        if ability_name in self.ability_order:
            return max(0, min(3, self.ability_order.index(ability_name)))
        return 0

    def maybe_sweep_bananas(
        self,
        rect: ClientRect,
        towers: List[TrackedTower],
        now_s: float,
        interval_s: float = 2.0,
        max_farms_per_tick: int = 2,
        urgent_defense: bool = False,
        farmers_xyr: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> bool:
        """
        Staggered non-blocking cursor sweep across non-bank Banana Farms to collect bunches/crates.
        Sweeps at most `max_farms_per_tick` (1-2) farms round-robin per idle tick (skipping sweeps
        on urgent active-defense ticks) and widens sweep reach to `±34 px` for `4-2` BRF green crates.
        When `farmers_xyr` (sequence of `(fx, fy, radius)`) is provided, skips any Farm whose center
        `(t.x, t.y)` lies within `radius` of a placed Monkey Farmer.
        """
        if self.dry_run or not rect.is_foreground or urgent_defense:
            return False
        if now_s - self._last_banana_sweep_t < interval_s:
            return False
        farms = [t for t in towers if t.kind == KIND_FARM and not t.is_bank()]
        if farmers_xyr:
            uncovered: List[TrackedTower] = []
            for t in farms:
                covered = False
                for fx, fy, fr in farmers_xyr:
                    rad = float(fr)
                    if rad < 0.0:
                        continue
                    dx = float(t.x) - float(fx)
                    dy = float(t.y) - float(fy)
                    if (dx * dx + dy * dy) <= (rad * rad):
                        covered = True
                        break
                if not covered:
                    uncovered.append(t)
            farms = uncovered
        if not farms:
            return False
        self._last_banana_sweep_t = now_s
        n_farms = len(farms)
        budget = max(1, min(int(max_farms_per_tick), n_farms))
        start = self._banana_sweep_cursor % n_farms
        self._banana_sweep_cursor = (start + budget) % n_farms

        for offset_i in range(budget):
            f = farms[(start + offset_i) % n_farms]
            # Widen drop sweep radius to ±34 px for 4-2 BRF green crates (regular farms ±24 px)
            pts = (
                ((-34.0, 0.0), (0.0, 24.0), (34.0, -14.0))
                if f.path1 >= 4
                else ((-24.0, 0.0), (0.0, 16.0), (24.0, -10.0))
            )
            for dx, dy in pts:
                cx = float(np.clip(f.x + dx, 4.0, MAP_WIDTH - 4.0))
                cy = float(np.clip(f.y + dy, 4.0, MAP_HEIGHT - 4.0))
                sx, sy = self._to_screen(rect, cx, cy)
                self._move(sx, sy)
        return True
