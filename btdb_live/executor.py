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
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .capture import ClientRect
from .config import LEFT_PITCH_UV, MAP_HEIGHT, MAP_WIDTH, RIGHT_PITCH_UV, UI_UV, VK_CODES
from .state_tracker import KIND_ACE, KIND_DART, KIND_FARM, TrackedTower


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


# Exact Private Battle (Host = Left Side) bottom-right Bloon Send bar layout,
# verified pixel-by-pixel from live host capture `logs/private_live_overlay.png`:
# Cols 0..3 at u = 0.618, 0.665, 0.712, 0.760 | Top row v = 0.875, Bottom row v = 0.950
# Camo & Regen toggles sit to the RIGHT of the send bar at u = 0.838.
PRIVATE_SEND_UI_UV: List[Tuple[float, float]] = [
    (0.618, 0.875), (0.618, 0.950),  # Col 0: Top=GroupedReds,   Bottom=SpacedBlues
    (0.665, 0.875), (0.665, 0.950),  # Col 1: Top=GroupedBlues,  Bottom=SpacedPinks
    (0.712, 0.875), (0.712, 0.950),  # Col 2: Top=GroupedGreens, Bottom=SpacedBlacks
    (0.760, 0.875), (0.760, 0.950),  # Col 3: Top=GroupedYellows, Bottom=SpacedWhites
]
CAMO_MOD_UV = (0.838, 0.875)
REGROW_MOD_UV = (0.838, 0.950)

# Special-case live BTDB1 Private Battle send-bar page/slot overrides for sends appended after
# index 22 (keeping checkpoint send indices 0..22 invariant).
# `send_idx=23` (`GroupedRainbows`, unlocked R13, camo=False, regrow=False) shares the exact
# Page 1 Slot 6 base button as `RegrowRainbows` (`send_idx=14`), clicked with no modifier toggles.
SEND_UI_PAGE_SLOT_OVERRIDES: Dict[int, Tuple[int, int]] = {
    23: (1, 6),
}


def resolve_send_ui_page_slot(send_idx: int) -> Tuple[int, int]:
    """Return `(target_page, slot_idx)` in the BTDB1 Private Battle send bar for `send_idx` (0..23)."""
    idx = int(send_idx)
    if idx in SEND_UI_PAGE_SLOT_OVERRIDES:
        return SEND_UI_PAGE_SLOT_OVERRIDES[idx]
    n_slots = len(PRIVATE_SEND_UI_UV)
    return min(2, idx // n_slots), idx % n_slots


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


def classify_hover_ring(patch_bgr: np.ndarray, bg_patch_bgr: np.ndarray, ring_mask: np.ndarray) -> str:
    """Exact OpenGL alpha-blend classifier (RED=blocked, DARK-GRAY=legal, NONE=no circle)."""
    cur = patch_bgr.astype(np.float32)
    bg = bg_patch_bgr.astype(np.float32)
    delta = cur - bg
    db = float(np.median(delta[:, :, 0][ring_mask]))
    dg = float(np.median(delta[:, :, 1][ring_mask]))
    dr = float(np.median(delta[:, :, 2][ring_mask]))
    med_cur_r = float(np.median(cur[:, :, 2][ring_mask]))
    if (dr > 12.0 or med_cur_r > 85.0) and dr > -2.0 and (dr - dg) > 24.0 and (dr - db) > 18.0:
        return "blocked"
    cur_l = 0.114 * cur[:, :, 0] + 0.587 * cur[:, :, 1] + 0.299 * cur[:, :, 2]
    bg_l = 0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]
    med_bg_l = float(np.median(bg_l[ring_mask]))
    rel_dark = (float(np.median(cur_l[ring_mask])) - med_bg_l) / max(med_bg_l, 15.0)
    if rel_dark < -0.18:
        return "legal"
    return "none"


class LiveExecutor:
    """Translates 63-action plans into clean OS clicks/hotkeys with Left/Right mirroring & Hover-Verify-Nudge."""

    def __init__(
        self,
        dry_run: bool = True,
        click_delay_s: float = 0.022,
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
        self._send_page: int = 0
        self._killed: bool = False
        # Per-map, per-spot cached (dx, dy) canonical nudge learned automatically from Hover-Verify-Nudge
        self._nudge_cache: Dict[Tuple[str, int, int, int], Tuple[float, float]] = {}
        self._bg_pad: Optional[np.ndarray] = None
        self._map_slug: str = "offside"
        self._hover_r_can: int = 32
        yy, xx = np.ogrid[-32:33, -32:33]
        self._hover_ring_mask = (xx * xx + yy * yy >= 18 * 18) & (xx * xx + yy * yy <= 30 * 30)

    def set_map_context(
        self,
        map_slug: str,
        clean_bg_bgr: Optional[np.ndarray] = None,
        player_side: Optional[str] = None,
    ) -> None:
        self._map_slug = map_slug
        if player_side is not None:
            self.player_side = player_side
        if clean_bg_bgr is not None:
            bg = clean_bg_bgr
            if bg.shape[:2] != (int(MAP_HEIGHT), int(MAP_WIDTH)):
                bg = cv2.resize(bg, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
            r = self._hover_r_can
            self._bg_pad = cv2.copyMakeBorder(bg, r, r, r, r, cv2.BORDER_REPLICATE)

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

    def _send_key(self, vk: int, hold_s: float = 0.032) -> None:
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
        time.sleep(max(self.click_delay_s, 0.030))

    def _move(self, sx: int, sy: int) -> None:
        self._guard()
        if self.dry_run:
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(0.010)

    def _click(self, sx: int, sy: int, right: bool = False) -> None:
        self._guard()
        if self.dry_run:
            return
        user32.SetCursorPos(int(sx), int(sy))
        time.sleep(0.014)
        down_flag = MOUSEEVENTF_RIGHTDOWN if right else MOUSEEVENTF_LEFTDOWN
        up_flag = MOUSEEVENTF_RIGHTUP if right else MOUSEEVENTF_LEFTUP
        down = _INPUT(type=INPUT_MOUSE)
        down.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=down_flag, time=0, dwExtraInfo=None)
        up = _INPUT(type=INPUT_MOUSE)
        up.union.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=up_flag, time=0, dwExtraInfo=None)
        user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
        time.sleep(0.014)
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
        # Pressing Esc in BTDB1 Steam clears placement cursor without opening pause if a tower is held;
        # clicking neutral center wall cleanly deselects any selected tower panel.
        self._click_uv(rect, UI_UV["neutral_wall"])

    def _hover_verify_and_nudge(
        self,
        rect: ClientRect,
        cap_sct,
        x: float,
        y: float,
        kind: int,
        settle_s: float = 0.036,
    ) -> Optional[Tuple[float, float]]:
        """
        Closed-loop live Hover-Verify-Nudge:
        Checks if the currently held tower's OpenGL range preview at `(x, y)` is GRAY (legal) or RED (blocked).
        If RED, runs a fast expanding 2px spiral search and caches the winning `(dx, dy)` offset per map spot!
        Returns canonical `(placed_x, placed_y)` if legal, or `None` if every spiral offset stayed RED.
        """
        if cap_sct is None or self._bg_pad is None:
            return (x, y)
        pitch_uv = RIGHT_PITCH_UV if self.player_side == "right" else LEFT_PITCH_UV
        u0, v0, u1, v1 = pitch_uv
        scale_x = ((u1 - u0) * rect.width) / MAP_WIDTH
        scale_y = ((v1 - v0) * rect.height) / MAP_HEIGHT
        r_can = self._hover_r_can
        patch_sz = 2 * r_can + 1
        half_sw = max(4, int(round(r_can * scale_x)))
        half_sh = max(4, int(round(r_can * scale_y)))

        cache_key = (self._map_slug, kind, int(round(x)), int(round(y)))
        cached = self._nudge_cache.get(cache_key)
        offsets: List[Tuple[float, float]] = []
        if cached is not None:
            offsets.append(cached)
        for off in _NUDGE_SPIRAL:
            if off != cached:
                offsets.append(off)

        for dx, dy in offsets:
            cx = float(np.clip(x + dx, 8.0, MAP_WIDTH - 9.0))
            cy = float(np.clip(y + dy, 8.0, MAP_HEIGHT - 9.0))
            sx, sy = self._to_screen(rect, cx, cy)
            self._move(sx, sy)
            time.sleep(settle_s)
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
            bg_patch = self._bg_pad[icy : icy + patch_sz, icx : icx + patch_sz]
            status = classify_hover_ring(patch, bg_patch, self._hover_ring_mask)
            if status == "legal":
                if (dx, dy) != (0.0, 0.0):
                    self._nudge_cache[cache_key] = (dx, dy)
                return (cx, cy)
            if status == "none":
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
            time.sleep(0.020)
            self._send_key(hk)
            time.sleep(0.025)

            if self.hover_verify and cap_sct is not None and self._bg_pad is not None:
                verified = self._hover_verify_and_nudge(rect, cap_sct, px, py, kind)
                if verified is None:
                    nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
                    self._click(nx, ny, right=True)
                    self._deselect(rect)
                    return False
                px, py = verified
                plan["x"], plan["y"] = px, py
                sx, sy = self._to_screen(rect, px, py)
            else:
                time.sleep(0.015)

            self._click(sx, sy)
            # Right-click neutral divider cleanly cancels if placement was blocked & deselects tower
            nx, ny = rect.uv_to_screen(*UI_UV["neutral_wall"])
            self._click(nx, ny, right=True)
            self._deselect(rect)
            return True

        if ptype == "upgrade":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            time.sleep(0.040)
            vk = VK_CODES["comma"] if int(plan["path"]) == 0 else VK_CODES["period"]
            self._send_key(vk)
            if plan.get("auto_last", False):
                # Replicate simulator's auto-Last on Juggernaut (First -> Last = 1 Tab press)
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "sell":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            time.sleep(0.040)
            self._send_key(VK_CODES["backspace"])
            self._deselect(rect)
            return True

        if ptype == "collect_bank":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            time.sleep(0.040)
            self._click_uv(rect, UI_UV["panel_upg_p2"])
            self._deselect(rect)
            return True

        if ptype == "cycle_ace":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            time.sleep(0.040)
            for _ in range(int(plan.get("tabs", 1))):
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "toggle_target":
            self._click_offside(rect, float(plan["x"]), float(plan["y"]))
            time.sleep(0.040)
            for _ in range(int(plan.get("tabs", 1))):
                self._send_key(VK_CODES["tab"])
            self._deselect(rect)
            return True

        if ptype == "ability_smfc":
            if self.old_school:
                self._click_uv(rect, UI_UV["ability_smfc_os"], mirror_on_right=True)
            else:
                self._click_uv(rect, UI_UV["ability_0"], mirror_on_right=True)
            return True

        if ptype == "ability_gz":
            if self.old_school:
                # Old School places Ground Zero strictly under Ace slot (avoids Monkey Farmer in middle!)
                self._click_uv(rect, UI_UV["ability_gz_os"], mirror_on_right=True)
            else:
                self._click_uv(rect, UI_UV["ability_1"], mirror_on_right=True)
                self._click_uv(rect, UI_UV["ability_0"], mirror_on_right=True)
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
            # Private Battle bloon send via exact send button clicks + page arrows + Camo/Regen toggles
            # (mirrors horizontally onto bottom-left when playing on right side!)
            spec = plan["spec"]
            send_idx = int(plan["send_idx"])
            target_page, slot_idx = resolve_send_ui_page_slot(send_idx)
            while self._send_page < target_page:
                self._click_uv(rect, UI_UV["send_next"], mirror_on_right=True)
                time.sleep(0.16)
                self._send_page += 1
            while self._send_page > target_page:
                self._click_uv(rect, UI_UV["send_prev"], mirror_on_right=True)
                time.sleep(0.16)
                self._send_page -= 1
            if spec.camo:
                self._click_uv(rect, CAMO_MOD_UV, mirror_on_right=True)
            if spec.regrow:
                self._click_uv(rect, REGROW_MOD_UV, mirror_on_right=True)
            uv = PRIVATE_SEND_UI_UV[slot_idx]
            self._click_uv(rect, uv, mirror_on_right=True)
            if spec.camo:
                self._click_uv(rect, CAMO_MOD_UV, mirror_on_right=True)
            if spec.regrow:
                self._click_uv(rect, REGROW_MOD_UV, mirror_on_right=True)
            return True

        return False

    def maybe_sweep_bananas(
        self,
        rect: ClientRect,
        towers: List[TrackedTower],
        now_s: float,
        interval_s: float = 2.0,
    ) -> bool:
        """Rapidly sweep cursor across non-bank Banana Farms every `interval_s` seconds to collect bunches."""
        if self.dry_run or not rect.is_foreground:
            return False
        if now_s - self._last_banana_sweep_t < interval_s:
            return False
        farms = [t for t in towers if t.kind == KIND_FARM and not t.is_bank()]
        if not farms:
            return False
        self._last_banana_sweep_t = now_s
        for f in farms:
            # Sweep 3 points around each farm's drop radius so bunches are cleanly collected
            for dx, dy in ((-22.0, 0.0), (0.0, 14.0), (22.0, -8.0)):
                sx, sy = self._to_screen(rect, f.x + dx, f.y + dy)
                self._move(sx, sy)
        return True
