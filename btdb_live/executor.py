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
from typing import List, Optional, Tuple

from .capture import ClientRect
from .config import LEFT_PITCH_UV, UI_UV, VK_CODES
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


class KillSwitchTriggered(Exception):
    """Raised immediately when user presses F9 or moves mouse to top-left corner."""


class LiveExecutor:
    """Translates 63-action plans into clean, human-paced OS clicks and hotkeys."""

    def __init__(self, dry_run: bool = True, click_delay_s: float = 0.022, old_school: bool = False):
        self.dry_run = dry_run
        self.click_delay_s = click_delay_s
        self.old_school = old_school
        self._last_banana_sweep_t: float = 0.0
        self._send_page: int = 0
        self._killed: bool = False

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

    def _click_uv(self, rect: ClientRect, uv: Tuple[float, float]) -> None:
        sx, sy = rect.uv_to_screen(uv[0], uv[1])
        self._click(sx, sy)

    def _click_offside(self, rect: ClientRect, x: float, y: float) -> None:
        sx, sy = rect.offside_to_screen(x, y, LEFT_PITCH_UV)
        self._click(sx, sy)

    def _deselect(self, rect: ClientRect) -> None:
        # Pressing Esc in BTDB1 Steam clears placement cursor without opening pause if a tower is held;
        # clicking neutral center wall cleanly deselects any selected tower panel.
        self._click_uv(rect, UI_UV["neutral_wall"])

    def execute_plan(self, plan: dict, rect: ClientRect) -> bool:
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
            sx, sy = rect.offside_to_screen(float(plan["x"]), float(plan["y"]), LEFT_PITCH_UV)
            self._move(sx, sy)
            time.sleep(0.025)
            self._send_key(hk)
            time.sleep(0.035)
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
                self._click_uv(rect, UI_UV["ability_smfc_os"])
            else:
                self._click_uv(rect, UI_UV["ability_0"])
            return True

        if ptype == "ability_gz":
            if self.old_school:
                # Old School places Ground Zero strictly under Ace slot (avoids Monkey Farmer in middle!)
                self._click_uv(rect, UI_UV["ability_gz_os"])
            else:
                self._click_uv(rect, UI_UV["ability_1"])
                self._click_uv(rect, UI_UV["ability_0"])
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
            # Private Battle bloon send via exact host-side send button clicks + page arrows + Camo/Regen toggles
            spec = plan["spec"]
            send_idx = int(plan["send_idx"])
            # BTDB1 send bar shows 4 columns (8 buttons) per page; Page 0 = idx 0..7 (R2-R8), Page 1 = idx 8..15 (R10-R13), Page 2 = idx 16+ (R18+)
            target_page = min(2, send_idx // 8)
            while self._send_page < target_page:
                self._click_uv(rect, UI_UV["send_next"])
                time.sleep(0.16)
                self._send_page += 1
            while self._send_page > target_page:
                self._click_uv(rect, UI_UV["send_prev"])
                time.sleep(0.16)
                self._send_page -= 1
            if spec.camo:
                self._click_uv(rect, CAMO_MOD_UV)
            if spec.regrow:
                self._click_uv(rect, REGROW_MOD_UV)
            uv = PRIVATE_SEND_UI_UV[send_idx % len(PRIVATE_SEND_UI_UV)]
            self._click_uv(rect, uv)
            if spec.camo:
                self._click_uv(rect, CAMO_MOD_UV)
            if spec.regrow:
                self._click_uv(rect, REGROW_MOD_UV)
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
                sx, sy = rect.offside_to_screen(f.x + dx, f.y + dy, LEFT_PITCH_UV)
                self._move(sx, sy)
        return True
