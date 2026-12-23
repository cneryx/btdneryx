"""
Live BTDB1 v6.24 Sandbox Mode Spot Verification Harness (Offside).

Empirically verifies micro-aware Offside oracle spots vs passive/median anchors directly
inside the live running `Bloons TD Battles` Sandbox Mode using pure OS screen capture +
Win32 SendInput (zero memory reading or injection).

Safety & Isolation:
  - STRICTLY Sandbox Mode ONLY: verifies `_is_sandbox_ingame()` before ANY click and
    NEVER clicks Arena / Battle / Quick Play / Assault / Defense matchmaking.
  - Defaults to READ-ONLY `--overlay-only` mode unless `--run` is explicitly passed.
  - Global `F9` or top-left corner (`x <= 8, y <= 8`) kill switch immediately aborts.
  - Saves cropped tower-inspector screenshots for every tested spot/mode so every
    reported Pop Count is 100% visually auditable.

Usage:
  # Read-only capture + coordinate overlay + OCR self-test (ZERO mouse/keyboard input):
  .venv/Scripts/python.exe scripts/sandbox_verify_spots.py --overlay-only --self-test-ocr

  # Live execution (hands off mouse; press F9 or slam top-left to abort):
  .venv/Scripts/python.exe -u scripts/sandbox_verify_spots.py --run --roles dart_trip,dart_jugg,ace_ods
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from btdb_live.capture import ClientRect, WindowCapture
from btdb_live.config import (
    CALIB_DIR,
    MAP_HEIGHT,
    MAP_WIDTH,
    PROJECT_ROOT,
    RIGHT_PITCH_UV,
    VK_CODES,
    load_specs,
)
from btdb_live.executor import (
    KillSwitchTriggered,
    LiveExecutor,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP,
    classify_hover_ring,
    user32,
)
from scripts.calibrate_sandbox_maps import (
    _current_left_tab,
    _is_sandbox_ingame,
    crop_right_pitch_flipped,
    rp_canonical_to_screen,
)


OUT_DIR = PROJECT_ROOT / "logs" / "step1_oracle_sanity"

# =============================================================================
# Verified Sandbox Mode UI Coordinates (normalized 16:9 client UV, 2498x1405)
# Verified directly from:
#   - logs/step1_oracle_sanity/sandbox_initial_screen.png (Towers tab, Page 1)
#   - calibration/debug_sandbox_ui_grid.png (Towers tab UV grid)
#   - calibration/debug_sandbox_bloons_grid.png (Bloons tab UV grid)
#   - calibration/debug_sb_40_jugg.png (Selected-tower bottom upgrade panel)
# =============================================================================

SB_TOWER_UV: Dict[str, Tuple[float, float]] = {
    # Page 1 of Sandbox Towers tab (both Dart Monkey and Monkey Ace are on Page 1!)
    "dart": (0.215, 0.095),        # Row 0, Col 0 ($200)
    "ace": (0.279, 0.325),         # Row 2, Col 1 ($850)
    "page_prev": (0.172, 0.210),   # Left pagination arrow (visible only on Page 2)
    "page_next": (0.456, 0.210),   # Right pagination arrow (visible on Page 1)
}

SB_BLOON_UV: Dict[str, Tuple[float, float]] = {
    # Row 0 (v = 0.215)
    "red": (0.198, 0.215),
    "blue": (0.258, 0.215),
    "green": (0.318, 0.215),
    "yellow": (0.378, 0.215),
    "pink": (0.436, 0.215),
    # Row 1 (v = 0.320)
    "black": (0.198, 0.320),
    "white": (0.258, 0.320),
    "lead": (0.318, 0.320),
    "zebra": (0.378, 0.320),
    "rainbow": (0.436, 0.320),
    # Row 2 (v = 0.425)
    "ceramic": (0.198, 0.425),
    "moab": (0.258, 0.425),
    "bfb": (0.318, 0.425),
    "zomg": (0.378, 0.425),
    # Modifiers & Round Controls
    "camo": (0.198, 0.095),
    "regen": (0.258, 0.095),
    "round_box": (0.350, 0.095),
    "round_play": (0.422, 0.095),
}

SB_CTRL_UV: Dict[str, Tuple[float, float]] = {
    "tab_toggle": (0.440, 0.565),       # Switches left panel between Towers <-> Bloons
    "reset_cooldowns": (0.250, 0.785),  # Stopwatch icon
    "clear_towers": (0.313, 0.785),     # Monkey + X icon
    "clear_bloons": (0.372, 0.785),     # Bloon + X icon
    "neutral_wall": (0.500, 0.280),     # Center stone divider (safe deselect/cancel)
    "quit_btn_avoid": (0.495, 0.955),   # NEVER clicked by this script (drawn as warning only)
}

# Selected-tower bottom panel clickable centers (verified on calibration/debug_sb_40_jugg.png)
SB_PANEL_CLICK_UV: Dict[str, Tuple[float, float]] = {
    "sell": (0.365, 0.906),          # Red "Sell: $..." button
    "target_prev": (0.233, 0.959),   # Left triangle "<" on Target / Flight Path bar
    "target_next": (0.382, 0.959),   # Right triangle ">" on Target / Flight Path bar
    "upg_p1": (0.672, 0.920),        # Path 1 next-upgrade green card
    "upg_p2": (0.826, 0.920),        # Path 2 next-upgrade green card
}

# Selected-tower bottom panel OCR / inspection crop boxes (u0, v0, u1, v1)
SB_PANEL_BOX_UV: Dict[str, Tuple[float, float, float, float]] = {
    "inspector_left": (0.128, 0.835, 0.432, 0.992),   # Portrait + Name + Pops + Sell + Target
    "panel_full": (0.125, 0.835, 0.870, 0.995),       # Entire bottom upgrade bar
    "tower_name": (0.205, 0.835, 0.380, 0.886),       # "Dart Monkey" / "Monkey Ace"
    "pops_value": (0.246, 0.888, 0.318, 0.928),       # White pop-count digits right of "Pops:"
    "sell_box": (0.320, 0.890, 0.415, 0.923),         # Red Sell button (used to verify selection)
    "target_text": (0.246, 0.934, 0.372, 0.982),      # "Target: First" / "[icon] Path"
    "ace_icon": (0.260, 0.935, 0.296, 0.983),         # Orange flight-path icon (O / ∞ / 8) left of "Path"
    "p1_pips": (0.566, 0.970, 0.634, 0.986),          # 4 Path-1 tier indicator pips
    "p2_pips": (0.720, 0.970, 0.788, 0.986),          # 4 Path-2 tier indicator pips
}


# =============================================================================
# Candidate Offside Spots & Test Specifications (canonical 480x640 left-pitch)
# =============================================================================

@dataclass(frozen=True)
class SpotCandidate:
    role: str
    spot_id: str
    label: str
    x: float
    y: float
    tower_key: str               # "dart" or "ace"
    path1: int
    path2: int
    is_anchor: bool = False


@dataclass(frozen=True)
class StreamSpec:
    name: str
    # Sequence of bloon keys to cycle through when bursting
    pattern: Tuple[str, ...]
    total_bloons: int
    send_interval_s: float
    settle_timeout_s: float


@dataclass
class SpotRunResult:
    role: str
    spot_id: str
    label: str
    canonical_xy: Tuple[float, float]
    placed_xy: Tuple[float, float]
    upgrade: str
    mode: str
    stream_name: str
    repeat_idx: int
    pops: Optional[int]
    pops_raw_ocr: str
    pops_conf: float
    target_start_ocr: str
    target_end_ocr: str
    switches_executed: int
    elapsed_s: float
    crop_path: str
    notes: str = ""


ROLE_STREAMS: Dict[str, StreamSpec] = {
    # Dense Rainbow + Yellow stream (alternating 1 Rainbow + 2 Yellows, 36 bloons over ~3.6s)
    "dart_trip": StreamSpec(
        name="dense_rainbow_yellow_36",
        pattern=("rainbow", "yellow", "yellow"),
        total_bloons=36,
        send_interval_s=0.10,
        settle_timeout_s=22.0,
    ),
    # Dense Ceramic + Lead stream (alternating Ceramic + Lead, 30 bloons over ~3.6s)
    "dart_jugg": StreamSpec(
        name="dense_ceramic_lead_30",
        pattern=("ceramic", "lead"),
        total_bloons=30,
        send_interval_s=0.12,
        settle_timeout_s=24.0,
    ),
    # Dense Rainbow + MOAB stream (1 MOAB every 6 Rainbows, 28 bloons over ~4.2s)
    "ace_ods": StreamSpec(
        name="dense_moab_rainbow_28",
        pattern=("moab", "rainbow", "rainbow", "rainbow", "rainbow", "rainbow", "rainbow"),
        total_bloons=28,
        send_interval_s=0.15,
        settle_timeout_s=28.0,
    ),
}

ROLE_MODES: Dict[str, Tuple[str, ...]] = {
    "dart_trip": ("static_first", "static_close", "micro_target"),
    "dart_jugg": ("static_last", "static_first", "micro_target"),
    "ace_ods": ("static_circle", "static_figinf", "static_fig8", "micro_path"),
}

CANDIDATE_SPOTS: List[SpotCandidate] = [
    # --- dart_trip (0-3 Triple Darts) ---
    SpotCandidate("dart_trip", "trip_oracle_1", "Oracle #1 (200,230)", 200.0, 230.0, "dart", 0, 3, False),
    SpotCandidate("dart_trip", "trip_oracle_2", "Oracle #2 (248,334)", 248.0, 334.0, "dart", 0, 3, False),
    SpotCandidate("dart_trip", "trip_oracle_3", "Oracle #3 / Old Passive (224,254)", 224.0, 254.0, "dart", 0, 3, False),
    SpotCandidate("dart_trip", "trip_median", "Median p50 Anchor (120,558)", 120.0, 558.0, "dart", 0, 3, True),
    # --- dart_jugg (4-2 Juggernaut) ---
    SpotCandidate("dart_jugg", "jugg_oracle_1", "Oracle #1 (336,454)", 336.0, 454.0, "dart", 4, 2, False),
    SpotCandidate("dart_jugg", "jugg_oracle_2", "Oracle #2 (456,486)", 456.0, 486.0, "dart", 4, 2, False),
    SpotCandidate("dart_jugg", "jugg_old_passive", "Old Passive #1 (432,558)", 432.0, 558.0, "dart", 4, 2, True),
    # --- ace_ods (1-3 Operation: Dart Storm) ---
    SpotCandidate("ace_ods", "ace_oracle_1", "Oracle #1 (240,206)", 240.0, 206.0, "ace", 1, 3, False),
    SpotCandidate("ace_ods", "ace_oracle_2", "Oracle #2 (224,238)", 224.0, 238.0, "ace", 1, 3, False),
    SpotCandidate("ace_ods", "ace_old_passive", "Old Passive W-Center (288,334)", 288.0, 334.0, "ace", 1, 3, True),
]


# =============================================================================
# Clean Pop-Count & Target OCR (100% verified on BTDB1 v6.24 Sandbox fonts)
# =============================================================================

class SandboxPanelReader:
    """Reads Pop Count, Target / Ace Flight Path, and selection state from the Sandbox bottom bar."""

    def __init__(self) -> None:
        self._ocr = RapidOCR()

    @staticmethod
    def crop_uv(frame_bgr: np.ndarray, uv: Tuple[float, float, float, float]) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x0 = max(0, min(w - 1, int(round(uv[0] * w))))
        y0 = max(0, min(h - 1, int(round(uv[1] * h))))
        x1 = max(x0 + 1, min(w, int(round(uv[2] * w))))
        y1 = max(y0 + 1, min(h, int(round(uv[3] * h))))
        return frame_bgr[y0:y1, x0:x1]

    @classmethod
    def is_tower_selected(cls, frame_bgr: np.ndarray) -> bool:
        """Detect red 'Sell: $...' button in the Sandbox bottom upgrade panel."""
        sell_crop = cls.crop_uv(frame_bgr, SB_PANEL_BOX_UV["sell_box"])
        if sell_crop.size == 0:
            return False
        b = sell_crop[:, :, 0].astype(np.int16)
        g = sell_crop[:, :, 1].astype(np.int16)
        r = sell_crop[:, :, 2].astype(np.int16)
        red_frac = float(np.mean((r > 140) & ((r - g) > 55) & ((r - b) > 55)))
        return red_frac >= 0.12

    @classmethod
    def count_green_pips(cls, frame_bgr: np.ndarray, path_idx: int) -> int:
        """Count lit green upgrade pips (0..4) under Path 1 (0) or Path 2 (1) on the bottom panel."""
        key = "p1_pips" if path_idx == 0 else "p2_pips"
        strip = cls.crop_uv(frame_bgr, SB_PANEL_BOX_UV[key])
        if strip.size == 0:
            return 0
        w = strip.shape[1]
        lit = 0
        for i in range(4):
            seg = strip[:, int(i * w / 4) : int((i + 1) * w / 4)]
            b, g, r = seg[:, :, 0].astype(np.int16), seg[:, :, 1].astype(np.int16), seg[:, :, 2].astype(np.int16)
            green_frac = float(np.mean((g > 150) & ((g - b) > 60) & ((g - r) > 20)))
            if green_frac >= 0.20:
                lit += 1
        return lit

    @staticmethod
    def preprocess_pop_digits(crop_bgr: np.ndarray, with_prefix: bool = True) -> Optional[np.ndarray]:
        """
        Isolate BTDB1's pure-white outlined digits from the tan brick background and prepend
        a crisp 'Pops:' Latin anchor so PP-OCRv4 locks onto Latin/digit decoding (even on '0'!).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        b = crop_bgr[:, :, 0].astype(np.int16)
        g = crop_bgr[:, :, 1].astype(np.int16)
        r = crop_bgr[:, :, 2].astype(np.int16)
        mx = np.maximum(np.maximum(b, g), r)
        mn = np.minimum(np.minimum(b, g), r)
        white = ((mn > 195) & ((mx - mn) < 48)).astype(np.uint8) * 255

        h, w = white.shape
        nl, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        clean = np.zeros_like(white)
        for i in range(1, nl):
            _, _, _, bh, area = stats[i]
            if area >= max(8, int(h * 0.35)) and bh >= int(h * 0.28):
                clean[labels == i] = 255

        ys, xs = np.where(clean > 0)
        if len(xs) == 0:
            return None
        x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
        y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
        tight = clean[y0:y1, x0:x1]

        scale = 48.0 / max(1, tight.shape[0])
        up = cv2.resize(tight, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        inv = 255 - up
        canvas = cv2.copyMakeBorder(inv, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        if with_prefix:
            pre = np.full((bgr.shape[0], 170, 3), 255, dtype=np.uint8)
            cv2.putText(
                pre,
                "Pops:",
                (10, bgr.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            bgr = np.hstack([pre, bgr])
        return bgr

    @staticmethod
    def _parse_int_from_ocr(text: str) -> Optional[int]:
        sub = text.split(":")[-1] if ":" in text else text
        norm = (
            sub.replace("O", "0")
            .replace("o", "0")
            .replace("Q", "0")
            .replace("D", "0")
            .replace("I", "1")
            .replace("l", "1")
            .replace("|", "1")
            .replace("S", "5")
            .replace("s", "5")
            .replace("B", "8")
            .replace(",", "")
            .replace(".", "")
            .replace(" ", "")
        )
        m = re.findall(r"\d+", norm)
        if not m:
            return None
        try:
            return int("".join(m))
        except ValueError:
            return None

    def read_pops_from_crop(self, crop_bgr: np.ndarray) -> Tuple[Optional[int], str, float]:
        """Parse integer pop count from a pops-value BGR crop. Returns (pops, raw_text, conf)."""
        img_pre = self.preprocess_pop_digits(crop_bgr, with_prefix=True)
        if img_pre is not None:
            res, _ = self._ocr(img_pre, use_det=False, use_cls=False, use_rec=True)
            if res:
                raw = str(res[0][0]).strip()
                conf = float(res[0][1])
                val = self._parse_int_from_ocr(raw)
                if val is not None:
                    return val, raw, conf

        # Fallback: standalone clean white digits
        img_clean = self.preprocess_pop_digits(crop_bgr, with_prefix=False)
        if img_clean is not None:
            res, _ = self._ocr(img_clean, use_det=False, use_cls=False, use_rec=True)
            if res:
                raw = str(res[0][0]).strip()
                conf = float(res[0][1])
                val = self._parse_int_from_ocr(raw)
                if val is not None:
                    return val, raw, conf
        return None, "", 0.0

    def read_pops(self, frame_bgr: np.ndarray) -> Tuple[Optional[int], str, float]:
        crop = self.crop_uv(frame_bgr, SB_PANEL_BOX_UV["pops_value"])
        return self.read_pops_from_crop(crop)

    @classmethod
    def read_ace_path_icon(cls, frame_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Classify Monkey Ace flight-path icon left of 'Path' by orange glyph aspect ratio (w/h):
          - 'fig8'   (8 Path):  tall & narrow (aspect ~ 0.60, < 0.80)
          - 'circle' (O Path):  round square  (aspect ~ 1.00, 0.80..1.25)
          - 'figinf' (∞ Path):  wide & short  (aspect ~ 1.67, > 1.25)
        """
        roi = cls.crop_uv(frame_bgr, SB_PANEL_BOX_UV["ace_icon"])
        if roi.size == 0:
            return "unknown", 0.0
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        orange = ((r > 170) & (g > 110) & ((r - b) > 65) & ((g - b) > 25)).astype(np.uint8) * 255
        ys, xs = np.where(orange > 0)
        if len(xs) < 25:
            return "unknown", 0.0
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        aspect = bw / max(1.0, bh)
        if aspect < 0.80:
            return "fig8", aspect
        if aspect > 1.25:
            return "figinf", aspect
        return "circle", aspect

    def read_sell_price(self, frame_bgr: np.ndarray) -> Optional[int]:
        """Parse integer Sell price from the red 'Sell: $XXXX' button."""
        crop = self.crop_uv(frame_bgr, SB_PANEL_BOX_UV["sell_box"])
        if crop.size == 0:
            return None
        res, _ = self._ocr(crop, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return None
        return self._parse_int_from_ocr(str(res[0][0]))

    def read_target_label(self, frame_bgr: np.ndarray, tower_key: str = "dart") -> str:
        """Read normalized target / Ace flight path label from bottom panel."""
        if tower_key == "ace":
            mode, aspect = self.read_ace_path_icon(frame_bgr)
            return f"{mode} (ar={aspect:.2f})"
        crop = self.crop_uv(frame_bgr, SB_PANEL_BOX_UV["target_text"])
        if crop.size == 0:
            return ""
        up = cv2.resize(crop, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
        res, _ = self._ocr(up, use_det=False, use_cls=False, use_rec=True)
        raw = str(res[0][0]).strip() if res else ""
        return raw

    @staticmethod
    def canonicalize_target_mode(raw_ocr: str) -> str:
        """Map noisy BTDB1 stylized font OCR ('Target:Eirst', 'figinf (ar=1.67)', etc.) to canonical key."""
        s = re.sub(r"[^a-z0-9]", "", raw_ocr.lower())
        if s.startswith("figinf"):
            return "figinf"
        if s.startswith("fig8"):
            return "fig8"
        if s.startswith("circle"):
            return "circle"
        if "first" in s or "eirst" in s or "flrst" in s:
            return "first"
        if "last" in s or "iast" in s or "1ast" in s:
            return "last"
        if "close" in s or "ciose" in s:
            return "close"
        if "strong" in s or "str0ng" in s:
            return "strong"
        if "circle" in s or "circie" in s:
            return "circle"
        if "infinite" in s or "infinit" in s or "lnfinite" in s:
            return "figinf"
        if "eight" in s or "elght" in s or "8" in s:
            return "fig8"
        if "wing" in s or "centered" in s:
            return "centered"
        return s


def run_ocr_self_test(reader: SandboxPanelReader) -> bool:
    """Verify 100% pop-count OCR accuracy against saved BTDB1 v6.24 Sandbox ground-truth screenshots."""
    tests: List[Tuple[str, int, Optional[int], str, float]] = []

    p_jugg = CALIB_DIR / "debug_sb_40_jugg.png"
    if p_jugg.exists():
        img = cv2.imread(str(p_jugg))
        val, raw, conf = reader.read_pops(img)
        tests.append(("debug_sb_40_jugg.png", 0, val, raw, conf))

    p_dart = CALIB_DIR / "debug_sb_dart_pops.png"
    if p_dart.exists():
        pimg = cv2.imread(str(p_dart))
        ph, pw = pimg.shape[:2]
        c13 = pimg[int(0.30 * ph) : int(0.55 * ph), int(0.38 * pw) : int(0.58 * pw)]
        val, raw, conf = reader.read_pops_from_crop(c13)
        tests.append(("debug_sb_dart_pops.png", 13, val, raw, conf))

    p_sheet = CALIB_DIR / "debug_sb_00_pops_sheet.png"
    if p_sheet.exists():
        simg = cv2.imread(str(p_sheet))
        sh, sw = simg.shape[:2]
        expected = [2, 4, 8, 11, 13, 15]
        rh = sh // 6
        for i, exp in enumerate(expected):
            row = simg[i * rh : (i + 1) * rh, int(sw * 0.65) : sw]
            val, raw, conf = reader.read_pops_from_crop(row)
            tests.append((f"debug_sb_00_pops_sheet[{i}]", exp, val, raw, conf))

    passed = 0
    print("[OCR-SELF-TEST] Verifying pop-count reader on saved BTDB1 v6.24 Sandbox crops:")
    for name, exp, got, raw, conf in tests:
        ok = got == exp
        passed += int(ok)
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name:28s} expected={exp:3d} got={str(got):4s} conf={conf:.3f} raw={raw!r}")
    all_ok = len(tests) > 0 and passed == len(tests)
    print(f"[OCR-SELF-TEST] Result: {passed}/{len(tests)} passed ({'OK' if all_ok else 'FAILED'})")
    return all_ok


# =============================================================================
# Read-Only Visual Coordinate & Spot Overlay Builder
# =============================================================================

def verify_offside_sandbox_screen(frame_bgr: np.ndarray) -> Dict[str, object]:
    """Read-only inspection of the current live `Bloons TD Battles` frame."""
    in_sandbox = _is_sandbox_ingame(frame_bgr)
    tab = _current_left_tab(frame_bgr) if in_sandbox else "unknown"
    selected = SandboxPanelReader.is_tower_selected(frame_bgr) if in_sandbox else False

    # Compare right pitch (flipped) against calibration/maps/offside_bg.png or calibration/offside_left.png
    offside_corr = -1.0
    if in_sandbox:
        rp = crop_right_pitch_flipped(frame_bgr)
        ref_p = CALIB_DIR / "maps" / "offside_bg.png"
        if not ref_p.exists():
            ref_p = CALIB_DIR / "offside_left.png"
        if ref_p.exists():
            ref = cv2.imread(str(ref_p))
            if ref is not None:
                ref = cv2.resize(ref, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
                # Mask top SANDBOX MODE banner & confetti edges
                a = rp[32:-24, 24:-24].astype(np.float32).ravel()
                b = ref[32:-24, 24:-24].astype(np.float32).ravel()
                a -= a.mean()
                b -= b.mean()
                offside_corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    # Check if Towers Page 1 right-arrow is visible at (0.456, 0.210)
    h, w = frame_bgr.shape[:2]
    p1_arrow = frame_bgr[int(0.185 * h) : int(0.235 * h), int(0.448 * w) : int(0.466 * w)]
    towers_page1 = False
    if p1_arrow.size > 0 and tab == "towers":
        mb, mg, mr = p1_arrow.mean(axis=(0, 1))
        towers_page1 = bool(mb > 150 and mb > mr + 25)

    return {
        "in_sandbox": in_sandbox,
        "left_tab": tab,
        "towers_page1": towers_page1,
        "tower_selected": selected,
        "offside_bg_corr": round(offside_corr, 4),
        "is_offside_sandbox": bool(in_sandbox and offside_corr >= 0.70),
    }


def render_sandbox_ui_overlay(
    frame_bgr: np.ndarray,
    out_path: Path,
    spots: Sequence[SpotCandidate] = CANDIDATE_SPOTS,
) -> Path:
    """
    Draw EVERY verified Sandbox UI button, bottom upgrade/pop-count box, mirrored Offside track,
    and all candidate spots onto `out_path` for 100% visual verification prior to any live clicks.
    """
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    def uv_px(u: float, v: float) -> Tuple[int, int]:
        return int(round(u * w)), int(round(v * h))

    def box_px(uv: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        return (
            int(round(uv[0] * w)),
            int(round(uv[1] * h)),
            int(round(uv[2] * w)),
            int(round(uv[3] * h)),
        )

    def draw_btn(u: float, v: float, label: str, color: Tuple[int, int, int], r: int = 16) -> None:
        px, py = uv_px(u, v)
        cv2.circle(vis, (px, py), r, color, 3)
        cv2.drawMarker(vis, (px, py), color, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis, label, (px - 42, py - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (px - 42, py - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)

    def draw_box(uv: Tuple[float, float, float, float], label: str, color: Tuple[int, int, int], lw: int = 2) -> None:
        x0, y0, x1, y1 = box_px(uv)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, lw)
        cv2.putText(vis, label, (x0 + 4, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, label, (x0 + 4, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2, cv2.LINE_AA)

    # 1. Right Sandbox pitch bounding box + mirrored Offside track polyline
    rx0, ry0, rx1, ry1 = box_px(RIGHT_PITCH_UV)
    cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (0, 255, 255), 3)

    def can_to_px(cx: float, cy: float) -> Tuple[int, int]:
        # Mirrored right Sandbox pitch: x_pitch = 480 - cx
        mx = MAP_WIDTH - cx
        px = rx0 + int(round((mx / MAP_WIDTH) * (rx1 - rx0)))
        py = ry0 + int(round((cy / MAP_HEIGHT) * (ry1 - ry0)))
        return px, py

    specs = load_specs()
    poly = np.array([can_to_px(float(p[0]), float(p[1])) for p in specs.track_pts], dtype=np.int32)
    cv2.polylines(vis, [poly.reshape((-1, 1, 2))], False, (255, 255, 0), 3, cv2.LINE_AA)
    # Mark Entry (cx=480 -> left of right pitch) and Exit (cx=0 -> right goal net)
    ent = can_to_px(float(specs.track_pts[0, 0]), float(specs.track_pts[0, 1]))
    ext = can_to_px(float(specs.track_pts[-1, 0]), float(specs.track_pts[-1, 1]))
    cv2.putText(vis, "AI ENTRY", (ent[0] + 8, ent[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(vis, "AI ENTRY", (ent[0] + 8, ent[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(vis, "GOAL EXIT", (ext[0] - 115, ext[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(vis, "GOAL EXIT", (ext[0] - 115, ext[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 120, 255), 2)

    # 2. Left Sandbox panel controls (Towers tab buttons + Bloons tab preview positions + Utility buttons)
    draw_btn(*SB_TOWER_UV["dart"], "TOWER: DART", (0, 255, 120), r=22)
    draw_btn(*SB_TOWER_UV["ace"], "TOWER: ACE", (255, 140, 255), r=22)
    draw_btn(*SB_TOWER_UV["page_next"], "P2->", (200, 200, 200), r=12)

    # Draw Bloons-tab send centers as translucent-style cyan diamonds so both tabs are visually auditable
    for bname in ("yellow", "lead", "rainbow", "ceramic", "moab"):
        u, v = SB_BLOON_UV[bname]
        px, py = uv_px(u, v)
        cv2.drawMarker(vis, (px, py), (255, 230, 0), cv2.MARKER_DIAMOND, 20, 2)
        cv2.putText(
            vis,
            f"B:{bname}",
            (px - 34, py + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"B:{bname}",
            (px - 34, py + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 240, 80),
            1,
            cv2.LINE_AA,
        )

    draw_btn(*SB_CTRL_UV["tab_toggle"], "TAB TOGGLE", (0, 220, 255), r=18)
    draw_btn(*SB_CTRL_UV["reset_cooldowns"], "RST CD", (180, 180, 255), r=14)
    draw_btn(*SB_CTRL_UV["clear_towers"], "CLR TOWERS", (0, 165, 255), r=18)
    draw_btn(*SB_CTRL_UV["clear_bloons"], "CLR BLOONS", (0, 165, 255), r=18)
    draw_btn(*SB_CTRL_UV["neutral_wall"], "NEUTRAL", (220, 220, 220), r=14)
    draw_btn(*SB_CTRL_UV["quit_btn_avoid"], "QUIT (AVOID)", (0, 0, 255), r=20)

    # 3. Bottom selected-tower panel boxes & buttons
    draw_box(SB_PANEL_BOX_UV["inspector_left"], "INSPECTOR CROP", (180, 255, 180), lw=2)
    draw_box(SB_PANEL_BOX_UV["pops_value"], "POPS OCR BOX", (0, 255, 0), lw=3)
    draw_box(SB_PANEL_BOX_UV["sell_box"], "SELL", (60, 60, 255), lw=2)
    draw_box(SB_PANEL_BOX_UV["target_text"], "TARGET OCR", (0, 220, 255), lw=2)
    draw_box(SB_PANEL_BOX_UV["p1_pips"], "P1 PIPS", (0, 255, 120), lw=2)
    draw_box(SB_PANEL_BOX_UV["p2_pips"], "P2 PIPS", (0, 255, 120), lw=2)
    draw_btn(*SB_PANEL_CLICK_UV["target_prev"], "<TGT", (0, 220, 255), r=12)
    draw_btn(*SB_PANEL_CLICK_UV["target_next"], "TGT>", (0, 220, 255), r=12)
    draw_btn(*SB_PANEL_CLICK_UV["upg_p1"], "UPG P1", (80, 255, 80), r=20)
    draw_btn(*SB_PANEL_CLICK_UV["upg_p2"], "UPG P2", (80, 255, 80), r=20)

    # 4. Candidate Offside spots on the mirrored right pitch
    role_colors = {
        "dart_trip": (0, 255, 255),   # Yellow-cyan
        "dart_jugg": (60, 140, 255),  # Bright orange
        "ace_ods": (255, 80, 255),    # Magenta
    }
    # Custom non-overlapping label offsets (dx, dy) in screen pixels for the 10 candidate spots
    label_offsets: Dict[str, Tuple[int, int]] = {
        "ace_oracle_1": (-120, -24),
        "trip_oracle_1": (18, -14),
        "ace_oracle_2": (-195, 16),
        "trip_oracle_3": (18, 22),
        "ace_old_passive": (-205, 10),
        "trip_oracle_2": (18, 8),
        "jugg_oracle_1": (-60, -20),
        "jugg_oracle_2": (14, -14),
        "jugg_old_passive": (14, 18),
        "trip_median": (-95, 28),
    }
    scale_x = (rx1 - rx0) / MAP_WIDTH
    for idx, sp in enumerate(spots):
        px, py = can_to_px(sp.x, sp.y)
        col = role_colors.get(sp.role, (255, 255, 255))
        # Draw footprint circle (dart=8px, ace=18px) + subtle range/circle ring for top #1 spots
        fp_r = max(6, int(round((18.0 if sp.tower_key == "ace" else 8.0) * scale_x)))
        cv2.circle(vis, (px, py), fp_r, col, 3 if not sp.is_anchor else 2, cv2.LINE_AA)
        if sp.spot_id.endswith("_1"):
            rr = int(round((88.0 if sp.tower_key == "ace" else 129.0) * scale_x))
            cv2.circle(vis, (px, py), rr, col, 1, cv2.LINE_AA)
        marker = cv2.MARKER_TILTED_CROSS if sp.is_anchor else cv2.MARKER_CROSS
        cv2.drawMarker(vis, (px, py), (255, 255, 255), marker, 14, 2)
        tag = f"{sp.spot_id} ({int(sp.x)},{int(sp.y)})"
        dx, dy = label_offsets.get(sp.spot_id, (-60, -14 if idx % 2 == 0 else 24))
        tx = min(rx1 - 220, max(rx0 + 6, px + dx))
        ty = min(ry1 - 10, max(ry0 + 24, py + dy))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)

    # Legend banner at top-left
    legend = (
        "SANDBOX UI + OFFSIDE SPOT OVERLAY (READ-ONLY) | "
        "Cyan=dart_trip(0-3)  Orange=dart_jugg(4-2)  Magenta=ace_ods(1-3)  X=anchor"
    )
    cv2.rectangle(vis, (10, 8), (min(w - 10, 1520), 42), (18, 18, 18), -1)
    cv2.putText(vis, legend, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    return out_path


# =============================================================================
# Live Sandbox Mode Spot Verification Runner (gated strictly behind --run)
# =============================================================================

class SandboxSpotVerifier:
    """Safe, kill-switch-guarded live BTDB1 Sandbox Mode spot verifier."""

    def __init__(
        self,
        cap: WindowCapture,
        executor: LiveExecutor,
        reader: SandboxPanelReader,
        hover_verify: bool = True,
        micro_target_interval_s: float = 3.0,
        micro_ace_interval_s: float = 0.45,
        out_dir: Path = OUT_DIR,
    ) -> None:
        self.cap = cap
        self.executor = executor
        self.reader = reader
        self.hover_verify = hover_verify
        self.micro_target_interval_s = micro_target_interval_s
        self.micro_ace_interval_s = micro_ace_interval_s
        self.out_dir = out_dir
        self.crops_dir = out_dir / "live_crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.clean_bg: Optional[np.ndarray] = None
        self.bg_pad: Optional[np.ndarray] = None
        self._hover_r_can = 32
        yy, xx = np.ogrid[-32:33, -32:33]
        self._hover_ring_mask = (xx * xx + yy * yy >= 18 * 18) & (xx * xx + yy * yy <= 30 * 30)

    def _grab_verified_sandbox(self) -> Tuple[np.ndarray, ClientRect]:
        self.executor._guard()
        fr, rc = self.cap.grab()
        if fr is None or rc is None:
            raise RuntimeError("Bloons TD Battles window not found or minimized!")
        if not _is_sandbox_ingame(fr):
            raise RuntimeError(
                "SAFETY ABORT: Bloons TD Battles is NOT in Sandbox Mode! "
                "Refusing to send any input outside Sandbox Mode."
            )
        return fr, rc

    def _click_uv(self, rect: ClientRect, uv: Tuple[float, float], settle_s: float = 0.08, right: bool = False) -> None:
        self.executor._guard()
        if not rect.is_foreground:
            user32.SetForegroundWindow(rect.hwnd)
            time.sleep(0.06)
        sx, sy = rect.uv_to_screen(uv[0], uv[1])
        self.executor._click(sx, sy, right=right)
        if settle_s > 0:
            time.sleep(settle_s)

    def _click_canonical(self, rect: ClientRect, cx: float, cy: float, settle_s: float = 0.08) -> None:
        self.executor._guard()
        sx, sy = rp_canonical_to_screen(rect, cx, cy)
        self.executor._click(sx, sy, right=False)
        if settle_s > 0:
            time.sleep(settle_s)

    def _ensure_tab(self, desired: str) -> ClientRect:
        for _ in range(5):
            fr, rc = self._grab_verified_sandbox()
            if _current_left_tab(fr) == desired:
                return rc
            self._click_uv(rc, SB_CTRL_UV["tab_toggle"], settle_s=0.30)
        fr, rc = self._grab_verified_sandbox()
        if _current_left_tab(fr) != desired:
            raise RuntimeError(f"Failed to switch Sandbox left panel to {desired!r}")
        return rc

    def _ensure_towers_page1(self) -> ClientRect:
        rc = self._ensure_tab("towers")
        fr, rc = self._grab_verified_sandbox()
        h, w = fr.shape[:2]
        # On Page 2, the left arrow at (0.172, 0.210) is bright sky-blue; on Page 1 it's dark navy.
        left_arrow = fr[int(0.185 * h) : int(0.235 * h), int(0.164 * w) : int(0.182 * w)]
        if left_arrow.size > 0:
            mb, _, mr = left_arrow.mean(axis=(0, 1))
            if mb > 150 and mb > mr + 25:
                self._click_uv(rc, SB_TOWER_UV["page_prev"], settle_s=0.25)
        return rc

    def _cancel_held_and_deselect(self, rect: ClientRect) -> None:
        self.executor._guard()
        self.executor._send_key(VK_CODES["esc"], hold_s=0.03)
        time.sleep(0.04)
        self._click_uv(rect, SB_CTRL_UV["neutral_wall"], settle_s=0.05, right=True)
        self._click_uv(rect, SB_CTRL_UV["neutral_wall"], settle_s=0.05, right=False)

    def clear_field(self) -> ClientRect:
        _, rc = self._grab_verified_sandbox()
        self._cancel_held_and_deselect(rc)
        self._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.18)
        self._click_uv(rc, SB_CTRL_UV["clear_towers"], settle_s=0.18)
        self._click_uv(rc, SB_CTRL_UV["reset_cooldowns"], settle_s=0.12)
        return rc

    def capture_clean_background(self, n_frames: int = 6) -> None:
        self.clear_field()
        frames = []
        for _ in range(n_frames):
            fr, _ = self._grab_verified_sandbox()
            frames.append(crop_right_pitch_flipped(fr))
            time.sleep(0.04)
        self.clean_bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
        r = self._hover_r_can
        self.bg_pad = cv2.copyMakeBorder(self.clean_bg, r, r, r, r, cv2.BORDER_REPLICATE)

    def _hover_verify_spot(self, rect: ClientRect, cx: float, cy: float) -> Tuple[float, float]:
        """Optional small 2px spiral hover check so placed tower never silently fails on a 1px edge."""
        if not self.hover_verify or self.bg_pad is None:
            return cx, cy
        u0, v0, u1, v1 = RIGHT_PITCH_UV
        scale_x = ((u1 - u0) * rect.width) / MAP_WIDTH
        scale_y = ((v1 - v0) * rect.height) / MAP_HEIGHT
        r_can = self._hover_r_can
        patch_sz = 2 * r_can + 1
        half_sw = max(4, int(round(r_can * scale_x)))
        half_sh = max(4, int(round(r_can * scale_y)))

        spiral = (
            (0.0, 0.0),
            (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0),
            (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0),
            (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0),
        )
        for dx, dy in spiral:
            self.executor._guard()
            tx = float(np.clip(cx + dx, 12.0, MAP_WIDTH - 12.0))
            ty = float(np.clip(cy + dy, 26.0, MAP_HEIGHT - 12.0))
            sx, sy = rp_canonical_to_screen(rect, tx, ty)
            self.executor._move(sx, sy)
            time.sleep(0.045)
            mon = {
                "left": sx - half_sw,
                "top": sy - half_sh,
                "width": 2 * half_sw + 1,
                "height": 2 * half_sh + 1,
            }
            raw = self.cap._sct.grab(mon)
            sub_bgr = cv2.flip(np.asarray(raw, dtype=np.uint8)[:, :, :3], 1)
            patch = cv2.resize(sub_bgr, (patch_sz, patch_sz), interpolation=cv2.INTER_LINEAR)
            itx, ity = int(round(tx)), int(round(ty))
            bg_p = self.bg_pad[ity : ity + patch_sz, itx : itx + patch_sz]
            st = classify_hover_ring(patch, bg_p, self._hover_ring_mask)
            if st == "legal":
                return tx, ty
            if st == "none":
                return cx, cy
        raise RuntimeError(f"Hover-verify stayed BLOCKED at canonical ({cx}, {cy}) across spiral!")

    def place_and_upgrade(self, spot: SpotCandidate) -> Tuple[Tuple[float, float], ClientRect]:
        px, py = spot.x, spot.y
        rc: Optional[ClientRect] = None
        selected = False
        for place_try in range(3):
            if place_try > 0:
                print(f"  [RETRY] Re-attempting placement of {spot.spot_id} (attempt {place_try + 1}/3)...", flush=True)
                self.clear_field()
                time.sleep(0.18)
            rc = self._ensure_towers_page1()
            self._cancel_held_and_deselect(rc)
            time.sleep(0.08)
            # Pick up tower from Sandbox Page 1
            self._click_uv(rc, SB_TOWER_UV[spot.tower_key], settle_s=0.22)
            px, py = self._hover_verify_spot(rc, spot.x, spot.y)
            self._click_canonical(rc, px, py, settle_s=0.18)
            self._cancel_held_and_deselect(rc)

            # Select placed tower and verify bottom upgrade panel appears
            for _ in range(4):
                self._click_canonical(rc, px, py, settle_s=0.18)
                fr, rc = self._grab_verified_sandbox()
                if self.reader.is_tower_selected(fr):
                    selected = True
                    break
                time.sleep(0.08)
            if selected:
                break
        if not selected or rc is None:
            raise RuntimeError(f"Placed tower {spot.spot_id} at ({px:.1f},{py:.1f}) could not be selected!")

        expected_sell_map = {
            ("dart", 0, 3): 788,
            ("dart", 4, 2): 2528,
            ("ace", 1, 3): 4160,
        }
        exp_sell = expected_sell_map.get((spot.tower_key, spot.path1, spot.path2))

        for upg_try in range(2):
            # Upgrade Path 1 then Path 2 via exact bottom-panel green cards
            for _ in range(spot.path1):
                self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p1"], settle_s=0.14)
            for _ in range(spot.path2):
                self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p2"], settle_s=0.14)
            time.sleep(0.16)
            fr, rc = self._grab_verified_sandbox()
            got_sell = self.reader.read_sell_price(fr)
            if exp_sell is None or got_sell == exp_sell:
                return (px, py), rc
            if got_sell is not None and got_sell < exp_sell:
                # Missing 1 tier click; top up carefully using green pips without ever overshooting
                p1_got = self.reader.count_green_pips(fr, 0)
                p2_got = self.reader.count_green_pips(fr, 1)
                for _ in range(max(0, spot.path1 - p1_got)):
                    self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p1"], settle_s=0.16)
                for _ in range(max(0, spot.path2 - p2_got)):
                    self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p2"], settle_s=0.16)
                time.sleep(0.16)
                fr, rc = self._grab_verified_sandbox()
                got_sell = self.reader.read_sell_price(fr)
                if got_sell == exp_sell:
                    return (px, py), rc
            print(
                f"  [UPG-RETRY] {spot.spot_id} got Sell=${got_sell} (expected ${exp_sell}); clearing & re-placing...",
                flush=True,
            )
            self.clear_field()
            time.sleep(0.18)
            rc = self._ensure_towers_page1()
            self._cancel_held_and_deselect(rc)
            self._click_uv(rc, SB_TOWER_UV[spot.tower_key], settle_s=0.22)
            px, py = self._hover_verify_spot(rc, spot.x, spot.y)
            self._click_canonical(rc, px, py, settle_s=0.18)
            self._cancel_held_and_deselect(rc)
            self._click_canonical(rc, px, py, settle_s=0.18)
        return (px, py), rc

    def ensure_selected(self, rect: ClientRect, px: float, py: float) -> Tuple[np.ndarray, ClientRect]:
        fr, rc = self._grab_verified_sandbox()
        if not self.reader.is_tower_selected(fr):
            self._click_canonical(rc, px, py, settle_s=0.12)
            fr, rc = self._grab_verified_sandbox()
        return fr, rc

    def set_target_mode(self, px: float, py: float, desired_key: str, tower_key: str = "dart") -> str:
        """Cycle the bottom Target / Flight Path bar until verified match for `desired_key`."""
        _, rc = self._grab_verified_sandbox()
        fr, rc = self.ensure_selected(rc, px, py)
        for _ in range(6):
            raw = self.reader.read_target_label(fr, tower_key=tower_key)
            cur = self.reader.canonicalize_target_mode(raw)
            if cur == desired_key:
                return raw
            self._click_uv(rc, SB_PANEL_CLICK_UV["target_next"], settle_s=0.16)
            fr, rc = self.ensure_selected(rc, px, py)
        return self.reader.read_target_label(fr, tower_key=tower_key)

    def _pitch_activity_score(self, frame_bgr: np.ndarray, exclude_xy: Tuple[float, float], exclude_r: float = 42.0) -> float:
        """Fraction of non-tower pitch pixels differing from clean_bg (tracks active bloons/projectiles)."""
        if self.clean_bg is None:
            return 1.0
        rp = crop_right_pitch_flipped(frame_bgr)
        diff = cv2.absdiff(rp, self.clean_bg).max(axis=2)
        diff[:26, :] = 0
        diff[-8:, :] = 0
        cv2.circle(diff, (int(round(exclude_xy[0])), int(round(exclude_xy[1]))), int(exclude_r), 0, -1)
        return float(np.mean(diff > 34))

    def run_single_test(self, spot: SpotCandidate, mode: str, repeat_idx: int) -> SpotRunResult:
        stream = ROLE_STREAMS[spot.role]
        t_start = time.perf_counter()

        # 1. Clean field, place & upgrade tower
        self.clear_field()
        (px, py), rc = self.place_and_upgrade(spot)

        # 2. Set initial target / Ace flight path
        init_map = {
            "static_first": "first",
            "static_close": "close",
            "static_last": "last",
            "static_strong": "strong",
            "static_circle": "circle",
            "static_figinf": "figinf",
            "static_fig8": "fig8",
            "micro_target": "close" if spot.role == "dart_trip" else "last",
            "micro_path": "figinf",
        }
        desired_init = init_map[mode]
        target_start_ocr = self.set_target_mode(px, py, desired_init, tower_key=spot.tower_key)

        # 3. Switch left panel to Bloons tab and verify tower remains selected
        rc = self._ensure_tab("bloons")
        self.ensure_selected(rc, px, py)

        # 4. Burst continuous bloon stream while interleaving micro (if micro mode)
        switches = 0
        last_micro_t = time.perf_counter()
        micro_toggle_dir = True
        send_t0 = time.perf_counter()
        for i in range(stream.total_bloons):
            self.executor._guard()
            bkey = stream.pattern[i % len(stream.pattern)]
            self._click_uv(rc, SB_BLOON_UV[bkey], settle_s=0.0)
            target_next_t = send_t0 + (i + 1) * stream.send_interval_s
            while time.perf_counter() < target_next_t:
                self.executor._guard()
                now = time.perf_counter()
                if mode == "micro_path" and (now - last_micro_t) >= self.micro_ace_interval_s:
                    # Oscillate between adjacent Ace paths (FigInf <-> Fig8) to lock plane near dense lanes
                    btn = SB_PANEL_CLICK_UV["target_next"] if micro_toggle_dir else SB_PANEL_CLICK_UV["target_prev"]
                    self._click_uv(rc, btn, settle_s=0.02)
                    micro_toggle_dir = not micro_toggle_dir
                    switches += 1
                    last_micro_t = now
                elif mode == "micro_target" and (now - last_micro_t) >= self.micro_target_interval_s:
                    self._click_uv(rc, SB_PANEL_CLICK_UV["target_next"], settle_s=0.02)
                    switches += 1
                    last_micro_t = now
                time.sleep(0.015)

        # 5. Track wave traversal: keep running active micro & wait until pops stabilize / pitch clears
        fr, rc = self.ensure_selected(rc, px, py)
        wait_t0 = time.perf_counter()
        last_pops: Optional[int] = None
        stable_since = time.perf_counter()
        last_poll_t = 0.0

        while (time.perf_counter() - wait_t0) < stream.settle_timeout_s:
            self.executor._guard()
            now = time.perf_counter()

            # Active micro while bloons are traversing the track
            if mode == "micro_path" and (now - last_micro_t) >= self.micro_ace_interval_s:
                fr, rc = self.ensure_selected(rc, px, py)
                btn = SB_PANEL_CLICK_UV["target_next"] if micro_toggle_dir else SB_PANEL_CLICK_UV["target_prev"]
                self._click_uv(rc, btn, settle_s=0.02)
                micro_toggle_dir = not micro_toggle_dir
                switches += 1
                last_micro_t = now
            elif mode == "micro_target" and (now - last_micro_t) >= self.micro_target_interval_s:
                fr, rc = self.ensure_selected(rc, px, py)
                self._click_uv(rc, SB_PANEL_CLICK_UV["target_next"], settle_s=0.02)
                switches += 1
                last_micro_t = now

            # Poll pop count + pitch activity every 0.45s
            if (now - last_poll_t) >= 0.45:
                last_poll_t = now
                fr, rc = self.ensure_selected(rc, px, py)
                cur_pops, _, _ = self.reader.read_pops(fr)
                act = self._pitch_activity_score(fr, (px, py), exclude_r=52.0 if spot.tower_key == "ace" else 36.0)
                if cur_pops is not None and cur_pops == last_pops:
                    # Wait at least 3.0s after last pop increase (or 2.0s if pitch is already quiet)
                    need_s = 2.0 if act < 0.006 else 3.5
                    if (now - wait_t0) >= 6.0 and (now - stable_since) >= need_s:
                        break
                else:
                    last_pops = cur_pops
                    stable_since = now
            time.sleep(0.03)

        # 6. Take final 3-frame majority/max pop-count reading + save auditable cropped inspector screenshot
        fr, rc = self.ensure_selected(rc, px, py)
        readings: List[Tuple[Optional[int], str, float]] = []
        final_frame = fr
        for _ in range(3):
            f_i, _ = self._grab_verified_sandbox()
            readings.append(self.reader.read_pops(f_i))
            final_frame = f_i
            time.sleep(0.08)

        valid_vals = [r for r in readings if r[0] is not None]
        if valid_vals:
            # Prefer highest-confidence reading matching the maximum observed pop count
            max_p = max(r[0] for r in valid_vals if r[0] is not None)
            best = max((r for r in valid_vals if r[0] == max_p), key=lambda z: z[2])
            pops_val, pops_raw, pops_conf = best
        else:
            pops_val, pops_raw, pops_conf = None, "", 0.0

        target_end_ocr = self.reader.read_target_label(final_frame, tower_key=spot.tower_key)

        crop_name = f"{spot.role}__{spot.spot_id}__{mode}__r{repeat_idx}.png"
        crop_path = self.crops_dir / crop_name
        insp = self.reader.crop_uv(final_frame, SB_PANEL_BOX_UV["inspector_left"])
        cv2.imwrite(str(crop_path), insp)

        # Clean up bloons + tower immediately after recording
        self.clear_field()

        elapsed_s = time.perf_counter() - t_start
        res = SpotRunResult(
            role=spot.role,
            spot_id=spot.spot_id,
            label=spot.label,
            canonical_xy=(spot.x, spot.y),
            placed_xy=(round(px, 1), round(py, 1)),
            upgrade=f"{spot.path1}-{spot.path2}",
            mode=mode,
            stream_name=stream.name,
            repeat_idx=repeat_idx,
            pops=pops_val,
            pops_raw_ocr=pops_raw,
            pops_conf=round(pops_conf, 3),
            target_start_ocr=target_start_ocr,
            target_end_ocr=target_end_ocr,
            switches_executed=switches,
            elapsed_s=round(elapsed_s, 2),
            crop_path=str(crop_path),
        )
        print(
            f"[LIVE] {spot.role:9s} | {spot.spot_id:17s} ({int(spot.x):3d},{int(spot.y):3d}) | "
            f"{mode:14s} | r{repeat_idx} | pops={str(pops_val):>6s} (conf={pops_conf:.2f}, raw={pops_raw!r}) | "
            f"sw={switches:2d} | {elapsed_s:.1f}s",
            flush=True,
        )
        return res


def write_results_report(results: List[SpotRunResult], out_dir: Path) -> Tuple[Path, Path]:
    json_path = out_dir / "sandbox_live_results.json"
    md_path = out_dir / "sandbox_live_results.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    lines = [
        "# Live BTDB1 v6.24 Sandbox Mode — Offside Oracle Spot Verification",
        "",
        "| Role | Spot | Canonical `(x,y)` | Upg | Mode | Pops | OCR Conf | Switches | Inspector Crop |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for r in results:
        p_str = str(r.pops) if r.pops is not None else "OCR_ERR"
        crop_rel = Path(r.crop_path).name
        lines.append(
            f"| `{r.role}` | `{r.spot_id}` ({r.label}) | `({int(r.canonical_xy[0])},{int(r.canonical_xy[1])})` | "
            f"`{r.upgrade}` | `{r.mode}` | **{p_str}** | {r.pops_conf:.2f} | {r.switches_executed} | `{crop_rel}` |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Live BTDB1 Sandbox Mode Offside spot verifier")
    parser.add_argument(
        "--overlay-only",
        action="store_true",
        help="Read-only mode: capture screenshot and render coordinate overlay (zero mouse/keyboard input).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute live Sandbox verification clicks (hands off mouse; F9 or top-left corner aborts).",
    )
    parser.add_argument(
        "--self-test-ocr",
        action="store_true",
        help="Run offline pop-count OCR accuracy self-test against calibration/debug_sb_*.png.",
    )
    parser.add_argument(
        "--roles",
        type=str,
        default="dart_trip,dart_jugg,ace_ods",
        help="Comma-separated roles to verify (dart_trip,dart_jugg,ace_ods).",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Number of repeats per (spot, mode).")
    parser.add_argument(
        "--no-hover-verify",
        action="store_true",
        help="Disable 2px spiral hover-ring check before placing towers.",
    )
    parser.add_argument("--micro-target-s", type=float, default=3.0, help="Dart target-switch cadence in seconds.")
    parser.add_argument("--micro-ace-s", type=float, default=0.45, help="Ace path-switch cadence in seconds.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load existing sandbox_live_results.json and skip already-completed (role, spot_id, mode, repeat_idx) runs.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reader = SandboxPanelReader()

    if args.self_test_ocr:
        ok = run_ocr_self_test(reader)
        if not ok:
            print("[WARN] OCR self-test had failures!", flush=True)

    # Always begin with a read-only screenshot of the live window
    cap = WindowCapture()
    try:
        frame, rect = cap.grab()
        if frame is None or rect is None:
            print("[ERROR] Bloons TD Battles window not found or minimized!", flush=True)
            return 2

        init_path = OUT_DIR / "sandbox_initial_screen.png"
        cv2.imwrite(str(init_path), frame)
        status = verify_offside_sandbox_screen(frame)
        print(f"[SCREEN] Captured {init_path} ({rect.width}x{rect.height}, fg={rect.is_foreground})", flush=True)
        print(f"[SCREEN] State: {json.dumps(status)}", flush=True)

        wanted_roles = {r.strip() for r in args.roles.split(",") if r.strip()}
        spots = [s for s in CANDIDATE_SPOTS if s.role in wanted_roles]

        overlay_path = OUT_DIR / "sandbox_ui_overlay.png"
        render_sandbox_ui_overlay(frame, overlay_path, spots=spots)
        print(f"[OVERLAY] Saved {overlay_path} ({len(spots)} spots plotted)", flush=True)

        if not args.run or args.overlay_only:
            print(
                "[READY] Read-only check complete (ZERO mouse/keyboard input sent). "
                "Re-run with `--run` when hands are off mouse!",
                flush=True,
            )
            return 0

        if not status["is_offside_sandbox"]:
            print(
                "[ABORT] Current screen is NOT verified Offside Sandbox Mode! "
                "Please open Offside in Sandbox Mode first.",
                flush=True,
            )
            return 3

        print("[LIVE] Starting live Sandbox verification in 2.0s (F9 or top-left corner aborts)...", flush=True)
        time.sleep(2.0)

        executor = LiveExecutor(dry_run=False, click_delay_s=0.025, player_side="right")
        verifier = SandboxSpotVerifier(
            cap=cap,
            executor=executor,
            reader=reader,
            hover_verify=not args.no_hover_verify,
            micro_target_interval_s=args.micro_target_s,
            micro_ace_interval_s=args.micro_ace_s,
            out_dir=OUT_DIR,
        )
        verifier.capture_clean_background()

        results: List[SpotRunResult] = []
        done_keys = set()
        prev_json = OUT_DIR / "sandbox_live_results.json"
        if args.resume and prev_json.exists():
            try:
                raw_prev = json.loads(prev_json.read_text(encoding="utf-8"))
                for item in raw_prev:
                    item["canonical_xy"] = tuple(item["canonical_xy"])
                    item["placed_xy"] = tuple(item["placed_xy"])
                    r_obj = SpotRunResult(**item)
                    results.append(r_obj)
                    done_keys.add((r_obj.role, r_obj.spot_id, r_obj.mode, r_obj.repeat_idx))
                print(f"[RESUME] Loaded {len(results)} completed runs from {prev_json}", flush=True)
            except Exception as exc:
                print(f"[RESUME] Warning: failed to load {prev_json}: {exc}", flush=True)

        try:
            for sp in spots:
                for mode in ROLE_MODES[sp.role]:
                    for rep in range(args.repeats):
                        key = (sp.role, sp.spot_id, mode, rep)
                        if key in done_keys:
                            print(f"[SKIP] Already completed {key}", flush=True)
                            continue
                        res = verifier.run_single_test(sp, mode, rep)
                        results.append(res)
                        done_keys.add(key)
                        write_results_report(results, OUT_DIR)
        except KillSwitchTriggered as exc:
            print(f"\n[KILL-SWITCH] {exc} — saving partial results ({len(results)} runs).", flush=True)
        finally:
            if results:
                jp, mp = write_results_report(results, OUT_DIR)
                print(f"[REPORT] Wrote {jp} and {mp}", flush=True)
        return 0
    finally:
        cap.close()


if __name__ == "__main__":
    raise SystemExit(main())
