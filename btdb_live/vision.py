"""
Fast computer-vision & OCR pipeline for BTDB1 Offside (Steam/PC).

Extracts:
  1. HUD scalars via RapidOCR on tight calibrated crops (cash, eco, lives, round, timer, mode).
  2. Exact 16-bucket x 6-feature track bloon histograms via background subtraction against
     `calibration/offside_left.png` restricted to the empirically fitted Offside track corridor.
  3. Mirrored right-half opponent tower detections (in Private Battle mode only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .config import (
    BLOON_IS_MOAB,
    BLOON_MOAB_HP,
    BLOON_NAMES,
    BLOON_RBE,
    BUCKET_FEAT_DIM,
    CALIB_DIR,
    HUD_UV,
    HUD_UV_RIGHT_LIVES,
    LEFT_PITCH_UV,
    LiveGameSpecs,
    MAP_HEIGHT,
    MAP_WIDTH,
    RIGHT_PITCH_UV,
    TRACK_BUCKETS,
)
from .map_loader import _resolve_bg_path, build_hud_free_mask


_INT_RE = re.compile(r"\d+")
_TIME_RE = re.compile(r"(\d{1,2})\s*[:;.]\s*(\d{2})")
_TIME_4DIG_RE = re.compile(r"(?<!\d)(\d{2})(\d{2})(?!\d)")


@dataclass
class HudReading:
    lives_p0: Optional[int] = None
    lives_p1: Optional[int] = None
    round_num: Optional[int] = None
    in_pregame: bool = False
    timer_s: Optional[float] = None
    cash: Optional[float] = None
    eco: Optional[float] = None
    is_practice_mode: Optional[bool] = None
    match_outcome: Optional[str] = None
    raw_texts: dict = field(default_factory=dict)


@dataclass
class DetectedBloon:
    x: float
    y: float
    track_frac: float
    bucket: int
    kind: int
    count_est: float
    area: float
    camo: bool = False
    regrow: bool = False
    lane_idx: int = 0
    track_id: int = 0
    is_sent: bool = False
    moab_hp_override: Optional[float] = None


@dataclass
class DetectedOppTower:
    kind: int        # 0=Dart, 1=Farm, 2=Ace
    x: float
    y: float
    path1: int = 0
    path2: int = 0
    obs_slot: int = -1
    plane_x: Optional[float] = None
    plane_y: Optional[float] = None
    smfc_active: bool = False


def map_has_same_paths(map_profile: Any) -> bool:
    """
    Return True iff the map's AI and Sent paths are identical (`BattleMap::same_paths` in
    `crates/btdb-sim/src/map.rs`). Respects an explicit `map_profile.same_paths` attribute
    when present, otherwise compares `ai_paths` vs `sent_paths` elementwise.
    """
    if map_profile is None:
        return False
    explicit = getattr(map_profile, "same_paths", None)
    if explicit is not None:
        return bool(explicit)
    ai_paths = getattr(map_profile, "ai_paths", None) or []
    sent_paths = getattr(map_profile, "sent_paths", None) or []
    if not ai_paths or not sent_paths or len(ai_paths) != len(sent_paths):
        return False
    for a, s in zip(ai_paths, sent_paths):
        a_arr = np.asarray(a, dtype=np.float32)
        s_arr = np.asarray(s, dtype=np.float32)
        if a_arr.shape != s_arr.shape or not np.allclose(a_arr, s_arr, atol=1.0):
            return False
    return True


def _count_unique_ai_lanes(map_profile: Any) -> int:
    """Count deduplicated AI lanes matching `OffsideVision.set_map_profile` lane indexing."""
    if map_profile is None:
        return 1
    seen: List[np.ndarray] = []
    for wp in getattr(map_profile, "ai_paths", None) or []:
        arr = np.asarray(wp, dtype=np.float32)
        if len(arr) < 2:
            continue
        if any(arr.shape == prev.shape and np.allclose(arr, prev, atol=1.0) for prev in seen):
            continue
        seen.append(arr)
    return len(seen)


def _max_natural_ai_kind_for_round(round_num: int) -> int:
    """
    Conservative upper bound on natural AI bloon kind (0..13) for `round_num` from `data/rounds.toml`
    (with +1 round lag safety where natural AI escalates, so popped AI children are never mis-tagged).
    """
    r = max(1, int(round_num))
    if r <= 1:
        return 0   # Red
    if r <= 3:
        return 1   # Blue
    if r <= 5:
        return 2   # Green
    if r <= 7:
        return 3   # Yellow
    if r <= 15:
        return 4   # Pink (natural AI has NO Black/White/Lead/Zebra/Rainbow on R8..R15!)
    if r <= 17:
        return 8   # Zebra (R16 Zebra, R17 Yellow Camo; keep Zebra for R16->R17 carryover)
    if r <= 21:
        return 9   # Rainbow (R18..R21; NO natural Ceramics/MOABs/BFBs!)
    if r <= 26:
        return 10  # Ceramic (R22..R26; NO natural MOABs/BFBs/ZOMGs!)
    if r <= 32:
        return 11  # MOAB (R27..R32; first natural BFB is R33!)
    if r <= 42:
        return 12  # BFB (R33..R42; first natural ZOMG is R43!)
    return 13      # ZOMG (R43+)


def _is_conservative_shared_path_sent(b: DetectedBloon, round_num: int) -> bool:
    """
    Conservatively classify a bloon as player-sent on shared/overlapping tracks without
    false-triggering on natural AI rounds (`data/rounds.toml`).
    """
    r = max(1, int(round_num))
    k = int(b.kind)
    # 1. Bloon tier strictly above any natural AI bloon legal on this round (or its popped children)
    if k > _max_natural_ai_kind_for_round(r):
        return True
    # 2. Camo bloons when natural AI has no camo for that round/kind
    if b.camo:
        if r < 12:
            return True
        # Natural AI camos (`data/rounds.toml`):
        #   R12 Green(2), R17 Yellow(3), R19 White(6) [pops->Pink(4)], R24/R27 Pink(4), R30 Lead(7) [pops->Black(5)]
        if k >= 8:  # Camo Zebra / Rainbow / Ceramic / Blimp never spawn as natural AI
            return True
        if k == 7 and r < 30:  # Natural R30 spawns 28 Camo Leads!
            return True
        if k in (5, 6) and r < 19:
            return True
        if k == 4 and r < 19:
            return True
        if k == 3 and r < 17:
            return True
    # 3. Regrow bloons when natural AI has no regrow for that round/kind
    if b.regrow:
        if r < 9:
            return True
        # Natural AI regrows (`data/rounds.toml`):
        #   R9/R10/R13 Yellow(3), R15 Pink(4), R16/R31 Zebra(8), R25/R26/R40 Rainbow(9), R35 Ceramic(10)
        if k >= 11:
            return True
        if k == 10 and r < 35:
            return True
        if k == 9 and r < 25:
            return True
        if k in (5, 6, 7, 8) and r < 16:
            return True
        if k == 4 and r < 15:
            return True
    return False


def split_ai_vs_sent_bloons(
    bloons: Sequence[DetectedBloon],
    map_profile: Any,
    round_num: int,
) -> Tuple[List[DetectedBloon], List[DetectedBloon]]:
    """
    Partition detected bloons on one half-field into disjoint `(ai_bloons, sent_bloons)` lists
    with zero double-counting:
      - Bloons explicitly marked `is_sent=True` go to `sent_bloons`.
      - On split-path maps (`not map_has_same_paths(map_profile)`), bloons projected onto a
        sent-only lane (`lane_idx >= n_ai_lanes`) go to `sent_bloons`.
      - On shared-path maps (or overlapping reverse-geometry tracks where `lane_idx < n_ai_lanes`),
        out-of-round / non-AI Camo / non-AI Regrow / early-blimp rush bloons are conservatively
        assigned to `sent_bloons`.
    """
    ai_bloons: List[DetectedBloon] = []
    sent_bloons: List[DetectedBloon] = []
    if not bloons:
        return ai_bloons, sent_bloons

    same_paths = map_has_same_paths(map_profile)
    n_ai_lanes = _count_unique_ai_lanes(map_profile)

    for b in bloons:
        if bool(getattr(b, "is_sent", False)):
            sent_bloons.append(b)
        elif (not same_paths) and n_ai_lanes > 0 and int(b.lane_idx) >= n_ai_lanes:
            sent_bloons.append(b)
        elif _is_conservative_shared_path_sent(b, round_num):
            sent_bloons.append(b)
        else:
            ai_bloons.append(b)
    return ai_bloons, sent_bloons


def build_bloon_hist(bloons: Sequence[DetectedBloon]) -> np.ndarray:
    """
    Build exact `(96,)` float32 16-bucket x 6-feature track histogram matching
    `OffsideVision.extract_bloons` and `crates/btdb-sim/src/obs.rs`.
    """
    hist = np.zeros((TRACK_BUCKETS * BUCKET_FEAT_DIM,), dtype=np.float32)
    if not bloons:
        return hist
    rbe = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    counts = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    max_layer = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    camo_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    regrow_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    moab_hp = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    inv_bloon_kinds = 1.0 / float(len(BLOON_NAMES))

    for b in bloons:
        b_idx = max(0, min(TRACK_BUCKETS - 1, int(b.bucket)))
        kind = max(0, min(len(BLOON_NAMES) - 1, int(b.kind)))
        cnt_est = float(max(0.0, b.count_est))
        if cnt_est <= 0.0:
            continue
        rbe[b_idx] += BLOON_RBE[kind] * cnt_est
        counts[b_idx] += cnt_est
        layer_norm = (kind + 1.0) * inv_bloon_kinds
        if layer_norm > max_layer[b_idx]:
            max_layer[b_idx] = layer_norm
        if b.camo:
            camo_cnt[b_idx] += cnt_est
        if b.regrow:
            regrow_cnt[b_idx] += cnt_est
        if BLOON_IS_MOAB[kind]:
            hp = float(b.moab_hp_override) if b.moab_hp_override is not None else (BLOON_MOAB_HP[kind] * cnt_est)
            moab_hp[b_idx] += hp / 4000.0

    for idx in range(TRACK_BUCKETS):
        c = float(counts[idx])
        if c > 0.0:
            base = idx * BUCKET_FEAT_DIM
            inv_c = 1.0 / c
            hist[base] = float(np.log(rbe[idx] + 1.0)) * 0.1
            hist[base + 1] = float(np.log(c + 1.0)) * 0.2
            hist[base + 2] = float(max_layer[idx])
            hist[base + 3] = float(camo_cnt[idx] * inv_c)
            hist[base + 4] = float(regrow_cnt[idx] * inv_c)
            hist[base + 5] = float(min(5.0, moab_hp[idx]))
    return hist


def _crop_uv(frame: np.ndarray, uv: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 1, int(round(uv[0] * w))))
    y0 = max(0, min(h - 1, int(round(uv[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(uv[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(uv[3] * h))))
    return frame[y0:y1, x0:x1]


def _compute_camo_texture_features(roi_hsv: np.ndarray, roi_mask: np.ndarray) -> Tuple[float, float]:
    """
    Compute interior camo blotch texture features for both multi-hue Rainbow blobs and
    R11+ monochrome colored Camo bloons (Red, Blue, Green, Yellow, Pink):
      - `camo_patch_frac`: fraction of interior foreground pixels darkened (`V < 110`)
        or desaturated (`S < 95`), characteristic of BTDB1's dark/muted camo blotches.
      - `v_hf_std`: local high-frequency luminance RMS residual against a 5x5 masked
        neighborhood mean, separating mottled camo splotches from smooth bloon skins
        and glossy specular reflections.
    Erodes the 1px contour rim when interior has >= 16 pixels so normal bloon outlines
    never trigger false-positive camo on plain bloons.
    """
    mask_bool = roi_mask > 0
    if int(np.count_nonzero(mask_bool)) < 16:
        return 0.0, 0.0
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode((mask_bool.astype(np.uint8) * 255), kernel, iterations=1) > 0
    eval_mask = eroded if int(np.count_nonzero(eroded)) >= 16 else mask_bool

    s_vals = roi_hsv[:, :, 1][eval_mask]
    v_vals = roi_hsv[:, :, 2][eval_mask]
    camo_patch_frac = float(np.mean((s_vals < 95) | (v_vals < 110)))

    m_f = mask_bool.astype(np.float32)
    v_f = roi_hsv[:, :, 2].astype(np.float32)
    v_sum = cv2.blur(v_f * m_f, (5, 5))
    m_sum = cv2.blur(m_f, (5, 5))
    v_local_mean = np.divide(v_sum, np.maximum(m_sum, 1e-4))
    v_resid = (v_f - v_local_mean)[eval_mask]
    v_hf_std = float(np.sqrt(np.mean(v_resid * v_resid))) if v_resid.size > 0 else 0.0
    return camo_patch_frac, v_hf_std


# Backwards-compatible alias
_compute_rainbow_camo_features = _compute_camo_texture_features


def _is_range_circle_shadow(
    roi_bgr: np.ndarray,
    ref_bgr_roi: np.ndarray,
    mask_bool: np.ndarray,
    med_s: float,
    med_v: float,
) -> bool:
    """
    Detect a selected tower's translucent dark-gray range circle alpha-shadow so it is
    never misclassified as phantom Black/Lead/Green bloons.

    A range circle multiplies underlying track pixels uniformly across all 3 BGR channels
    (typically ~0.40..0.85x) with near-zero saturation shift, near-zero hue shift, and no
    bright white specular highlight of a real monochrome bloon.
    """
    if med_v < 35.0 or roi_bgr.size == 0 or ref_bgr_roi.size == 0 or not bool(np.any(mask_bool)):
        return False

    cur_u8 = roi_bgr[mask_bool]
    bg_u8 = ref_bgr_roi[mask_bool]
    if cur_u8.size == 0:
        return False

    cur_f = cur_u8.astype(np.float32)
    bg_f = np.maximum(bg_u8.astype(np.float32), 12.0)
    ratios = cur_f / bg_f
    med_rat = np.median(ratios, axis=0)
    rb, rg, rr = float(med_rat[0]), float(med_rat[1]), float(med_rat[2])
    r_min = min(rb, rg, rr)
    r_max = max(rb, rg, rr)
    spread = r_max - r_min

    # Fast exit: real bloons either brighten channels (> 0.86), are ultra-dark (< 0.38),
    # or shift color channels non-uniformly (spread > 0.14).
    if r_min < 0.38 or r_max > 0.86 or spread > 0.14:
        return False

    cur_hsv = cv2.cvtColor(cur_u8.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bg_hsv = cv2.cvtColor(bg_u8.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    med_bg_s = float(np.median(bg_hsv[:, 1]))
    p95_v = float(np.percentile(cur_hsv[:, 2], 95))

    # Case 1: Low-saturation / grayish track darkened by range circle (e.g. Concrete Alley, Industrial Zone)
    if med_s < 60.0:
        if p95_v < 185.0 and abs(med_s - med_bg_s) < 20.0:
            return True
        return False

    # Case 2: Colored ground darkened by range circle (e.g. Offside green turf, tan sand)
    if 0.45 <= r_min and r_max <= 0.85 and spread <= 0.12 and abs(med_s - med_bg_s) < 22.0 and p95_v < 210.0:
        # Compute circular hue difference in standard [0, 360) degrees (OpenCV H is [0, 180))
        cur_ang = cur_hsv[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
        bg_ang = bg_hsv[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
        cur_h_deg = (float(np.arctan2(np.mean(np.sin(cur_ang)), np.mean(np.cos(cur_ang)))) % (2.0 * np.pi)) * (
            180.0 / np.pi
        )
        bg_h_deg = (float(np.arctan2(np.mean(np.sin(bg_ang)), np.mean(np.cos(bg_ang)))) % (2.0 * np.pi)) * (
            180.0 / np.pi
        )
        hue_diff_deg = abs((cur_h_deg - bg_h_deg + 180.0) % 360.0 - 180.0)
        if hue_diff_deg < 12.0:
            return True

    return False


def _match_outcome_text(text: str) -> Optional[str]:
    """Classify OCR text from an end-of-match modal into 'victory', 'defeat', 'match_ended', or None."""
    if not text:
        return None
    raw_low = text.lower().strip()
    if not raw_low:
        return None
    # Normalize common OCR digit->letter confusions (e.g. 'vict0ry', 'd3feat', 'defe4t')
    norm = (
        raw_low.replace("0", "o")
        .replace("1", "i")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
    )
    compact = re.sub(r"[^a-z]", "", norm)
    if not compact:
        return None

    if "victory" in compact or "youwin" in compact:
        return "victory"
    if (
        "defeat" in compact
        or "defeet" in compact
        or "dereat" in compact
        or "deffat" in compact
        or "youlose" in compact
    ):
        return "defeat"
    if (
        "rematch" in compact
        or "sharereplay" in compact
        or "reportplayer" in compact
        or "battlearena" in compact
    ):
        return "match_ended"
    return None


def _classify_bloon_hsv(
    h_deg: float,
    s: float,
    v: float,
    area: float,
    circ_std_rad: float,
    round_num: int = 99,
    camo_patch_frac: float = 0.0,
    v_hf_std: float = 0.0,
) -> Tuple[int, float, bool]:
    """
    Classify a track foreground blob into (bloon_kind_idx [0..13], count_est, is_camo),
    clamped strictly to round-legal BTDB1 bloon types (1-round buffer for OCR transition lag)
    so grouped early-round bloons or Spike-o-pult projectiles NEVER trigger phantom MOABs/Leads/Camos!
    """
    # MOAB-class detection ONLY on rounds where MOAB/BFB/ZOMG can legally exist (R18/R20/R22, -1 buffer)
    if area >= 3400.0 and round_num >= 17:
        if round_num >= 21 and area >= 5200.0 and 35.0 <= h_deg <= 85.0 and v < 150.0:
            return 13, max(1.0, area / 4800.0), False  # ZOMG
        if round_num >= 19 and area >= 4200.0 and (h_deg <= 12.0 or h_deg >= 165.0) and s >= 110.0:
            return 12, max(1.0, area / 3800.0), False  # BFB
        return 11, max(1.0, area / 3200.0), False      # MOAB

    # Normal bloon size on 480x640 is ~850-1050 px^2 (verified empirically on offside_r1_60fps.mp4)
    single_area = 950.0
    count_est = max(1.0, min(25.0, round(area / single_area)))
    is_camo = (round_num >= 11) and (circ_std_rad > 0.65 and s > 40.0)

    # High circular hue dispersion across many colors -> Rainbow (kind=9, legal R13+, -1 buffer).
    # Distinguish Camo (Regrow) Rainbows from plain Rainbows via interior desaturated/dark camo
    # patch fraction and high-frequency luminance mottling (plain stripes have smooth bright V/S).
    if round_num >= 12 and circ_std_rad > 1.15 and s > 90.0 and v > 105.0:
        rainbow_camo = (
            (camo_patch_frac >= 0.14)
            or (v_hf_std >= 22.0 and camo_patch_frac >= 0.06)
            or (v_hf_std >= 30.0)
        )
        return 9, count_est, bool(rainbow_camo)

    # Low saturation: Black (5, R6+), White (6, R8+), Lead (7, R10+), Zebra (8, R11+)
    if s < 55.0:
        if round_num < 5:
            # On R1-R4 no monochrome bloon exists (likely Spike-o-pult grey ball / dart pop flash!)
            return -1, 0.0, False
        if v < 65.0:
            return 5, count_est, is_camo   # Black (real Black bloons are very dark V < 65)
        if v > 205.0 and round_num >= 7:
            return 6, count_est, is_camo   # White
        if circ_std_rad > 0.50 and round_num >= 10:
            return 8, count_est, is_camo   # Zebra
        if round_num >= 9 and 65.0 <= v <= 190.0:
            return 7, count_est, is_camo   # Lead (metallic grey)
        return -1, 0.0, False

    # Brownish / tan -> Ceramic (10, R15+, -1 buffer)
    if round_num >= 14 and 10.0 <= h_deg <= 24.0 and 70.0 <= s <= 190.0 and 110.0 <= v <= 215.0:
        return 10, count_est, is_camo

    # Monochrome Camo detection for R11+ colored bloons (Red, Blue, Green, Yellow, Pink; s >= 55.0):
    # Monochrome Camo blotches share the bloon's base hue (low circ_std_rad), so hue dispersion alone
    # misses them. Detect dark/desaturated interior camo blotches via (camo_patch_frac, v_hf_std),
    # requiring bright bloon median V >= 140.0 (excludes dark brown tower edges) and elevated high-freq
    # luminance contrast (excludes smooth plain bloons & glossy white specular highlights).
    if (
        round_num >= 11
        and v >= 140.0
        and (
            (camo_patch_frac >= 0.105 and v_hf_std >= 28.0)
            or (camo_patch_frac >= 0.22 and v_hf_std >= 22.0)
        )
    ):
        is_camo = True

    # Red (0) vs Pink (4, R4+, -1 buffer)
    if h_deg <= 10.0 or h_deg >= 168.0:
        if round_num >= 3 and (h_deg >= 152.0 or (s < 185.0 and v > 200.0)):
            return 4, count_est, is_camo   # Pink
        return 0, count_est, is_camo       # Red
    if 140.0 <= h_deg < 168.0:
        return (4 if round_num >= 3 else 0), count_est, is_camo

    # Yellow (3, R3+) — reject green/yellow turf alignment slivers on R1-R2 instead of relabeling as Red!
    if 20.0 <= h_deg <= 36.0:
        if round_num < 3:
            return -1, 0.0, False
        return 3, count_est, is_camo

    # Green (2, R2+) — reject green turf slivers on R1 instead of turning grass into phantom Red bloons!
    if 37.0 <= h_deg <= 85.0:
        if round_num < 2:
            return -1, 0.0, False
        return 2, count_est, is_camo

    # Blue (1)
    if 86.0 <= h_deg <= 139.0:
        return 1, count_est, is_camo

    return 0, count_est, is_camo


class OffsideVision:
    """Fast calibrated HUD OCR + track bloon histogram + opponent tower vision."""

    def __init__(self, specs: LiveGameSpecs, enable_ocr: bool = True):
        self.specs = specs
        # Recognition-only RapidOCR skips DBNet text detection -> ~25x faster (~30-90ms for all 7 HUD boxes!)
        self._ocr: Optional[RapidOCR] = RapidOCR(use_det=False, use_cls=False) if enable_ocr else None
        # Lazy detection-enabled OCR used ONLY as a fallback on potential end-of-match modal screens
        self._ocr_det: Optional[RapidOCR] = None

        # Load clean spotlight-lit 480x640 Offside reference pitch for background subtraction
        live_bg = CALIB_DIR / "offside_live_bg.png"
        ref_path = live_bg if live_bg.exists() else (CALIB_DIR / "offside_left.png")
        ref = cv2.imread(str(ref_path))
        if ref is None:
            raise RuntimeError(f"Missing calibration reference: {ref_path}")
        if ref.shape[:2] != (int(MAP_HEIGHT), int(MAP_WIDTH)):
            ref = cv2.resize(ref, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
        self._static_ref_bgr = ref.copy()
        self.ref_bgr = ref
        self.ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        self.ref_f32 = ref.astype(np.int16)
        self.ref_right_f32 = self.ref_f32.copy()
        self._bg_calibrated_live: bool = False
        self._bg_right_calibrated_live: bool = False
        self._hud_free_mask: np.ndarray = build_hud_free_mask(int(MAP_WIDTH), int(MAP_HEIGHT))

        # Build exact binary track corridor mask (±22 px around empirically fitted polyline)
        # Strictly inside playable green turf x in [36..464] so goal-net & stone-wall seams never false-trigger!
        self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        pts_i = np.round(specs.track_pts).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(self.track_mask, [pts_i], isClosed=False, color=255, thickness=44)
        self.track_mask[:6, :] = 0
        self.track_mask[-6:, :] = 0
        self.track_mask[:, :36] = 0
        self.track_mask[:, 464:] = 0

        # Non-track playable mask for right-half opponent tower detection
        self.opp_tower_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        cv2.rectangle(
            self.opp_tower_mask,
            (int(specs.min_x) - 10, int(specs.min_y) - 10),
            (int(specs.max_x) + 6, int(specs.max_y) + 10),
            255,
            thickness=-1,
        )
        # Clear wider corridor around track so bloons aren't mistaken for opponent towers
        wide_track = np.zeros_like(self.track_mask)
        cv2.polylines(wide_track, [pts_i], isClosed=False, color=255, thickness=56)
        self.opp_tower_mask = cv2.bitwise_and(self.opp_tower_mask, cv2.bitwise_not(wide_track))
        # Mask out mirrored top-right spectator/thumbs-up overlay widget (0 eye / 0 thumbs)
        self.opp_tower_mask[:95, :76] = 0

        self._morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._morph_k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.player_side: str = "left"
        self._lanes_proj: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = None

    def set_map_profile(self, map_profile, player_side: Optional[str] = None) -> None:
        """Hot-swap background reference, multi-lane track corridor mask, and lane projection tables."""
        if player_side is not None:
            self.player_side = player_side
        # Switching maps ALWAYS invalidates any prior live background calibration
        self._bg_calibrated_live = False
        self._bg_right_calibrated_live = False

        bg_path = getattr(map_profile, "bg_path", None) or getattr(map_profile, "ref_path", None)
        if bg_path is not None:
            bg_path = Path(bg_path)
        if bg_path is None or not bg_path.exists():
            slug = str(getattr(map_profile, "slug", "") or "")
            if slug:
                bg_path = _resolve_bg_path(slug)
        if bg_path is not None and bg_path.exists():
            ref = cv2.imread(str(bg_path))
            if ref is not None:
                if ref.shape[:2] != (int(MAP_HEIGHT), int(MAP_WIDTH)):
                    ref = cv2.resize(ref, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
                self._static_ref_bgr = ref.copy()
                self.ref_bgr = ref
                self.ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
                self.ref_f32 = ref.astype(np.int16)
                self.ref_right_f32 = self.ref_f32.copy()

        # Stamp ALL AI + Sent lanes into track_mask & opp_tower_mask
        self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        wide_track = np.zeros_like(self.track_mask)
        all_lanes = list(map_profile.ai_paths) + list(map_profile.sent_paths)
        for wp in all_lanes:
            pts_i = np.round(wp).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.track_mask, [pts_i], isClosed=False, color=255, thickness=44)
            cv2.polylines(wide_track, [pts_i], isClosed=False, color=255, thickness=56)
        self.track_mask[:6, :] = 0
        self.track_mask[-6:, :] = 0
        self.track_mask[:, :12] = 0
        self.track_mask[:, -12:] = 0

        self.opp_tower_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
        cv2.rectangle(self.opp_tower_mask, (14, 48), (int(MAP_WIDTH) - 14, int(MAP_HEIGHT) - 22), 255, thickness=-1)
        self.opp_tower_mask = cv2.bitwise_and(self.opp_tower_mask, cv2.bitwise_not(wide_track))
        # Mask out HUD overlays (mirrored top-left spectator widget, top-right boost/round circles, bottom-right timer)
        self.opp_tower_mask[:100, :80] = 0
        self.opp_tower_mask[:156, 364:] = 0
        self.opp_tower_mask[560:, 396:] = 0

        # Precompute fast multi-lane polyline projection tables (BOTH AI + Sent lanes so split-lane sends project cleanly!)
        lanes_proj = []
        seen_lanes: List[np.ndarray] = []
        for wp in all_lanes:
            arr = np.asarray(wp, dtype=np.float32)
            if len(arr) < 2:
                continue
            if any(arr.shape == prev.shape and np.allclose(arr, prev, atol=1.0) for prev in seen_lanes):
                continue
            seen_lanes.append(arr)
            a = arr[:-1]
            b = arr[1:]
            ab = b - a
            seg_lens = np.sqrt((ab * ab).sum(axis=1)).clip(min=1e-6)
            cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
            lanes_proj.append((a, ab, cum, float(cum[-1])))
        self._lanes_proj = lanes_proj

    def _project_points_with_lane(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._lanes_proj:
            fracs, dists = self.specs.project_points(pts)
            return fracs, dists, np.zeros((len(pts),), dtype=np.int32)
        n = len(pts)
        best_frac = np.zeros((n,), dtype=np.float32)
        best_dist = np.full((n,), np.inf, dtype=np.float32)
        best_lane = np.zeros((n,), dtype=np.int32)
        for lane_idx, (a, ab, cum, total) in enumerate(self._lanes_proj):
            ab_len2 = (ab * ab).sum(axis=1).clip(min=1e-6)
            # pts: (N, 1, 2), a: (1, S, 2)
            ap = pts[:, None, :] - a[None, :, :]
            t = np.clip((ap * ab[None, :, :]).sum(axis=2) / ab_len2[None, :], 0.0, 1.0)
            proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
            d = np.linalg.norm(pts[:, None, :] - proj, axis=2)  # (N, S)
            idx = np.argmin(d, axis=1)
            d_min = d[np.arange(n), idx]
            seg_len = np.sqrt(ab_len2[idx])
            frac = (cum[idx] + t[np.arange(n), idx] * seg_len) / max(total, 1.0)
            better = d_min < best_dist
            best_dist[better] = d_min[better]
            best_frac[better] = np.clip(frac[better], 0.0, 1.0)
            best_lane[better] = lane_idx
        return best_frac, best_dist, best_lane

    def _project_points(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fracs, dists, _ = self._project_points_with_lane(pts)
        return fracs, dists

    def _ocr_crop_text(self, crop: np.ndarray) -> str:
        if self._ocr is None or crop.size == 0:
            return ""
        res, _ = self._ocr(crop, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return ""
        return str(res[0][0]).strip()

    def detect_match_outcome(self, frame: np.ndarray) -> Optional[str]:
        """
        Detect BTDB1 end-of-match screens ('victory', 'defeat', or 'match_ended'):
          1. Fast recognition-only OCR on calibrated Victory/Defeat banner crops:
               - Center real BTDB1 Victory/Defeat splash: (0.33, 0.40, 0.67, 0.59)
               - Center-upper modal banners: (0.26, 0.10, 0.74, 0.36) and (0.28, 0.18, 0.72, 0.44)
          2. Fast recognition-only OCR on Battle Arena post-match Rematch modal crops:
               - 'REMATCH?' (0.38, 0.68, 0.62, 0.77), 'BATTLE ARENA' (0.38, 0.37, 0.62, 0.44),
                 'SHARE REPLAY' (0.71, 0.45, 0.87, 0.56), 'REPORT PLAYER?' (0.14, 0.45, 0.28, 0.55)
          3. Lazy detection-enabled OCR fallback on (0.24, 0.10, 0.76, 0.62) for centered/multi-line
             modals where recognition-only crops miss smaller text.
        """
        if self._ocr is None or frame is None or frame.size == 0:
            return None

        # Stage 1a: Primary Victory / Defeat banner crops (real center splash + upper modal fallbacks)
        banner_uvs = (
            (0.33, 0.40, 0.67, 0.59),
            (0.26, 0.10, 0.74, 0.36),
            (0.28, 0.18, 0.72, 0.44),
        )
        for uv in banner_uvs:
            txt = self._ocr_crop_text(_crop_uv(frame, uv))
            hit = _match_outcome_text(txt)
            if hit in ("victory", "defeat"):
                return hit

        # Stage 1b: Battle Arena post-match Rematch modal crops
        postmatch_uvs = (
            (0.38, 0.68, 0.62, 0.77),
            (0.38, 0.37, 0.62, 0.44),
            (0.71, 0.45, 0.87, 0.56),
            (0.14, 0.45, 0.28, 0.55),
        )
        for uv in postmatch_uvs:
            txt = self._ocr_crop_text(_crop_uv(frame, uv))
            hit = _match_outcome_text(txt)
            if hit is not None:
                return hit

        # Stage 2: Lazy det=True fallback on the combined modal region for smaller/offset text
        if self._ocr_det is None:
            self._ocr_det = RapidOCR(use_det=True, use_cls=False)
        modal_crop = _crop_uv(frame, (0.24, 0.10, 0.76, 0.62))
        if modal_crop.size == 0:
            return None
        res, _ = self._ocr_det(modal_crop, use_det=True, use_cls=False, use_rec=True)
        if not res:
            return None
        fallback_ended = False
        texts = [str(item[1]).strip() for item in res if len(item) >= 2 and item[1]]
        for t in texts + [" ".join(texts)]:
            hit = _match_outcome_text(t)
            if hit in ("victory", "defeat"):
                return hit
            if hit == "match_ended":
                fallback_ended = True
        return "match_ended" if fallback_ended else None

    def read_hud(self, frame: np.ndarray, check_practice: bool = True) -> HudReading:
        out = HudReading()
        if self._ocr is None:
            return out

        def _norm_digits(txt: str) -> str:
            return (
                txt.replace("O", "0")
                .replace("o", "0")
                .replace("Q", "0")
                .replace("I", "1")
                .replace("l", "1")
                .replace("S", "5")
            )

        def _parse_int(txt: str) -> Optional[int]:
            # Require at least one real ASCII digit before letter->digit normalization so
            # non-numeric OCR strings like "OP", "ON", or "o" never fabricate bogus 0 lives!
            if not any(ch.isdigit() for ch in txt):
                return None
            m = _INT_RE.findall(_norm_digits(txt).replace(",", "").replace(".", ""))
            if not m:
                return None
            try:
                return int("".join(m))
            except ValueError:
                return None

        if check_practice:
            ptxt = self._ocr_crop_text(_crop_uv(frame, HUD_UV["practice_banner"]))
            out.raw_texts["practice_banner"] = ptxt
            out.is_practice_mode = "practice" in ptxt.lower()

        lives_uv = HUD_UV_RIGHT_LIVES if (self.player_side == "right" and not out.is_practice_mode) else HUD_UV

        # Lives P0
        t_l0 = self._ocr_crop_text(_crop_uv(frame, lives_uv["lives_p0"]))
        out.raw_texts["lives_p0"] = t_l0
        v_l0 = _parse_int(t_l0)
        if v_l0 is not None and 0 <= v_l0 <= 500:
            out.lives_p0 = v_l0

        # Lives P1 (only if not Practice Mode)
        if not out.is_practice_mode:
            t_l1 = self._ocr_crop_text(_crop_uv(frame, lives_uv["lives_p1"]))
            out.raw_texts["lives_p1"] = t_l1
            v_l1 = _parse_int(t_l1)
            if v_l1 is not None and 0 <= v_l1 <= 500:
                out.lives_p1 = v_l1
            if self.player_side == "right":
                out.lives_p0, out.lives_p1 = out.lives_p1, out.lives_p0

        # Pregame vs Round header + round number
        t_hdr = self._ocr_crop_text(_crop_uv(frame, HUD_UV["round_hdr"]))
        out.raw_texts["round_hdr"] = t_hdr
        if "pre" in t_hdr.lower():
            out.in_pregame = True
            out.round_num = 1
        else:
            t_r = self._ocr_crop_text(_crop_uv(frame, HUD_UV["round"]))
            out.raw_texts["round"] = t_r
            v_r = _parse_int(t_r)
            if v_r is not None and 1 <= v_r <= 99:
                out.round_num = v_r

        # Match timer MM:SS (with colon-less 4-digit MMSS fallback, e.g. RapidOCR reading '0130')
        t_tm = self._ocr_crop_text(_crop_uv(frame, HUD_UV["timer"]))
        out.raw_texts["timer"] = t_tm
        tm_norm = _norm_digits(t_tm) if any(ch.isdigit() for ch in t_tm) else ""
        mt = _TIME_RE.search(tm_norm)
        if mt:
            mins, secs = int(mt.group(1)), int(mt.group(2))
            if 0 <= secs < 60:
                out.timer_s = mins * 60.0 + secs
        else:
            mt4 = _TIME_4DIG_RE.search(tm_norm)
            if mt4:
                mins, secs = int(mt4.group(1)), int(mt4.group(2))
                if 0 <= mins <= 59 and 0 <= secs < 60:
                    out.timer_s = mins * 60.0 + secs

        # Cash
        t_c = self._ocr_crop_text(_crop_uv(frame, HUD_UV["cash"]))
        out.raw_texts["cash"] = t_c
        v_c = _parse_int(t_c)
        if v_c is not None and 0 <= v_c <= 5_000_000:
            out.cash = float(v_c)

        # Eco
        t_e = self._ocr_crop_text(_crop_uv(frame, HUD_UV["eco"]))
        out.raw_texts["eco"] = t_e
        v_e = _parse_int(t_e)
        if v_e is not None and 0 <= v_e <= 50_000:
            out.eco = float(v_e)

        # Only run end-of-match modal detector when normal HUD shows a potential match end
        # (adds 0.0 ms overhead during normal live gameplay).
        if (
            out.cash is None
            or out.round_num is None
            or out.lives_p0 in (None, 0)
            or ((not out.is_practice_mode) and out.lives_p1 in (None, 0))
        ):
            out.match_outcome = self.detect_match_outcome(frame)

        return out

    def _blend_live_bg(
        self,
        live_pitch: np.ndarray,
        static_ref: np.ndarray,
        *,
        mask_track: bool,
    ) -> np.ndarray:
        """
        Build a live-calibrated 480x640 canonical background pitch:
          - `mask_track=False` (Pregame): uses the full live pitch directly.
          - `mask_track=True` (R1+ start where bloons may already be on the track):
              * Off-track pixels (`~self.track_mask`, i.e., grass, tower-placement areas, and
                opponent tower spots) take the exact live pixels so lighting/DPI/compression shifts
                never cause phantom `opp_towers` or degrade `hover_verify`.
              * On-track pixels (`self.track_mask`, ±22 px around all `ai_paths + sent_paths`) keep
                the clean static reference shifted by the robust per-channel median off-track color
                offset, so R1 bloons on the track are NEVER baked into the background reference.
        """
        if live_pitch.shape[:2] != (int(MAP_HEIGHT), int(MAP_WIDTH)):
            live_pitch = cv2.resize(live_pitch, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)
        if not mask_track:
            return live_pitch.copy()

        track_bool = self.track_mask > 0
        if not bool(track_bool.any()):
            return live_pitch.copy()

        live_f = live_pitch.astype(np.float32)
        static_f = static_ref.astype(np.float32)

        # Estimate global lighting/color shift strictly from HUD-free off-track playfield pixels
        sample_mask = (~track_bool) & self._hud_free_mask
        if int(np.count_nonzero(sample_mask)) < 64:
            sample_mask = ~track_bool

        if bool(sample_mask.any()):
            delta_bgr = np.median(live_f[sample_mask] - static_f[sample_mask], axis=0)
            delta_bgr = np.clip(delta_bgr, -64.0, 64.0)
        else:
            delta_bgr = np.zeros((3,), dtype=np.float32)

        out = live_pitch.copy()
        matched_track = np.clip(np.round(static_f + delta_bgr.reshape((1, 1, 3))), 0.0, 255.0).astype(np.uint8)
        out[track_bool] = matched_track[track_bool]
        return out

    def calibrate_background(
        self,
        pitch_bgr: Optional[np.ndarray] = None,
        right_pitch_mirrored_bgr: Optional[np.ndarray] = None,
        *,
        mask_track: bool = False,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Snapshot clean live background references for zero-error bloon & opponent-tower diffing.

        Accepts either:
          - Canonical warped own pitch `pitch_bgr` (480x640) + optional `right_pitch_mirrored_bgr`, OR
          - A full 16:9 client window `frame_bgr` (passed positionally or via `frame_bgr=`), which is
            automatically warped into both own and mirrored-opponent pitches using `self.player_side`.

        When `mask_track=True` (R1+ live start), preserves color-matched static reference pixels along
        `self.track_mask` while replacing all off-track pixels with live pixels so on-track bloons
        are never baked into the reference and off-track lighting/DPI offsets produce 0 phantom towers.
        """
        src = frame_bgr if frame_bgr is not None else pitch_bgr
        if src is None or src.size == 0 or src.ndim != 3:
            return False

        # Detect full landscape client window frame vs canonical portrait pitch crop
        h, w = src.shape[:2]
        if right_pitch_mirrored_bgr is None and w > int(round(h * 1.15)):
            own_is_right = self.player_side == "right"
            left_src = self.warp_pitch(src, right_side=own_is_right)
            right_src: Optional[np.ndarray] = self.warp_pitch(src, right_side=(not own_is_right))
            explicit_right = True
        else:
            left_src = src
            right_src = right_pitch_mirrored_bgr
            explicit_right = right_pitch_mirrored_bgr is not None

        cal_left = self._blend_live_bg(left_src, self._static_ref_bgr, mask_track=mask_track)
        self.ref_bgr = cal_left
        self.ref_hsv = cv2.cvtColor(self.ref_bgr, cv2.COLOR_BGR2HSV)
        self.ref_f32 = self.ref_bgr.astype(np.int16)
        self._bg_calibrated_live = True

        if right_src is not None and right_src.size > 0:
            cal_right = self._blend_live_bg(right_src, self._static_ref_bgr, mask_track=mask_track)
            self.ref_right_f32 = cal_right.astype(np.int16)
            self._bg_right_calibrated_live = bool(explicit_right)
        else:
            self.ref_right_f32 = self.ref_f32.copy()
            self._bg_right_calibrated_live = False
        return True

    def warp_pitch(self, frame: np.ndarray, right_side: bool = False) -> np.ndarray:
        uv = RIGHT_PITCH_UV if right_side else LEFT_PITCH_UV
        crop = _crop_uv(frame, uv)
        warped = cv2.resize(crop, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_LINEAR)
        if right_side:
            warped = cv2.flip(warped, 1)
        return warped

    def extract_bloons(
        self,
        pitch_bgr: np.ndarray,
        exclude_towers_xyr: Optional[List[Tuple[float, float, float]]] = None,
        right_side: bool = False,
        round_num: int = 99,
        round_elapsed_s: float = 99.0,
    ) -> Tuple[np.ndarray, List[DetectedBloon]]:
        """
        Detect bloons along the track corridor on a 480x640 Offside half-field image.
        Returns:
          - hist: (96,) float32 matching crates/btdb-sim/src/obs.rs write_player_bloon_hist
          - detected: list of DetectedBloon for debug overlays/logging
        """
        hist = np.zeros((TRACK_BUCKETS * BUCKET_FEAT_DIM,), dtype=np.float32)
        detected: List[DetectedBloon] = []

        # Color diff vs clean Offside background (use dedicated right-pitch ref when right_side=True!)
        ref_arr = self.ref_right_f32 if right_side else self.ref_f32
        diff = np.abs(pitch_bgr.astype(np.int16) - ref_arr)
        diff_sum = diff[:, :, 0] + diff[:, :, 1] + diff[:, :, 2]

        # Strong color change OR sharp non-green chroma on track
        fg = (diff_sum > 95).astype(np.uint8) * 255
        fg = cv2.bitwise_and(fg, self.track_mask)

        # Exclude placed tower sprites & spike piles so overhanging sprites/range rings aren't misread as bloons
        if exclude_towers_xyr:
            for tx, ty, tr in exclude_towers_xyr:
                cv2.circle(fg, (int(round(tx)), int(round(ty))), int(round(tr)), 0, thickness=-1)

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._morph_k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._morph_k)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return hist, detected

        hsv = cv2.cvtColor(pitch_bgr, cv2.COLOR_BGR2HSV)
        ref_bgr_full = np.clip(ref_arr, 0, 255).astype(np.uint8) if right_side else self.ref_bgr

        # Collect candidate centroids & features
        pts: List[Tuple[float, float]] = []
        blobs: List[Tuple[float, float, int, float, float, bool]] = []

        def _eval_and_append_region(
            sub_bgr: np.ndarray,
            sub_ref_bgr: np.ndarray,
            sub_hsv: np.ndarray,
            sub_mask: np.ndarray,
            sub_diff: np.ndarray,
            rcx: float,
            rcy: float,
            r_area: float,
        ) -> None:
            mask_bool = sub_mask > 0
            pix = sub_hsv[mask_bool]
            if len(pix) == 0:
                return
            # Circular hue mean & dispersion (fixes Red wrap-around at H=0/179!)
            ang = pix[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
            mc = float(np.mean(np.cos(ang)))
            ms = float(np.mean(np.sin(ang)))
            R = max(1e-5, min(1.0, float(np.hypot(mc, ms))))
            mean_h = (float(np.arctan2(ms, mc)) % (2.0 * np.pi)) * (180.0 / (2.0 * np.pi))
            circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(R))))
            med_s = float(np.median(pix[:, 1]))
            med_v = float(np.median(pix[:, 2]))

            # Reject selected-tower range-circle translucent dark-gray alpha-shadows
            if _is_range_circle_shadow(sub_bgr, sub_ref_bgr, mask_bool, med_s, med_v):
                return

            # Reject subtle stadium-grass lighting shifts (pure green low-diff shadow)
            if 36.0 <= mean_h <= 56.0 and 110.0 <= med_s <= 210.0 and 115.0 <= med_v <= 185.0 and r_area < 1500.0:
                roi_diff_vals = sub_diff[mask_bool]
                if float(np.median(roi_diff_vals)) < 135.0:
                    return

            # Reject transient orange/yellow "Round N" splash banner letters near center divider
            if round_elapsed_s < 2.2 and rcx >= 315.0 and 205.0 <= rcy <= 325.0 and 10.0 <= mean_h <= 34.0:
                return

            camo_patch_frac = 0.0
            v_hf_std = 0.0
            if round_num >= 11:
                camo_patch_frac, v_hf_std = _compute_camo_texture_features(sub_hsv, sub_mask)

            kind, cnt_est, is_camo = _classify_bloon_hsv(
                mean_h,
                med_s,
                med_v,
                r_area,
                circ_std,
                round_num=round_num,
                camo_patch_frac=camo_patch_frac,
                v_hf_std=v_hf_std,
            )
            if kind < 0:
                return
            pts.append((rcx, rcy))
            blobs.append((rcx, rcy, kind, cnt_est, r_area, is_camo))

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 90.0:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-6:
                continue
            cx = float(m["m10"] / m["m00"])
            cy = float(m["m01"] / m["m00"])

            x, y, bw, bh = cv2.boundingRect(cnt)
            roi_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(roi_mask, [cnt - np.array([[[x, y]]])], -1, 255, thickness=-1)
            # Intersect with actual fg mask so closed-loop bloon snakes around islands/water tanks
            # never include interior background holes inside the contour mask.
            roi_mask = cv2.bitwise_and(roi_mask, fg[y : y + bh, x : x + bw])
            roi_bgr = pitch_bgr[y : y + bh, x : x + bw]
            roi_ref_bgr = ref_bgr_full[y : y + bh, x : x + bw]
            roi_hsv = hsv[y : y + bh, x : x + bw]
            roi_diff = diff_sum[y : y + bh, x : x + bw]

            # Detect merged/multi-bloon snake contours so dense rushes & curved loops
            # distribute accurately across track buckets instead of collapsing to one
            # off-track centroid (while keeping single compact R17+ MOABs/BFBs/ZOMGs intact).
            should_split = False
            if area >= 1800.0:
                if round_num < 17 or max(bw, bh) > 110 or area > 9000.0:
                    should_split = True
                else:
                    _, c_dists = self._project_points(np.array([[cx, cy]], dtype=np.float32))
                    if len(c_dists) > 0 and float(c_dists[0]) > 26.0:
                        should_split = True

            if should_split:
                tile = 56 if round_num >= 17 else 40
                gx0 = (x // tile) * tile
                gy0 = (y // tile) * tile
                gx1 = x + bw
                gy1 = y + bh
                for ty0 in range(gy0, gy1, tile):
                    ry0 = max(0, ty0 - y)
                    ry1 = min(bh, ty0 + tile - y)
                    if ry1 <= ry0:
                        continue
                    for tx0 in range(gx0, gx1, tile):
                        rx0 = max(0, tx0 - x)
                        rx1 = min(bw, tx0 + tile - x)
                        if rx1 <= rx0:
                            continue
                        sub_mask = roi_mask[ry0:ry1, rx0:rx1]
                        ys, xs = np.nonzero(sub_mask)
                        tile_area = float(len(xs))
                        if tile_area < 90.0:
                            continue
                        tcx = float(x + rx0) + float(xs.mean())
                        tcy = float(y + ry0) + float(ys.mean())
                        _eval_and_append_region(
                            roi_bgr[ry0:ry1, rx0:rx1],
                            roi_ref_bgr[ry0:ry1, rx0:rx1],
                            roi_hsv[ry0:ry1, rx0:rx1],
                            sub_mask,
                            roi_diff[ry0:ry1, rx0:rx1],
                            tcx,
                            tcy,
                            tile_area,
                        )
            else:
                _eval_and_append_region(roi_bgr, roi_ref_bgr, roi_hsv, roi_mask, roi_diff, cx, cy, area)

        if not pts:
            return hist, detected

        fracs, dists, lanes = self._project_points_with_lane(np.array(pts, dtype=np.float32))
        rbe = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        counts = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        max_layer = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        camo_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        regrow_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        moab_hp = np.zeros((TRACK_BUCKETS,), dtype=np.float32)

        inv_bloon_kinds = 1.0 / len(BLOON_NAMES)
        for i, (cx, cy, kind, cnt_est, area, is_camo) in enumerate(blobs):
            if float(dists[i]) > 26.0:
                continue
            frac = float(fracs[i])
            b_idx = min(TRACK_BUCKETS - 1, int(frac * TRACK_BUCKETS))
            rbe[b_idx] += BLOON_RBE[kind] * cnt_est
            counts[b_idx] += cnt_est
            layer_norm = (kind + 1.0) * inv_bloon_kinds
            if layer_norm > max_layer[b_idx]:
                max_layer[b_idx] = layer_norm
            if is_camo:
                camo_cnt[b_idx] += cnt_est
            if BLOON_IS_MOAB[kind]:
                moab_hp[b_idx] += (BLOON_MOAB_HP[kind] * cnt_est) / 4000.0

            detected.append(
                DetectedBloon(
                    x=cx,
                    y=cy,
                    track_frac=frac,
                    bucket=b_idx,
                    kind=kind,
                    count_est=cnt_est,
                    area=area,
                    camo=is_camo,
                    lane_idx=int(lanes[i]),
                )
            )

        for idx in range(TRACK_BUCKETS):
            c = float(counts[idx])
            if c > 0.0:
                base = idx * BUCKET_FEAT_DIM
                inv_c = 1.0 / c
                hist[base] = float(np.log(rbe[idx] + 1.0)) * 0.1
                hist[base + 1] = float(np.log(c + 1.0)) * 0.2
                hist[base + 2] = float(max_layer[idx])
                hist[base + 3] = float(camo_cnt[idx] * inv_c)
                hist[base + 4] = float(regrow_cnt[idx] * inv_c)
                hist[base + 5] = float(min(5.0, moab_hp[idx]))

        return hist, detected

    def extract_opp_towers(self, right_pitch_mirrored_bgr: np.ndarray) -> List[DetectedOppTower]:
        """
        Visual detector + conservative upgrade-tier estimator for opponent Dart/Farm/Ace towers
        on the mirrored right half-field. Distinguishes upgraded Farms (`3-0` Republic, `4-0`/`4-2`
        BRF, `x-3`/`x-4` Bank/BIA), upgraded Darts (`2-x` Camo, `4-x` Juggernaut, `x-4` SMFC),
        and upgraded Aces (`x-2` Spy Plane, `3-x` ODS, `4-x` Spectre, `x-4` GZ) while keeping
        0-0 starter towers and empty calibration frames strictly conservative.
        """
        diff = np.abs(right_pitch_mirrored_bgr.astype(np.int16) - self.ref_right_f32)
        diff_sum = diff[:, :, 0] + diff[:, :, 1] + diff[:, :, 2]
        fg = (diff_sum > 105).astype(np.uint8) * 255
        fg = cv2.bitwise_and(fg, self.opp_tower_mask)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._morph_k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._morph_k5)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hsv = cv2.cvtColor(right_pitch_mirrored_bgr, cv2.COLOR_BGR2HSV)
        towers: List[DetectedOppTower] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 240.0 or area > 12000.0:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-6:
                continue
            cx = float(m["m10"] / m["m00"])
            cy = float(m["m01"] / m["m00"])
            x, y, bw, bh = cv2.boundingRect(cnt)
            # Reject elongated wall/spotlight/confetti seam strips (real Dart/Farm/Ace footprints are compact <= 3:1)
            if max(float(bw) / max(float(bh), 1.0), float(bh) / max(float(bw), 1.0)) > 3.0:
                continue
            roi_hsv = hsv[y : y + bh, x : x + bw]
            roi_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(roi_mask, [cnt - np.array([[[x, y]]])], -1, 255, thickness=-1)
            fg_pix = roi_hsv[roi_mask > 0]
            if len(fg_pix) == 0:
                fg_pix = roi_hsv.reshape(-1, 3)

            h_ch = fg_pix[:, 0]
            s_ch = fg_pix[:, 1]
            v_ch = fg_pix[:, 2]
            med_s = float(np.median(s_ch))

            yellow_frac = float(np.mean((h_ch >= 18) & (h_ch <= 38) & (s_ch >= 90) & (v_ch >= 100)))
            cyan_frac = float(np.mean((h_ch >= 85) & (h_ch <= 115) & (s_ch >= 80) & (v_ch >= 110)))
            blue_frac = float(np.mean((h_ch >= 100) & (h_ch <= 132) & (s_ch >= 100) & (v_ch >= 90)))
            neon_green_frac = float(np.mean((h_ch >= 48) & (h_ch <= 82) & (s_ch >= 140) & (v_ch >= 150)))
            red_frac = float(np.mean(((h_ch <= 12) | (h_ch >= 166)) & (s_ch >= 115) & (v_ch >= 85)))
            white_marble_frac = float(np.mean((s_ch <= 48) & (v_ch >= 175)))
            metal_grey_frac = float(np.mean((s_ch <= 55) & (v_ch >= 45) & (v_ch <= 155)))
            dark_frac = float(np.mean(v_ch <= 75))

            is_gz_ace_visual = area >= 1050.0 and med_s < 75.0 and dark_frac >= 0.25 and yellow_frac >= 0.10
            is_bank_visual = area >= 1550.0 and white_marble_frac >= 0.20 and yellow_frac >= 0.05
            is_brf_visual = area >= 1850.0 and cyan_frac >= 0.14
            is_farm_visual = (not is_gz_ace_visual) and (
                is_brf_visual
                or is_bank_visual
                or (area >= 1350.0 and (yellow_frac > 0.08 or med_s > 75.0))
            )

            if is_farm_visual:
                kind = 1  # Banana Farm
                if is_brf_visual:
                    # 4-0 / 4-2 Banana Research Facility (cyan glass lab + optional 4-2 green crate glow)
                    p1 = 4
                    p2 = 2 if neon_green_frac >= 0.08 else 0
                elif is_bank_visual:
                    # x-3 Monkey Bank / x-4 BIA (marble white facade + gold dollar trim)
                    p1 = 2 if yellow_frac >= 0.14 else (1 if yellow_frac >= 0.09 else 0)
                    p2 = 4 if area >= 3000.0 else 3
                elif area >= 1850.0 and red_frac >= 0.14:
                    # 3-0 Banana Republic (large terracotta/red-roofed building)
                    p1 = 3
                    p2 = 0
                else:
                    p1 = 2 if yellow_frac > 0.22 else (1 if yellow_frac > 0.12 else 0)
                    p2 = 0
            elif area >= 1050.0 and (med_s < 75.0 or is_gz_ace_visual):
                kind = 2  # Monkey Ace runway
                if is_gz_ace_visual or (yellow_frac >= 0.10 and dark_frac >= 0.18):
                    # x-4 Ground Zero nuclear hazard pad
                    p1, p2 = 0, 4
                elif area >= 2000.0 and dark_frac >= 0.30 and red_frac >= 0.08:
                    # 4-x Spectre stealth pad
                    p1, p2 = 4, 0
                elif red_frac >= 0.10:
                    # 3-x Operation Dart Storm red trim
                    p1, p2 = 3, 0
                elif dark_frac >= 0.35 and area >= 1200.0:
                    # x-2 Spy Plane dark radar/trim
                    p1, p2 = 0, 2
                else:
                    p1, p2 = 0, 0
            else:
                kind = 0  # Dart Monkey
                if blue_frac >= 0.14 and red_frac >= 0.08:
                    # x-4 Super Monkey Fan Club (bright blue cape + red emblem)
                    p1, p2 = 2, 4
                elif area >= 650.0 and metal_grey_frac >= 0.22:
                    # 4-x Juggernaut (large metallic iron catapult/spiked ball)
                    p1, p2 = 4, 0
                elif red_frac >= 0.12:
                    # 2-x Enhanced Eyesight (red camo headband/wristbands)
                    p1, p2 = 2, 0
                else:
                    p1, p2 = 0, 0
            towers.append(DetectedOppTower(kind=kind, x=cx, y=cy, path1=p1, path2=p2))

        towers.sort(key=lambda t: (t.kind, t.y, t.x))
        return towers[:24]

    def render_debug_overlay(
        self,
        frame: np.ndarray,
        hud: HudReading,
        bloons_p0: List[DetectedBloon],
        towers_p0: list,
        chosen_action_str: str,
        value_est: float,
    ) -> np.ndarray:
        """Render annotated debug frame showing calibrated pitch, HUD readings, bloons, and AI action."""
        vis = frame.copy()
        h, w = vis.shape[:2]

        # Draw left pitch rectangle
        u0, v0, u1, v1 = LEFT_PITCH_UV
        px0, py0 = int(round(u0 * w)), int(round(v0 * h))
        px1, py1 = int(round(u1 * w)), int(round(v1 * h))
        cv2.rectangle(vis, (px0, py0), (px1, py1), (0, 255, 255), 2)

        def _off_to_px(ox: float, oy: float) -> Tuple[int, int]:
            return (
                px0 + int(round((ox / MAP_WIDTH) * (px1 - px0))),
                py0 + int(round((oy / MAP_HEIGHT) * (py1 - py0))),
            )

        # Draw fitted track polyline
        poly_px = np.array([_off_to_px(float(p[0]), float(p[1])) for p in self.specs.track_pts], dtype=np.int32)
        cv2.polylines(vis, [poly_px.reshape((-1, 1, 2))], False, (255, 255, 0), 2)

        # Draw detected / tracked bloons
        for b in bloons_p0:
            bx, by = _off_to_px(b.x, b.y)
            cv2.circle(vis, (bx, by), 10, (0, 0, 255), 2)
            flags = ("C" if b.camo else "") + ("R" if b.regrow else "")
            tid = f"#{b.track_id} " if b.track_id > 0 else ""
            lbl = f"{tid}{BLOON_NAMES[b.kind]}{flags}x{int(round(b.count_est))} b{b.bucket}"
            cv2.putText(vis, lbl, (bx - 24, by - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
            cv2.putText(vis, lbl, (bx - 24, by - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # Draw tracked self towers
        colors = {0: (255, 180, 0), 1: (0, 230, 0), 2: (255, 0, 255)}
        labels = {0: "D", 1: "F", 2: "A"}
        for t in towers_p0:
            tx, ty = _off_to_px(t.x, t.y)
            c = colors.get(t.kind, (255, 255, 255))
            cv2.circle(vis, (tx, ty), 12, c, 2)
            cv2.putText(
                vis,
                f"{labels[t.kind]}({t.path1}-{t.path2})",
                (tx - 18, ty + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                c,
                2,
            )

        # Draw HUD summary banner at bottom-left
        mode_s = "PRACTICE" if hud.is_practice_mode else "PRIVATE"
        banner = (
            f"[{mode_s}] R{hud.round_num} | Cash=${hud.cash} | Eco={hud.eco} | "
            f"Lives={hud.lives_p0} | T={hud.timer_s}s | Bloons={len(bloons_p0)} | "
            f"Act={chosen_action_str} | V={value_est:+.2f}"
        )
        cv2.rectangle(vis, (8, h - 36), (min(w - 8, 1280), h - 6), (20, 20, 20), -1)
        cv2.putText(vis, banner, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2)
        return vis
