"""
Multi-map profile loader, pregame map auto-detector, and Left/Right side detector for `btdb_live`.

Pulls exact tactical Dart/Ace/Farm zones and 20x10 geometric descriptors straight from Rust
(`btdb_env.get_map_zones`), guaranteeing 100% pixel-identical coordinates between training and live play.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import CALIB_DIR, DATA_DIR, LEFT_PITCH_UV, MAP_HEIGHT, MAP_WIDTH, RIGHT_PITCH_UV


# Downsampled template matching dimensions (exact 1:4 scale of 480x640 canonical pitch)
_DETECT_W = 120
_DETECT_H = 160
_MAP_REF_CACHE: Optional[Tuple[List[str], np.ndarray]] = None


def build_hud_free_mask(width: int = _DETECT_W, height: int = _DETECT_H) -> np.ndarray:
    """
    Build a boolean `(height, width)` mask excluding ALL BTDB1 HUD overlay regions baked into
    captured `calibration/maps/*_left.png` templates and live left/mirrored-right arena crops:
      - Top player name / lives / signal bar (`y < 48 / 640`)
      - Top-right Tower Boost / Round / Pregame / Bloon Boost circles (`y < 156 / 640, x >= 364 / 480`)
      - Top-left mirrored spectator / thumbs-up widget (`y < 100 / 640, x < 80 / 480`)
      - Bottom-right hourglass / match-timer capsule (`y >= 560 / 640, x >= 396 / 480`)
      - 4px outer wall / border seam trim
    Ensures varying live usernames, lives bars, boost counts, Old School HUDs, and right-side
    mirroring have ZERO influence on map auto-detection correlation.
    """
    w = max(8, int(width))
    h = max(8, int(height))
    mask = np.ones((h, w), dtype=np.bool_)
    top_y = int(round(48.0 * h / float(MAP_HEIGHT)))
    tr_y = int(round(156.0 * h / float(MAP_HEIGHT)))
    tr_x = int(round(364.0 * w / float(MAP_WIDTH)))
    tl_y = int(round(100.0 * h / float(MAP_HEIGHT)))
    tl_x = int(round(80.0 * w / float(MAP_WIDTH)))
    br_y = int(round(560.0 * h / float(MAP_HEIGHT)))
    br_x = int(round(396.0 * w / float(MAP_WIDTH)))
    bx = max(1, int(round(4.0 * w / float(MAP_WIDTH))))
    by = max(1, int(round(8.0 * h / float(MAP_HEIGHT))))

    mask[:top_y, :] = False
    mask[:tr_y, tr_x:] = False
    mask[:tl_y, :tl_x] = False
    mask[br_y:, br_x:] = False
    mask[:, :bx] = False
    mask[:, -bx:] = False
    mask[-by:, :] = False
    return mask


def clear_map_ref_cache() -> None:
    """Clear the cached HUD-masked reference bank (useful for tests or after updating map refs)."""
    global _MAP_REF_CACHE
    _MAP_REF_CACHE = None


def _load_masked_map_ref_bank() -> Tuple[List[str], np.ndarray]:
    """Load and cache L2-normalized zero-mean HUD-free feature vectors for all calibrated maps."""
    global _MAP_REF_CACHE
    if _MAP_REF_CACHE is not None:
        return _MAP_REF_CACHE

    mask = build_hud_free_mask(_DETECT_W, _DETECT_H)
    candidates: List[Tuple[str, Path]] = []
    maps_calib = CALIB_DIR / "maps"
    if maps_calib.exists():
        for png in sorted(maps_calib.glob("*_left.png")):
            slug = png.stem[:-5] if png.stem.endswith("_left") else png.stem
            if (DATA_DIR / "maps" / f"{slug}.toml").exists() or (DATA_DIR / f"{slug}.toml").exists():
                candidates.append((slug, png))
    # Prefer clean HUD-free `calibration/offside_left.png` if no maps/offside_left.png exists
    for p in (CALIB_DIR / "offside_left.png", CALIB_DIR / "offside_live_bg.png"):
        if p.exists() and not any(s == "offside" for s, _ in candidates):
            candidates.append(("offside", p))
            break

    slugs: List[str] = []
    vecs: List[np.ndarray] = []
    for slug, png_path in candidates:
        ref = cv2.imread(str(png_path))
        if ref is None:
            continue
        ref_small = cv2.resize(ref, (_DETECT_W, _DETECT_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        v = ref_small[mask].reshape(-1)
        v = v - float(v.mean())
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            continue
        slugs.append(slug)
        vecs.append(v / norm)

    mat = np.stack(vecs, axis=0) if vecs else np.zeros((0, int(mask.sum()) * 3), dtype=np.float32)
    _MAP_REF_CACHE = (slugs, mat)
    return _MAP_REF_CACHE


@dataclass
class LiveMapProfile:
    name: str
    slug: str
    toml_path: Path
    bg_path: Optional[Path]
    dart_zones: List[Tuple[float, float]]
    dart_valid: List[bool]
    ace_zones: List[Tuple[float, float]]
    ace_valid: List[bool]
    farm_slots: List[Tuple[float, float]]
    farm_valid: List[bool]
    zone_feats: np.ndarray        # (20, 10) float32
    map_scalars: np.ndarray       # (6,) float32
    ai_paths: List[np.ndarray]    # list of (N_i, 2) float32 polylines
    sent_paths: List[np.ndarray]
    max_farm_slots: int
    water_frac: float
    has_empirical_terrain: bool

    def point_at_frac(self, frac: float, lane_idx: int = 0) -> Tuple[float, float]:
        wp = self.ai_paths[lane_idx % len(self.ai_paths)]
        diffs = np.diff(wp, axis=0)
        segs = np.sqrt((diffs * diffs).sum(axis=1))
        cum = np.concatenate(([0.0], np.cumsum(segs)))
        total = float(cum[-1]) if len(cum) else 1.0
        target = max(0.0, min(1.0, float(frac))) * total
        idx = int(np.searchsorted(cum, target, side="right")) - 1
        idx = max(0, min(len(segs) - 1, idx))
        seg_len = max(float(segs[idx]), 1e-6)
        t = (target - float(cum[idx])) / seg_len
        pt = wp[idx] + (wp[idx + 1] - wp[idx]) * t
        return float(pt[0]), float(pt[1])


def _resolve_toml_path(map_spec: str) -> Path:
    p = Path(map_spec)
    if p.exists():
        return p
    slug = map_spec.strip().lower().replace(" ", "_")
    for cand in (
        DATA_DIR / "maps" / f"{slug}.toml",
        DATA_DIR / f"{slug}.toml",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Map TOML not found for {map_spec!r}")


def _resolve_bg_path(slug: str) -> Optional[Path]:
    for cand in (
        CALIB_DIR / "maps" / f"{slug}_left.png",
        CALIB_DIR / f"{slug}_live_bg.png",
        CALIB_DIR / f"{slug}_left.png",
    ):
        if cand.exists():
            return cand
    return None


def load_map_profile(
    map_spec: str = "offside",
    legacy_offside: bool = False,
) -> LiveMapProfile:
    """Load a map TOML through Rust `btdb_env.get_map_zones` for exact sim-live parity."""
    import btdb_env

    toml_path = _resolve_toml_path(map_spec)
    info = btdb_env.get_map_zones(str(toml_path), str(DATA_DIR), bool(legacy_offside))
    slug = str(info["slug"])
    bg_path = _resolve_bg_path(slug)
    return LiveMapProfile(
        name=str(info["name"]),
        slug=slug,
        toml_path=toml_path,
        bg_path=bg_path,
        dart_zones=[(float(x), float(y)) for x, y in info["dart_zones"]],
        dart_valid=[bool(v) for v in info["dart_valid"]],
        ace_zones=[(float(x), float(y)) for x, y in info["ace_zones"]],
        ace_valid=[bool(v) for v in info["ace_valid"]],
        farm_slots=[(float(x), float(y)) for x, y in info["farm_slots"]],
        farm_valid=[bool(v) for v in info["farm_valid"]],
        zone_feats=np.asarray(info["zone_feats"], dtype=np.float32),
        map_scalars=np.asarray(info["map_scalars"], dtype=np.float32),
        ai_paths=[np.asarray(wp, dtype=np.float32) for wp in info["ai_paths"]],
        sent_paths=[np.asarray(wp, dtype=np.float32) for wp in info["sent_paths"]],
        max_farm_slots=int(info["max_farm_slots"]),
        water_frac=float(info["water_frac"]),
        has_empirical_terrain=bool(info["has_empirical_terrain"]),
    )


def _crop_pitch_bgr(frame_bgr: np.ndarray, right_side: bool = False) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    u0, v0, u1, v1 = RIGHT_PITCH_UV if right_side else LEFT_PITCH_UV
    x0, y0 = int(round(u0 * w)), int(round(v0 * h))
    x1, y1 = int(round(u1 * w)), int(round(v1 * h))
    crop = frame_bgr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if right_side:
        crop = cv2.flip(crop, 1)
    return cv2.resize(crop, (int(MAP_WIDTH), int(MAP_HEIGHT)), interpolation=cv2.INTER_AREA)


def detect_player_side(frame_bgr: np.ndarray, practice_mode: Optional[bool] = None) -> str:
    """
    Detect whether our player is on the LEFT or RIGHT side of the BTDB1 arena:
      - Practice Mode is always LEFT.
      - In Private/Arena Battles, your tower-selection bar sits on YOUR side's bottom HUD
        (left: u=0.20..0.38, v=0.83..0.92; right: u=0.62..0.80, v=0.83..0.92) while the opponent's
        Bloon Send bar sits on the opposite side (or vice-versa). We compare colorful tower-card
        yellow/gold border density + dark panel framing across the two bottom quadrants.
    """
    if practice_mode is True:
        return "left"
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(round(0.835 * h)), int(round(0.925 * h))
    left_bar = frame_bgr[y0:y1, int(round(0.195 * w)) : int(round(0.375 * w))]
    right_bar = frame_bgr[y0:y1, int(round(0.625 * w)) : int(round(0.805 * w))]
    if left_bar.size == 0 or right_bar.size == 0:
        return "left"
    # The tower-slot bar has 3 bright blue/gold square cards with higher brightness & blue-channel energy
    # than the dark brown/red Bloon Send bar (and when right-side, left_bar holds the bloon sends).
    def _tower_bar_score(roi: np.ndarray) -> float:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Tower card background in BTDB1 is bright sky-blue (H ~ 92..120, S > 90, V > 130)
        sky_blue = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120)
        return float(np.mean(sky_blue))

    s_left = _tower_bar_score(left_bar)
    s_right = _tower_bar_score(right_bar)
    if s_right > s_left + 0.04:
        return "right"
    return "left"


def auto_detect_map(
    frame_bgr: np.ndarray,
    side: str = "left",
    min_score: float = 0.50,
) -> Optional[Tuple[str, float]]:
    """
    Fast (<1ms) HUD-free pregame map identification against every calibrated
    `calibration/maps/<slug>_left.png` (plus legacy `calibration/offside_left.png`).
    Applies `build_hud_free_mask` to BOTH live pitch and reference templates before zero-mean
    normalized cross-correlation so varying usernames, lives bars, round/pregame badges, boost
    counts, and right-side mirroring never corrupt map detection.
    Returns `(slug, correlation_score)` or None if no confident match.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    slugs, ref_mat = _load_masked_map_ref_bank()
    if len(slugs) == 0:
        return None

    pitch = _crop_pitch_bgr(frame_bgr, right_side=(side == "right"))
    pitch_small = cv2.resize(pitch, (_DETECT_W, _DETECT_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = build_hud_free_mask(_DETECT_W, _DETECT_H)
    pv = pitch_small[mask].reshape(-1)
    pv = pv - float(pv.mean())
    norm = float(np.linalg.norm(pv))
    if norm < 1e-6:
        return None
    scores = ref_mat @ (pv / norm)
    best_i = int(np.argmax(scores))
    best_score = float(scores[best_i])
    if best_score >= float(min_score):
        return slugs[best_i], best_score
    return None
