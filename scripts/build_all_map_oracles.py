"""
CPU-Only Throttled 66-Map Oracle Cache Pre-Builder & Geometry Scanner.

Scans all `data/maps/*.toml` maps, extracts exact simulator-faithful track and terrain
geometry (`ai_rbs`, `sent_rbs`, `ai_px`, `sent_px`, `sp==ap`, `ai_lanes`, `sent_lanes`,
`loops`, `crossings`, `water_frac`, `terrain_lut`), checks `data/oracle_cache/` for
existing valid `*_k128_f17_v2.json` caches (NEVER overwriting or deleting any existing
cache file), and builds + validates finite `(1, 3, 128, 17)` / `(1, 3, 128, 2)` V5
placement oracle caches for every uncached map using throttled Rayon CPU threads.

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    $env:RAYON_NUM_THREADS="4"
    .venv/Scripts/python.exe scripts/build_all_map_oracles.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Enforce CPU-only and throttled Rayon BEFORE importing btdb_env so we never
# compete with active GPU rollout thread pools.
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _preparse_rayon_threads(argv: Sequence[str]) -> int:
    threads = int(os.environ.get("RAYON_NUM_THREADS", "4") or "4")
    for idx, tok in enumerate(argv):
        if tok == "--rayon-threads" and idx + 1 < len(argv):
            threads = int(argv[idx + 1])
        elif tok.startswith("--rayon-threads="):
            threads = int(tok.split("=", 1)[1])
    return max(1, threads)


_RAYON_THREADS = _preparse_rayon_threads(sys.argv[1:])
os.environ["RAYON_NUM_THREADS"] = str(_RAYON_THREADS)

import numpy as np
from PIL import Image

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

K_PER_KIND = 128
FEAT_DIM = 17
SCHEMA_VER = 2
DEFAULT_RED_SPEED_PX_S = 94.77


def load_toml(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_default_red_speed(data_dir: Path) -> float:
    bloons_path = data_dir / "bloons.toml"
    if bloons_path.exists():
        cfg = load_toml(bloons_path)
        val = cfg.get("red_speed_px_per_s")
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return DEFAULT_RED_SPEED_PX_S


def effective_paths(cfg: Dict[str, Any]) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """Matches Rust `MapConfig::effective_ai_paths` / `effective_sent_paths`."""
    raw_ai = cfg.get("ai_paths") or []
    if not raw_ai and cfg.get("ai_path"):
        raw_ai = [cfg["ai_path"]]
    ai_paths = [[(float(p[0]), float(p[1])) for p in lane] for lane in raw_ai if len(lane) >= 2]

    raw_sent = cfg.get("sent_paths") or []
    if not raw_sent and cfg.get("sent_path"):
        raw_sent = [cfg["sent_path"]]
    if not raw_sent:
        sent_paths = [list(lane) for lane in ai_paths]
    else:
        sent_paths = [[(float(p[0]), float(p[1])) for p in lane] for lane in raw_sent if len(lane) >= 2]
    return ai_paths, sent_paths


def polyline_length(pts: Sequence[Tuple[float, float]]) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def paths_equal(
    a: Sequence[Sequence[Tuple[float, float]]],
    b: Sequence[Sequence[Tuple[float, float]]],
    tol: float = 1e-4,
) -> bool:
    if len(a) != len(b):
        return False
    for la, lb in zip(a, b):
        if len(la) != len(lb):
            return False
        for (ax, ay), (bx, by) in zip(la, lb):
            if abs(ax - bx) > tol or abs(ay - by) > tol:
                return False
    return True


def _lane_bidirectional_dist(
    a_pts: Sequence[Tuple[float, float]],
    b_pts: Sequence[Tuple[float, float]],
) -> Tuple[float, float]:
    """Return `(median_dist, p90_dist)` between two resampled polylines."""
    xy_a, _ = resample_polyline(a_pts, step=8.0)
    xy_b, _ = resample_polyline(b_pts, step=8.0)
    if len(xy_a) == 0 or len(xy_b) == 0:
        return 1e9, 1e9
    diff = xy_a[:, None, :] - xy_b[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    d_ab = np.min(dmat, axis=1)
    d_ba = np.min(dmat, axis=0)
    both = np.concatenate([d_ab, d_ba])
    return float(np.median(both)), float(np.percentile(both, 90))


def paths_reversed_equal(
    a: Sequence[Sequence[Tuple[float, float]]],
    b: Sequence[Sequence[Tuple[float, float]]],
    endpoint_tol: float = 24.0,
    median_tol: float = 8.0,
    p90_tol: float = 16.0,
) -> bool:
    """True when `sent_paths` traces the exact same physical road as `ai_paths` in reverse."""
    if len(a) != len(b) or len(a) == 0:
        return False
    for la, lb in zip(a, b):
        if len(la) < 2 or len(lb) < 2:
            return False
        if math.hypot(la[0][0] - lb[-1][0], la[0][1] - lb[-1][1]) > endpoint_tol:
            return False
        if math.hypot(la[-1][0] - lb[0][0], la[-1][1] - lb[0][1]) > endpoint_tol:
            return False
        med, p90 = _lane_bidirectional_dist(la, lb)
        if med > median_tol or p90 > p90_tol:
            return False
    return True


def paths_same_road_forward(
    a: Sequence[Sequence[Tuple[float, float]]],
    b: Sequence[Sequence[Tuple[float, float]]],
    endpoint_tol: float = 24.0,
    median_tol: float = 8.0,
    p90_tol: float = 16.0,
) -> bool:
    """True when `sent_paths` traces the same physical road in the same direction (even with waypoint jitter)."""
    if len(a) != len(b) or len(a) == 0:
        return False
    for la, lb in zip(a, b):
        if len(la) < 2 or len(lb) < 2:
            return False
        if math.hypot(la[0][0] - lb[0][0], la[0][1] - lb[0][1]) > endpoint_tol:
            return False
        if math.hypot(la[-1][0] - lb[-1][0], la[-1][1] - lb[-1][1]) > endpoint_tol:
            return False
        med, p90 = _lane_bidirectional_dist(la, lb)
        if med > median_tol or p90 > p90_tol:
            return False
    return True


def resample_polyline(pts: Sequence[Tuple[float, float]], step: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly resample a polyline at `step` px intervals, returning `(xy, s)`."""
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 1e-6:
        return arr[:1], np.array([0.0], dtype=np.float64)
    n = max(2, int(math.ceil(total / step)) + 1)
    s_vals = np.linspace(0.0, total, n)
    xs = np.interp(s_vals, cum, arr[:, 0])
    ys = np.interp(s_vals, cum, arr[:, 1])
    return np.stack([xs, ys], axis=1), s_vals


def _seg_intersect(
    a0: Tuple[float, float],
    a1: Tuple[float, float],
    b0: Tuple[float, float],
    b1: Tuple[float, float],
    eps: float = 1e-6,
    min_sin_angle: float = 0.34,  # >= ~20 degrees transverse crossing (filters parallel overlap jitter)
) -> Optional[Tuple[float, float]]:
    """Return intersection point of closed segments a0-a1 and b0-b1 if they transversely cross."""
    ax, ay = a1[0] - a0[0], a1[1] - a0[1]
    bx, by = b1[0] - b0[0], b1[1] - b0[1]
    alen = math.hypot(ax, ay)
    blen = math.hypot(bx, by)
    if alen < 1e-6 or blen < 1e-6:
        return None
    denom = ax * by - ay * bx
    if abs(denom) / (alen * blen) < min_sin_angle:
        return None
    dx, dy = b0[0] - a0[0], b0[1] - a0[1]
    t = (dx * by - dy * bx) / denom
    u = (dx * ay - dy * ax) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        return (a0[0] + t * ax, a0[1] + t * ay)
    return None


def _cluster_points(pts: Sequence[Tuple[float, float]], radius: float = 18.0) -> List[Tuple[float, float]]:
    clusters: List[Tuple[float, float]] = []
    r2 = radius * radius
    for px, py in pts:
        merged = False
        for cx, cy in clusters:
            if (px - cx) * (px - cx) + (py - cy) * (py - cy) <= r2:
                merged = True
                break
        if not merged:
            clusters.append((px, py))
    return clusters


def analyze_track_topology(
    ai_paths: Sequence[Sequence[Tuple[float, float]]],
    sent_paths: Sequence[Sequence[Tuple[float, float]]],
    same_paths: bool,
    rev_paths: bool,
) -> Dict[str, Any]:
    """
    Compute deterministic track topology descriptors across all unique lanes:
      - `loops`: count of distinct closed/revisited cycles (arc >= 140 px, closure <= 34 px,
        excursion >= 48 px) summed across unique lanes.
      - `crossings`: count of spatially distinct (18 px clustered) proper crossings
        (self-crossings with arc gap >= 40 px + inter-lane / AI-vs-Sent crossings).
      - `winding_turns`: average cumulative absolute turning angle / (2*pi) on AI lanes.
      - `retrace_frac`: fraction of AI lane length lying within 16 px of another point on the
        same lane separated by >= 100 px of arc length (captures multi-lap circles/loops).
      - `bbox_coverage`: fraction of 480x640 playfield covered by track bounding box.
    """
    unique_lanes: List[Sequence[Tuple[float, float]]] = list(ai_paths)
    if not same_paths and not rev_paths:
        unique_lanes.extend(sent_paths)

    # 1. Crossings (within-lane self-crossings + inter-lane crossings)
    raw_crossings: List[Tuple[float, float]] = []
    lane_segs: List[List[Tuple[Tuple[float, float], Tuple[float, float], float]]] = []
    for lane in unique_lanes:
        segs = []
        s_acc = 0.0
        for p0, p1 in zip(lane[:-1], lane[1:]):
            slen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if slen > 1e-3:
                segs.append((p0, p1, s_acc + 0.5 * slen))
                s_acc += slen
        lane_segs.append(segs)

    # Within-lane self-crossings (require arc gap >= 40 px so sharp bends don't false-trigger)
    for segs in lane_segs:
        m = len(segs)
        for i in range(m):
            a0, a1, sa = segs[i]
            for j in range(i + 2, m):
                b0, b1, sb = segs[j]
                if sb - sa < 40.0:
                    continue
                hit = _seg_intersect(a0, a1, b0, b1)
                if hit is not None:
                    raw_crossings.append(hit)

    # Inter-lane crossings (ignore shared start/end spawn portals within 18 px of endpoints)
    for li in range(len(lane_segs)):
        for lj in range(li + 1, len(lane_segs)):
            ep_i = [unique_lanes[li][0], unique_lanes[li][-1]]
            ep_j = [unique_lanes[lj][0], unique_lanes[lj][-1]]
            for a0, a1, _ in lane_segs[li]:
                for b0, b1, _ in lane_segs[lj]:
                    hit = _seg_intersect(a0, a1, b0, b1)
                    if hit is not None:
                        near_portal = any(
                            math.hypot(hit[0] - px, hit[1] - py) < 18.0 for px, py in (ep_i + ep_j)
                        )
                        if not near_portal:
                            raw_crossings.append(hit)

    clustered_crossings = _cluster_points(raw_crossings, radius=18.0)

    # 2. Loops, winding turns, and retrace fraction on unique lanes
    total_loops = 0
    ai_winding_turns: List[float] = []
    ai_retrace_fracs: List[float] = []
    all_xs: List[float] = []
    all_ys: List[float] = []

    for idx, lane in enumerate(unique_lanes):
        xy, s_vals = resample_polyline(lane, step=4.0)
        n = len(xy)
        if n < 4:
            continue
        all_xs.extend(xy[:, 0].tolist())
        all_ys.extend(xy[:, 1].tolist())

        # Pairwise distance matrix (n <= ~900, fast in numpy)
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
        arc_gap = np.abs(s_vals[:, None] - s_vals[None, :])

        # Retrace fraction: points within 16px of another point >= 100px away along the lane
        retrace_mask = np.any((dist <= 16.0) & (arc_gap >= 100.0), axis=1)
        retrace_frac = float(np.mean(retrace_mask))

        # Cumulative unsigned turning angle / (2*pi)
        vecs = np.diff(xy, axis=0)
        norms = np.hypot(vecs[:, 0], vecs[:, 1])
        valid_v = norms > 1e-6
        vecs = vecs[valid_v]
        norms = norms[valid_v]
        if len(vecs) >= 2:
            unit = vecs / norms[:, None]
            dots = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0)
            angles = np.arccos(dots)
            turns = float(np.sum(angles) / (2.0 * math.pi))
        else:
            turns = 0.0

        if idx < len(ai_paths):
            ai_winding_turns.append(turns)
            ai_retrace_fracs.append(retrace_frac)

        # Greedy closed-loop extraction:
        # Walk i forward; find the earliest j with s[j]-s[i] >= 140px, dist(i,j) <= 34px,
        # and max excursion from i along [i..j] >= 48px. Advance i to j after recording a loop.
        i = 0
        lane_loops = 0
        while i < n:
            # Candidate j indices satisfying arc gap & closure
            cand_j = np.where((s_vals - s_vals[i] >= 140.0) & (dist[i] <= 34.0))[0]
            found = None
            for j in cand_j:
                if float(np.max(dist[i, i : j + 1])) >= 48.0:
                    found = int(j)
                    break
            if found is not None:
                lane_loops += 1
                i = found + 1
            else:
                i += 1
        total_loops += lane_loops

    bbox_cov = 0.0
    if all_xs and all_ys:
        bw = max(all_xs) - min(all_xs)
        bh = max(all_ys) - min(all_ys)
        bbox_cov = max(0.0, min(1.0, (bw * bh) / (480.0 * 640.0)))

    return {
        "loops": int(total_loops),
        "crossings": int(len(clustered_crossings)),
        "winding_turns": round(float(np.mean(ai_winding_turns)) if ai_winding_turns else 0.0, 2),
        "retrace_frac": round(float(np.mean(ai_retrace_fracs)) if ai_retrace_fracs else 0.0, 4),
        "bbox_cov": round(bbox_cov, 3),
    }


def resolve_terrain_path(terrain_rel: Optional[str], toml_path: Path) -> Optional[Path]:
    """Matches Rust `MapConfig::load_from_file` + `resolve_terrain_path`."""
    if not terrain_rel:
        return None
    p = Path(terrain_rel)
    if p.is_absolute() and p.exists():
        return p
    parent = toml_path.parent
    if parent.name == "maps":
        base_dir = parent.parent.parent
    elif parent.name == "data":
        base_dir = parent.parent
    else:
        base_dir = parent
    joined = base_dir / p
    if joined.exists():
        return joined
    if p.exists():
        return p
    return None


def analyze_terrain_lut(
    png_path: Optional[Path],
    width: float,
    height: float,
    lut_cell_size: float,
) -> Dict[str, Any]:
    """
    Replicates Rust `load_terrain_png` pixel bucketing on the exact `(lut_w, lut_h)` grid:
      - pix <= 42  -> TERRAIN_LAND (0)
      - pix <= 127 -> TERRAIN_TRACK (1)
      - pix <= 212 -> TERRAIN_WATER (2)
      - pix > 212  -> TERRAIN_BLOCKED (3)
    """
    if png_path is None or not png_path.exists():
        return {
            "terrain_lut_exists": False,
            "land_frac": None,
            "track_frac": None,
            "water_frac": None,
            "blocked_frac": None,
            "png_size": None,
        }
    lut_cell = max(1.0, float(lut_cell_size))
    lut_w = int(math.ceil(width / lut_cell))
    lut_h = int(math.ceil(height / lut_cell))
    with Image.open(png_path) as im:
        pw, ph = im.size
        # Take channel 0 identically to Rust `bytes[(sy * pw + sx) * bpp]`
        arr = np.asarray(im)
        if arr.ndim == 3:
            ch0 = arr[:, :, 0]
        else:
            ch0 = arr
    sy = np.minimum((np.arange(lut_h) * ph) // lut_h, max(0, ph - 1))
    sx = np.minimum((np.arange(lut_w) * pw) // lut_w, max(0, pw - 1))
    sampled = ch0[np.ix_(sy, sx)]
    total = float(lut_w * lut_h)
    land = float(np.sum(sampled <= 42)) / total
    track = float(np.sum((sampled > 42) & (sampled <= 127))) / total
    water = float(np.sum((sampled > 127) & (sampled <= 212))) / total
    blocked = float(np.sum(sampled > 212)) / total
    return {
        "terrain_lut_exists": True,
        "land_frac": round(land, 5),
        "track_frac": round(track, 5),
        "water_frac": round(water, 5),
        "blocked_frac": round(blocked, 5),
        "png_size": [int(pw), int(ph)],
    }


def validate_oracle_arrays(
    cf: np.ndarray,
    cxy: np.ndarray,
    expected_m: int = 1,
    k: int = K_PER_KIND,
    feat_dim: int = FEAT_DIM,
) -> Tuple[bool, str, Dict[str, Any]]:
    if cf.shape != (expected_m, 3, k, feat_dim):
        return False, f"cand_feats shape {cf.shape} != {(expected_m, 3, k, feat_dim)}", {}
    if cxy.shape != (expected_m, 3, k, 2):
        return False, f"cand_xy shape {cxy.shape} != {(expected_m, 3, k, 2)}", {}
    if not np.all(np.isfinite(cf)):
        bad = int(np.sum(~np.isfinite(cf)))
        return False, f"non-finite values in cand_feats ({bad})", {}
    if not np.all(np.isfinite(cxy)):
        bad = int(np.sum(~np.isfinite(cxy)))
        return False, f"non-finite values in cand_xy ({bad})", {}

    # Extract summary diagnostics for the first map (index 0)
    f0 = cf[0]  # (3, K, 17)
    xy0 = cxy[0]  # (3, K, 2)
    valid_counts = [int(np.sum(f0[kind, :, 0] > 0.5)) for kind in range(3)]

    def _kind_stats(kind: int) -> Dict[str, float]:
        mask = f0[kind, :, 0] > 0.5
        if not np.any(mask):
            return {
                "valid": 0,
                "max_role0": 0.0,
                "max_role1": 0.0,
                "max_role2": 0.0,
                "top8_ai": 0.0,
                "top8_sent": 0.0,
                "max_cov55": 0.0,
                "max_cov132": 0.0,
                "max_straight": 0.0,
                "max_bend": 0.0,
                "mean_clear": 0.0,
                "xy_span_x": 0.0,
                "xy_span_y": 0.0,
            }
        fk = f0[kind, mask]
        xyk = xy0[kind, mask]
        top_n = min(8, len(fk))
        return {
            "valid": int(len(fk)),
            "max_role0": round(float(np.max(fk[:, 3])), 4),
            "max_role1": round(float(np.max(fk[:, 4])), 4),
            "max_role2": round(float(np.max(fk[:, 5])), 4),
            "top8_ai": round(float(np.mean(np.sort(fk[:, 6])[-top_n:])), 4),
            "top8_sent": round(float(np.mean(np.sort(fk[:, 7])[-top_n:])), 4),
            "max_cov55": round(float(np.max(fk[:, 10])), 4),
            "max_cov132": round(float(np.max(fk[:, 11])), 4),
            "max_straight": round(float(np.max(fk[:, 12])), 4),
            "max_bend": round(float(np.max(fk[:, 13])), 4),
            "mean_clear": round(float(np.mean(fk[:, 16])), 4),
            "xy_span_x": round(float(np.max(xyk[:, 0]) - np.min(xyk[:, 0])), 1),
            "xy_span_y": round(float(np.max(xyk[:, 1]) - np.min(xyk[:, 1])), 1),
        }

    stats = {
        "valid_dart": valid_counts[0],
        "valid_farm": valid_counts[1],
        "valid_ace": valid_counts[2],
        "dart": _kind_stats(0),
        "farm": _kind_stats(1),
        "ace": _kind_stats(2),
    }
    return True, "ok", stats


def validate_existing_cache_file(
    cache_path: Path,
    expected_slug: str,
    expected_hash_12: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Validate an existing `*_k128_f17_v2.json` file on disk WITHOUT modifying it."""
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            parsed = json.load(f)
    except Exception as exc:
        return False, f"json_load_error: {exc}", None

    if parsed.get("schema_ver") != SCHEMA_VER:
        return False, f"schema_ver={parsed.get('schema_ver')} != {SCHEMA_VER}", None
    if parsed.get("feat_dim") != FEAT_DIM:
        return False, f"feat_dim={parsed.get('feat_dim')} != {FEAT_DIM}", None
    if parsed.get("k_per_kind") != K_PER_KIND:
        return False, f"k_per_kind={parsed.get('k_per_kind')} != {K_PER_KIND}", None
    if parsed.get("map_slug") != expected_slug:
        return False, f"map_slug={parsed.get('map_slug')} != {expected_slug}", None
    if parsed.get("sim_hash_12") != expected_hash_12:
        return False, f"sim_hash_12={parsed.get('sim_hash_12')} != {expected_hash_12}", None

    cf = np.asarray(parsed.get("cand_feats"), dtype=np.float32)
    cxy = np.asarray(parsed.get("cand_xy"), dtype=np.float32)
    if cf.ndim == 3:
        cf = cf[None, ...]
    if cxy.ndim == 3:
        cxy = cxy[None, ...]
    ok, msg, stats = validate_oracle_arrays(cf, cxy, expected_m=1)
    if not ok:
        return False, msg, None
    stats["cached_elapsed_s"] = parsed.get("elapsed_s")
    return True, "ok", stats


def parse_map_geometry(toml_path: Path, default_red_speed: float) -> Dict[str, Any]:
    cfg = load_toml(toml_path)
    name = str(cfg.get("name", toml_path.stem))
    slug = str(cfg.get("slug") or toml_path.stem)
    width = float(cfg.get("width", 480.0))
    height = float(cfg.get("height", 640.0))
    target_rbs = float(cfg.get("target_rbs", 0.0))
    lut_cell_size = float(cfg.get("lut_cell_size", 2.0))

    ai_paths, sent_paths = effective_paths(cfg)
    ai_lens = [polyline_length(p) for p in ai_paths]
    sent_lens = [polyline_length(p) for p in sent_paths]
    ai_px = float(np.mean(ai_lens)) if ai_lens else 0.0
    sent_px = float(np.mean(sent_lens)) if sent_lens else 0.0

    # Matches Rust `BattleMap::effective_red_speed`, `ai_rbs`, `sent_rbs`
    if target_rbs > 0.0 and ai_px > 0.0:
        eff_red_speed = ai_px / target_rbs
    else:
        eff_red_speed = default_red_speed

    ai_rbs = ai_px / eff_red_speed if eff_red_speed > 0 else 0.0
    sent_rbs = sent_px / eff_red_speed if eff_red_speed > 0 else 0.0
    raw_ai_rbs = ai_px / default_red_speed
    raw_sent_rbs = sent_px / default_red_speed

    sp_eq_ap = paths_equal(ai_paths, sent_paths)
    sp_rev_ap = (not sp_eq_ap) and paths_reversed_equal(ai_paths, sent_paths)
    sp_approx_ap = sp_eq_ap or paths_same_road_forward(ai_paths, sent_paths)

    topo = analyze_track_topology(ai_paths, sent_paths, sp_approx_ap, sp_rev_ap)

    terrain_rel = cfg.get("terrain_lut")
    terrain_path = resolve_terrain_path(terrain_rel, toml_path)
    terrain_info = analyze_terrain_lut(terrain_path, width, height, lut_cell_size)

    return {
        "toml_path": str(toml_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "name": name,
        "slug": slug,
        "width": width,
        "height": height,
        "target_rbs": round(target_rbs, 3),
        "eff_red_speed": round(eff_red_speed, 3),
        "ai_px": round(ai_px, 1),
        "sent_px": round(sent_px, 1),
        "ai_rbs": round(ai_rbs, 2),
        "sent_rbs": round(sent_rbs, 2),
        "raw_ai_rbs": round(raw_ai_rbs, 2),
        "raw_sent_rbs": round(raw_sent_rbs, 2),
        "sp_eq_ap": sp_eq_ap,
        "sp_approx_ap": sp_approx_ap,
        "sp_rev_ap": sp_rev_ap,
        "ai_lanes": len(ai_paths),
        "sent_lanes": len(sent_paths),
        "ai_lane_px_min": round(min(ai_lens), 1) if ai_lens else 0.0,
        "ai_lane_px_max": round(max(ai_lens), 1) if ai_lens else 0.0,
        "sent_lane_px_min": round(min(sent_lens), 1) if sent_lens else 0.0,
        "sent_lane_px_max": round(max(sent_lens), 1) if sent_lens else 0.0,
        "loops": topo["loops"],
        "crossings": topo["crossings"],
        "winding_turns": topo["winding_turns"],
        "retrace_frac": topo["retrace_frac"],
        "bbox_cov": topo["bbox_cov"],
        "terrain_lut_field": terrain_rel,
        "terrain_lut_resolved": (
            str(terrain_path.relative_to(REPO_ROOT)).replace("\\", "/")
            if terrain_path is not None and terrain_path.is_relative_to(REPO_ROOT)
            else (str(terrain_path) if terrain_path is not None else None)
        ),
        **terrain_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan all 66 maps and build missing V5 k128_f17_v2 oracle caches (CPU-only, throttled Rayon)."
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory (default: data)")
    parser.add_argument("--maps-dir", type=str, default="data/maps", help="Maps TOML directory (default: data/maps)")
    parser.add_argument("--rayon-threads", type=int, default=4, help="Rayon thread count (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Scan geometry & existing caches without building new ones.")
    parser.add_argument("--only-slugs", nargs="*", default=None, help="Optional subset of map slugs to process.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to write full JSON summary.")
    args = parser.parse_args()

    # Import btdb_env strictly AFTER env vars are locked
    import btdb_env

    data_dir = (REPO_ROOT / args.data_dir).resolve()
    maps_dir = (REPO_ROOT / args.maps_dir).resolve()
    cache_dir = data_dir / "oracle_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    default_red_speed = load_default_red_speed(data_dir)
    toml_files = sorted(maps_dir.glob("*.toml"), key=lambda p: p.stem)
    if args.only_slugs:
        wanted = {s.strip().lower() for s in args.only_slugs}
        toml_files = [p for p in toml_files if p.stem.lower() in wanted]

    existing_cache_files_before = sorted(cache_dir.glob("*_k128_f17_v2.json"))
    print(
        f"[INIT] maps={len(toml_files)} | cache_files_before={len(existing_cache_files_before)} "
        f"| RAYON_NUM_THREADS={os.environ['RAYON_NUM_THREADS']} "
        f"| CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} "
        f"| default_red_speed={default_red_speed:.2f} px/s",
        flush=True,
    )

    records: List[Dict[str, Any]] = []
    counts = {
        "cached_existing": 0,
        "built_new": 0,
        "skipped_no_terrain": 0,
        "skipped_dry_run": 0,
        "failed": 0,
        "invalid_existing": 0,
    }
    t_all = time.perf_counter()

    for idx, toml_path in enumerate(toml_files, start=1):
        t0 = time.perf_counter()
        try:
            geom = parse_map_geometry(toml_path, default_red_speed)
        except Exception as exc:
            counts["failed"] += 1
            rec = {
                "toml_path": str(toml_path),
                "slug": toml_path.stem,
                "cache_status": "PARSE_FAILED",
                "error": str(exc),
            }
            records.append(rec)
            print(f"[{idx:02d}/{len(toml_files):02d}] {toml_path.stem:24s} PARSE_FAILED: {exc}", flush=True)
            continue

        slug = geom["slug"]
        if not geom["terrain_lut_exists"]:
            counts["skipped_no_terrain"] += 1
            geom["cache_status"] = "SKIPPED_NO_TERRAIN_LUT"
            geom["sim_hash_12"] = None
            geom["cache_file"] = None
            geom["oracle_stats"] = None
            geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
            records.append(geom)
            print(
                f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} SKIPPED_NO_TERRAIN_LUT "
                f"(field={geom['terrain_lut_field']!r})",
                flush=True,
            )
            continue

        try:
            env = btdb_env.VecOffsideEnv(
                data_dir=str(data_dir),
                num_envs=1,
                map_paths=[str(toml_path)],
                use_legacy_offside_zones=False,
            )
            sim_hash_full = env.sim_hash()
            sim_hash_12 = sim_hash_full[:12]
            cache_filename = f"{slug}_{sim_hash_12}_k{K_PER_KIND}_f{FEAT_DIM}_v{SCHEMA_VER}.json"
            cache_path = cache_dir / cache_filename

            geom["sim_hash_12"] = sim_hash_12
            geom["cache_file"] = cache_filename

            if cache_path.exists():
                # Existing cache file: validate from disk first, NEVER overwrite or delete!
                ok_disk, msg_disk, disk_stats = validate_existing_cache_file(cache_path, slug, sim_hash_12)
                if not ok_disk:
                    counts["invalid_existing"] += 1
                    geom["cache_status"] = "INVALID_EXISTING_UNTOUCHED"
                    geom["error"] = msg_disk
                    geom["oracle_stats"] = None
                    geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} INVALID_EXISTING_UNTOUCHED: {msg_disk}",
                        flush=True,
                    )
                    continue

                # Also verify runtime v5_oracle_table(128) load parity (strict cache hit, zero overwrite)
                cf_np, cxy_np = env.v5_oracle_table(K_PER_KIND)
                ok_rt, msg_rt, rt_stats = validate_oracle_arrays(np.asarray(cf_np), np.asarray(cxy_np))
                if not ok_rt:
                    counts["failed"] += 1
                    geom["cache_status"] = "RUNTIME_VERIFY_FAILED"
                    geom["error"] = msg_rt
                    geom["oracle_stats"] = disk_stats
                    geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} RUNTIME_VERIFY_FAILED: {msg_rt}",
                        flush=True,
                    )
                    continue

                counts["cached_existing"] += 1
                geom["cache_status"] = "CACHED_EXISTING"
                geom["oracle_stats"] = rt_stats
                geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
                records.append(geom)
                print(
                    f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} CACHED_EXISTING "
                    f"hash={sim_hash_12} rbs={geom['sent_rbs']:5.2f}/{geom['ai_rbs']:5.2f} "
                    f"lanes={geom['ai_lanes']}/{geom['sent_lanes']} sp==ap={int(geom['sp_eq_ap'])} "
                    f"loops={geom['loops']} xing={geom['crossings']} water={geom['water_frac']*100:4.1f}% "
                    f"valid={rt_stats['valid_dart']}/{rt_stats['valid_farm']}/{rt_stats['valid_ace']} "
                    f"({geom['build_elapsed_s']:.2f}s)",
                    flush=True,
                )
            else:
                if args.dry_run:
                    counts["skipped_dry_run"] += 1
                    geom["cache_status"] = "UNCACHED_DRY_RUN"
                    geom["oracle_stats"] = None
                    geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} UNCACHED_DRY_RUN "
                        f"hash={sim_hash_12} rbs={geom['sent_rbs']:5.2f}/{geom['ai_rbs']:5.2f} "
                        f"water={geom['water_frac']*100:4.1f}%",
                        flush=True,
                    )
                    continue

                # Build NEW cache file via VecOffsideEnv.v5_oracle_table(128)
                t_build = time.perf_counter()
                cf_np, cxy_np = env.v5_oracle_table(K_PER_KIND)
                build_s = time.perf_counter() - t_build

                ok_rt, msg_rt, rt_stats = validate_oracle_arrays(np.asarray(cf_np), np.asarray(cxy_np))
                if not ok_rt:
                    counts["failed"] += 1
                    geom["cache_status"] = "BUILD_VALIDATION_FAILED"
                    geom["error"] = msg_rt
                    geom["oracle_stats"] = None
                    geom["build_elapsed_s"] = round(build_s, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} BUILD_VALIDATION_FAILED: {msg_rt}",
                        flush=True,
                    )
                    continue

                if not cache_path.exists():
                    counts["failed"] += 1
                    geom["cache_status"] = "CACHE_WRITE_MISSING"
                    geom["error"] = f"Expected cache file not written: {cache_path}"
                    geom["oracle_stats"] = rt_stats
                    geom["build_elapsed_s"] = round(build_s, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} CACHE_WRITE_MISSING",
                        flush=True,
                    )
                    continue

                ok_disk, msg_disk, _ = validate_existing_cache_file(cache_path, slug, sim_hash_12)
                if not ok_disk:
                    counts["failed"] += 1
                    geom["cache_status"] = "CACHE_DISK_INVALID"
                    geom["error"] = msg_disk
                    geom["oracle_stats"] = rt_stats
                    geom["build_elapsed_s"] = round(build_s, 3)
                    records.append(geom)
                    print(
                        f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} CACHE_DISK_INVALID: {msg_disk}",
                        flush=True,
                    )
                    continue

                counts["built_new"] += 1
                geom["cache_status"] = "BUILT_NEW"
                geom["oracle_stats"] = rt_stats
                geom["build_elapsed_s"] = round(build_s, 3)
                records.append(geom)
                print(
                    f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} BUILT_NEW       "
                    f"hash={sim_hash_12} rbs={geom['sent_rbs']:5.2f}/{geom['ai_rbs']:5.2f} "
                    f"lanes={geom['ai_lanes']}/{geom['sent_lanes']} sp==ap={int(geom['sp_eq_ap'])} "
                    f"loops={geom['loops']} xing={geom['crossings']} water={geom['water_frac']*100:4.1f}% "
                    f"valid={rt_stats['valid_dart']}/{rt_stats['valid_farm']}/{rt_stats['valid_ace']} "
                    f"({build_s:.2f}s)",
                    flush=True,
                )
        except Exception as exc:
            counts["failed"] += 1
            geom["cache_status"] = "BUILD_FAILED"
            geom["error"] = str(exc)
            geom["oracle_stats"] = None
            geom["build_elapsed_s"] = round(time.perf_counter() - t0, 3)
            records.append(geom)
            print(f"[{idx:02d}/{len(toml_files):02d}] {slug:24s} BUILD_FAILED: {exc}", flush=True)

    existing_cache_files_after = sorted(cache_dir.glob("*_k128_f17_v2.json"))
    total_elapsed = time.perf_counter() - t_all
    total_cached_before = counts["cached_existing"]
    total_cached_after = counts["cached_existing"] + counts["built_new"]

    summary = {
        "total_maps_scanned": len(toml_files),
        "rayon_threads": int(os.environ["RAYON_NUM_THREADS"]),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cache_files_on_disk_before": len(existing_cache_files_before),
        "cache_files_on_disk_after": len(existing_cache_files_after),
        "active_hash_maps_cached_before": total_cached_before,
        "active_hash_maps_cached_after": total_cached_after,
        "counts": counts,
        "total_elapsed_s": round(total_elapsed, 2),
        "maps": records,
    }

    print(
        f"\n[DONE] scanned={len(toml_files)} | active_cached={total_cached_before} -> {total_cached_after} "
        f"| built_new={counts['built_new']} | disk_files={len(existing_cache_files_before)} -> "
        f"{len(existing_cache_files_after)} | failed={counts['failed']} "
        f"| skipped_no_terrain={counts['skipped_no_terrain']} | elapsed={total_elapsed:.1f}s",
        flush=True,
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[SAVED] {out_p}", flush=True)

    return 0 if (counts["failed"] == 0 and counts["invalid_existing"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
