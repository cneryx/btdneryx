"""
Temporal 1D track-space bloon tracker for `btdb_live`.

Sits between single-frame computer vision (`vision.py::extract_bloons`) and the
policy observation builder (`state_tracker.py::build_observation`), replacing
memoryless single-frame blob-area guesses with continuous time-window tracking:

  1. Entrance-zone spawning: bloons crossing the track entrance while isolated
     are confirmed immediately (0-frame rush latency) with their exact kind/camo/regrow.
  2. 1D spline motion propagation: advances tracked bloons at exact calibrated
     BTDB1 speeds (`data/bloons.toml`) along each lane's arc-length, scaling by
     1.20x when Bloon Boost is active.
  3. Overtaking & occlusion resilience: preserves slower bloons when faster bloons
     overtake them into a single merged CV blob (e.g. Red -> Pink), bridges tower/Ace
     occlusions, and filters 1-frame mid-track pop-flash/projectile phantoms.
  4. Parent -> child pop reconciliation & dense R13 pile-up clamping: preserves
     Camo/Regrow tags across pops and never undercounts chaotic child splits.
  5. Optional known-send injection on the opponent's track when our own executor
     queues bloon sends (actions 36..58).

Outputs the exact (96,) float32 histogram matching `crates/btdb-sim/src/obs.rs`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from .config import (
    BLOON_IS_MOAB,
    BLOON_MOAB_HP,
    BLOON_NAMES,
    BLOON_RBE,
    BUCKET_FEAT_DIM,
    DATA_DIR,
    TRACK_BUCKETS,
    LiveGameSpecs,
    SendSpec,
)
from .vision import DetectedBloon


_NAME_TO_KIND: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(BLOON_NAMES)}

# Fallback speeds if data/bloons.toml cannot be read (kept in sync with data/bloons.toml)
_DEFAULT_RED_SPEED_PX_S = 85.99
_DEFAULT_SPEED_MULTS = [
    1.0, 1.4, 1.8, 3.2, 3.5,   # Red, Blue, Green, Yellow, Pink
    1.8, 2.0, 1.2, 1.8, 2.2,   # Black, White, Lead, Zebra, Rainbow
    2.5, 1.0, 0.25, 0.18,      # Ceramic, Moab, Bfb, Zomg
]
_DEFAULT_BLOON_BOOST_MULT = 1.20


@dataclass(frozen=True)
class BloonPhysicsTable:
    red_speed_px_s: float
    speed_mults: Tuple[float, ...]
    children_map: Tuple[Tuple[int, ...], ...]
    descendants_map: Tuple[frozenset, ...]
    bloon_boost_mult: float = _DEFAULT_BLOON_BOOST_MULT

    def speed_px_s(self, kind: int, bloon_boosted: bool = False) -> float:
        k = max(0, min(len(self.speed_mults) - 1, int(kind)))
        v = self.red_speed_px_s * self.speed_mults[k]
        if bloon_boosted and not BLOON_IS_MOAB[k]:
            v *= self.bloon_boost_mult
        return v

    def is_descendant(self, parent_kind: int, child_kind: int) -> bool:
        if parent_kind < 0 or parent_kind >= len(self.descendants_map):
            return False
        return child_kind in self.descendants_map[parent_kind]


def _effective_map_red_speed(map_path: Path, default_red_speed: float) -> float:
    """Compute effective Red speed `avg_ai_path_len / target_rbs` matching `BattleMap::effective_red_speed`."""
    if not map_path.exists():
        return default_red_speed
    with open(map_path, "rb") as f:
        mraw = tomllib.load(f)
    target_rbs = float(mraw.get("target_rbs", 0.0))
    if target_rbs <= 0.0:
        return default_red_speed
    lanes = mraw.get("ai_paths")
    if not lanes:
        single = mraw.get("ai_path")
        lanes = [single] if single else []
    if not lanes:
        return default_red_speed
    total_len = 0.0
    for pts in lanes:
        if len(pts) < 2:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        diffs = arr[1:] - arr[:-1]
        total_len += float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    avg_len = total_len / float(len(lanes))
    if avg_len > 0.0:
        return avg_len / target_rbs
    return default_red_speed


def load_bloon_physics(data_dir: Path = DATA_DIR, map_path: Optional[Path] = None) -> BloonPhysicsTable:
    red_speed = _DEFAULT_RED_SPEED_PX_S
    mults = list(_DEFAULT_SPEED_MULTS)
    children: List[Tuple[int, ...]] = [tuple() for _ in BLOON_NAMES]
    boost_mult = _DEFAULT_BLOON_BOOST_MULT

    bloons_toml = data_dir / "bloons.toml"
    if bloons_toml.exists():
        with open(bloons_toml, "rb") as f:
            raw = tomllib.load(f)
        red_speed = float(raw.get("red_speed_px_per_s", red_speed))
        for item in raw.get("bloons", []):
            idx = _NAME_TO_KIND.get(str(item.get("id", "")).lower())
            if idx is None:
                continue
            mults[idx] = float(item.get("speed_mult", mults[idx]))
            ch = []
            for cname in item.get("children", []):
                ci = _NAME_TO_KIND.get(str(cname).lower())
                if ci is not None:
                    ch.append(ci)
            children[idx] = tuple(ch)

    # Apply map-calibrated effective_red_speed = avg_ai_len / target_rbs (85.99 px/s on canonical Offside)
    # matching crates/btdb-sim/src/map.rs::BattleMap::effective_red_speed.
    eff_map_path = Path(map_path) if map_path is not None else (data_dir / "maps" / "offside.toml")
    red_speed = _effective_map_red_speed(eff_map_path, red_speed)

    towers_toml = data_dir / "towers.toml"
    if towers_toml.exists():
        with open(towers_toml, "rb") as f:
            t_raw = tomllib.load(f)
        boost_mult = float(t_raw.get("boosts", {}).get("bloon_boost_speed_mult", boost_mult))

    # Precompute transitive descendant sets so pop-down checks are O(1)
    desc_sets: List[frozenset] = []
    for k in range(len(BLOON_NAMES)):
        visited = set()
        stack = list(children[k])
        while stack:
            c = stack.pop()
            if c not in visited:
                visited.add(c)
                stack.extend(children[c])
        desc_sets.append(frozenset(visited))

    return BloonPhysicsTable(
        red_speed_px_s=red_speed,
        speed_mults=tuple(mults),
        children_map=tuple(children),
        descendants_map=tuple(desc_sets),
        bloon_boost_mult=boost_mult,
    )


@dataclass
class _LaneGeom:
    pts: np.ndarray        # (N, 2) float32
    cum_lens: np.ndarray   # (N,) float32
    seg_lens: np.ndarray   # (N-1,) float32
    total_len: float

    @classmethod
    def from_polyline(cls, wp: np.ndarray) -> "_LaneGeom":
        arr = np.asarray(wp, dtype=np.float32)
        if len(arr) < 2:
            arr = np.array([[0.0, 0.0], [480.0, 640.0]], dtype=np.float32)
        diffs = np.diff(arr, axis=0)
        seg_lens = np.sqrt((diffs * diffs).sum(axis=1)).clip(min=1e-6).astype(np.float32)
        cum = np.concatenate(([0.0], np.cumsum(seg_lens))).astype(np.float32)
        return cls(pts=arr, cum_lens=cum, seg_lens=seg_lens, total_len=float(cum[-1]))

    def point_at_dist(self, dist_px: float) -> Tuple[float, float]:
        d = float(np.clip(dist_px, 0.0, self.total_len))
        idx = int(np.searchsorted(self.cum_lens, d, side="right")) - 1
        idx = max(0, min(len(self.seg_lens) - 1, idx))
        t = (d - float(self.cum_lens[idx])) / max(float(self.seg_lens[idx]), 1e-6)
        t = float(np.clip(t, 0.0, 1.0))
        p = self.pts[idx] + t * (self.pts[idx + 1] - self.pts[idx])
        return float(p[0]), float(p[1])


@dataclass
class TrackedBloon:
    track_id: int
    lane_idx: int
    kind: int
    dist_px: float
    count: float = 1.0
    camo: bool = False
    regrow: bool = False
    is_sent: bool = False
    hits: int = 1
    age_s: float = 0.0
    missed_s: float = 0.0
    overlapped: bool = False
    occluded: bool = False
    x: float = 0.0
    y: float = 0.0
    moab_hp_est: float = 0.0
    low_kind_streak: int = 0
    pending_kind: int = -1

    def confirmed(self) -> bool:
        return self.hits >= 2


@dataclass
class _ScheduledSendBloon:
    spawn_time_s: float
    kind: int
    camo: bool
    regrow: bool
    lane_idx: int


class TemporalBloonTracker:
    """
    Stateful 1D track-space bloon tracker for a single player's half-field.

    Designed to run cleanly at any cadence from 4 Hz (policy step rate) up to
    30-60 Hz (sub-stepped frame polling between policy decisions).
    """

    def __init__(
        self,
        specs: LiveGameSpecs,
        physics: Optional[BloonPhysicsTable] = None,
        is_opponent: bool = False,
        entrance_frac: float = 0.14,
        entrance_px: float = 175.0,
        clear_miss_timeout_s: float = 0.32,
        occluded_miss_timeout_s: float = 0.70,
        overlap_miss_timeout_s: float = 0.90,
        max_tracks: int = 160,
    ):
        self.specs = specs
        self.physics = physics if physics is not None else load_bloon_physics()
        self.is_opponent = bool(is_opponent)
        self.entrance_frac = float(entrance_frac)
        self.entrance_px = float(entrance_px)
        self.clear_miss_timeout_s = float(clear_miss_timeout_s)
        self.occluded_miss_timeout_s = float(occluded_miss_timeout_s)
        self.overlap_miss_timeout_s = float(overlap_miss_timeout_s)
        self.max_tracks = int(max_tracks)

        self._lanes: List[_LaneGeom] = [_LaneGeom.from_polyline(specs.track_pts)]
        self._sent_lane_indices: List[int] = [0]
        self._sent_lane_rr: int = 0

        self.tracks: List[TrackedBloon] = []
        self._next_id: int = 1
        self._time_s: float = 0.0
        self._frame_count: int = 0
        self._last_round: int = 0
        self._pending_sends: List[_ScheduledSendBloon] = []
        self._bucket_excess_streak: np.ndarray = np.zeros((TRACK_BUCKETS,), dtype=np.int32)
        self.last_histogram: np.ndarray = np.zeros((TRACK_BUCKETS * BUCKET_FEAT_DIM,), dtype=np.float32)

    def reset(self) -> None:
        self.tracks.clear()
        self._pending_sends.clear()
        self._bucket_excess_streak.fill(0)
        self.last_histogram.fill(0.0)
        self._time_s = 0.0
        self._frame_count = 0
        self._last_round = 0
        self._sent_lane_rr = 0

    def set_map_profile(self, map_profile) -> None:
        """Align lane geometry with `vision.py::set_map_profile` deduplicated lane order."""
        lanes: List[_LaneGeom] = []
        seen: List[np.ndarray] = []
        sent_indices: List[int] = []

        all_ai = list(getattr(map_profile, "ai_paths", []))
        all_sent = list(getattr(map_profile, "sent_paths", []))
        for wp in all_ai + all_sent:
            arr = np.asarray(wp, dtype=np.float32)
            if len(arr) < 2:
                continue
            if any(arr.shape == prev.shape and np.allclose(arr, prev, atol=1.0) for prev in seen):
                continue
            seen.append(arr)
            lanes.append(_LaneGeom.from_polyline(arr))

        for wp in all_sent:
            arr = np.asarray(wp, dtype=np.float32)
            for idx, prev in enumerate(seen):
                if arr.shape == prev.shape and np.allclose(arr, prev, atol=1.0):
                    if idx not in sent_indices:
                        sent_indices.append(idx)
                    break

        if lanes:
            self._lanes = lanes
            self._sent_lane_indices = sent_indices if sent_indices else [0]
        else:
            self._lanes = [_LaneGeom.from_polyline(self.specs.track_pts)]
            self._sent_lane_indices = [0]
        self.reset()

    def _lane(self, lane_idx: int) -> _LaneGeom:
        if not self._lanes:
            return _LaneGeom.from_polyline(self.specs.track_pts)
        return self._lanes[int(lane_idx) % len(self._lanes)]

    def enqueue_known_send(self, send_spec: SendSpec, delay_s: float = 0.05) -> None:
        """
        Register a known outgoing bloon send (typically on the opponent's tracker
        when our executor just clicked a send button). Spawns exact bloon trains
        at their real spacing cadence and reconciles them visually down-track.
        """
        kind = _NAME_TO_KIND.get(send_spec.bloon.lower())
        if kind is None:
            return
        lane_pool = self._sent_lane_indices or [0]
        base_t = self._time_s + max(0.0, float(delay_s))
        for i in range(max(1, int(send_spec.count))):
            lane_idx = lane_pool[self._sent_lane_rr % len(lane_pool)]
            self._sent_lane_rr += 1
            self._pending_sends.append(
                _ScheduledSendBloon(
                    spawn_time_s=base_t + i * float(send_spec.spacing_s),
                    kind=kind,
                    camo=bool(send_spec.camo),
                    regrow=bool(send_spec.regrow),
                    lane_idx=lane_idx,
                )
            )

    def _spawn_scheduled_sends(self) -> None:
        if not self._pending_sends:
            return
        remaining: List[_ScheduledSendBloon] = []
        for item in self._pending_sends:
            if item.spawn_time_s <= self._time_s:
                lane = self._lane(item.lane_idx)
                elapsed = max(0.0, self._time_s - item.spawn_time_s)
                d0 = elapsed * self.physics.speed_px_s(item.kind, bloon_boosted=False)
                x0, y0 = lane.point_at_dist(d0)
                self._add_track(
                    lane_idx=item.lane_idx,
                    kind=item.kind,
                    dist_px=d0,
                    count=1.0,
                    camo=item.camo,
                    regrow=item.regrow,
                    is_sent=True,
                    hits=2,
                    x=x0,
                    y=y0,
                )
            else:
                remaining.append(item)
        self._pending_sends = remaining

    def _add_track(
        self,
        lane_idx: int,
        kind: int,
        dist_px: float,
        count: float = 1.0,
        camo: bool = False,
        regrow: bool = False,
        is_sent: bool = False,
        hits: int = 1,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> TrackedBloon:
        lane = self._lane(lane_idx)
        if x is None or y is None:
            x, y = lane.point_at_dist(dist_px)
        k = max(0, min(len(BLOON_NAMES) - 1, int(kind)))
        tb = TrackedBloon(
            track_id=self._next_id,
            lane_idx=int(lane_idx) % len(self._lanes),
            kind=k,
            dist_px=float(max(0.0, dist_px)),
            count=float(max(1.0, count)),
            camo=bool(camo),
            regrow=bool(regrow),
            is_sent=bool(is_sent),
            hits=int(hits),
            x=float(x),
            y=float(y),
            moab_hp_est=(BLOON_MOAB_HP[k] * max(1.0, count)) if BLOON_IS_MOAB[k] else 0.0,
        )
        self._next_id += 1
        self.tracks.append(tb)
        return tb

    @staticmethod
    def _is_point_occluded(
        x: float,
        y: float,
        exclude_towers_xyr: Optional[Sequence[Tuple[float, float, float]]],
        margin: float = 14.0,
    ) -> bool:
        if not exclude_towers_xyr:
            return False
        for tx, ty, tr in exclude_towers_xyr:
            dx = x - tx
            dy = y - ty
            rad = tr + margin
            if dx * dx + dy * dy <= rad * rad:
                return True
        return False

    def _is_entrance(self, lane: _LaneGeom, dist_px: float) -> bool:
        frac = dist_px / max(lane.total_len, 1.0)
        return (frac <= self.entrance_frac) or (dist_px <= self.entrance_px)

    def update(
        self,
        detections: Sequence[DetectedBloon],
        dt: float,
        round_num: int = 99,
        bloon_boost_active: bool = False,
        exclude_towers_xyr: Optional[Sequence[Tuple[float, float, float]]] = None,
        single_frame_init: bool = False,
    ) -> Tuple[np.ndarray, List[DetectedBloon]]:
        """
        Ingest one frame's raw visual detections, propagate existing tracks forward
        by `dt`, reconcile overlaps/occlusions/pops, and emit the smoothed (96,)
        bloon histogram + confirmed TrackedBloon list (as DetectedBloon).
        """
        dt = float(max(0.0, min(1.5, dt)))
        if self._last_round > 0 and round_num > 0 and round_num < self._last_round - 1:
            # New match restarted (e.g. went back to Round 1)
            self.reset()
        if round_num > 0:
            self._last_round = round_num

        self._time_s += dt
        first_frame = (self._frame_count == 0) or single_frame_init
        self._frame_count += 1

        # 1. Propagate active tracks along their 1D lane arc-length
        alive: List[TrackedBloon] = []
        for tr in self.tracks:
            lane = self._lane(tr.lane_idx)
            spd = self.physics.speed_px_s(tr.kind, bloon_boosted=(bloon_boost_active and tr.is_sent))
            tr.dist_px += spd * dt
            tr.age_s += dt
            tr.overlapped = False
            if tr.dist_px > lane.total_len * 1.03:
                continue
            tr.x, tr.y = lane.point_at_dist(tr.dist_px)
            tr.occluded = self._is_point_occluded(tr.x, tr.y, exclude_towers_xyr)
            alive.append(tr)
        self.tracks = alive

        # 2. Spawn any due known outgoing sends (opponent-side boost)
        self._spawn_scheduled_sends()

        # Convert incoming detections into lane-space arc-length coordinates
        n_det = len(detections)
        det_lane = [int(getattr(d, "lane_idx", 0)) % len(self._lanes) for d in detections]
        det_dist = [float(detections[i].track_frac) * self._lane(det_lane[i]).total_len for i in range(n_det)]

        # 3. Associate detections to active tracks (distance + kind/descendant compatibility)
        # Build all valid (cost, tr_idx, det_idx) candidate pairs and match greedily by lowest cost.
        n_tr = len(self.tracks)
        candidates: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            spd = self.physics.speed_px_s(tr.kind, bloon_boosted=(bloon_boost_active and tr.is_sent))
            # Forward/backward positional gate scales cleanly with speed & frame dt
            gate_px = max(36.0, spd * max(dt, 0.05) * 1.45 + 26.0)
            for di, det in enumerate(detections):
                if det_lane[di] != tr.lane_idx:
                    continue
                delta = det_dist[di] - tr.dist_px
                abs_d = abs(delta)
                if abs_d > gate_px:
                    continue
                # Backward tolerance is tighter than forward tolerance (bloons never move backwards)
                if delta < -max(28.0, 0.45 * gate_px):
                    continue

                if det.kind == tr.kind:
                    kind_pen = 0.0
                elif self.physics.is_descendant(tr.kind, det.kind):
                    # Valid pop-down (e.g. Rainbow -> Zebra -> Black -> Pink -> Yellow -> Green -> Blue -> Red)
                    kind_pen = 14.0 + 2.5 * max(0, tr.kind - det.kind)
                elif abs(det.kind - tr.kind) == 1 and not BLOON_IS_MOAB[tr.kind] and not BLOON_IS_MOAB[det.kind]:
                    # Adjacent color flicker (e.g. Red/Pink lighting jitter)
                    kind_pen = 22.0
                else:
                    # Unrelated higher/different kind (e.g. fast Pink overtaking slow Red) -> do NOT hijack the slow track!
                    continue

                # Slight preference for confirmed tracks over tentative 1-hit tracks
                conf_pen = 0.0 if tr.confirmed() else 8.0
                candidates.append((abs_d + kind_pen + conf_pen, ti, di))

        candidates.sort(key=lambda item: item[0])
        matched_tr = [False] * n_tr
        matched_det = [False] * n_det
        tr_to_det: Dict[int, int] = {}

        for _cost, ti, di in candidates:
            if matched_tr[ti] or matched_det[di]:
                continue
            matched_tr[ti] = True
            matched_det[di] = True
            tr_to_det[ti] = di

        # 4. Update matched tracks
        for ti, di in tr_to_det.items():
            tr = self.tracks[ti]
            det = detections[di]
            d_meas = det_dist[di]
            # Blend predicted & measured arc-length (reduces single-frame centroid jitter while tracking speed accurately)
            alpha = 0.65 if tr.confirmed() else 0.85
            tr.dist_px = (1.0 - alpha) * tr.dist_px + alpha * d_meas
            tr.x, tr.y = self._lane(tr.lane_idx).point_at_dist(tr.dist_px)
            tr.hits += 1
            tr.missed_s = 0.0

            # Sticky Camo / Regrow / is_sent memory: once detected on this bloon (e.g. isolated at entrance
            # or injected via enqueue_known_send), never lose it mid-pile!
            if det.camo:
                tr.camo = True
            if det.regrow:
                tr.regrow = True
            if bool(getattr(det, "is_sent", False)):
                tr.is_sent = True

            # Handle layer change (pop-down vs transient color flicker)
            if det.kind == tr.kind:
                tr.low_kind_streak = 0
                tr.pending_kind = -1
            elif self.physics.is_descendant(tr.kind, det.kind):
                # Confirm pop-down immediately if at low cadence (>=0.18s) or after 2 consecutive high-FPS frames
                if dt >= 0.18 or (tr.pending_kind == det.kind and tr.low_kind_streak >= 1):
                    old_kind = tr.kind
                    tr.kind = det.kind
                    tr.low_kind_streak = 0
                    tr.pending_kind = -1
                    # Multi-child split (e.g. Black -> 2 Pinks, Lead -> 2 Blacks, Zebra -> Black+White, Rainbow -> 2 Zebras)
                    ch = self.physics.children_map[old_kind]
                    if len(ch) >= 2 and det.count_est > tr.count:
                        tr.count = min(25.0, max(tr.count, float(det.count_est)))
                else:
                    tr.pending_kind = det.kind
                    tr.low_kind_streak += 1
            else:
                tr.low_kind_streak = 0
                tr.pending_kind = -1

            # Update count estimate cleanly for dense merged stacks (fast response upward for R13 bursts, slow downward)
            if det.count_est > tr.count + 0.5:
                tr.count = 0.35 * tr.count + 0.65 * float(det.count_est)
            elif det.count_est < tr.count - 0.5 and dt >= 0.15:
                tr.count = max(1.0, 0.7 * tr.count + 0.3 * float(det.count_est))

            if BLOON_IS_MOAB[tr.kind]:
                tr.moab_hp_est = max(0.0, min(tr.moab_hp_est or BLOON_MOAB_HP[tr.kind], BLOON_MOAB_HP[tr.kind] * tr.count))

        # 5. Handle unmatched tracks: check overlap (overtaking!) and occlusion before expiring
        kept_tracks: List[TrackedBloon] = []
        for ti, tr in enumerate(self.tracks):
            if matched_tr[ti]:
                kept_tracks.append(tr)
                continue

            # Check whether ANY visual detection overlaps this track's predicted 1D position
            # (e.g. a faster Pink overtook this Red and CV merged both into one Pink blob!).
            overlap_radius_px = 30.0
            is_overlapped = False
            for di in range(n_det):
                if det_lane[di] == tr.lane_idx and abs(det_dist[di] - tr.dist_px) <= overlap_radius_px:
                    is_overlapped = True
                    break
            tr.overlapped = is_overlapped

            # Decay missed_s slower when visually overlapped or occluded behind a tower/Ace
            if is_overlapped:
                tr.missed_s += dt * 0.45
                timeout = self.overlap_miss_timeout_s
            elif tr.occluded:
                tr.missed_s += dt * 0.55
                timeout = self.occluded_miss_timeout_s
            else:
                tr.missed_s += dt
                timeout = self.clear_miss_timeout_s

            # Unconfirmed tentative tracks (1-frame mid-track phantoms) drop immediately on first miss
            if not tr.confirmed() and tr.missed_s > max(dt * 0.9, 0.04):
                continue
            if tr.missed_s <= timeout:
                kept_tracks.append(tr)
        self.tracks = kept_tracks

        # 6. Spawn new tracks from unmatched detections
        for di, det in enumerate(detections):
            if matched_det[di]:
                continue
            lane_idx = det_lane[di]
            lane = self._lane(lane_idx)
            d_px = det_dist[di]

            # Avoid duplicate spawns right on top of an existing track of the same kind
            dup = False
            for tr in self.tracks:
                if tr.lane_idx == lane_idx and tr.kind == det.kind and abs(tr.dist_px - d_px) <= 22.0:
                    tr.missed_s = 0.0
                    tr.hits += 1
                    if det.camo:
                        tr.camo = True
                    if det.regrow:
                        tr.regrow = True
                    if bool(getattr(det, "is_sent", False)):
                        tr.is_sent = True
                    dup = True
                    break
            if dup:
                continue

            in_entrance = self._is_entrance(lane, d_px)
            # Confirm immediately if:
            #   - entering at the track entrance (0-frame latency for incoming rushes!), OR
            #   - MOAB-class (too huge to be a pop-flash phantom), OR
            #   - frame 0 / single-image offline evaluation.
            # Otherwise start tentative (hits=1) so 1-frame mid-track pop flashes are rejected.
            init_hits = 2 if (in_entrance or BLOON_IS_MOAB[det.kind] or first_frame) else 1
            self._add_track(
                lane_idx=lane_idx,
                kind=det.kind,
                dist_px=d_px,
                count=max(1.0, float(det.count_est)),
                camo=bool(det.camo),
                regrow=bool(det.regrow),
                is_sent=bool(getattr(det, "is_sent", False)),
                hits=init_hits,
                x=det.x,
                y=det.y,
            )

        # 7. Dense R13 pile-up reconciliation: if raw visual density in a bucket persistently
        # exceeds tracked count (e.g. sudden Rainbow/Regrow explosion), top up so we never undercount.
        raw_bucket_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        raw_bucket_best: Dict[int, DetectedBloon] = {}
        for det in detections:
            b = max(0, min(TRACK_BUCKETS - 1, int(det.bucket)))
            raw_bucket_cnt[b] += float(det.count_est)
            prev = raw_bucket_best.get(b)
            if prev is None or det.kind > prev.kind:
                raw_bucket_best[b] = det

        tr_bucket_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        for tr in self.tracks:
            if not tr.confirmed():
                continue
            lane = self._lane(tr.lane_idx)
            b = min(TRACK_BUCKETS - 1, max(0, int((tr.dist_px / max(lane.total_len, 1.0)) * TRACK_BUCKETS)))
            tr_bucket_cnt[b] += tr.count

        for b in range(TRACK_BUCKETS):
            excess = float(raw_bucket_cnt[b] - tr_bucket_cnt[b])
            if excess >= 2.0 and raw_bucket_cnt[b] >= 1.6 * max(1.0, float(tr_bucket_cnt[b])):
                self._bucket_excess_streak[b] += 1
                if self._bucket_excess_streak[b] >= 2 and b in raw_bucket_best:
                    det = raw_bucket_best[b]
                    li = int(getattr(det, "lane_idx", 0)) % len(self._lanes)
                    d_px = float(det.track_frac) * self._lane(li).total_len
                    self._add_track(
                        lane_idx=li,
                        kind=det.kind,
                        dist_px=d_px,
                        count=max(1.0, excess),
                        camo=bool(det.camo),
                        regrow=bool(det.regrow),
                        is_sent=bool(getattr(det, "is_sent", False)),
                        hits=2,
                        x=det.x,
                        y=det.y,
                    )
                    self._bucket_excess_streak[b] = 0
            else:
                self._bucket_excess_streak[b] = 0

        # Cap total active tracks cleanly (keep highest-RBE / farthest-along tracks)
        if len(self.tracks) > self.max_tracks:
            self.tracks.sort(key=lambda t: (t.confirmed(), BLOON_RBE[t.kind] * t.count, t.dist_px), reverse=True)
            self.tracks = self.tracks[: self.max_tracks]

        return self.build_output()

    def build_output(self) -> Tuple[np.ndarray, List[DetectedBloon]]:
        """
        Build the exact (96,) float32 histogram matching `crates/btdb-sim/src/obs.rs`
        and return confirmed tracked bloons as `DetectedBloon` entries.
        """
        hist = np.zeros((TRACK_BUCKETS * BUCKET_FEAT_DIM,), dtype=np.float32)
        rbe = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        counts = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        max_layer = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        camo_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        regrow_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        moab_hp = np.zeros((TRACK_BUCKETS,), dtype=np.float32)

        out_bloons: List[DetectedBloon] = []
        inv_bloon_kinds = 1.0 / len(BLOON_NAMES)

        for tr in self.tracks:
            if not tr.confirmed():
                continue
            lane = self._lane(tr.lane_idx)
            frac = float(np.clip(tr.dist_px / max(lane.total_len, 1.0), 0.0, 0.9999))
            b_idx = min(TRACK_BUCKETS - 1, int(frac * TRACK_BUCKETS))
            c = float(max(1.0, tr.count))
            k = tr.kind

            rbe[b_idx] += BLOON_RBE[k] * c
            counts[b_idx] += c
            layer_norm = (k + 1.0) * inv_bloon_kinds
            if layer_norm > max_layer[b_idx]:
                max_layer[b_idx] = layer_norm
            if tr.camo:
                camo_cnt[b_idx] += c
            if tr.regrow:
                regrow_cnt[b_idx] += c
            if BLOON_IS_MOAB[k]:
                hp_val = tr.moab_hp_est if tr.moab_hp_est > 0.0 else (BLOON_MOAB_HP[k] * c)
                moab_hp[b_idx] += hp_val / 4000.0

            out_bloons.append(
                DetectedBloon(
                    x=tr.x,
                    y=tr.y,
                    track_frac=frac,
                    bucket=b_idx,
                    kind=k,
                    count_est=c,
                    area=950.0 * c,
                    camo=tr.camo,
                    regrow=tr.regrow,
                    lane_idx=tr.lane_idx,
                    track_id=tr.track_id,
                    is_sent=bool(tr.is_sent),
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

        self.last_histogram = hist
        return hist, out_bloons
