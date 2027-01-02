"""
V5 `1102`-dim `oracle_ptr` + `deploy_minimax` live deployment adapter for `btdb_live`.

Implements:
  1. Exact V5 `1102`-dim `--sim2real`-legal observation builder (`build_v5_live_obs`) matching
     `crates/btdb-sim/src/obs.rs` and `crates/btdb-sim/src/v5_mdp.rs` index-for-index:
       - `[0..28)`     : 28 global scalars (privileged 3, 4, 16, 17, 27 zeroed)
       - `[28..124)`   : own AI-only 16x6 bloon histogram (96)
       - `[124..220)`  : opponent AI-only 16x6 bloon histogram (96)
       - `[220..508)`  : own 24 stable tower slots x 12 features (288)
       - `[508..796)`  : opponent 24 visible tower slots x 12 features (288; +8/+10/+11 zeroed except Ace plane_y)
       - `[796..802)`  : 6 map geometry scalars
       - `[802..898)`  : own Sent-only 16x6 bloon histogram (96)
       - `[898..994)`  : opponent Sent-only 16x6 bloon histogram (96)
       - `[994..1004)` : 10-dim own private Purchase Intent features
       - `[1004..1017)`: 13-dim own combat/ability/send signals (1004..1008 zeroed in sim2real)
       - `[1017..1030)`: 13-dim opp combat/ability/send signals (1025 zeroed in sim2real)
       - `[1030..1094)`: 64-dim per-bucket `lead_frac` (16 self_ai, 16 self_sent, 16 opp_ai, 16 opp_sent)
       - `[1094..1102)`: 8-dim screen-legal econ summary (`opp_farm_sold_last_3s/10s`, `opp_visible_send_spend_last_6s`, ...)
  2. Exact V5 `52`-type action mask, `(14, 24)` tower pointer masks, and `(3, 128)` `oracle_ptr`
     candidate masks (`build_v5_live_masks`), including send #24 `GroupedRainbows`, `1.5s` Dart
     target / `2.0s` Ace path RL cooldowns, and `--disable-reserve` masking of types `18..23`.
  3. `V5OracleTable` loader directly from `data/oracle_cache/*_k128_f17_v2.json` for any of the 66 maps
     (with automatic Rust cache generation fallback if a map has not been pre-cached yet).
  4. `V5LiveAgent`:
       - Loads any V5 `1102`-dim OR `1103`-dim (`has_ep_locked_feature=True`) `oracle_ptr` checkpoint
         via lazy import of `V5DFAGruPolicy` from `rl.train_v5`.
       - Supports `deploy_minimax` multi-checkpoint ensemble mode (`payoff_*_deploy_minimax.json`),
         sampling one active checkpoint per match according to `deploy_minimax.weights`, preserving
         full GRU hidden state throughout the match, and re-sampling on `reset_match()`.
       - Decodes factored V5 actions `(act_type, ptr_slot, oracle_cand_idx)` cleanly to live screen
         actions + `LiveExecutor` plans + Semi-MDP `Wait1/4/12` cadence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from rl.cand_map_summary import build_cand_map_summary

from .config import (
    BLOON_IS_MOAB,
    BLOON_KIND_LEAD,
    BLOON_MOAB_HP,
    BLOON_NAMES,
    BLOON_RBE,
    BUCKET_FEAT_DIM,
    DATA_DIR,
    GLOBAL_FEAT_DIM,
    LiveGameSpecs,
    MAP_HEIGHT,
    MAP_WIDTH,
    MAX_OBS_TOWERS,
    OBS_DIM,
    OBS_EXTRA_DIM,
    OBS_EXTRA_ECON_DIM,
    OBS_EXTRA_LEAD_FRAC_DIM,
    PROJECT_ROOT,
    SendSpec,
    TOWER_FEAT_DIM,
    TRACK_BUCKETS,
    V4_BASE_OBS_DIM,
    V5_ACE_PATH_MASK_COOLDOWN_S,
    V5_ACTION_NAMES,
    V5_BASE_OBS_DIM,
    V5_COMBAT_PLAYER_DIM,
    V5_COMBAT_TAIL_OFFSET,
    V5_EXTRA_ECON_START,
    V5_EXTRA_LEAD_FRAC_START,
    V5_NUM_PTR_TYPES,
    V5_NUM_SENDS,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_FEAT_DIM,
    V5_ORACLE_K,
    V5_PLACE_TYPES,
    V5_PRIV_INTENT_DIM,
    V5_PRIV_INTENT_OFFSET,
    V5_PTR_TYPE_START,
    V5_SEND_TYPE_START,
    V5_SIM2REAL_PRIVILEGED_TAIL_INDICES,
    V5_TARGET_TOGGLE_MASK_COOLDOWN_S,
    load_specs,
)
from .state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    MAX_SEND_QUEUE,
    PendingExpectation,
    TrackedTower,
)
from .vision import DetectedBloon, DetectedOppTower, map_has_same_paths


BLOON_HIST_DIM = TRACK_BUCKETS * BUCKET_FEAT_DIM  # 96
PLAYER_TOWERS_DIM = MAX_OBS_TOWERS * TOWER_FEAT_DIM  # 288
V4_SENT_HIST_OFFSET = OBS_DIM + 6  # 802

_BLOON_NAME_TO_IDX: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(BLOON_NAMES)}

# V5 action type -> TargetMode (crates/btdb-sim/src/tower.rs: First=0, Last=1, Close=2, Strong=3)
_V5_TYPE_TO_TARGET_MODE: Dict[int, int] = {
    9: 0,   # SetTargetFirst  -> First
    10: 1,  # SetTargetLast   -> Last
    11: 3,  # SetTargetStrong -> Strong
    12: 2,  # SetTargetClose  -> Close
}

# V5 action type -> AceFlightPath (crates/btdb-sim/src/tower.rs: Circle=0, FigInf=1, Fig8=2)
_V5_TYPE_TO_ACE_PATH: Dict[int, int] = {
    13: 0,  # SetAceCircle
    14: 1,  # SetAceFigInf
    15: 2,  # SetAceFig8
}

_WAIT_TYPE_TO_TICKS: Dict[int, int] = {
    0: 1,   # Wait1
    1: 4,   # Wait4
    2: 12,  # Wait12
}


def _polyline_point_at_frac(wp: np.ndarray, frac: float) -> Tuple[float, float]:
    """Sample `(x, y)` at arc-length fraction `frac in [0, 1]` along a `(N, 2)` polyline."""
    arr = np.asarray(wp, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"Invalid track polyline shape: {arr.shape}")
    if arr.shape[0] == 1:
        return float(arr[0, 0]), float(arr[0, 1])
    diffs = np.diff(arr[:, :2], axis=0)
    segs = np.sqrt((diffs * diffs).sum(axis=1))
    cum = np.concatenate(([0.0], np.cumsum(segs)))
    total = float(cum[-1])
    if total <= 1e-6:
        return float(arr[0, 0]), float(arr[0, 1])
    target = max(0.0, min(1.0, float(frac))) * total
    idx = int(np.searchsorted(cum, target, side="right")) - 1
    idx = max(0, min(len(segs) - 1, idx))
    seg_len = max(float(segs[idx]), 1e-6)
    t = (target - float(cum[idx])) / seg_len
    pt = arr[idx, :2] + (arr[idx + 1, :2] - arr[idx, :2]) * t
    return float(pt[0]), float(pt[1])


def sample_spike_xy(
    act_type: int,
    map_profile: Any,
    specs: LiveGameSpecs,
) -> Tuple[float, float, float]:
    """
    Resolve canonical `(x, y, track_frac)` for V5 road-spike actions matching
    `crates/btdb-sim/src/v5_mdp.rs:1039-1050`:
      - `act_type == 26` (`PlaceSpikesSentExit`): samples `frac=0.94` on `map_profile.sent_paths[0]`
        (falling back safely to `map_profile.ai_paths[0]` via `point_at_frac` only if `sent_paths` is empty).
      - `act_type == 27` (`PlaceSpikesAiExit`): samples `frac=0.94` on `map_profile.ai_paths[0]`
        on split-path maps (`not map_has_same_paths(map_profile)`), and `frac=0.65` on shared-path
        maps (`map_has_same_paths(map_profile)`).
    Coordinates are clamped to `[0, MAP_WIDTH] x [0, MAP_HEIGHT]`.
    """
    is_sent_exit = int(act_type) == 26
    if is_sent_exit:
        frac = 0.94
    else:
        frac = 0.65 if map_has_same_paths(map_profile) else 0.94
    if map_profile is not None:
        if is_sent_exit:
            sent_paths = getattr(map_profile, "sent_paths", None)
            if sent_paths:
                wp = np.asarray(sent_paths[0], dtype=np.float32)
                if wp.ndim == 2 and wp.shape[0] > 0:
                    sx, sy = _polyline_point_at_frac(wp, frac)
                    sx = float(np.clip(sx, 0.0, float(MAP_WIDTH)))
                    sy = float(np.clip(sy, 0.0, float(MAP_HEIGHT)))
                    return sx, sy, frac
        sx, sy = map_profile.point_at_frac(frac)
    else:
        sx, sy = specs.point_at_frac(frac)
    sx = float(np.clip(sx, 0.0, float(MAP_WIDTH)))
    sy = float(np.clip(sy, 0.0, float(MAP_HEIGHT)))
    return sx, sy, frac


@dataclass(frozen=True)
class V5ReserveIntent:
    """Active Purchase Intent held by the player when reserve actions are enabled."""

    kind: str  # "upgrade" | "place"
    tower_slot: int = -1
    tower_id: int = -1
    path: int = 0
    expected_tier: int = 0
    tower_kind: int = KIND_DART  # For kind == "place"


@dataclass
class V5OracleTable:
    """Per-map `oracle_ptr` 128-candidate placement table loaded from `data/oracle_cache/*_k128_f17_v2.json`."""

    map_slug: str
    sim_hash_12: str
    k_per_kind: int
    feat_dim: int
    cand_feats: np.ndarray    # (3, 128, 17) float32
    cand_xy: np.ndarray       # (3, 128, 2) float32
    static_valid: np.ndarray  # (3, 128) bool
    source_path: Optional[Path] = None

    def compute_live_cand_masks(
        self,
        towers: Sequence[TrackedTower],
        specs: LiveGameSpecs,
    ) -> np.ndarray:
        """
        Compute live `(3, K)` boolean candidate legality mask matching
        `V5PlayerMdpState::ensure_cand_masks_fresh` in `crates/btdb-sim/src/v5_mdp.rs`.
        """
        masks = self.static_valid.copy()
        if not towers:
            return masks

        radii = (
            float(specs.dart.footprint_radius),
            float(specs.farm.footprint_radius),
            float(specs.ace.footprint_radius),
        )
        t_xy = np.array([[float(t.x), float(t.y)] for t in towers], dtype=np.float32)  # (T, 2)
        t_r = np.array([float(t.footprint_radius(specs)) for t in towers], dtype=np.float32)  # (T,)

        for k in range(3):
            valid_idx = np.flatnonzero(masks[k])
            if valid_idx.size == 0:
                continue
            c_xy = self.cand_xy[k, valid_idx]  # (V, 2)
            diff = c_xy[:, None, :] - t_xy[None, :, :]  # (V, T, 2)
            dist2 = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]  # (V, T)
            min_d = radii[k] + t_r[None, :]  # (1, T)
            blocked = np.any(dist2 < (min_d * min_d), axis=1)
            if np.any(blocked):
                masks[k, valid_idx[blocked]] = False
        return masks


def _normalize_map_slug(map_spec: str) -> str:
    s = str(map_spec).strip()
    if s.lower().endswith(".toml") or "/" in s or "\\" in s:
        s = Path(s).stem
    return s.lower().replace(" ", "_")


def _current_sim_hash_12(data_dir: Path) -> str:
    try:
        import btdb_env

        if hasattr(btdb_env, "sim_hash"):
            return str(btdb_env.sim_hash(str(data_dir)))[:12]
    except Exception:
        pass
    return ""


def _decode_oracle_json(path: Path) -> V5OracleTable:
    raw = json.loads(path.read_text(encoding="utf-8"))
    k = int(raw.get("k_per_kind", V5_ORACLE_K))
    feat_dim = int(raw.get("feat_dim", V5_ORACLE_FEAT_DIM))
    feats = np.zeros((3, k, feat_dim), dtype=np.float32)
    xy = np.zeros((3, k, 2), dtype=np.float32)
    static_valid = np.zeros((3, k), dtype=np.bool_)

    raw_feats = raw["cand_feats"]
    raw_xy = raw["cand_xy"]
    raw_bits = raw.get("static_valid_bits")

    for kind_i in range(3):
        f_arr = np.asarray(raw_feats[kind_i], dtype=np.float32)
        xy_arr = np.asarray(raw_xy[kind_i], dtype=np.float32)
        n_c = min(k, len(f_arr), len(xy_arr))
        if n_c > 0:
            feats[kind_i, :n_c, : min(feat_dim, f_arr.shape[1])] = f_arr[:n_c, : min(feat_dim, f_arr.shape[1])]
            xy[kind_i, :n_c, :2] = xy_arr[:n_c, :2]
        if raw_bits is not None and kind_i < len(raw_bits):
            w0 = int(raw_bits[kind_i][0])
            w1 = int(raw_bits[kind_i][1]) if len(raw_bits[kind_i]) > 1 else 0
            for c_i in range(n_c):
                word = w0 if c_i < 64 else w1
                bit = c_i if c_i < 64 else (c_i - 64)
                static_valid[kind_i, c_i] = bool((word >> bit) & 1) and (feats[kind_i, c_i, 0] > 0.5)
        else:
            static_valid[kind_i, :n_c] = feats[kind_i, :n_c, 0] > 0.5

    return V5OracleTable(
        map_slug=str(raw.get("map_slug", "")),
        sim_hash_12=str(raw.get("sim_hash_12", "")),
        k_per_kind=k,
        feat_dim=feat_dim,
        cand_feats=feats,
        cand_xy=xy,
        static_valid=static_valid,
        source_path=path,
    )


def load_v5_oracle_table(
    map_slug: str = "offside",
    data_dir: Path = DATA_DIR,
    allow_build: bool = True,
) -> V5OracleTable:
    """
    Load the `128`-candidate `oracle_ptr` placement table for ANY of the 66 maps directly from
    `data/oracle_cache/<slug>_*_k128_f17_v2.json`.

    Preference order:
      1. Exact current `sim_hash_12` cache file `<slug>_<sim_hash_12>_k128_f17_v2.json`.
      2. Newest matching `<slug>_*_k128_f17_v2.json` file in `data/oracle_cache/`.
      3. If not yet cached on disk and `allow_build=True`, builds and caches it via Rust
         `btdb_env.VecOffsideEnv.v5_oracle_table(128)` (CPU-only).
    """
    slug = _normalize_map_slug(map_slug)
    cache_dir = Path(data_dir) / "oracle_cache"
    sim_h12 = _current_sim_hash_12(Path(data_dir))

    if cache_dir.exists():
        if sim_h12:
            exact = cache_dir / f"{slug}_{sim_h12}_k{V5_ORACLE_K}_f{V5_ORACLE_FEAT_DIM}_v2.json"
            if exact.exists():
                return _decode_oracle_json(exact)
        matches = sorted(
            cache_dir.glob(f"{slug}_*_k{V5_ORACLE_K}_f{V5_ORACLE_FEAT_DIM}_v2.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return _decode_oracle_json(matches[0])

    if allow_build:
        toml_path = None
        for cand in (
            Path(data_dir) / "maps" / f"{slug}.toml",
            Path(data_dir) / f"{slug}.toml",
            Path(map_slug),
        ):
            if cand.exists() and cand.is_file():
                toml_path = cand
                break
        if toml_path is not None:
            import btdb_env

            env = btdb_env.VecOffsideEnv(
                str(data_dir),
                num_envs=1,
                frame_skip=6,
                max_ticks=12000,
                mode=0,
                shaping_weight=0.0,
                drill_mix=False,
                map_paths=[str(toml_path)],
                num_synthetic_maps=0,
                use_v3_obs=True,
                use_legacy_offside_zones=False,
                seed=1,
            )
            feats_np, xy_np = env.v5_oracle_table(V5_ORACLE_K)
            # Re-read from freshly written disk cache if present, else construct directly from arrays
            if cache_dir.exists():
                if sim_h12:
                    exact = cache_dir / f"{slug}_{sim_h12}_k{V5_ORACLE_K}_f{V5_ORACLE_FEAT_DIM}_v2.json"
                    if exact.exists():
                        return _decode_oracle_json(exact)
                matches = sorted(
                    cache_dir.glob(f"{slug}_*_k{V5_ORACLE_K}_f{V5_ORACLE_FEAT_DIM}_v2.json"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if matches:
                    return _decode_oracle_json(matches[0])
            feats_arr = np.asarray(feats_np[0], dtype=np.float32)
            xy_arr = np.asarray(xy_np[0], dtype=np.float32)
            return V5OracleTable(
                map_slug=slug,
                sim_hash_12=sim_h12,
                k_per_kind=V5_ORACLE_K,
                feat_dim=int(feats_arr.shape[-1]),
                cand_feats=feats_arr,
                cand_xy=xy_arr,
                static_valid=(feats_arr[:, :, 0] > 0.5),
                source_path=None,
            )

    raise FileNotFoundError(
        f"V5 oracle cache not found for map_slug={slug!r} in {cache_dir}"
    )


def build_v5_sim2real_mask_np(obs_dim: int = V5_OBS_DIM) -> np.ndarray:
    """
    Exact numpy equivalent of `rl.train_v5.build_sim2real_obs_mask`:
      - Zeroes global privileged indices `(3, 4, 16, 17, 27)`
      - Zeroes opponent tower private slots `(+8, +10, +11)` across all 24 slots
      - Zeroes V5 privileged tail indices `(1004, 1005, 1006, 1007, 1008, 1025)`
      - Preserves all 72 Priority #3 screen-legal tail dims `[1030..1102)` as `1.0`
    """
    m = np.ones((obs_dim,), dtype=np.float32)
    for idx in (3, 4, 16, 17, 27):
        if idx < obs_dim:
            m[idx] = 0.0
    for s in range(MAX_OBS_TOWERS):
        base = 508 + s * TOWER_FEAT_DIM
        for off in (8, 10, 11):
            if base + off < obs_dim:
                m[base + off] = 0.0
    if obs_dim >= V5_BASE_OBS_DIM:
        for idx in V5_SIM2REAL_PRIVILEGED_TAIL_INDICES:
            if idx < obs_dim:
                m[idx] = 0.0
    return m


def apply_v5_sim2real_mask_np(
    obs: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Applies the V5 `--sim2real` observation mask while preserving opponent Monkey Ace `plane_y`
    at `508 + s*12 + 10` whenever `obs[508 + s*12 + 3] > 0.5`, matching
    `rl.train_v5.apply_sim2real_obs_mask`.
    """
    m = build_v5_sim2real_mask_np(int(obs.shape[-1])) if mask is None else mask
    res = obs * m
    if obs.shape[-1] >= 796:
        for s in range(MAX_OBS_TOWERS):
            base = 508 + s * TOWER_FEAT_DIM
            if obs[base + 3] > 0.5:
                res[base + 10] = obs[base + 10]
    return res


def sync_stable_tower_slots(towers: Sequence[TrackedTower]) -> List[Optional[TrackedTower]]:
    """
    Map live `TrackedTower` instances into a stable 24-slot table matching `btdb-sim`'s
    `slot_to_vec_idx[24]`. Towers that already hold a valid `obs_slot in 0..23` keep their slot;
    newly placed towers take the lowest available slot.
    """
    slots: List[Optional[TrackedTower]] = [None] * MAX_OBS_TOWERS
    unassigned: List[TrackedTower] = []
    for t in towers:
        s = int(getattr(t, "obs_slot", -1))
        if 0 <= s < MAX_OBS_TOWERS and slots[s] is None:
            slots[s] = t
        else:
            unassigned.append(t)
    free_idx = 0
    for t in unassigned:
        while free_idx < MAX_OBS_TOWERS and slots[free_idx] is not None:
            free_idx += 1
        if free_idx >= MAX_OBS_TOWERS:
            break
        t.obs_slot = free_idx
        slots[free_idx] = t
        free_idx += 1
    return slots


def build_bloon_hist_from_detections(bloons: Sequence[DetectedBloon]) -> np.ndarray:
    """
    Build the exact `(96,)` float32 16-bucket x 6-feature bloon histogram matching
    `crates/btdb-sim/src/obs.rs::write_player_bloon_hist_filtered`.
    """
    out = np.zeros((BLOON_HIST_DIM,), dtype=np.float32)
    if not bloons:
        return out
    rbe = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    counts = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    max_layer = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    camo_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    regrow_cnt = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    moab_hp = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
    n_kinds = float(len(BLOON_NAMES))

    for b in bloons:
        idx = max(0, min(TRACK_BUCKETS - 1, int(b.bucket)))
        k = max(0, min(len(BLOON_NAMES) - 1, int(b.kind)))
        c = float(max(0.0, b.count_est))
        if c <= 0.0:
            continue
        rbe[idx] += c * float(BLOON_RBE[k])
        counts[idx] += c
        lnorm = float(k + 1) / n_kinds
        if lnorm > max_layer[idx]:
            max_layer[idx] = lnorm
        if b.camo:
            camo_cnt[idx] += c
        if b.regrow:
            regrow_cnt[idx] += c
        if BLOON_IS_MOAB[k]:
            hp_val = float(b.moab_hp_override) if getattr(b, "moab_hp_override", None) is not None else (c * float(BLOON_MOAB_HP[k]))
            moab_hp[idx] += hp_val / 4000.0

    for idx in range(TRACK_BUCKETS):
        c = float(counts[idx])
        if c <= 0.0:
            continue
        base = idx * BUCKET_FEAT_DIM
        inv_c = 1.0 / c
        out[base] = math.log(float(rbe[idx]) + 1.0) * 0.1
        out[base + 1] = math.log(c + 1.0) * 0.2
        out[base + 2] = float(max_layer[idx])
        out[base + 3] = float(camo_cnt[idx]) * inv_c
        out[base + 4] = float(regrow_cnt[idx]) * inv_c
        out[base + 5] = min(5.0, max(0.0, float(moab_hp[idx])))
    return out


def _dfa_capability_mask_5(kind: int, path1: int, path2: int) -> int:
    """First 5 capability bits `[can_camo, can_lead, is_aoe, is_moab_dps, is_stall]` matching `tower.rs`."""
    bits = 0
    if kind == KIND_DART:
        if path1 >= 2:
            bits |= 1 << 0  # can_camo
        if path1 >= 4:
            bits |= 1 << 1  # can_lead (Juggernaut only)
        if path2 >= 4:
            bits |= 1 << 3  # is_moab_dps (SMFC)
    elif kind == KIND_ACE:
        if path2 >= 2:
            bits |= 1 << 0  # can_camo (Spy Plane)
        if path1 >= 4:
            bits |= 1 << 1  # can_lead (Spectre)
        if path1 >= 4 or path2 >= 4:
            bits |= 1 << 2  # is_aoe (Spectre / GZ)
            bits |= 1 << 3  # is_moab_dps (Spectre / GZ)
    return bits


def _validate_reserve_intent(
    tracker: LiveStateTracker,
    slot_towers: Sequence[Optional[TrackedTower]],
    intent: Optional[V5ReserveIntent],
) -> Optional[Tuple[float, bool]]:
    """Validate `V5ReserveIntent` matching `v5_mdp.rs::validate_intent_and_cost`."""
    if intent is None:
        return None
    cash_eps = float(tracker.cash) + 1e-4
    if intent.kind == "upgrade":
        if 0 <= intent.tower_slot < MAX_OBS_TOWERS:
            t = slot_towers[intent.tower_slot]
            if t is not None and t.tower_id == intent.tower_id:
                cur_tier = t.path1 if intent.path == 0 else t.path2
                if cur_tier == intent.expected_tier:
                    cost = t.upgrade_cost(intent.path, tracker.specs)
                    if cost is not None:
                        return float(cost), (cash_eps >= float(cost))
        return None
    if intent.kind == "place":
        if len(tracker.towers) >= MAX_OBS_TOWERS:
            return None
        spec = (
            tracker.specs.dart
            if intent.tower_kind == KIND_DART
            else (tracker.specs.farm if intent.tower_kind == KIND_FARM else tracker.specs.ace)
        )
        cost = float(spec.base_cost)
        return cost, (cash_eps >= cost)
    return None


def _write_v5_private_intent(
    tracker: LiveStateTracker,
    slot_towers: Sequence[Optional[TrackedTower]],
    intent: Optional[V5ReserveIntent],
    out: np.ndarray,
) -> None:
    """Write 10-dim private Purchase Intent slice matching `v5_mdp.rs::write_v5_private_intent_f32`."""
    out[:V5_PRIV_INTENT_DIM] = 0.0
    info = _validate_reserve_intent(tracker, slot_towers, intent)
    if info is None or intent is None:
        return
    cost, affordable = info
    if intent.kind == "upgrade":
        oh = 0 if intent.path == 0 else 1
        slot_norm = float(intent.tower_slot + 1) / float(MAX_OBS_TOWERS)
    else:
        oh = 2 if intent.tower_kind == KIND_DART else (3 if intent.tower_kind == KIND_FARM else 4)
        slot_norm = 0.0
    cash = max(0.0, float(tracker.cash))
    shortfall = max(0.0, cost - cash)
    out[0] = 1.0
    out[1 + oh] = 1.0
    out[6] = slot_norm
    out[7] = min(1.0, max(0.0, cash / max(cost, 1.0)))
    out[8] = min(1.5, max(0.0, math.log(shortfall + 1.0) * 0.1))
    out[9] = 1.0 if affordable else 0.0


def build_v5_live_obs(
    tracker: LiveStateTracker,
    *,
    self_ai_hist: Optional[np.ndarray] = None,
    self_sent_hist: Optional[np.ndarray] = None,
    opp_ai_hist: Optional[np.ndarray] = None,
    opp_sent_hist: Optional[np.ndarray] = None,
    self_ai_bloons: Sequence[DetectedBloon] = (),
    self_sent_bloons: Sequence[DetectedBloon] = (),
    opp_ai_bloons: Sequence[DetectedBloon] = (),
    opp_sent_bloons: Sequence[DetectedBloon] = (),
    opp_towers: Optional[List[DetectedOppTower]] = None,
    map_profile: Any = None,
    reserved_intent: Optional[V5ReserveIntent] = None,
    own_queued_sends: Sequence[SendSpec] = (),
    slot_towers: Optional[Sequence[Optional[TrackedTower]]] = None,
) -> np.ndarray:
    """
    Build the exact `1102`-dim `--sim2real`-legal V5 observation matching `crates/btdb-sim/src/obs.rs`
    and `crates/btdb-sim/src/v5_mdp.rs` index-for-index.
    """
    obs = np.zeros((V5_OBS_DIM,), dtype=np.float32)

    o_towers = tracker.opp_towers if opp_towers is None else opp_towers
    mprof = tracker.map_profile if map_profile is None else map_profile
    slots = list(slot_towers) if slot_towers is not None else sync_stable_tower_slots(tracker.towers)

    # 1. [0..28) Global scalars
    round_elapsed = max(0.0, float(tracker.time_s) - float(tracker.round_start_time_s))
    eco_override = getattr(tracker, "eco_timer_s", None)
    eco_timer = float(eco_override) if eco_override is not None else (6.0 - (float(tracker.time_s) % 6.0))
    opp_tb_act = float(getattr(tracker, "opp_tower_boost_active_s", 0.0))
    opp_bb_act = float(getattr(tracker, "opp_bloon_boost_active_s", 0.0))

    obs[0] = min(2.0, max(0.0, float(tracker.round_num) / 40.0))
    obs[1] = min(1.0, max(0.0, float(tracker.pregame_remaining_s) / 8.0))
    obs[2] = min(2.0, max(0.0, round_elapsed / 30.0))
    obs[3] = 0.0  # privileged (round_all_spawned)
    obs[4] = 0.0  # privileged (stall_timer_s)
    obs[5] = min(1.0, max(0.0, eco_timer / 6.0))
    obs[6] = min(3.0, max(0.0, float(tracker.time_s) / 600.0))

    obs[7] = math.log(max(0.0, float(tracker.cash)) + 1.0) / 12.0
    obs[8] = min(2.0, max(0.0, float(tracker.eco) / 3000.0))
    obs[9] = min(1.5, max(0.0, float(tracker.lives_p0) / 150.0))
    obs[10] = float(tracker.tower_boosts_left) / 3.0
    obs[11] = 1.0 if tracker.tower_boost_active_s > 0.0 else 0.0
    obs[12] = min(1.0, max(0.0, float(tracker.tower_boost_cd_s) / max(float(tracker.specs.tb_cd), 1.0)))
    obs[13] = float(tracker.bloon_boosts_left) / 3.0
    obs[14] = 1.0 if tracker.bloon_boost_active_s > 0.0 else 0.0
    obs[15] = min(1.0, max(0.0, float(tracker.bloon_boost_cd_s) / max(float(tracker.specs.bb_cd), 1.0)))

    obs[16] = 0.0  # privileged (opp.cash)
    obs[17] = 0.0  # privileged (opp.eco)
    obs[18] = min(1.5, max(0.0, float(tracker.lives_p1) / 150.0))
    obs[19] = float(tracker.opp_tower_boosts_left) / 3.0
    obs[20] = 1.0 if opp_tb_act > 0.0 else 0.0
    obs[21] = float(tracker.opp_bloon_boosts_left) / 3.0
    obs[22] = 1.0 if opp_bb_act > 0.0 else 0.0
    obs[23] = min(1.5, float(len(tracker.towers)) / float(MAX_OBS_TOWERS))
    obs[24] = min(1.5, float(len(o_towers)) / float(MAX_OBS_TOWERS))
    obs[25] = float(tracker.spikes_left) / 3.0
    obs[26] = min(1.0, max(0.0, float(tracker.active_spike_pierce) / 60.0))
    obs[27] = 0.0  # privileged (opp.spikes_left)

    # 2. [28..124) Own AI-only bloon hist, [124..220) Opp AI-only bloon hist
    h_self_ai = (
        np.asarray(self_ai_hist, dtype=np.float32)
        if self_ai_hist is not None
        else build_bloon_hist_from_detections(self_ai_bloons)
    )
    h_opp_ai = (
        np.asarray(opp_ai_hist, dtype=np.float32)
        if opp_ai_hist is not None
        else build_bloon_hist_from_detections(opp_ai_bloons)
    )
    obs[GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + BLOON_HIST_DIM] = h_self_ai[:BLOON_HIST_DIM]
    obs[GLOBAL_FEAT_DIM + BLOON_HIST_DIM : GLOBAL_FEAT_DIM + 2 * BLOON_HIST_DIM] = h_opp_ai[:BLOON_HIST_DIM]

    # 3. [220..508) Own 24 stable tower slots
    t0_start = GLOBAL_FEAT_DIM + 2 * BLOON_HIST_DIM  # 220
    inv_w = 1.0 / float(MAP_WIDTH)
    inv_h = 1.0 / float(MAP_HEIGHT)
    own_max_smfc = 0.0
    own_min_ab_cd = float("inf")
    own_ace_vx = 0.0
    own_ace_vy = 0.0
    own_ace_cnt = 0
    own_cap_mask = 0
    for slot_idx in range(MAX_OBS_TOWERS):
        t = slots[slot_idx] if slot_idx < len(slots) else None
        if t is None:
            continue
        base = t0_start + slot_idx * TOWER_FEAT_DIM
        obs[base] = 1.0
        if 0 <= t.kind <= 2:
            obs[base + 1 + t.kind] = 1.0
        obs[base + 4] = float(t.x) * inv_w
        obs[base + 5] = float(t.y) * inv_h
        obs[base + 6] = float(t.path1) * 0.25
        obs[base + 7] = float(t.path2) * 0.25
        has_ab = t.has_activated_ability()
        obs[base + 8] = 1.0 if (has_ab and t.ability_cd <= 0.0) else 0.0
        if t.kind == KIND_ACE:
            px_raw = getattr(t, "plane_x", None)
            py_raw = getattr(t, "plane_y", None)
            px = float(t.x if px_raw is None else px_raw)
            py = float(t.y if py_raw is None else py_raw)
            obs[base + 9] = min(1.5, max(-0.5, px * inv_w))
            obs[base + 10] = min(1.5, max(-0.5, py * inv_h))
            obs[base + 11] = float(t.ace_path) * 0.5
            own_ace_vx += float(getattr(t, "ace_vel_x", 0.0))
            own_ace_vy += float(getattr(t, "ace_vel_y", 0.0))
            own_ace_cnt += 1
        else:
            obs[base + 9] = 1.0 if t.smfc_rem > 0.0 else 0.0
            if t.is_bank():
                cap = 20000.0 if t.path2 >= 4 else 5000.0
                obs[base + 10] = min(1.0, max(0.0, float(t.bank_balance) / cap))
            obs[base + 11] = float(t.target_mode) / 3.0

        if t.smfc_rem > own_max_smfc:
            own_max_smfc = float(t.smfc_rem)
        if has_ab and t.ability_cd < own_min_ab_cd:
            own_min_ab_cd = float(t.ability_cd)
        own_cap_mask |= _dfa_capability_mask_5(t.kind, t.path1, t.path2)

    # 4. [508..796) Opponent 24 visible tower slots
    t1_start = t0_start + PLAYER_TOWERS_DIM  # 508
    opp_cap_mask = 0
    opp_slots: List[Optional[DetectedOppTower]] = [None] * MAX_OBS_TOWERS
    opp_unassigned: List[DetectedOppTower] = []
    for ot in o_towers:
        s_raw = int(getattr(ot, "obs_slot", -1))
        if 0 <= s_raw < MAX_OBS_TOWERS and opp_slots[s_raw] is None:
            opp_slots[s_raw] = ot
        else:
            opp_unassigned.append(ot)
    opp_free = 0
    for ot in opp_unassigned:
        while opp_free < MAX_OBS_TOWERS and opp_slots[opp_free] is not None:
            opp_free += 1
        if opp_free >= MAX_OBS_TOWERS:
            break
        opp_slots[opp_free] = ot
        opp_free += 1
    for slot_idx in range(MAX_OBS_TOWERS):
        ot = opp_slots[slot_idx]
        if ot is None:
            continue
        base = t1_start + slot_idx * TOWER_FEAT_DIM
        obs[base] = 1.0
        if 0 <= ot.kind <= 2:
            obs[base + 1 + ot.kind] = 1.0
        obs[base + 4] = float(ot.x) * inv_w
        obs[base + 5] = float(ot.y) * inv_h
        obs[base + 6] = float(ot.path1) * 0.25
        obs[base + 7] = float(ot.path2) * 0.25
        # +8 (ability_ready) and +11 (target_mode/ace_path) stay 0.0 in sim2real
        if ot.kind == KIND_ACE:
            px_raw = getattr(ot, "plane_x", None)
            py_raw = getattr(ot, "plane_y", None)
            px = float(ot.x if px_raw is None else px_raw)
            py = float(ot.y if py_raw is None else py_raw)
            obs[base + 9] = min(1.5, max(-0.5, px * inv_w))
            obs[base + 10] = min(1.5, max(-0.5, py * inv_h))
        elif bool(getattr(ot, "smfc_active", False)):
            obs[base + 9] = 1.0
        opp_cap_mask |= _dfa_capability_mask_5(ot.kind, ot.path1, ot.path2)

    # 5. [796..802) 6 Map geometry scalars
    if mprof is not None and getattr(mprof, "map_scalars", None) is not None:
        ms = np.asarray(mprof.map_scalars, dtype=np.float32)
        obs[OBS_DIM : OBS_DIM + min(6, ms.size)] = ms[: min(6, ms.size)]
    else:
        # Clean Offside fallback matching btdb-sim defaults
        rbs = float(tracker.specs.total_track_len) / 85.99
        obs[OBS_DIM + 0] = min(2.0, rbs / 25.0)
        obs[OBS_DIM + 1] = min(2.0, rbs / 25.0)
        obs[OBS_DIM + 2] = 0.25
        obs[OBS_DIM + 3] = 0.0
        obs[OBS_DIM + 4] = min(1.0, float(len(tracker.farm_slots)) / 16.0)
        obs[OBS_DIM + 5] = 1.0

    # 6. [802..898) Own Sent-only bloon hist, [898..994) Opp Sent-only bloon hist
    h_self_sent = (
        np.asarray(self_sent_hist, dtype=np.float32)
        if self_sent_hist is not None
        else build_bloon_hist_from_detections(self_sent_bloons)
    )
    h_opp_sent = (
        np.asarray(opp_sent_hist, dtype=np.float32)
        if opp_sent_hist is not None
        else build_bloon_hist_from_detections(opp_sent_bloons)
    )
    obs[V4_SENT_HIST_OFFSET : V4_SENT_HIST_OFFSET + BLOON_HIST_DIM] = h_self_sent[:BLOON_HIST_DIM]
    obs[V4_SENT_HIST_OFFSET + BLOON_HIST_DIM : V4_BASE_OBS_DIM] = h_opp_sent[:BLOON_HIST_DIM]

    # 7. [994..1004) 10-dim Own Private Purchase Intent
    _write_v5_private_intent(
        tracker,
        slots,
        reserved_intent,
        obs[V5_PRIV_INTENT_OFFSET:V5_COMBAT_TAIL_OFFSET],
    )

    # 8. [1004..1017) 13-dim Own Combat/Ability/Send Signals
    c0 = V5_COMBAT_TAIL_OFFSET  # 1004
    # c0 + 0..4 (1004..1008) are privileged unspawned incoming_sends -> 0.0 in sim2real
    obs[c0 + 5] = min(1.0, max(0.0, float(tracker.tower_boost_active_s) / 15.0))
    obs[c0 + 6] = min(1.0, max(0.0, float(tracker.bloon_boost_active_s) / 15.0))
    obs[c0 + 7] = min(1.0, max(0.0, own_max_smfc / 15.0))
    obs[c0 + 8] = min(1.0, max(0.0, own_min_ab_cd / 50.0)) if math.isfinite(own_min_ab_cd) else 1.0
    if own_ace_cnt > 0:
        inv_ace = 1.0 / float(own_ace_cnt)
        obs[c0 + 9] = min(1.0, max(-1.0, own_ace_vx * inv_ace))
        obs[c0 + 10] = min(1.0, max(-1.0, own_ace_vy * inv_ace))
    else:
        obs[c0 + 9] = 0.0
        obs[c0 + 10] = 0.0
    self_sent_lc = any(b.camo or int(b.kind) == BLOON_KIND_LEAD for b in self_sent_bloons)
    if not self_sent_lc and h_self_sent is not None:
        # Also detect camo from sent histogram channel 3 if raw list wasn't supplied
        self_sent_lc = bool(np.any(h_self_sent[3::BUCKET_FEAT_DIM] > 0.0))
    obs[c0 + 11] = 1.0 if self_sent_lc else 0.0
    obs[c0 + 12] = float(bin(own_cap_mask).count("1")) * 0.2

    # 9. [1017..1030) 13-dim Opponent Combat/Ability/Send Signals
    c1 = c0 + V5_COMBAT_PLAYER_DIM  # 1017
    if own_queued_sends:
        q_rbe = 0.0
        q_moab = False
        q_camo = False
        q_lead = False
        for sp in own_queued_sends:
            bk = _BLOON_NAME_TO_IDX.get(sp.bloon.lower(), 0)
            q_rbe += float(sp.count) * float(BLOON_RBE[bk])
            if BLOON_IS_MOAB[bk]:
                q_moab = True
            if sp.camo:
                q_camo = True
            if bk == BLOON_KIND_LEAD:
                q_lead = True
        obs[c1 + 0] = min(1.5, float(len(own_queued_sends)) / 8.0)
        obs[c1 + 1] = math.log(q_rbe + 1.0) * 0.1
        obs[c1 + 2] = 1.0 if q_moab else 0.0
        obs[c1 + 3] = 1.0 if q_camo else 0.0
        obs[c1 + 4] = 1.0 if q_lead else 0.0
    obs[c1 + 5] = min(1.0, max(0.0, opp_tb_act / 15.0))
    obs[c1 + 6] = min(1.0, max(0.0, opp_bb_act / 15.0))
    obs[c1 + 7] = 0.0   # opp max_smfc_rem_s
    obs[c1 + 8] = 0.0   # 1025: privileged opp min_ability_cd_norm -> 0.0 in sim2real
    obs[c1 + 9] = 0.0
    obs[c1 + 10] = 0.0
    opp_sent_lc = any(b.camo or int(b.kind) == BLOON_KIND_LEAD for b in opp_sent_bloons)
    if not opp_sent_lc and h_opp_sent is not None:
        opp_sent_lc = bool(np.any(h_opp_sent[3::BUCKET_FEAT_DIM] > 0.0))
    obs[c1 + 11] = 1.0 if opp_sent_lc else 0.0
    obs[c1 + 12] = float(bin(opp_cap_mask).count("1")) * 0.2

    # 10. [1030..1094) 64-dim per-bucket lead_frac + [1094..1102) 8-dim screen-legal econ scalars
    obs[V5_EXTRA_LEAD_FRAC_START:V5_EXTRA_ECON_START] = tracker.compute_extra_lead_frac_tail(
        self_ai_bloons,
        self_sent_bloons,
        opp_ai_bloons,
        opp_sent_bloons,
    )
    obs[V5_EXTRA_ECON_START:V5_OBS_DIM] = tracker.compute_screen_legal_econ_scalars(opp_towers=o_towers)

    # Enforce exact sim2real mask + sanitize any non-finite edge cases
    obs = apply_v5_sim2real_mask_np(obs)
    if not np.all(np.isfinite(obs)):
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return obs


def build_v5_live_masks(
    tracker: LiveStateTracker,
    oracle_table: V5OracleTable,
    *,
    allow_sends: Optional[bool] = None,
    disable_reserve: bool = True,
    wait1_only: bool = False,
    forbid_farm: bool = False,
    forbid_subbrf_farm_p2: bool = False,
    reserved_intent: Optional[V5ReserveIntent] = None,
    slot_towers: Optional[Sequence[Optional[TrackedTower]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact V5 action masks matching `crates/btdb-sim/src/v5_mdp.rs::compute_v5_masks_into_ext`:
      - `type_mask` : `(52,)` bool (Wait1/4/12, 3 Place, 14 Ptr verbs, 4 Reserve, 4 Boosts/Spikes, 24 Sends incl. #24 GroupedRainbows)
      - `ptr_masks` : `(14, 24)` bool (24-slot tower pointer legality for types `6..19`)
      - `cand_masks`: `(3, 128)` bool (`oracle_ptr` candidate legality for Dart/Farm/Ace)
    """
    type_mask = np.zeros((V5_NUM_TYPES,), dtype=np.bool_)
    ptr_masks = np.zeros((V5_NUM_PTR_TYPES, MAX_OBS_TOWERS), dtype=np.bool_)
    cand_masks = oracle_table.compute_live_cand_masks(tracker.towers, tracker.specs)

    # Mask out per-candidate `(tower_kind, cand_idx)` spots blacklisted after >=2 confirmed misses
    blocked_v5 = getattr(tracker, "blocked_v5_cands", None)
    if blocked_v5:
        k_lim = int(cand_masks.shape[1])
        for k_slot in (0, 1, 2):
            bset = blocked_v5.get(k_slot)
            if bset:
                for c_idx in bset:
                    ci = int(c_idx)
                    if 0 <= ci < k_lim:
                        cand_masks[k_slot, ci] = False

    slots = list(slot_towers) if slot_towers is not None else sync_stable_tower_slots(tracker.towers)

    # 0..=2: Interruptible Wait(1), Wait(4), Wait(12)
    type_mask[0] = True
    type_mask[1] = not wait1_only
    type_mask[2] = not wait1_only

    eff_intent = None if disable_reserve else reserved_intent
    intent_info = _validate_reserve_intent(tracker, slots, eff_intent)
    saving_active = (intent_info is not None) and (not intent_info[1])
    no_intent = intent_info is None

    cash_eps = float(tracker.cash) + 1e-4
    dart_cost = float(tracker.specs.dart.base_cost)
    farm_cost = float(tracker.specs.farm.base_cost)
    ace_cost = float(tracker.specs.ace.base_cost)

    has_spot = [bool(np.any(cand_masks[k])) for k in range(3)]
    pending_lock = tracker._pending is not None

    # 3..=5: PlaceDart, PlaceFarm, PlaceAce
    if (not pending_lock) and len(tracker.towers) < MAX_OBS_TOWERS:
        type_mask[3] = (cash_eps >= dart_cost) and has_spot[0]
        type_mask[4] = (not saving_active) and (not forbid_farm) and (cash_eps >= farm_cost) and has_spot[1]
        type_mask[5] = (cash_eps >= ace_cost) and has_spot[2]

    # 6..=19: 14 Pointer-Targeted Verbs across 24 stable tower slots
    # V5 matches crates/btdb-sim/src/v5_mdp.rs (0.0s sell cooldown for instant multi-farm liquidation!)
    can_sell = not pending_lock
    target_cd_ok = float(tracker.target_toggle_cd_s) <= 0.0
    ace_toggle_cd_ok = float(getattr(tracker, "ace_path_toggle_cd_s", 0.0)) <= 0.0

    for slot_idx in range(MAX_OBS_TOWERS):
        t = slots[slot_idx] if slot_idx < len(slots) else None
        if t is None:
            continue

        # ptr 2 (type 8): Sell
        if can_sell:
            ptr_masks[2, slot_idx] = True

        # ptr 0 (type 6): UpgradeP1 | ptr 12 (type 18): ReserveUpgradeP1
        c1 = t.upgrade_cost(0, tracker.specs)
        if c1 is not None and tracker._upg_cooldown_until.get((t.tower_id, 0), 0.0) <= tracker.time_s:
            if (not pending_lock) and cash_eps >= float(c1):
                blocked_farm = (
                    saving_active
                    and t.kind == KIND_FARM
                    and not (
                        eff_intent is not None
                        and eff_intent.kind == "upgrade"
                        and eff_intent.tower_slot == slot_idx
                        and eff_intent.path == 0
                    )
                )
                if not blocked_farm:
                    ptr_masks[0, slot_idx] = True
            elif cash_eps < float(c1) and no_intent and (not disable_reserve):
                ptr_masks[12, slot_idx] = True

        # ptr 1 (type 7): UpgradeP2 | ptr 13 (type 19): ReserveUpgradeP2
        c2 = t.upgrade_cost(1, tracker.specs)
        block_subbrf_p2 = bool(forbid_subbrf_farm_p2) and (t.kind == KIND_FARM) and (t.path1 < 4)
        if (not block_subbrf_p2) and c2 is not None and tracker._upg_cooldown_until.get((t.tower_id, 1), 0.0) <= tracker.time_s:
            if (not pending_lock) and cash_eps >= float(c2):
                blocked_farm = (
                    saving_active
                    and t.kind == KIND_FARM
                    and not (
                        eff_intent is not None
                        and eff_intent.kind == "upgrade"
                        and eff_intent.tower_slot == slot_idx
                        and eff_intent.path == 1
                    )
                )
                if not blocked_farm:
                    ptr_masks[1, slot_idx] = True
            elif cash_eps < float(c2) and no_intent and (not disable_reserve):
                ptr_masks[13, slot_idx] = True

        if t.kind == KIND_DART:
            # ptr 3..=6 (types 9..=12): SetTargetFirst/Last/Strong/Close (1.5s RL cooldown)
            if target_cd_ok:
                if t.target_mode != 0:
                    ptr_masks[3, slot_idx] = True  # First
                if t.target_mode != 1:
                    ptr_masks[4, slot_idx] = True  # Last
                if t.target_mode != 3:
                    ptr_masks[5, slot_idx] = True  # Strong
                if t.target_mode != 2:
                    ptr_masks[6, slot_idx] = True  # Close
        elif t.kind == KIND_ACE:
            # ptr 7..=9 (types 13..=15): SetAceCircle/FigInf/Fig8 (2.0s RL cooldown)
            if t.ace_path_cd <= 0.0 and ace_toggle_cd_ok:
                if t.ace_path != 0:
                    ptr_masks[7, slot_idx] = True  # Circle
                if t.ace_path != 1:
                    ptr_masks[8, slot_idx] = True  # FigInf
                if t.ace_path != 2:
                    ptr_masks[9, slot_idx] = True  # Fig8
        elif t.kind == KIND_FARM:
            # ptr 11 (type 17): CollectBank
            if t.is_bank() and t.bank_balance > 0.0:
                ptr_masks[11, slot_idx] = True

        # ptr 10 (type 16): Ability (SMFC / GZ)
        if t.has_activated_ability() and t.ability_cd <= 0.0:
            ptr_masks[10, slot_idx] = True

    for k in range(V5_NUM_PTR_TYPES):
        type_mask[V5_PTR_TYPE_START + k] = bool(np.any(ptr_masks[k]))

    # 20..=23: ReservePlaceDart / ReservePlaceFarm / ReservePlaceAce / CancelReserve
    if (not disable_reserve) and no_intent and len(tracker.towers) < MAX_OBS_TOWERS:
        type_mask[20] = (cash_eps < dart_cost) and has_spot[0]
        type_mask[21] = (not forbid_farm) and (cash_eps < farm_cost) and has_spot[1]
        type_mask[22] = (cash_eps < ace_cost) and has_spot[2]
    type_mask[23] = (not disable_reserve) and (not no_intent)

    # 24..=27: Boosts & Spikes
    in_pregame = float(tracker.pregame_remaining_s) > 0.0
    sends_enabled = (not tracker.practice_mode) if allow_sends is None else bool(allow_sends)
    type_mask[24] = (not in_pregame) and (tracker.tower_boosts_left > 0) and (tracker.tower_boost_cd_s <= 0.0)
    type_mask[25] = (
        sends_enabled
        and (not in_pregame)
        and (tracker.round_num >= 2)
        and (tracker.bloon_boosts_left > 0)
        and (tracker.bloon_boost_cd_s <= 0.0)
    )
    can_spikes = (
        (not in_pregame)
        and (tracker.spikes_left > 0)
        and (float(getattr(tracker, "spikes_cd_s", 0.0)) <= 0.0)
    )
    type_mask[26] = can_spikes
    type_mask[27] = can_spikes

    # 28..=51: All 24 Bloon Sends (including send #24 index 23 = GroupedRainbows at type 51!)
    all_sends = getattr(tracker.specs, "all_sends", tracker.specs.sends)
    if sends_enabled and (not saving_active) and (not in_pregame) and (len(tracker.send_queue) < MAX_SEND_QUEUE):
        for i, spec in enumerate(all_sends[:V5_NUM_SENDS]):
            cd = tracker.send_cooldowns[i] if i < len(tracker.send_cooldowns) else 0.0
            if spec.is_available(tracker.round_num) and cd <= 0.0 and cash_eps >= float(spec.cost):
                type_mask[V5_SEND_TYPE_START + i] = True

    return type_mask, ptr_masks, cand_masks


@dataclass
class V5DecodedAction:
    """Clean live-screen representation of a decoded V5 factored action `(act_type, ptr_slot, oracle_cand_idx)`."""

    act_type: int
    act_name: str
    ptr_slot: Optional[int] = None
    oracle_cand_idx: Optional[int] = None
    tower_xy: Optional[Tuple[float, float]] = None
    tower_kind: Optional[int] = None
    tower_id: Optional[int] = None
    upgrade_path: Optional[int] = None
    sell: bool = False
    set_target: Optional[int] = None
    set_ace_path: Optional[int] = None
    ability: Optional[str] = None     # "smfc" | "gz"
    collect_bank: bool = False
    send_idx: Optional[int] = None    # 0..23 (23 = GroupedRainbows)
    send_spec: Optional[SendSpec] = None
    boost: Optional[str] = None       # "tower" | "bloon"
    spikes: Optional[str] = None      # "sent_exit" | "ai_exit"
    reserve_op: Optional[str] = None  # "reserve_upg" | "reserve_place" | "cancel_reserve"
    wait_ticks: int = 1               # 1, 4, or 12
    value_est: float = 0.5
    active_member: str = ""
    active_route: str = ""
    sleeping: bool = False

    def format_short(self) -> str:
        if self.sleeping:
            return f"Sleep(rem={self.wait_ticks})"
        if self.act_type in (0, 1, 2):
            return f"{self.act_name}(dt={self.wait_ticks})"
        if self.act_type in (3, 4, 5) and self.tower_xy is not None:
            return f"{self.act_name}[c{self.oracle_cand_idx}]({int(round(self.tower_xy[0]))},{int(round(self.tower_xy[1]))})"
        if self.ptr_slot is not None:
            return f"{self.act_name}[s{self.ptr_slot}]"
        return self.act_name


@dataclass
class _LoadedV5Member:
    name: str
    ckpt_path: Path
    weight: float
    model: Any  # V5DFAGruPolicy
    obs_dim: int
    has_ep_locked_feature: bool
    num_types: int
    z_dim: int
    strategy_z: str
    disable_reserve: bool
    wait1_only: bool
    forbid_farm: bool
    oracle_keys_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    map_summary_dim: int = 0
    map_summary_cache: Dict[str, torch.Tensor] = field(default_factory=dict)
    forbid_subbrf_farm_p2: bool = False
    tower_encoder_mode: str = "flat"
    decoupled_ptr_query: bool = False
    legal_target_cond: bool = False


def _infer_map_summary_dim(
    ckpt: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
) -> int:
    """
    Detect `map_summary_dim` from checkpoint metadata (`map_summary_dim` / `cand_map_summary_dim`)
    with state_dict fallbacks (`actor_map_res.fc1.weight`, `actor_map_res.fc2.weight`, or
    legacy `actor_map_proj.weight`). Defaults to `0` for legacy checkpoints.
    """
    for meta_key in ("map_summary_dim", "cand_map_summary_dim"):
        val = ckpt.get(meta_key)
        if val is not None:
            return int(val)
    if "actor_map_res.fc1.weight" in state_dict:
        return int(state_dict["actor_map_res.fc1.weight"].shape[1])
    if "actor_map_res.fc2.weight" in state_dict:
        return int(state_dict["actor_map_res.fc2.weight"].shape[1])
    if "actor_map_proj.weight" in state_dict:
        return int(state_dict["actor_map_proj.weight"].shape[1])
    return 0


def _adapt_map_summary_keys_for_model(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Reconciles single-linear `actor_map_proj.*`/`critic_map_proj.*` and
    `actor_map_res.fc2.*`/`critic_map_res.fc2.*` state-dict naming transparently.
    """
    target_keys = set(model.state_dict().keys())
    sd = dict(state_dict)
    pairs = (
        ("actor_map_proj.weight", "actor_map_res.fc2.weight"),
        ("actor_map_proj.bias", "actor_map_res.fc2.bias"),
        ("critic_map_proj.weight", "critic_map_res.fc2.weight"),
        ("critic_map_proj.bias", "critic_map_res.fc2.bias"),
    )
    for legacy_k, res_k in pairs:
        if res_k in target_keys and res_k not in sd and legacy_k in sd:
            sd[res_k] = sd.pop(legacy_k)
        elif legacy_k in target_keys and legacy_k not in sd and res_k in sd:
            sd[legacy_k] = sd.pop(res_k)
    return sd


def _resolve_checkpoint_path(raw_path: str, base_dirs: Sequence[Path]) -> Path:
    norm = str(raw_path).replace("\\", "/")
    p = Path(norm)
    if p.is_absolute() and p.exists():
        return p
    for b in base_dirs:
        cand = (b / norm).resolve()
        if cand.exists():
            return cand
    # Try native path directly
    p_raw = Path(raw_path)
    if p_raw.exists():
        return p_raw.resolve()
    raise FileNotFoundError(f"Could not resolve V5 checkpoint path {raw_path!r} under {[str(b) for b in base_dirs]}")


DEPLOY_ROUTER_SCHEMA = "v5_deploy_router_v1"


def is_deploy_router_json(path_or_data: Union[str, Path, Mapping[str, Any]]) -> bool:
    """Return True if `path_or_data` is a `v5_deploy_router_v1` map-aware router JSON."""
    if isinstance(path_or_data, Mapping):
        return str(path_or_data.get("schema", "")).strip() == DEPLOY_ROUTER_SCHEMA
    jp = Path(path_or_data)
    if not jp.exists():
        jp_root = PROJECT_ROOT / jp
        if jp_root.exists():
            jp = jp_root
        else:
            return False
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, Mapping) and str(data.get("schema", "")).strip() == DEPLOY_ROUTER_SCHEMA


def _parse_route_entries_from_node(
    node: Mapping[str, Any],
    base_dirs: Sequence[Path],
    *,
    src_desc: str,
) -> Tuple[List[Tuple[str, Path, float]], Dict[str, Any]]:
    """Parse strictly-positive normalized `(name, resolved_ckpt_path, weight)` tuples from a bundle/route node."""
    meta = node.get("meta", {}) if isinstance(node.get("meta"), Mapping) else {}
    dm = meta.get("deploy_minimax") or node.get("deploy_minimax") or {}
    weights_raw: Dict[str, float] = {}
    if isinstance(node.get("weights"), Mapping) and node["weights"]:
        weights_raw = {str(k): float(v) for k, v in node["weights"].items()}
    elif isinstance(dm, Mapping) and isinstance(dm.get("weights"), Mapping) and dm["weights"]:
        weights_raw = {str(k): float(v) for k, v in dm["weights"].items()}
    if not weights_raw:
        raise ValueError(f"No positive weights found in {src_desc}")

    paths_map: Dict[str, str] = {}
    if isinstance(meta.get("paths"), Mapping):
        paths_map.update({str(k): str(v) for k, v in meta["paths"].items()})
    if isinstance(node.get("paths"), Mapping):
        paths_map.update({str(k): str(v) for k, v in node["paths"].items()})
    for entry in node.get("members", []) or []:
        if not isinstance(entry, Mapping):
            continue
        lbl = entry.get("name") or entry.get("label")
        pth = entry.get("path") or entry.get("abs_path")
        if lbl and pth and str(lbl) not in paths_map:
            paths_map[str(lbl)] = str(pth)
    for entry in node.get("checkpoints", []) or []:
        em = entry.get("meta", {}) if isinstance(entry, Mapping) else {}
        lbl = em.get("label") or entry.get("label")
        pth = em.get("path") or entry.get("path")
        if lbl and pth and str(lbl) not in paths_map:
            paths_map[str(lbl)] = str(pth)

    extra_dirs = list(base_dirs)
    bundle_path_raw = node.get("bundle_path") or node.get("bundle_abs_path")
    if bundle_path_raw:
        bp = Path(str(bundle_path_raw).replace("\\", "/"))
        if bp.is_absolute():
            extra_dirs.append(bp.parent)
        else:
            extra_dirs.append((PROJECT_ROOT / bp).parent)

    active: List[Tuple[str, Path, float]] = []
    for name, w_val in weights_raw.items():
        w = float(w_val)
        if w <= 0.0:
            continue
        if name not in paths_map:
            raise KeyError(f"Active member {name!r} (weight={w}) missing path in {src_desc}")
        resolved = _resolve_checkpoint_path(paths_map[name], extra_dirs)
        active.append((str(name), resolved, w))

    if not active:
        raise ValueError(f"No positive weights in {src_desc}")
    tot = sum(w for _, _, w in active)
    normalized = [(n, p, w / tot) for (n, p, w) in active]
    return normalized, dict(dm) if isinstance(dm, Mapping) else {}


def load_deploy_minimax_spec(ensemble_json: Union[str, Path]) -> Tuple[List[Tuple[str, Path, float]], Dict[str, Any]]:
    """
    Parse a `payoff_*_deploy_minimax.json` file (or standalone `{weights, paths}` / `v5_deploy_bundle_v1` JSON)
    into strictly-positive normalized `(name, resolved_ckpt_path, weight)` tuples.
    """
    jp = Path(ensemble_json)
    if not jp.exists():
        jp_root = PROJECT_ROOT / jp
        if jp_root.exists():
            jp = jp_root
        else:
            raise FileNotFoundError(f"Ensemble JSON not found: {ensemble_json}")
    data = json.loads(jp.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Ensemble JSON must be a JSON object: {jp}")
    base_dirs = (PROJECT_ROOT, jp.parent, Path.cwd())
    return _parse_route_entries_from_node(data, base_dirs, src_desc=str(jp))


def load_deploy_router_spec(
    router_json: Union[str, Path],
) -> Tuple[Dict[str, List[Tuple[str, Path, float]]], Dict[str, Any]]:
    """
    Parse a `v5_deploy_router_v1` JSON into route-keyed strictly-positive normalized
    `{"offside": [(name, path, weight), ...], "default": [(name, path, weight), ...]}` pools.
    """
    jp = Path(router_json)
    if not jp.exists():
        jp_root = PROJECT_ROOT / jp
        if jp_root.exists():
            jp = jp_root
        else:
            raise FileNotFoundError(f"Deploy router JSON not found: {router_json}")
    data = json.loads(jp.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or str(data.get("schema", "")).strip() != DEPLOY_ROUTER_SCHEMA:
        raise ValueError(
            f"Expected schema={DEPLOY_ROUTER_SCHEMA!r} in {jp}, got {data.get('schema') if isinstance(data, Mapping) else type(data).__name__!r}"
        )

    routes_raw = data.get("routes")
    if not isinstance(routes_raw, Mapping):
        raise ValueError(f"Missing 'routes' mapping in router JSON {jp}")
    for req_route in ("offside", "default"):
        if req_route not in routes_raw or not isinstance(routes_raw[req_route], Mapping):
            raise ValueError(f"Router JSON {jp} missing required route {req_route!r}")

    base_dirs = (PROJECT_ROOT, jp.parent, Path.cwd())
    route_entries: Dict[str, List[Tuple[str, Path, float]]] = {}
    route_metas: Dict[str, Dict[str, Any]] = {}
    ordered_keys = ["offside", "default"] + [
        str(k) for k in routes_raw.keys() if str(k) not in ("offside", "default")
    ]
    for raw_key in ordered_keys:
        r_node = routes_raw[raw_key]
        if not isinstance(r_node, Mapping):
            raise ValueError(f"Router JSON {jp} route {raw_key!r} must be a mapping")
        r_key = raw_key if raw_key in ("offside", "default") else _normalize_map_slug(raw_key)
        entries, r_dm = _parse_route_entries_from_node(
            r_node, base_dirs, src_desc=f"{jp}[routes.{raw_key}]"
        )
        route_entries[r_key] = entries
        route_metas[r_key] = {
            "route_name": r_key,
            "label": str(r_node.get("label") or ("multimap" if r_key == "default" else r_key)),
            "bundle_path": r_node.get("bundle_path"),
            "deploy_minimax": r_dm,
        }

    router_meta = {
        "schema": DEPLOY_ROUTER_SCHEMA,
        "router_path": str(jp.resolve()),
        "routing_policy": data.get("routing_policy") or {},
        "source_bundles": data.get("source_bundles") or {},
        "routes": route_metas,
    }
    return route_entries, router_meta


def _load_v5_member(
    name: str,
    ckpt_path: Path,
    weight: float,
    device: torch.device,
    *,
    model_cache: Optional[Dict[Path, Tuple[Any, Dict[str, Any], Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, torch.Tensor]]]] = None,
) -> _LoadedV5Member:
    """Lazy-imports `V5DFAGruPolicy` from `rl.train_v5` and loads any 1102/1103-dim V5 checkpoint (deduplicating by path)."""
    abs_path = ckpt_path.resolve()
    if model_cache is not None and abs_path in model_cache:
        model, info, shared_oracle_cache, shared_map_summary_cache = model_cache[abs_path]
        return _LoadedV5Member(
            name=name,
            ckpt_path=abs_path,
            weight=weight,
            model=model,
            obs_dim=info["obs_dim"],
            has_ep_locked_feature=info["has_ep_locked_feature"],
            num_types=info["num_types"],
            z_dim=info["z_dim"],
            strategy_z=info["strategy_z"],
            disable_reserve=info["disable_reserve"],
            wait1_only=info["wait1_only"],
            forbid_farm=info["forbid_farm"],
            oracle_keys_cache=shared_oracle_cache,
            map_summary_dim=info["map_summary_dim"],
            map_summary_cache=shared_map_summary_cache,
            forbid_subbrf_farm_p2=info["forbid_subbrf_farm_p2"],
            tower_encoder_mode=info.get("tower_encoder_mode", "flat"),
            decoupled_ptr_query=bool(info.get("decoupled_ptr_query", False)),
            legal_target_cond=bool(info.get("legal_target_cond", False)),
        )

    from rl.decoupled_tower_encoder import TOWERS_TOTAL_DIM, infer_tower_encoder_mode
    from rl.train_v5 import (
        V5DFAGruPolicy,
        infer_ckpt_decoupled_ptr_query,
        infer_ckpt_legal_target_cond,
    )

    ckpt = torch.load(str(abs_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(ckpt, dict):
        ckpt = {}

    # Detect tower_encoder_mode FIRST before inferring obs_dim from first-layer weight shape
    tower_encoder_mode = infer_tower_encoder_mode(ckpt=ckpt, state_dict=state_dict)
    decoupled_ptr_query = infer_ckpt_decoupled_ptr_query(ckpt=ckpt, state_dict=state_dict)
    legal_target_cond = infer_ckpt_legal_target_cond(ckpt=ckpt, state_dict=state_dict)

    # Infer architecture safely from metadata with state_dict shape fallbacks
    z_dim = int(ckpt.get("z_dim", 4))
    if tower_encoder_mode == "decoupled_v1":
        enc_w = state_dict["enc_nontower.weight"]
        hidden = int(ckpt.get("hidden", enc_w.shape[0]))
        in_dim = int(enc_w.shape[1])
        obs_dim = int(ckpt.get("obs_dim", in_dim - z_dim + TOWERS_TOTAL_DIM))
        if (obs_dim - TOWERS_TOTAL_DIM) + z_dim != in_dim:
            obs_dim = in_dim - z_dim + TOWERS_TOTAL_DIM
    else:
        enc_w = state_dict["enc.0.weight"]
        hidden = int(ckpt.get("hidden", enc_w.shape[0]))
        in_dim = int(enc_w.shape[1])
        obs_dim = int(ckpt.get("obs_dim", in_dim - z_dim))
        if obs_dim + z_dim != in_dim:
            obs_dim = in_dim - z_dim
    has_ep_locked = bool(ckpt.get("has_ep_locked_feature", False)) or (obs_dim == V5_OBS_DIM + 1)
    gru_dim = int(ckpt.get("gru_dim", state_dict["gru.weight_hh_l0"].shape[1]))
    num_types = int(ckpt.get("num_types", state_dict["actor_type.weight"].shape[0]))
    spatial_arch = str(ckpt.get("spatial_arch", "oracle_ptr" if "oracle_static_mlp.0.weight" in state_dict else "resunet_micro"))
    if spatial_arch != "oracle_ptr":
        raise ValueError(f"V5LiveAgent currently supports spatial_arch='oracle_ptr', got {spatial_arch!r} in {abs_path}")
    ptr_dim = int(ckpt.get("ptr_dim", state_dict["place_q.weight"].shape[0] // 3))
    oracle_feat_dim = int(ckpt.get("oracle_feat_dim", state_dict["oracle_static_mlp.0.weight"].shape[1] - 16))
    spatial_feat_dim = int(ckpt.get("spatial_feat_dim", 11))
    map_summary_dim = _infer_map_summary_dim(ckpt, state_dict)

    model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch=spatial_arch,
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
        spatial_feat_dim=spatial_feat_dim,
        has_ep_locked_feature=has_ep_locked,
        map_summary_dim=map_summary_dim,
        tower_encoder_mode=tower_encoder_mode,
        decoupled_ptr_query=decoupled_ptr_query,
        legal_target_cond=legal_target_cond,
    ).to(device)
    load_sd = _adapt_map_summary_keys_for_model(model, state_dict)
    model.load_state_dict(load_sd, strict=True)
    model.eval()

    shared_oracle_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    shared_map_summary_cache: Dict[str, torch.Tensor] = {}
    info = {
        "obs_dim": obs_dim,
        "has_ep_locked_feature": has_ep_locked,
        "num_types": num_types,
        "z_dim": z_dim,
        "strategy_z": str(ckpt.get("strategy_z", "") or ""),
        "disable_reserve": bool(ckpt.get("disable_reserve", True)),
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "forbid_farm": bool(ckpt.get("forbid_farm", False)),
        "forbid_subbrf_farm_p2": bool(ckpt.get("forbid_subbrf_farm_p2", False)),
        "map_summary_dim": map_summary_dim,
        "tower_encoder_mode": tower_encoder_mode,
        "decoupled_ptr_query": decoupled_ptr_query,
        "legal_target_cond": legal_target_cond,
    }
    if model_cache is not None:
        model_cache[abs_path] = (model, info, shared_oracle_cache, shared_map_summary_cache)

    return _LoadedV5Member(
        name=name,
        ckpt_path=abs_path,
        weight=weight,
        model=model,
        obs_dim=obs_dim,
        has_ep_locked_feature=has_ep_locked,
        num_types=num_types,
        z_dim=z_dim,
        strategy_z=info["strategy_z"],
        disable_reserve=info["disable_reserve"],
        wait1_only=info["wait1_only"],
        forbid_farm=info["forbid_farm"],
        oracle_keys_cache=shared_oracle_cache,
        map_summary_dim=map_summary_dim,
        map_summary_cache=shared_map_summary_cache,
        forbid_subbrf_farm_p2=info["forbid_subbrf_farm_p2"],
        tower_encoder_mode=tower_encoder_mode,
        decoupled_ptr_query=decoupled_ptr_query,
        legal_target_cond=legal_target_cond,
    )


class V5LiveAgent:
    """
    Live CPU/GPU inference agent for V5 `1102`/`1103`-dim `oracle_ptr` policies, supporting:
      - Single-checkpoint deployment (`ckpt_path`)
      - `deploy_minimax` / `v5_deploy_bundle_v1` multi-checkpoint ensemble deployment (`ensemble_json`)
      - Map-aware `v5_deploy_router_v1` deployment (`router_json` or `ensemble_json` pointing to a router JSON),
        routing `offside` -> `offside` minimax pool and all other 65 maps -> `default` (`multimap`) pool
        with automatic RAM deduplication of shared checkpoints.
    """

    def __init__(
        self,
        *,
        ckpt_path: Optional[Union[str, Path]] = None,
        ensemble_json: Optional[Union[str, Path]] = None,
        router_json: Optional[Union[str, Path]] = None,
        map_slug: str = "offside",
        device: Union[str, torch.device] = "cpu",
        deterministic: bool = False,
        disable_reserve: Optional[bool] = None,
        wait1_only: Optional[bool] = None,
        forbid_farm: Optional[bool] = None,
        forbid_subbrf_farm_p2: Optional[bool] = None,
        strategy_z: Optional[str] = None,
        seed: Optional[int] = None,
        specs: Optional[LiveGameSpecs] = None,
        data_dir: Path = DATA_DIR,
    ):
        if ensemble_json is not None and router_json is not None:
            raise ValueError("Provide at most one of `ensemble_json` or `router_json` to V5LiveAgent.")
        spec_json = router_json if router_json is not None else ensemble_json
        if bool(ckpt_path) == bool(spec_json):
            raise ValueError("Provide exactly one of `ckpt_path`, `ensemble_json`, or `router_json` to V5LiveAgent.")

        self.device = torch.device(device)
        self.deterministic = bool(deterministic)
        self.data_dir = Path(data_dir)
        self.specs = specs if specs is not None else load_specs()
        self._rng = np.random.default_rng(seed)

        self._override_disable_reserve = disable_reserve
        self._override_wait1_only = wait1_only
        self._override_forbid_farm = forbid_farm
        self._override_forbid_subbrf_farm_p2 = forbid_subbrf_farm_p2
        self._override_strategy_z = strategy_z

        self.is_router: bool = False
        self.active_route: Optional[str] = None
        self.route_members: Dict[str, List[_LoadedV5Member]] = {}
        self.route_weights: Dict[str, np.ndarray] = {}
        self.members: List[_LoadedV5Member] = []
        self._all_members: List[_LoadedV5Member] = []
        self.ensemble_meta: Dict[str, Any] = {}
        model_cache: Dict[Path, Any] = {}

        if spec_json is not None and (router_json is not None or is_deploy_router_json(spec_json)):
            self.is_router = True
            route_entries, router_meta = load_deploy_router_spec(spec_json)
            self.ensemble_meta = router_meta
            for r_key, entries in route_entries.items():
                r_members: List[_LoadedV5Member] = []
                for name, path, weight in entries:
                    mem = _load_v5_member(name, path, weight, self.device, model_cache=model_cache)
                    r_members.append(mem)
                    self._all_members.append(mem)
                r_weights = np.array([m.weight for m in r_members], dtype=np.float64)
                r_weights /= float(r_weights.sum())
                self.route_members[r_key] = r_members
                self.route_weights[r_key] = r_weights
        elif spec_json is not None:
            entries, dm_meta = load_deploy_minimax_spec(spec_json)
            self.ensemble_meta = dm_meta
            for name, path, weight in entries:
                mem = _load_v5_member(name, path, weight, self.device, model_cache=model_cache)
                self.members.append(mem)
                self._all_members.append(mem)
        else:
            p = _resolve_checkpoint_path(str(ckpt_path), (PROJECT_ROOT, Path.cwd()))
            mem = _load_v5_member(p.stem, p, 1.0, self.device, model_cache=model_cache)
            self.members.append(mem)
            self._all_members.append(mem)

        self.oracle_table: V5OracleTable = load_v5_oracle_table(map_slug, data_dir=self.data_dir)
        self.map_slug: str = self.oracle_table.map_slug or _normalize_map_slug(map_slug)

        if self.is_router:
            self._activate_route_for_map(self.map_slug)
        else:
            self.member_names: List[str] = [m.name for m in self.members]
            self.member_weights: np.ndarray = np.array([m.weight for m in self.members], dtype=np.float64)
            self.member_weights /= float(self.member_weights.sum())

        self.active_idx: int = 0
        self.hx: Optional[torch.Tensor] = None
        self.hc: Optional[torch.Tensor] = None
        self.wait_ticks_rem: int = 0
        self.reserved_intent: Optional[V5ReserveIntent] = None
        self._last_round: int = 1
        self._last_lives_p0: int = 150
        self._last_opp_bb_active: bool = False
        self._last_sent_bloon_sig: int = 0

        self._ensure_oracle_keys_cached(self.map_slug)
        self.reset_match()

    @property
    def active_route_label(self) -> str:
        """Human-readable active route label (`offside` / exact map slug vs `multimap` for routers; `ensemble`/`single` otherwise)."""
        if self.is_router:
            if self.active_route == "default" or not self.active_route:
                return "multimap"
            return str(self.active_route)
        return "ensemble" if len(self.members) > 1 else "single"

    @property
    def num_unique_loaded_models(self) -> int:
        """Number of unique `V5DFAGruPolicy` instances held in RAM (verifies shared checkpoint deduplication)."""
        return len({id(m.model) for m in self._all_members})

    def resolve_route_for_map(self, map_slug: str) -> str:
        """Return an exact map route key (e.g. `'offside'`, `'indoor_pools'`) when configured, else `'default'` (`multimap`)."""
        slug = _normalize_map_slug(map_slug)
        if slug in self.route_members:
            return slug
        return "default"

    def _activate_route_for_map(self, map_slug: str) -> str:
        route_key = self.resolve_route_for_map(map_slug)
        self.active_route = route_key
        self.members = self.route_members[route_key]
        self.member_names = [m.name for m in self.members]
        self.member_weights = self.route_weights[route_key]
        return route_key

    @property
    def active_member(self) -> _LoadedV5Member:
        return self.members[self.active_idx]

    @property
    def disable_reserve(self) -> bool:
        if self._override_disable_reserve is not None:
            return bool(self._override_disable_reserve)
        return self.active_member.disable_reserve

    @property
    def wait1_only(self) -> bool:
        if self._override_wait1_only is not None:
            return bool(self._override_wait1_only)
        return self.active_member.wait1_only

    @property
    def forbid_farm(self) -> bool:
        if self._override_forbid_farm is not None:
            return bool(self._override_forbid_farm)
        return self.active_member.forbid_farm

    @property
    def forbid_subbrf_farm_p2(self) -> bool:
        if self._override_forbid_subbrf_farm_p2 is not None:
            return bool(self._override_forbid_subbrf_farm_p2)
        return self.active_member.forbid_subbrf_farm_p2

    def _ensure_oracle_keys_cached(self, slug: str) -> None:
        cand_feats_t = torch.from_numpy(self.oracle_table.cand_feats).unsqueeze(0).to(
            device=self.device, dtype=torch.float32
        )
        cand_xy_t = torch.from_numpy(self.oracle_table.cand_xy).unsqueeze(0).to(
            device=self.device, dtype=torch.float32
        )
        with torch.no_grad():
            map_summary_t = build_cand_map_summary(cand_feats_t).to(
                device=self.device, dtype=torch.float32
            )
            if not torch.isfinite(map_summary_t).all():
                raise RuntimeError(f"Non-finite cand_map_summary computed for map_slug={slug!r}")
            self.map_summary: torch.Tensor = map_summary_t
            for m in self.members:
                if slug not in m.oracle_keys_cache:
                    static_k = m.model.encode_oracle_static_keys(cand_feats_t)
                    m.oracle_keys_cache[slug] = (static_k, cand_xy_t)
                if slug not in m.map_summary_cache:
                    m.map_summary_cache[slug] = map_summary_t

    def set_map(self, map_slug: str) -> V5OracleTable:
        """
        Switch active map's 128-candidate `oracle_ptr` table and precompute static candidate keys.
        When loaded from a `v5_deploy_router_v1` JSON, also switches the active route (`offside` vs
        `default`/`multimap`) and re-samples the active member strictly from that route's weights.
        """
        self.oracle_table = load_v5_oracle_table(map_slug, data_dir=self.data_dir)
        self.map_slug = self.oracle_table.map_slug or _normalize_map_slug(map_slug)
        if self.is_router:
            self._activate_route_for_map(self.map_slug)
            self._ensure_oracle_keys_cached(self.map_slug)
            self.reset_match()
        else:
            self._ensure_oracle_keys_cached(self.map_slug)
        return self.oracle_table

    def reset_match(self) -> str:
        """
        Start a new match: sample ONE active checkpoint according to the active route's (or
        `deploy_minimax`) weights, reset GRU hidden state `(hx, hc)`, reset Semi-MDP wait
        countdown & reserve intent, and return the sampled member's name.
        """
        if self.is_router:
            self._activate_route_for_map(self.map_slug)
        if len(self.members) == 1:
            self.active_idx = 0
        else:
            self.active_idx = int(self._rng.choice(len(self.members), p=self.member_weights))
        m = self.active_member
        self.hx = m.model.init_hidden(1, device=self.device, dtype=torch.float32)
        self.hc = m.model.init_critic_hidden(1, device=self.device, dtype=torch.float32)
        self.wait_ticks_rem = 0
        self.reserved_intent = None
        self._last_round = 1
        self._last_lives_p0 = 150
        self._last_opp_bb_active = False
        self._last_sent_bloon_sig = 0
        return m.name

    def _strategy_z_tensor(self, m: _LoadedV5Member) -> Optional[torch.Tensor]:
        if m.z_dim <= 0:
            return None
        role = self._override_strategy_z if self._override_strategy_z is not None else m.strategy_z
        if not role:
            return None
        from rl.train_v5 import make_strategy_z_tensor

        return make_strategy_z_tensor(role, 1, m.z_dim, self.device, dtype=torch.float32)

    def _select_masked(self, logits_1d: torch.Tensor, mask_1d: np.ndarray, deterministic: bool) -> int:
        n = int(logits_1d.shape[0])
        m_bool = np.asarray(mask_1d[:n], dtype=np.bool_)
        if not np.any(m_bool):
            return 0
        l_np = logits_1d.detach().cpu().float().numpy()
        l_masked = np.where(m_bool, l_np, -1e9)
        if deterministic:
            return int(np.argmax(l_masked))
        l_shift = l_masked - float(np.max(l_masked))
        probs = np.where(m_bool, np.exp(np.clip(l_shift, -60.0, 0.0)), 0.0)
        s = float(probs.sum())
        if s <= 0.0 or not math.isfinite(s):
            legal = np.flatnonzero(m_bool)
            return int(self._rng.choice(legal))
        probs /= s
        return int(self._rng.choice(n, p=probs))

    @torch.no_grad()
    def act(
        self,
        obs_np: np.ndarray,
        type_mask: np.ndarray,
        ptr_masks: np.ndarray,
        cand_masks: np.ndarray,
        *,
        slot_towers: Optional[Sequence[Optional[TrackedTower]]] = None,
        map_profile: Any = None,
        deterministic: Optional[bool] = None,
    ) -> V5DecodedAction:
        """
        Run one V5 GRU policy decision step on `obs_np (1102,)` (auto-padded to `1103` if the
        active checkpoint has `has_ep_locked_feature=True`) and decode the factored action
        `(act_type, ptr_slot, oracle_cand_idx)` into a `V5DecodedAction`.
        """
        det = self.deterministic if deterministic is None else bool(deterministic)
        m = self.active_member
        if self.hx is None or self.hc is None:
            self.reset_match()
            m = self.active_member

        obs_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0).to(self.device)
        z_t = self._strategy_z_tensor(m)
        member_map_summary: Optional[torch.Tensor] = None
        if m.map_summary_dim > 0:
            member_map_summary = m.map_summary_cache.get(self.map_slug)
            if member_map_summary is None:
                raise RuntimeError(
                    f"Missing precomputed map_summary for map_slug={self.map_slug!r} "
                    f"(member={m.name!r}, map_summary_dim={m.map_summary_dim})"
                )
            if int(member_map_summary.shape[-1]) != int(m.map_summary_dim):
                raise RuntimeError(
                    f"map_summary dim mismatch for member={m.name!r} on map={self.map_slug!r}: "
                    f"got {tuple(member_map_summary.shape)}, expected (*, {m.map_summary_dim})"
                )

        # Actor & diagnostic critic forward (maintains GRU state across all ticks of the match)
        ptr_mask_t = (
            torch.from_numpy(np.asarray(ptr_masks[:2], dtype=np.bool_)).unsqueeze(0).to(self.device)
            if m.legal_target_cond
            else None
        )
        type_logits, h_out, self.hx = m.model.forward_actor_step(
            obs_t, self.hx, z=z_t, map_summary=member_map_summary, ptr_mask=ptr_mask_t
        )
        raw_val, self.hc = m.model.forward_critic_step(
            obs_t, self.hc, z=z_t, map_summary=member_map_summary
        )
        val_est = float(m.model.value_from_raw(raw_val).item())

        act_type = self._select_masked(type_logits[0], type_mask, deterministic=det)
        act_name = V5_ACTION_NAMES[act_type] if 0 <= act_type < len(V5_ACTION_NAMES) else f"Act_{act_type}"

        ptr_slot: Optional[int] = None
        cand_idx: Optional[int] = None

        if act_type in V5_PLACE_TYPES:
            k_slot = act_type - 3
            static_k, cand_xy_t = m.oracle_keys_cache[self.map_slug]
            t_slots = torch.tensor([k_slot], dtype=torch.long, device=self.device)
            map_ids = torch.tensor([0], dtype=torch.long, device=self.device)
            cand_logits = m.model.oracle_place_logits(
                h_out,
                obs_t[:, :V5_OBS_DIM],
                t_slots,
                map_ids,
                static_k,
                cand_xy_t,
            )
            cand_idx = self._select_masked(cand_logits[0], cand_masks[k_slot], deterministic=det)
        elif V5_PTR_TYPE_START <= act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
            verb_idx = act_type - V5_PTR_TYPE_START
            v_t = torch.tensor([verb_idx], dtype=torch.long, device=self.device)
            ptr_logits = m.model.tower_ptr_logits(h_out, obs_t[:, :V5_OBS_DIM], v_t)
            ptr_slot = self._select_masked(ptr_logits[0], ptr_masks[verb_idx], deterministic=det)

        decoded = self.decode_action(
            act_type=act_type,
            ptr_slot=ptr_slot,
            oracle_cand_idx=cand_idx,
            slot_towers=slot_towers,
            map_profile=map_profile,
            value_est=val_est,
        )
        # Update Semi-MDP cadence countdown (Wait1 -> 0 remaining, Wait4 -> 3, Wait12 -> 11)
        self.wait_ticks_rem = max(0, decoded.wait_ticks - 1)
        return decoded

    def decode_action(
        self,
        *,
        act_type: int,
        ptr_slot: Optional[int] = None,
        oracle_cand_idx: Optional[int] = None,
        slot_towers: Optional[Sequence[Optional[TrackedTower]]] = None,
        map_profile: Any = None,
        value_est: float = 0.5,
    ) -> V5DecodedAction:
        """Map factored V5 `(act_type, ptr_slot, oracle_cand_idx)` cleanly to live screen actions."""
        act_name = V5_ACTION_NAMES[act_type] if 0 <= act_type < len(V5_ACTION_NAMES) else f"Act_{act_type}"
        dec = V5DecodedAction(
            act_type=int(act_type),
            act_name=act_name,
            ptr_slot=ptr_slot,
            oracle_cand_idx=oracle_cand_idx,
            wait_ticks=_WAIT_TYPE_TO_TICKS.get(int(act_type), 1),
            value_est=float(value_est),
            active_member=self.active_member.name,
            active_route=(self.active_route_label if self.is_router else ""),
        )

        # 0..2: Wait1 / Wait4 / Wait12
        if act_type in (0, 1, 2):
            return dec

        # 3..5: PlaceDart / PlaceFarm / PlaceAce via oracle_ptr candidate
        if act_type in (3, 4, 5):
            k_slot = act_type - 3
            dec.tower_kind = k_slot
            c_idx = 0 if oracle_cand_idx is None else max(0, min(self.oracle_table.k_per_kind - 1, int(oracle_cand_idx)))
            dec.oracle_cand_idx = c_idx
            cx, cy = self.oracle_table.cand_xy[k_slot, c_idx]
            dec.tower_xy = (float(cx), float(cy))
            return dec

        # 6..19: Pointer-targeted verbs on stable 24-slot towers
        if V5_PTR_TYPE_START <= act_type < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES:
            tower = None
            if ptr_slot is not None and slot_towers is not None and 0 <= ptr_slot < len(slot_towers):
                tower = slot_towers[ptr_slot]
            if tower is not None:
                dec.tower_xy = (float(tower.x), float(tower.y))
                dec.tower_kind = int(tower.kind)
                dec.tower_id = int(tower.tower_id)
            if act_type == 6:
                dec.upgrade_path = 0
            elif act_type == 7:
                dec.upgrade_path = 1
            elif act_type == 8:
                dec.sell = True
            elif act_type in _V5_TYPE_TO_TARGET_MODE:
                dec.set_target = _V5_TYPE_TO_TARGET_MODE[act_type]
            elif act_type in _V5_TYPE_TO_ACE_PATH:
                dec.set_ace_path = _V5_TYPE_TO_ACE_PATH[act_type]
            elif act_type == 16:
                if tower is not None and tower.kind == KIND_ACE:
                    dec.ability = "gz"
                else:
                    dec.ability = "smfc"
            elif act_type == 17:
                dec.collect_bank = True
            elif act_type in (18, 19):
                dec.reserve_op = "reserve_upg"
                dec.upgrade_path = 0 if act_type == 18 else 1
            return dec

        # 20..23: ReservePlace / CancelReserve
        if act_type in (20, 21, 22):
            dec.reserve_op = "reserve_place"
            dec.tower_kind = act_type - 20
            return dec
        if act_type == 23:
            dec.reserve_op = "cancel_reserve"
            return dec

        # 24..25: Boosts
        if act_type == 24:
            dec.boost = "tower"
            return dec
        if act_type == 25:
            dec.boost = "bloon"
            return dec

        # 26..27: Spikes (SentExit / AiExit)
        if act_type in (26, 27):
            dec.spikes = "sent_exit" if act_type == 26 else "ai_exit"
            sx, sy, _frac = sample_spike_xy(act_type, map_profile, self.specs)
            dec.tower_xy = (float(sx), float(sy))
            return dec

        # 28..51: Bloon Sends 0..23 (23 = GroupedRainbows)
        if V5_SEND_TYPE_START <= act_type < V5_SEND_TYPE_START + V5_NUM_SENDS:
            s_idx = act_type - V5_SEND_TYPE_START
            dec.send_idx = s_idx
            all_sends = getattr(self.specs, "all_sends", self.specs.sends)
            if 0 <= s_idx < len(all_sends):
                dec.send_spec = all_sends[s_idx]
            return dec

        return dec

    def should_wake(
        self,
        tracker: LiveStateTracker,
        self_sent_bloons: Sequence[DetectedBloon] = (),
    ) -> bool:
        """
        Check Semi-MDP interruptible wait wake conditions matching `v5_mdp.rs::step_v5_one_macro_frame_rl`:
          - countdown reached 0
          - round changed
          - life lost
          - opponent activated Bloon Boost
          - new opponent-sent rush detected on our track
          - reserved purchase intent crossed into affordability
        """
        if self.wait_ticks_rem <= 0:
            return True
        if tracker.round_num != self._last_round:
            return True
        if tracker.lives_p0 < self._last_lives_p0:
            return True
        opp_bb_now = float(getattr(tracker, "opp_bloon_boost_active_s", 0.0)) > 0.0
        if (not self._last_opp_bb_active) and opp_bb_now:
            return True
        sent_sig = len(self_sent_bloons)
        if sent_sig > self._last_sent_bloon_sig:
            return True
        if self.reserved_intent is not None:
            slots = sync_stable_tower_slots(tracker.towers)
            info = _validate_reserve_intent(tracker, slots, self.reserved_intent)
            if info is not None and info[1]:
                return True
        return False

    def step_live(
        self,
        tracker: LiveStateTracker,
        *,
        self_ai_hist: Optional[np.ndarray] = None,
        self_sent_hist: Optional[np.ndarray] = None,
        opp_ai_hist: Optional[np.ndarray] = None,
        opp_sent_hist: Optional[np.ndarray] = None,
        self_ai_bloons: Sequence[DetectedBloon] = (),
        self_sent_bloons: Sequence[DetectedBloon] = (),
        opp_ai_bloons: Sequence[DetectedBloon] = (),
        opp_sent_bloons: Sequence[DetectedBloon] = (),
        opp_towers: Optional[List[DetectedOppTower]] = None,
        map_profile: Any = None,
        own_queued_sends: Optional[Sequence[SendSpec]] = None,
        allow_sends: Optional[bool] = None,
        respect_wait_cadence: bool = True,
        deterministic: Optional[bool] = None,
    ) -> Tuple[V5DecodedAction, np.ndarray, np.ndarray]:
        """
        Full live tick helper: handles Semi-MDP `Wait1/4/12` sleep/wake cadence, builds exact
        `1102`-dim sim2real obs and `52`-type/`24`-ptr/`128`-cand masks, and returns
        `(decoded_action, obs_np, type_mask)`.
        """
        slots = sync_stable_tower_slots(tracker.towers)
        eff_queued_sends = tracker.own_queued_sends if own_queued_sends is None else own_queued_sends
        obs_np = build_v5_live_obs(
            tracker,
            self_ai_hist=self_ai_hist,
            self_sent_hist=self_sent_hist,
            opp_ai_hist=opp_ai_hist,
            opp_sent_hist=opp_sent_hist,
            self_ai_bloons=self_ai_bloons,
            self_sent_bloons=self_sent_bloons,
            opp_ai_bloons=opp_ai_bloons,
            opp_sent_bloons=opp_sent_bloons,
            opp_towers=opp_towers,
            map_profile=map_profile,
            reserved_intent=self.reserved_intent,
            own_queued_sends=eff_queued_sends,
            slot_towers=slots,
        )
        type_mask, ptr_masks, cand_masks = build_v5_live_masks(
            tracker,
            self.oracle_table,
            allow_sends=allow_sends,
            disable_reserve=self.disable_reserve,
            wait1_only=self.wait1_only,
            forbid_farm=self.forbid_farm,
            forbid_subbrf_farm_p2=self.forbid_subbrf_farm_p2,
            reserved_intent=self.reserved_intent,
            slot_towers=slots,
        )

        woke = (not respect_wait_cadence) or self.should_wake(tracker, self_sent_bloons=self_sent_bloons)
        self._last_round = int(tracker.round_num)
        self._last_lives_p0 = int(tracker.lives_p0)
        self._last_opp_bb_active = float(getattr(tracker, "opp_bloon_boost_active_s", 0.0)) > 0.0
        self._last_sent_bloon_sig = len(self_sent_bloons)

        if not woke:
            self.wait_ticks_rem = max(0, self.wait_ticks_rem - 1)
            return (
                V5DecodedAction(
                    act_type=0,
                    act_name="Wait1",
                    wait_ticks=self.wait_ticks_rem + 1,
                    value_est=0.5,
                    active_member=self.active_member.name,
                    active_route=(self.active_route_label if self.is_router else ""),
                    sleeping=True,
                ),
                obs_np,
                type_mask,
            )

        decoded = self.act(
            obs_np,
            type_mask,
            ptr_masks,
            cand_masks,
            slot_towers=slots,
            map_profile=map_profile,
            deterministic=deterministic,
        )
        return decoded, obs_np, type_mask

    def apply_decoded_action(
        self,
        decoded: V5DecodedAction,
        tracker: LiveStateTracker,
        map_profile: Any = None,
    ) -> dict:
        """
        Optimistically apply `decoded` to `tracker` (maintaining stable 24-slot indices,
        1.5s target / 2.0s Ace RL cooldowns, and send #24 queue) and return a plan dict
        ready for `LiveExecutor.execute_plan(...)`.
        """
        plan: dict = {"action_id": decoded.act_type, "v5_act_name": decoded.act_name, "type": "noop"}
        if decoded.sleeping or decoded.act_type in (0, 1, 2):
            return plan

        slots = sync_stable_tower_slots(tracker.towers)
        cash_before = float(tracker.cash)

        # Place Dart / Farm / Ace
        if decoded.act_type in (3, 4, 5) and decoded.tower_xy is not None:
            kind = int(decoded.tower_kind if decoded.tower_kind is not None else (decoded.act_type - 3))
            cand_idx = int(decoded.oracle_cand_idx) if decoded.oracle_cand_idx is not None else None
            x, y = decoded.tower_xy
            spec = tracker.specs.dart if kind == KIND_DART else (tracker.specs.farm if kind == KIND_FARM else tracker.specs.ace)
            cost = float(spec.base_cost)
            free_slot = next((i for i, s in enumerate(slots) if s is None), -1)
            if free_slot < 0:
                return plan
            tid = tracker._next_tower_id
            tracker._next_tower_id += 1
            tracker.towers.append(
                TrackedTower(
                    tower_id=tid,
                    kind=kind,
                    x=x,
                    y=y,
                    total_invested=cost,
                    placed_round=tracker.round_num,
                    placed_time=tracker.time_s,
                    obs_slot=free_slot,
                    plane_x=(float(x) + float(tracker.specs.ace_circle_radius) if kind == KIND_ACE else None),
                    plane_y=(float(y) if kind == KIND_ACE else None),
                    ace_vel_x=0.0,
                    ace_vel_y=-1.0,
                    cand_idx=cand_idx,
                    cash_confirmed=False,
                    unconfirmed_upgrade_rollbacks=0,
                )
            )
            tracker.cash = max(0.0, cash_before - cost)
            tracker.enqueue_pending(
                PendingExpectation(
                    "place",
                    tid,
                    cost,
                    cash_before,
                    tracker.time_s,
                    action_id=decoded.act_type,
                    tower_kind=kind,
                    cand_idx=cand_idx,
                )
            )
            if self.reserved_intent is not None and self.reserved_intent.kind == "place" and self.reserved_intent.tower_kind == kind:
                self.reserved_intent = None
            return {
                "action_id": decoded.act_type,
                "type": "place",
                "kind": kind,
                "tower_kind": kind,
                "oracle_cand_idx": cand_idx,
                "x": x,
                "y": y,
                "tower_id": tid,
                "obs_slot": free_slot,
            }

        # Upgrade P1 / P2
        if decoded.act_type in (6, 7) and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None:
                return plan
            path = 0 if decoded.act_type == 6 else 1
            cost = t.upgrade_cost(path, tracker.specs)
            if cost is None:
                return plan
            prev_p1, prev_p2 = t.path1, t.path2
            if path == 0:
                t.path1 += 1
            else:
                t.path2 += 1
            t.total_invested += float(cost)
            tracker.cash = max(0.0, cash_before - float(cost))
            tracker.sync_ability_order()
            # Map V5 upgrade action_id to legacy 22..27 so PendingExpectation rollback path_idx stays exact
            legacy_aid = 22 + t.kind * 2 + path
            tracker.enqueue_pending(
                PendingExpectation(
                    "upgrade", t.tower_id, float(cost), cash_before, tracker.time_s, action_id=legacy_aid, prev_p1=prev_p1, prev_p2=prev_p2
                )
            )
            return {
                "action_id": decoded.act_type,
                "type": "upgrade",
                "kind": t.kind,
                "path": path,
                "x": t.x,
                "y": t.y,
                "tower_id": t.tower_id,
                "auto_last": False,
            }

        # Sell
        if decoded.act_type == 8 and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None:
                return plan
            tracker.towers = [x for x in tracker.towers if x.tower_id != t.tower_id]
            for p_idx in (0, 1):
                tracker._upg_fail_counts.pop((t.tower_id, p_idx), None)
                tracker._upg_cooldown_until.pop((t.tower_id, p_idx), None)
            tracker.sync_ability_order()
            tracker.cash += t.total_invested * tracker.specs.sell_ratio + t.bank_balance
            return {"action_id": decoded.act_type, "type": "sell", "kind": t.kind, "x": t.x, "y": t.y, "tower_id": t.tower_id}

        # SetTargetFirst/Last/Strong/Close (1.5s RL cooldown)
        if decoded.act_type in _V5_TYPE_TO_TARGET_MODE and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None or t.kind != KIND_DART:
                return plan
            prev = int(t.target_mode)
            nxt = _V5_TYPE_TO_TARGET_MODE[decoded.act_type]
            if prev == nxt:
                return plan
            tabs = (nxt - prev) % 4
            t.target_mode = nxt
            tracker.target_toggle_cd_s = V5_TARGET_TOGGLE_MASK_COOLDOWN_S
            return {
                "action_id": decoded.act_type,
                "type": "toggle_target",
                "x": t.x,
                "y": t.y,
                "tabs": tabs,
                "tower_id": t.tower_id,
            }

        # SetAceCircle/FigInf/Fig8 (2.0s RL cooldown)
        if decoded.act_type in _V5_TYPE_TO_ACE_PATH and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None or t.kind != KIND_ACE:
                return plan
            prev = int(t.ace_path)
            nxt = _V5_TYPE_TO_ACE_PATH[decoded.act_type]
            if prev == nxt:
                return plan
            tabs = (nxt - prev) % 3
            t.set_ace_path(nxt)
            t.ace_path_cd = 0.20
            tracker.ace_path_toggle_cd_s = V5_ACE_PATH_MASK_COOLDOWN_S
            return {
                "action_id": decoded.act_type,
                "type": "cycle_ace",
                "x": t.x,
                "y": t.y,
                "tabs": tabs,
                "tower_id": t.tower_id,
            }

        # Activated Ability (SMFC / GZ)
        if decoded.act_type == 16 and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None or not t.has_activated_ability() or t.ability_cd > 0.0:
                return plan
            if t.kind == KIND_DART:
                prev_ability_cd = float(t.ability_cd)
                t.ability_cd = tracker.specs.smfc_cd
                ox, oy = float(t.x), float(t.y)
                r_sq = float(tracker.specs.smfc_radius) ** 2
                max_targets = int(tracker.specs.smfc_max_targets)
                candidates = [
                    (
                        (float(dt_t.x) - ox) ** 2 + (float(dt_t.y) - oy) ** 2,
                        int(dt_t.tower_id),
                        dt_t,
                    )
                    for dt_t in tracker.towers
                    if dt_t.kind == KIND_DART and int(dt_t.path1) < 3
                ]
                candidates = [c for c in candidates if c[0] <= r_sq]
                candidates.sort(key=lambda c: (c[0], c[1]))
                affected = candidates[:max_targets]
                prev_smfc_rems = [(int(dt_t.tower_id), float(dt_t.smfc_rem)) for _, _, dt_t in affected]
                for _, _, dt_t in affected:
                    dt_t.smfc_rem = float(tracker.specs.smfc_dur)
                slot_idx = tracker.get_ability_slot("smfc")
                return {
                    "action_id": decoded.act_type,
                    "type": "ability_smfc",
                    "tower_id": t.tower_id,
                    "ability_slot": slot_idx,
                    "ability_order": list(tracker.ability_order),
                    "prev_ability_cd": prev_ability_cd,
                    "prev_smfc_rems": prev_smfc_rems,
                }
            if t.kind == KIND_ACE:
                prev_ability_cd = float(t.ability_cd)
                t.ability_cd = tracker.specs.gz_cd
                slot_idx = tracker.get_ability_slot("gz")
                return {
                    "action_id": decoded.act_type,
                    "type": "ability_gz",
                    "tower_id": t.tower_id,
                    "ability_slot": slot_idx,
                    "ability_order": list(tracker.ability_order),
                    "prev_ability_cd": prev_ability_cd,
                }
            return plan

        # CollectBank
        if decoded.act_type == 17 and decoded.ptr_slot is not None:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is None or not t.is_bank() or t.bank_balance <= 0.0:
                return plan
            tracker.cash += t.bank_balance
            t.bank_balance = 0.0
            return {"action_id": decoded.act_type, "type": "collect_bank", "x": t.x, "y": t.y, "tower_id": t.tower_id}

        # Purchase Intents (18..23)
        if decoded.act_type in (18, 19) and decoded.ptr_slot is not None and not self.disable_reserve:
            t = slots[decoded.ptr_slot] if 0 <= decoded.ptr_slot < MAX_OBS_TOWERS else None
            if t is not None and self.reserved_intent is None:
                path = 0 if decoded.act_type == 18 else 1
                self.reserved_intent = V5ReserveIntent(
                    kind="upgrade",
                    tower_slot=decoded.ptr_slot,
                    tower_id=t.tower_id,
                    path=path,
                    expected_tier=(t.path1 if path == 0 else t.path2),
                )
            return plan
        if decoded.act_type in (20, 21, 22) and not self.disable_reserve:
            if self.reserved_intent is None:
                self.reserved_intent = V5ReserveIntent(kind="place", tower_kind=decoded.act_type - 20)
            return plan
        if decoded.act_type == 23:
            self.reserved_intent = None
            return plan

        # Boosts (24..25) — enforce authentic BTDB1 4.0s global power cooldown floor across powers
        if decoded.act_type == 24 and tracker.tower_boosts_left > 0 and tracker.tower_boost_cd_s <= 0.0:
            prev_tb_left = tracker.tower_boosts_left
            prev_tb_act = tracker.tower_boost_active_s
            prev_tb_cd = tracker.tower_boost_cd_s
            prev_bb_cd = tracker.bloon_boost_cd_s
            prev_sp_cd = float(getattr(tracker, "spikes_cd_s", 0.0))
            tracker.tower_boosts_left -= 1
            tracker.tower_boost_active_s = tracker.specs.tb_dur
            tracker.tower_boost_cd_s = tracker.specs.tb_cd
            tracker.bloon_boost_cd_s = max(tracker.bloon_boost_cd_s, tracker.specs.spikes_cd)
            tracker.spikes_cd_s = max(prev_sp_cd, tracker.specs.spikes_cd)
            return {
                "action_id": decoded.act_type,
                "type": "tower_boost",
                "prev_tower_boosts_left": prev_tb_left,
                "prev_tower_boost_active_s": prev_tb_act,
                "prev_tower_boost_cd_s": prev_tb_cd,
                "prev_bloon_boost_cd_s": prev_bb_cd,
                "prev_spikes_cd_s": prev_sp_cd,
            }
        if decoded.act_type == 25 and tracker.bloon_boosts_left > 0 and tracker.bloon_boost_cd_s <= 0.0:
            prev_bb_left = tracker.bloon_boosts_left
            prev_bb_act = tracker.bloon_boost_active_s
            prev_bb_cd = tracker.bloon_boost_cd_s
            prev_tb_cd = tracker.tower_boost_cd_s
            prev_sp_cd = float(getattr(tracker, "spikes_cd_s", 0.0))
            tracker.bloon_boosts_left -= 1
            tracker.bloon_boost_active_s = tracker.specs.bb_dur
            tracker.bloon_boost_cd_s = tracker.specs.bb_cd
            tracker.tower_boost_cd_s = max(tracker.tower_boost_cd_s, tracker.specs.spikes_cd)
            tracker.spikes_cd_s = max(prev_sp_cd, tracker.specs.spikes_cd)
            return {
                "action_id": decoded.act_type,
                "type": "bloon_boost",
                "prev_bloon_boosts_left": prev_bb_left,
                "prev_bloon_boost_active_s": prev_bb_act,
                "prev_bloon_boost_cd_s": prev_bb_cd,
                "prev_tower_boost_cd_s": prev_tb_cd,
                "prev_spikes_cd_s": prev_sp_cd,
            }

        # Spikes (26..27) — enforce exact 4.0s Road Spikes global power cooldown matching btdb-sim
        if (
            decoded.act_type in (26, 27)
            and tracker.spikes_left > 0
            and float(getattr(tracker, "spikes_cd_s", 0.0)) <= 0.0
        ):
            mprof = map_profile if map_profile is not None else tracker.map_profile
            sx, sy, frac = sample_spike_xy(decoded.act_type, mprof, tracker.specs)
            prev_sp_left = tracker.spikes_left
            prev_sp_cd = float(getattr(tracker, "spikes_cd_s", 0.0))
            prev_pierce = tracker.active_spike_pierce
            prev_tb_cd = tracker.tower_boost_cd_s
            prev_bb_cd = tracker.bloon_boost_cd_s
            tracker.spikes_left -= 1
            tracker.spikes_cd_s = tracker.specs.spikes_cd
            tracker.tower_boost_cd_s = max(tracker.tower_boost_cd_s, tracker.specs.spikes_cd)
            tracker.bloon_boost_cd_s = max(tracker.bloon_boost_cd_s, tracker.specs.spikes_cd)
            tracker.active_spike_pierce = min(60.0, tracker.active_spike_pierce + 20.0)
            tracker.spike_piles_xyr.append((sx, sy, tracker.round_num))
            return {
                "action_id": decoded.act_type,
                "type": "spikes",
                "x": sx,
                "y": sy,
                "track_frac": frac,
                "prev_spikes_left": prev_sp_left,
                "prev_spikes_cd_s": prev_sp_cd,
                "prev_active_spike_pierce": prev_pierce,
                "prev_tower_boost_cd_s": prev_tb_cd,
                "prev_bloon_boost_cd_s": prev_bb_cd,
                "pushed_spike_pile": True,
            }

        # Bloon Sends (28..51, send_idx 0..23 including #24 GroupedRainbows)
        if V5_SEND_TYPE_START <= decoded.act_type < V5_SEND_TYPE_START + V5_NUM_SENDS:
            s_idx = decoded.act_type - V5_SEND_TYPE_START
            all_sends = getattr(tracker.specs, "all_sends", tracker.specs.sends)
            if 0 <= s_idx < len(all_sends):
                spec = all_sends[s_idx]
                tracker.cash = max(0.0, cash_before - float(spec.cost))
                tracker.record_pending_other_spend(float(spec.cost))
                tracker.enqueue_own_send(spec, s_idx)
                return {"action_id": decoded.act_type, "type": "send", "send_idx": s_idx, "spec": spec}

        return plan
