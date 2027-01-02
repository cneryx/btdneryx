"""
Deterministic self-tower state tracker, cash-reconciler, exact 63-action legal mask,
and exact 796-dim Sim-to-Real observation builder matching `crates/btdb-sim/src/obs.rs`
and `crates/btdb-py/src/lib.rs`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .config import (
    ACE_ZONES,
    BLOON_KIND_LEAD,
    BLOON_NAMES,
    BUCKET_FEAT_DIM,
    DART_ZONES,
    FARM_SLOTS,
    GLOBAL_FEAT_DIM,
    LiveGameSpecs,
    MAP_HEIGHT,
    MAP_WIDTH,
    MAX_OBS_TOWERS,
    NUM_ACTIONS,
    NUM_SENDS,
    OBS_DIM,
    OBS_EXTRA_DIM,
    OBS_EXTRA_ECON_DIM,
    OBS_EXTRA_LEAD_FRAC_DIM,
    SendSpec,
    TOWER_FEAT_DIM,
    TRACK_BUCKETS,
)
from .vision import DetectedBloon, DetectedOppTower, HudReading


KIND_DART = 0
KIND_FARM = 1
KIND_ACE = 2
MAX_SEND_QUEUE = 5
FARMER_PICKUP_RADIUS: float = 120.0
FARMER_FOOTPRINT_RADIUS: float = 18.0
_BLOON_NAME_TO_KIND: Dict[str, int] = {name.lower(): idx for idx, name in enumerate(BLOON_NAMES)}


@dataclass
class TrackedTower:
    tower_id: int
    kind: int           # 0=Dart, 1=Farm, 2=Ace
    x: float
    y: float
    path1: int = 0
    path2: int = 0
    total_invested: float = 0.0
    ability_cd: float = 0.0
    smfc_rem: float = 0.0
    bank_balance: float = 0.0
    target_mode: int = 0   # 0=First, 1=Last, 2=Close, 3=Strong
    ace_path: int = 0      # 0=Circle, 1=FigInf, 2=Fig8
    ace_path_cd: float = 0.0
    placed_round: int = 1
    placed_time: float = 0.0
    obs_slot: int = -1     # Stable 0..23 V5 tower slot (-1 = unassigned)
    plane_x: Optional[float] = None
    plane_y: Optional[float] = None
    ace_phase: float = 0.0
    ace_vel_x: float = 0.0
    ace_vel_y: float = -1.0
    ace_lobe: int = 0
    ace_lobe_armed: bool = False
    cand_idx: Optional[int] = None
    cash_confirmed: bool = False
    unconfirmed_upgrade_rollbacks: int = 0

    def __post_init__(self) -> None:
        if self.kind == KIND_ACE:
            if self.plane_x is None:
                self.plane_x = float(self.x) + 196.0
            if self.plane_y is None:
                self.plane_y = float(self.y)

    def set_ace_path(self, path: int) -> None:
        """Switch Monkey Ace flight path continuously matching `crates/btdb-sim/src/tower.rs::set_ace_path`."""
        self.ace_path = int(path)
        px = float(self.x if self.plane_x is None else self.plane_x)
        py = float(self.y if self.plane_y is None else self.plane_y)
        if self.ace_path == 2:  # FigureEight
            self.ace_lobe = 0 if py <= self.y else 1
            self.ace_lobe_armed = False
        elif self.ace_path == 1:  # FigureInfinite
            self.ace_lobe = 0 if px <= self.x else 1
            self.ace_lobe_armed = False
        else:  # Circle (0) or CenteredPath (3)
            self.ace_lobe = 0
            self.ace_lobe_armed = False

    def step_ace_flight(self, dt: float, specs: LiveGameSpecs) -> None:
        """
        Dead-reckon own Monkey Ace flight using exact `crates/btdb-sim/src/tower.rs::step_ace_flight`
        constant-speed, bounded turn-rate midpoint orbit guidance (sub-stepped at 0.05s = 20Hz).
        """
        if self.kind != KIND_ACE or dt <= 0.0:
            return
        v = float(specs.ace_flight_speed)
        r_circle = max(1.0, float(specs.ace_circle_radius))
        r_fig = max(1.0, float(specs.ace_figure_radius))
        r_turn = max(1.0, float(specs.ace_turn_radius))
        if self.plane_x is None:
            self.plane_x = float(self.x) + r_circle
        if self.plane_y is None:
            self.plane_y = float(self.y)

        rem = float(dt)
        while rem > 1e-7:
            sub_dt = 0.05 if rem > 0.05 else rem
            rem -= sub_dt
            max_turn = (v / r_turn) * sub_dt

            h2 = self.ace_vel_x * self.ace_vel_x + self.ace_vel_y * self.ace_vel_y
            if h2 > 1e-8:
                if abs(h2 - 1.0) < 1e-3:
                    inv_n = 0.5 * (3.0 - h2)
                else:
                    inv_n = 1.0 / math.sqrt(h2)
                hx = self.ace_vel_x * inv_n
                hy = self.ace_vel_y * inv_n
            else:
                hx, hy = 0.0, 1.0

            if self.ace_path == 0:  # Circle
                lx, ly, r, direction = self.x, self.y, r_circle, -1.0
            elif self.ace_path == 3:  # CenteredPath
                lx, ly, r, direction = MAP_WIDTH * 0.5, MAP_HEIGHT * 0.5, r_circle, -1.0
            elif self.ace_path == 2:  # FigureEight
                pdx = self.plane_x - self.x
                pdy = self.plane_y - self.y
                pad_d2 = pdx * pdx + pdy * pdy
                arm_r = 0.45 * r_fig
                flip_r = 0.28 * r_fig
                if not self.ace_lobe_armed:
                    if pad_d2 > arm_r * arm_r:
                        self.ace_lobe_armed = True
                elif pad_d2 < flip_r * flip_r and (pdx * hx + pdy * hy) >= 0.0:
                    self.ace_lobe ^= 1
                    self.ace_lobe_armed = False
                if self.ace_lobe == 0:
                    lx, ly, r, direction = self.x, self.y - r_fig, r_fig, 1.0
                else:
                    lx, ly, r, direction = self.x, self.y + r_fig, r_fig, -1.0
            else:  # FigureInfinite (1)
                pdx = self.plane_x - self.x
                pdy = self.plane_y - self.y
                pad_d2 = pdx * pdx + pdy * pdy
                arm_r = 0.45 * r_fig
                flip_r = 0.28 * r_fig
                if not self.ace_lobe_armed:
                    if pad_d2 > arm_r * arm_r:
                        self.ace_lobe_armed = True
                elif pad_d2 < flip_r * flip_r and (pdx * hx + pdy * hy) >= 0.0:
                    self.ace_lobe ^= 1
                    self.ace_lobe_armed = False
                if self.ace_lobe == 0:
                    lx, ly, r, direction = self.x - r_fig, self.y, r_fig, 1.0
                else:
                    lx, ly, r, direction = self.x + r_fig, self.y, r_fig, -1.0

            half_step = 0.5 * v * sub_dt
            rx = self.plane_x + hx * half_step - lx
            ry = self.plane_y + hy * half_step - ly
            dist_sq = rx * rx + ry * ry
            if dist_sq > 1e-4:
                inv_d = 1.0 / math.sqrt(dist_sq)
                ux = rx * inv_d
                uy = ry * inv_d
                dist = dist_sq * inv_d
            else:
                ux, uy, dist = 1.0, 0.0, 0.0

            tx = -direction * uy
            ty = direction * ux
            k_rad = max(-1.0, min(1.0, ((dist - r) / r) * 2.5))
            dx_des = tx - k_rad * ux
            dy_des = ty - k_rad * uy
            d_len2 = dx_des * dx_des + dy_des * dy_des
            if d_len2 > 1e-6:
                inv_l = 1.0 / math.sqrt(d_len2)
                ndx = dx_des * inv_l
                ndy = dy_des * inv_l
            else:
                ndx, ndy = tx, ty

            dot = hx * ndx + hy * ndy
            cross = hx * ndy - hy * ndx
            if dot < 0.0:
                dtheta = max_turn if cross >= 0.0 else -max_turn
            else:
                dtheta = max(-max_turn, min(max_turn, cross))
            dt2 = dtheta * dtheta
            sd = dtheta * (1.0 - dt2 * (1.0 / 6.0))
            cd = 1.0 - 0.5 * dt2
            nhx = hx * cd - hy * sd
            nhy = hy * cd + hx * sd
            inv_h = 0.5 * (3.0 - (nhx * nhx + nhy * nhy))
            hx = nhx * inv_h
            hy = nhy * inv_h

            self.ace_vel_x = hx
            self.ace_vel_y = hy
            self.plane_x += hx * v * sub_dt
            self.plane_y += hy * v * sub_dt

        self.ace_phase = math.atan2(self.plane_y - self.y, self.plane_x - self.x) % (2.0 * math.pi)

    def is_bank(self) -> bool:
        return self.kind == KIND_FARM and self.path2 >= 3

    def has_activated_ability(self) -> bool:
        return (self.kind == KIND_DART and self.path2 == 4) or (self.kind == KIND_ACE and self.path2 == 4)

    def upgrade_cost(self, path: int, specs: LiveGameSpecs) -> Optional[float]:
        spec = specs.dart if self.kind == KIND_DART else (specs.farm if self.kind == KIND_FARM else specs.ace)
        if path == 0:
            if self.path1 >= 4 or (self.path2 >= 3 and self.path1 >= 2):
                return None
            return spec.path1_costs[self.path1]
        else:
            if self.path2 >= 4 or (self.path1 >= 3 and self.path2 >= 2):
                return None
            return spec.path2_costs[self.path2]

    def footprint_radius(self, specs: LiveGameSpecs) -> float:
        if self.kind == KIND_DART:
            return specs.dart.footprint_radius
        if self.kind == KIND_FARM:
            return specs.farm.footprint_radius
        return specs.ace.footprint_radius


@dataclass
class PendingExpectation:
    """Tracks a recently-clicked placement/upgrade to verify cash dropped and auto-rollback failures."""
    kind: str                  # "place" | "upgrade"
    tower_id: int
    expected_cost: float
    cash_before: float
    created_time: float
    action_id: int = 0
    farm_slot_idx: int = -1
    prev_p1: int = 0
    prev_p2: int = 0
    other_spend: float = 0.0
    tower_kind: Optional[int] = None
    cand_idx: Optional[int] = None
    last_hud_cash: Optional[float] = None
    _hud_reset: bool = field(default=False, repr=False, compare=False)
    _prior_unsubtracted: List["PendingExpectation"] = field(default_factory=list, repr=False, compare=False)


class LiveStateTracker:
    """Maintains match & self-tower state, reconciles with OCR HUD, builds v2 (796,) or v3 (1002,) obs & mask (63,)."""

    FARMER_PICKUP_RADIUS: float = FARMER_PICKUP_RADIUS
    FARMER_FOOTPRINT_RADIUS: float = FARMER_FOOTPRINT_RADIUS

    def __init__(
        self,
        specs: LiveGameSpecs,
        practice_mode: bool = True,
        old_school: bool = False,
        map_profile=None,
        use_v3_obs: bool = False,
    ):
        self.specs = specs
        self.practice_mode = practice_mode
        self.old_school = old_school
        self.use_v3_obs = use_v3_obs
        self.map_profile = None

        self.dart_zones: List[Tuple[float, float]] = list(DART_ZONES)
        self.ace_zones: List[Tuple[float, float]] = list(ACE_ZONES)
        self.farm_slots: List[Tuple[float, float]] = list(FARM_SLOTS)
        self.dart_static_ok = [True] * len(self.dart_zones)
        self.farm_static_ok = [True] * len(self.farm_slots)
        self.ace_static_ok = [True] * len(self.ace_zones)

        if map_profile is not None:
            self.set_map_profile(map_profile)

        # Build exact Sim-to-Real numpy observation mask matching rl/train_ppo.py build_sim2real_obs_mask
        self.sim2real_mask = np.ones((OBS_DIM,), dtype=np.float32)
        for idx in (3, 4, 16, 17, 27):
            self.sim2real_mask[idx] = 0.0
        for s in range(MAX_OBS_TOWERS):
            base = 508 + s * TOWER_FEAT_DIM
            for off in (8, 10, 11):
                self.sim2real_mask[base + off] = 0.0

        self.reset(practice_mode=practice_mode)

    def set_map_profile(self, map_profile) -> None:
        self.map_profile = map_profile
        self.dart_zones = list(map_profile.dart_zones)
        self.dart_static_ok = list(map_profile.dart_valid)
        self.ace_zones = list(map_profile.ace_zones)
        self.ace_static_ok = list(map_profile.ace_valid)
        self.farm_slots = list(map_profile.farm_slots)
        self.farm_static_ok = list(map_profile.farm_valid)

    def update_tower_pos(self, tower_id: int, x: float, y: float) -> None:
        for t in self.towers:
            if t.tower_id == tower_id:
                dx = float(x) - t.x
                dy = float(y) - t.y
                t.x = float(x)
                t.y = float(y)
                if t.kind == KIND_ACE:
                    if t.plane_x is not None:
                        t.plane_x += dx
                    if t.plane_y is not None:
                        t.plane_y += dy
                break

    def reset(self, practice_mode: Optional[bool] = None) -> None:
        if practice_mode is not None:
            self.practice_mode = practice_mode
        self.round_num: int = 1
        self.time_s: float = 0.0
        self.round_start_time_s: float = 0.0
        self.pregame_remaining_s: float = 0.0
        self.cash: float = 650.0
        self.eco: float = 250.0
        self.lives_p0: int = 150
        self.lives_p1: int = 150

        self.tower_boosts_left: int = 0 if self.old_school else 3
        self.tower_boost_active_s: float = 0.0
        self.tower_boost_cd_s: float = self.specs.tb_init_cd
        self.bloon_boosts_left: int = 0 if self.old_school else 3
        self.bloon_boost_active_s: float = 0.0
        self.bloon_boost_cd_s: float = 0.0
        self.spikes_left: int = 0 if self.old_school else 3
        self.spikes_cd_s: float = 0.0
        self.active_spike_pierce: float = 0.0

        self.opp_tower_boosts_left: int = 0 if self.old_school else 3
        self.opp_tower_boost_active_s: float = 0.0
        self.opp_bloon_boosts_left: int = 0 if self.old_school else 3
        self.opp_bloon_boost_active_s: float = 0.0
        n_sends_total = max(NUM_SENDS, len(self.specs.sends), len(getattr(self.specs, "all_sends", self.specs.sends)))
        self.send_cooldowns: List[float] = [0.0] * n_sends_total
        self.send_queue: List[float] = []  # Shared 5-slot FIFO load_remaining_s queue matching btdb-sim
        self.queued_send_entries: List[Tuple[float, SendSpec]] = []  # Parallel (rem_s, SendSpec) for obs[1017..1022)
        self.target_toggle_cd_s: float = 0.0
        self.ace_path_toggle_cd_s: float = 0.0
        self.sell_cd_s: float = 0.0

        self.towers: List[TrackedTower] = []
        self.farmers_xyr: List[Tuple[float, float, float]] = []  # Placed Monkey Farmers (NEVER added to self.towers!)
        self.ability_order: List[str] = []  # Exact BTDB1 tray order of owned tier-4 abilities ("smfc", "gz")
        self.opp_towers: List[DetectedOppTower] = []
        # Screen-legal Priority #3 rolling event histories (exact parity with crates/btdb-sim/src/state.rs)
        self.opp_farm_sells_history: List[Tuple[float, float]] = []   # (time_s, visible_sell_val)
        self.opp_sent_groups_history: List[Tuple[float, float]] = []  # (time_s, send_cost)
        self.opp_cum_visible_eco_gain: float = 0.0
        self._seen_opp_sent_track_ids: Dict[int, float] = {}
        self._prev_untracked_sent_counts: Dict[Tuple[int, int, bool, bool], float] = {}
        self._prev_opp_farms: List[DetectedOppTower] = []
        self.spike_piles_xyr: List[Tuple[float, float, int]] = []  # (x, y, placed_round)
        self._next_tower_id: int = 1
        self._pending_queue: List[PendingExpectation] = []
        self._pending_round_cand: Optional[int] = None
        self._pending_round_hits: int = 0
        self._pending_lives_p0_cand: Optional[int] = None
        self._pending_lives_p0_hits: int = 0
        self._pending_lives_p1_cand: Optional[int] = None
        self._pending_lives_p1_hits: int = 0
        self._heal_lives_p0_cand: Optional[int] = None
        self._heal_lives_p0_hits: int = 0
        self._heal_lives_p1_cand: Optional[int] = None
        self._heal_lives_p1_hits: int = 0
        self._place_fail_counts: dict = {}
        self._blocked_place_actions: set = set()
        self._farm_slot_fail_counts: dict = {}
        self._blocked_farm_slots: set = set()
        self._v5_cand_miss_counts: Dict[Tuple[int, int], int] = {}
        self.blocked_v5_cands: Dict[int, Set[int]] = {0: set(), 1: set(), 2: set()}
        self._upg_fail_counts: dict = {}      # (tower_id, path) -> consecutive no-drop count
        self._upg_cooldown_until: dict = {}   # (tower_id, path) -> time_s to re-enable stuck upgrade

    def advance_timers(self, dt: float) -> None:
        dt = max(0.0, float(dt))
        self.time_s += dt
        self.pregame_remaining_s = max(0.0, self.pregame_remaining_s - dt)
        self.tower_boost_active_s = max(0.0, self.tower_boost_active_s - dt)
        self.tower_boost_cd_s = max(0.0, self.tower_boost_cd_s - dt)
        self.bloon_boost_active_s = max(0.0, self.bloon_boost_active_s - dt)
        self.bloon_boost_cd_s = max(0.0, self.bloon_boost_cd_s - dt)
        self.spikes_cd_s = max(0.0, self.spikes_cd_s - dt)
        self.opp_tower_boost_active_s = max(0.0, self.opp_tower_boost_active_s - dt)
        self.opp_bloon_boost_active_s = max(0.0, self.opp_bloon_boost_active_s - dt)
        self.target_toggle_cd_s = max(0.0, self.target_toggle_cd_s - dt)
        self.ace_path_toggle_cd_s = max(0.0, self.ace_path_toggle_cd_s - dt)
        self.sell_cd_s = max(0.0, self.sell_cd_s - dt)
        for i in range(len(self.send_cooldowns)):
            if self.send_cooldowns[i] > 0.0:
                self.send_cooldowns[i] = max(0.0, self.send_cooldowns[i] - dt)
        rem_q = dt
        while self.send_queue and rem_q > 0.0:
            if self.send_queue[0] > rem_q:
                self.send_queue[0] -= rem_q
                rem_q = 0.0
            else:
                rem_q -= self.send_queue.pop(0)
        rem_qs = dt
        while self.queued_send_entries and rem_qs > 0.0:
            head_rem, head_spec = self.queued_send_entries[0]
            if head_rem > rem_qs:
                self.queued_send_entries[0] = (head_rem - rem_qs, head_spec)
                rem_qs = 0.0
            else:
                rem_qs -= head_rem
                self.queued_send_entries.pop(0)
        for t in self.towers:
            if t.ability_cd > 0.0:
                t.ability_cd = max(0.0, t.ability_cd - dt)
            if t.smfc_rem > 0.0:
                t.smfc_rem = max(0.0, t.smfc_rem - dt)
            if t.ace_path_cd > 0.0:
                t.ace_path_cd = max(0.0, t.ace_path_cd - dt)
            if t.kind == KIND_ACE:
                t.step_ace_flight(dt, self.specs)
        self.prune_econ_histories()

    # ------------------------------------------------------------------
    # Activated Ability Tray Order & Send-Queue / Rollback Helpers
    # ------------------------------------------------------------------

    def sync_ability_order(self) -> List[str]:
        """
        Keep `self.ability_order` synchronized with currently owned tier-4 abilities
        (`"smfc"` for x-4 Dart, `"gz"` for x-4 Ace) in exact first-acquisition order.
        Removes an ability type only when the last tower of that tier-4 type is sold/rolled back.
        """
        has_smfc = any(t.kind == KIND_DART and t.path2 == 4 for t in self.towers)
        has_gz = any(t.kind == KIND_ACE and t.path2 == 4 for t in self.towers)
        self.ability_order = [
            ab for ab in self.ability_order
            if (ab == "smfc" and has_smfc) or (ab == "gz" and has_gz)
        ]
        if has_smfc and "smfc" not in self.ability_order:
            self.ability_order.append("smfc")
        if has_gz and "gz" not in self.ability_order:
            self.ability_order.append("gz")
        return self.ability_order

    def get_ability_slot(self, ability_name: str) -> int:
        """Return exact 0-based BTDB1 ability tray slot for `ability_name` (`'smfc'` or `'gz'`)."""
        self.sync_ability_order()
        if ability_name in self.ability_order:
            return self.ability_order.index(ability_name)
        return 0

    def enqueue_own_send(self, spec: SendSpec, send_idx: int) -> float:
        """Record an outgoing own bloon send in `send_cooldowns`, `send_queue`, and `queued_send_entries`."""
        if spec.cooldown_s >= 5.0 and 0 <= send_idx < len(self.send_cooldowns):
            self.send_cooldowns[send_idx] = float(spec.cooldown_s)
        load_s = max(float(spec.cooldown_s), float(spec.count) * float(spec.spacing_s))
        self.send_queue.append(load_s)
        self.queued_send_entries.append((load_s, spec))
        return load_s

    @property
    def own_queued_sends(self) -> List[SendSpec]:
        """Active outgoing `SendSpec` entries currently queued in the send window for `obs[1017..1022)`."""
        return [spec for (_rem, spec) in self.queued_send_entries]

    def _estimate_send_spec_for_bloon(self, b: DetectedBloon) -> Optional[SendSpec]:
        """Match a visibly detected enemy-sent bloon to the closest `SendSpec` available on `self.round_num`."""
        all_sends = getattr(self.specs, "all_sends", self.specs.sends)
        exact_avail: List[SendSpec] = []
        exact_any: List[SendSpec] = []
        kind_any: List[SendSpec] = []
        for sp in all_sends:
            sk = _BLOON_NAME_TO_KIND.get(sp.bloon.lower(), -1)
            if sk != int(b.kind):
                continue
            kind_any.append(sp)
            if bool(sp.camo) == bool(b.camo) and bool(sp.regrow) == bool(b.regrow):
                exact_any.append(sp)
                if sp.is_available(self.round_num):
                    exact_avail.append(sp)
        pool = exact_avail or exact_any or kind_any
        if not pool:
            return None
        # Prefer non-FC or standard send first (lowest cost when multiple variants share bloon+mods)
        return min(pool, key=lambda sp: sp.cost)

    def observe_self_sent_bloons(self, self_sent_bloons: Sequence[DetectedBloon]) -> int:
        """
        Detect newly appearing enemy-sent rush bloons on our half-field and record them via
        `record_opp_visible_send(...)` so `obs[1098..1099]` (`opp_visible_send_spend_last_6s`
        and `opp_cum_visible_eco_gain`) stays live without double-counting across frames.
        Returns the number of new send events recorded.
        """
        now = self.time_s
        if self._seen_opp_sent_track_ids:
            self._seen_opp_sent_track_ids = {
                tid: ts for tid, ts in self._seen_opp_sent_track_ids.items() if (now - ts) <= 12.0
            }
        recorded = 0
        cur_untracked: Dict[Tuple[int, int, bool, bool], float] = {}
        for b in self_sent_bloons:
            cnt = float(max(0.0, b.count_est))
            if cnt <= 0.0:
                continue
            tid = int(getattr(b, "track_id", 0))
            if tid > 0:
                if tid in self._seen_opp_sent_track_ids:
                    self._seen_opp_sent_track_ids[tid] = now
                    continue
                self._seen_opp_sent_track_ids[tid] = now
                spec = self._estimate_send_spec_for_bloon(b)
                if spec is not None:
                    frac_group = min(1.0, max(1.0 / max(float(spec.count), 1.0), cnt / max(float(spec.count), 1.0)))
                    self.record_opp_visible_send(spec.cost * frac_group, eco_delta=spec.eco_delta * frac_group)
                    recorded += 1
            else:
                key = (int(b.bucket), int(b.kind), bool(b.camo), bool(b.regrow))
                cur_untracked[key] = cur_untracked.get(key, 0.0) + cnt

        for key, cur_cnt in cur_untracked.items():
            prev_cnt = self._prev_untracked_sent_counts.get(key, 0.0)
            delta = cur_cnt - prev_cnt
            if delta > 0.25:
                bkt, kind, camo, regrow = key
                probe = DetectedBloon(0.0, 0.0, 0.0, bkt, kind, delta, 950.0 * delta, camo=camo, regrow=regrow)
                spec = self._estimate_send_spec_for_bloon(probe)
                if spec is not None:
                    frac_group = min(1.0, max(1.0 / max(float(spec.count), 1.0), delta / max(float(spec.count), 1.0)))
                    self.record_opp_visible_send(spec.cost * frac_group, eco_delta=spec.eco_delta * frac_group)
                    recorded += 1
        self._prev_untracked_sent_counts = cur_untracked
        return recorded

    def record_v5_placement_miss(self, tower_kind: int, cand_idx: Optional[int]) -> bool:
        """
        Record a confirmed placement failure for V5 candidate `(tower_kind, cand_idx)`.
        Once misses reach >= 2, adds `cand_idx` to `self.blocked_v5_cands[tower_kind]`
        and returns True; otherwise returns False.
        """
        if cand_idx is None:
            return False
        tk = int(tower_kind)
        ci = int(cand_idx)
        if tk not in (KIND_DART, KIND_FARM, KIND_ACE) or ci < 0:
            return False
        key = (tk, ci)
        cnt = self._v5_cand_miss_counts.get(key, 0) + 1
        self._v5_cand_miss_counts[key] = cnt
        if cnt >= 2:
            self.blocked_v5_cands.setdefault(tk, set()).add(ci)
            return True
        return False

    def _rollback_pending_placement(self, p: PendingExpectation) -> str:
        """Remove a failed pending placement tower and record per-candidate / legacy placement misses."""
        removed_tower = next((t for t in self.towers if t.tower_id == p.tower_id), None)
        self.towers = [t for t in self.towers if t.tower_id != p.tower_id]
        for p_i in (0, 1):
            self._upg_fail_counts.pop((p.tower_id, p_i), None)
            self._upg_cooldown_until.pop((p.tower_id, p_i), None)
        self.sync_ability_order()

        tk = p.tower_kind if p.tower_kind is not None else (removed_tower.kind if removed_tower is not None else None)
        ci = p.cand_idx if p.cand_idx is not None else (removed_tower.cand_idx if removed_tower is not None else None)

        extra = ""
        if tk is not None and ci is not None:
            if self.record_v5_placement_miss(tk, ci):
                extra = f" -> blacklisted v5 cand ({tk}, c{ci})"
        elif p.action_id == 17 and p.farm_slot_idx >= 0:
            sfc = self._farm_slot_fail_counts.get(p.farm_slot_idx, 0) + 1
            self._farm_slot_fail_counts[p.farm_slot_idx] = sfc
            if sfc >= 2:
                self._blocked_farm_slots.add(p.farm_slot_idx)
                extra = f" -> blacklisted farm slot F{p.farm_slot_idx}"
        else:
            fc = self._place_fail_counts.get(p.action_id, 0) + 1
            self._place_fail_counts[p.action_id] = fc
            if fc >= 2 and p.action_id != 17:
                self._blocked_place_actions.add(p.action_id)
                extra = f" -> blacklisted action {p.action_id}"
        return extra

    # ------------------------------------------------------------------
    # FIFO Pending Expectation Queue & Cascade Rollback Helpers
    # ------------------------------------------------------------------

    @property
    def _pending(self) -> Optional[PendingExpectation]:
        return self._pending_queue[-1] if self._pending_queue else None

    @_pending.setter
    def _pending(self, val: Optional[PendingExpectation]) -> None:
        if val is None:
            self._pending_queue.clear()
        else:
            self.enqueue_pending(val)

    def enqueue_pending(self, p: PendingExpectation) -> None:
        """Append a PendingExpectation to the FIFO queue without overwriting older unconfirmed entries."""
        for q in self._pending_queue:
            if q._hud_reset:
                p._prior_unsubtracted.append(q)
        self._pending_queue.append(p)

    def record_pending_other_spend(self, amount: float) -> None:
        """Account for a concurrent non-pending spend (e.g. bloon send) across all queued pending entries."""
        amt = float(amount)
        if amt <= 0.0:
            return
        for q in self._pending_queue:
            q.other_spend += amt

    def _on_pending_confirmed(self, confirmed: PendingExpectation, start_idx: int = 0) -> None:
        """Adjust later queued entries once `confirmed` is verified spent in real HUD cash."""
        for r in self._pending_queue[start_idx:]:
            if confirmed in r._prior_unsubtracted:
                r._prior_unsubtracted.remove(confirmed)
                r.other_spend += float(confirmed.expected_cost)

    def _on_pending_rolled_back(self, rolled: PendingExpectation, start_idx: int = 0) -> None:
        """Adjust later queued entries once `rolled` is cancelled/rolled back ($0 real spend)."""
        for r in self._pending_queue[start_idx:]:
            if rolled in r._prior_unsubtracted:
                r._prior_unsubtracted.remove(rolled)
            else:
                r.cash_before += float(rolled.expected_cost)

    def _cascade_remove_tower_pending(self, tower_id: int) -> int:
        """Remove all remaining queued pending entries for `tower_id` (preserving cash parity for other towers)."""
        tid_i = int(tower_id)
        removed = 0
        i = 0
        while i < len(self._pending_queue):
            if self._pending_queue[i].tower_id == tid_i:
                entry = self._pending_queue.pop(i)
                self._on_pending_rolled_back(entry, start_idx=i)
                removed += 1
            else:
                i += 1
        return removed

    def _confirm_pending_entry(self, p: PendingExpectation, *, unambiguous_drop: bool = True) -> None:
        """Mark a confirmed placement or upgrade on its tracked tower and clear miss counters."""
        t_conf = next((t for t in self.towers if t.tower_id == p.tower_id), None)
        if t_conf is not None:
            if p.kind == "place":
                if unambiguous_drop:
                    t_conf.cash_confirmed = True
                    t_conf.unconfirmed_upgrade_rollbacks = 0
            elif p.kind == "upgrade":
                t_conf.unconfirmed_upgrade_rollbacks = 0
                if unambiguous_drop:
                    t_conf.cash_confirmed = True
        if p.kind == "upgrade":
            path_idx = 0 if p.action_id in (22, 24, 26) else 1
            self._upg_fail_counts[(p.tower_id, path_idx)] = 0
        elif p.kind == "place" and unambiguous_drop:
            self._place_fail_counts[p.action_id] = 0
            ci = p.cand_idx if p.cand_idx is not None else (t_conf.cand_idx if t_conf is not None else None)
            tk = p.tower_kind if p.tower_kind is not None else (t_conf.kind if t_conf is not None else None)
            if tk is not None and ci is not None:
                self._v5_cand_miss_counts[(int(tk), int(ci))] = 0

    def _rollback_pending_upgrade_on_tower(self, p: PendingExpectation, t: TrackedTower, start_idx: int = 0) -> None:
        """Revert upgrade `p` on `t`, keeping any later queued upgrades on `t` tier-consistent."""
        path_idx = 0 if p.action_id in (22, 24, 26) else 1
        later_same = [
            r for r in self._pending_queue[start_idx:]
            if r.kind == "upgrade" and r.tower_id == p.tower_id
        ]
        if later_same:
            if path_idx == 0:
                t.path1 = max(0, t.path1 - 1)
                for r in later_same:
                    r.prev_p1 = max(0, r.prev_p1 - 1)
            else:
                t.path2 = max(0, t.path2 - 1)
                for r in later_same:
                    r.prev_p2 = max(0, r.prev_p2 - 1)
        else:
            t.path1 = p.prev_p1
            t.path2 = p.prev_p2
        t.total_invested = max(0.0, t.total_invested - float(p.expected_cost))
        self.sync_ability_order()

    def _rollback_pending_entry(
        self,
        p: PendingExpectation,
        *,
        hud_cash: float,
        eff_cash_before: float,
    ) -> Optional[str]:
        """Roll back a single timed-out pending entry, cascading all queued upgrades if a placement failed."""
        if p.kind == "place":
            extra = self._rollback_pending_placement(p)
            n_casc = self._cascade_remove_tower_pending(p.tower_id)
            casc_txt = f" (+{n_casc} cascaded)" if n_casc > 0 else ""
            return (
                f"Rollback phantom placement id={p.tower_id} "
                f"(cash={hud_cash:.0f} vs before={p.cash_before:.0f}){casc_txt}{extra}"
            )
        if p.kind == "upgrade":
            path_idx = 0 if p.action_id in (22, 24, 26) else 1
            ukey = (p.tower_id, path_idx)
            ufc = self._upg_fail_counts.get(ukey, 0) + 1
            self._upg_fail_counts[ukey] = ufc
            zero_spend = float(hud_cash) >= (eff_cash_before - 25.0)
            for t in self.towers:
                if t.tower_id == p.tower_id:
                    # Always roll back failed upgrades — never fabricate tier 4 (e.g. phantom SMFC/GZ)!
                    self._rollback_pending_upgrade_on_tower(p, t, start_idx=0)
                    # Ghost-Tower Auto-Purge Safety Net:
                    # A newly placed tower never confirmed by cash that suffers >=2 consecutive
                    # zero-spend upgrade rollbacks does not exist in-game -> purge immediately!
                    if (not t.cash_confirmed) and zero_spend:
                        t.unconfirmed_upgrade_rollbacks += 1
                        if t.unconfirmed_upgrade_rollbacks >= 2:
                            self.towers = [tw for tw in self.towers if tw.tower_id != t.tower_id]
                            for p_i in (0, 1):
                                self._upg_fail_counts.pop((t.tower_id, p_i), None)
                                self._upg_cooldown_until.pop((t.tower_id, p_i), None)
                            n_casc = self._cascade_remove_tower_pending(t.tower_id)
                            self.sync_ability_order()
                            extra_ghost = ""
                            if t.cand_idx is not None:
                                if self.record_v5_placement_miss(t.kind, t.cand_idx):
                                    extra_ghost = f" -> blacklisted v5 cand ({t.kind}, c{t.cand_idx})"
                            casc_txt = f" (+{n_casc} cascaded)" if n_casc > 0 else ""
                            return (
                                f"Purged ghost tower id={t.tower_id} slot={t.obs_slot} kind={t.kind} "
                                f"cand={t.cand_idx} after {t.unconfirmed_upgrade_rollbacks} zero-spend "
                                f"upgrade rollbacks (cash={hud_cash:.0f} vs before={p.cash_before:.0f}){casc_txt}{extra_ghost}"
                            )
                    if ufc >= 3:
                        self._upg_cooldown_until[ukey] = self.time_s + 15.0
                        self._upg_fail_counts[ukey] = 0
                        return (
                            f"Rollback + 15s cooldown stuck upgrade id={p.tower_id} path={path_idx} "
                            f"(stays {t.path1}-{t.path2}, cash={hud_cash:.0f} vs before={p.cash_before:.0f})"
                        )
                    return f"Rollback phantom upgrade id={p.tower_id} (cash={hud_cash:.0f} vs before={p.cash_before:.0f})"
        return None

    def rollback_failed_plan(self, plan: dict) -> bool:
        """
        Immediately roll back an optimistic action whose execution failed (e.g., `hover_verify`
        rejected a placement so `executor.execute_plan` returned `False`), restoring `towers`,
        `cash`, `ability_order`, and popping only the matching pending entry (cascading if `place`)
        while leaving other towers' pending entries intact.
        """
        if not plan:
            return False
        ptype = plan.get("type", "noop")
        tid = plan.get("tower_id")

        if ptype == "place" and tid is not None:
            tid_i = int(tid)
            removed_tower = next((t for t in self.towers if t.tower_id == tid_i), None)
            before_n = len(self.towers)
            self.towers = [t for t in self.towers if t.tower_id != tid_i]
            for p_i in (0, 1):
                self._upg_fail_counts.pop((tid_i, p_i), None)
                self._upg_cooldown_until.pop((tid_i, p_i), None)
            p_kind = None
            p_cand = None
            match_idx = next(
                (
                    i
                    for i in range(len(self._pending_queue) - 1, -1, -1)
                    if self._pending_queue[i].kind == "place" and self._pending_queue[i].tower_id == tid_i
                ),
                None,
            )
            if match_idx is not None:
                p = self._pending_queue.pop(match_idx)
                self._on_pending_rolled_back(p, start_idx=match_idx)
                p_kind = p.tower_kind
                p_cand = p.cand_idx
                self.cash = max(self.cash, float(p.cash_before) - float(p.other_spend))
            self._cascade_remove_tower_pending(tid_i)
            self.sync_ability_order()
            tk = plan.get("tower_kind")
            if tk is None:
                tk = plan.get("kind")
            if tk is None:
                tk = p_kind
            if tk is None and removed_tower is not None:
                tk = removed_tower.kind
            ci = plan.get("oracle_cand_idx")
            if ci is None:
                ci = plan.get("cand_idx")
            if ci is None:
                ci = p_cand
            if ci is None and removed_tower is not None:
                ci = removed_tower.cand_idx
            if tk is not None and ci is not None:
                self.record_v5_placement_miss(int(tk), int(ci))
            return len(self.towers) < before_n

        if ptype == "upgrade" and tid is not None:
            tid_i = int(tid)
            match_idx = next(
                (
                    i
                    for i in range(len(self._pending_queue) - 1, -1, -1)
                    if self._pending_queue[i].kind == "upgrade" and self._pending_queue[i].tower_id == tid_i
                ),
                None,
            )
            if match_idx is not None:
                p = self._pending_queue.pop(match_idx)
                self._on_pending_rolled_back(p, start_idx=match_idx)
                for t in self.towers:
                    if t.tower_id == tid_i:
                        self._rollback_pending_upgrade_on_tower(p, t, start_idx=match_idx)
                        break
                self.cash = max(self.cash, float(p.cash_before) - float(p.other_spend))
                self.sync_ability_order()
                return True

        if ptype == "spikes":
            if "prev_spikes_left" in plan:
                self.spikes_left = int(plan["prev_spikes_left"])
            if "prev_spikes_cd_s" in plan:
                self.spikes_cd_s = float(plan["prev_spikes_cd_s"])
            if "prev_active_spike_pierce" in plan:
                self.active_spike_pierce = float(plan["prev_active_spike_pierce"])
            if "prev_tower_boost_cd_s" in plan:
                self.tower_boost_cd_s = float(plan["prev_tower_boost_cd_s"])
            if "prev_bloon_boost_cd_s" in plan:
                self.bloon_boost_cd_s = float(plan["prev_bloon_boost_cd_s"])
            if self.spike_piles_xyr and plan.get("pushed_spike_pile", False):
                self.spike_piles_xyr.pop()
            return True

        if ptype == "tower_boost" and "prev_tower_boosts_left" in plan:
            self.tower_boosts_left = int(plan["prev_tower_boosts_left"])
            self.tower_boost_active_s = float(plan.get("prev_tower_boost_active_s", 0.0))
            self.tower_boost_cd_s = float(plan.get("prev_tower_boost_cd_s", 0.0))
            self.bloon_boost_cd_s = float(plan.get("prev_bloon_boost_cd_s", self.bloon_boost_cd_s))
            self.spikes_cd_s = float(plan.get("prev_spikes_cd_s", self.spikes_cd_s))
            return True

        if ptype == "bloon_boost" and "prev_bloon_boosts_left" in plan:
            self.bloon_boosts_left = int(plan["prev_bloon_boosts_left"])
            self.bloon_boost_active_s = float(plan.get("prev_bloon_boost_active_s", 0.0))
            self.bloon_boost_cd_s = float(plan.get("prev_bloon_boost_cd_s", 0.0))
            self.tower_boost_cd_s = float(plan.get("prev_tower_boost_cd_s", self.tower_boost_cd_s))
            self.spikes_cd_s = float(plan.get("prev_spikes_cd_s", self.spikes_cd_s))
            return True

        if ptype == "ability_smfc":
            restored = False
            if tid is not None and "prev_ability_cd" in plan:
                for t in self.towers:
                    if t.tower_id == int(tid):
                        t.ability_cd = float(plan["prev_ability_cd"])
                        restored = True
                        break
            if "prev_smfc_rems" in plan:
                rem_map = {int(dt_id): float(prev_rem) for dt_id, prev_rem in plan["prev_smfc_rems"]}
                for t in self.towers:
                    if t.tower_id in rem_map:
                        t.smfc_rem = rem_map[t.tower_id]
                        restored = True
            return restored

        if ptype == "ability_gz":
            if tid is not None and "prev_ability_cd" in plan:
                for t in self.towers:
                    if t.tower_id == int(tid):
                        t.ability_cd = float(plan["prev_ability_cd"])
                        return True
            return False

        if tid is not None:
            tid_i = int(tid)
            match_idx = next(
                (i for i in range(len(self._pending_queue) - 1, -1, -1) if self._pending_queue[i].tower_id == tid_i),
                None,
            )
            if match_idx is not None:
                p = self._pending_queue.pop(match_idx)
                self._on_pending_rolled_back(p, start_idx=match_idx)
                return True
        return False

    # ------------------------------------------------------------------
    # Screen-legal Priority #3 helpers (exact parity with obs.rs/state.rs)
    # ------------------------------------------------------------------

    def farm_total_invested(self, path1: int, path2: int) -> float:
        """Total visible cash invested in a Banana Farm at `(path1, path2)`."""
        p1 = max(0, min(4, int(path1)))
        p2 = max(0, min(4, int(path2)))
        total = float(self.specs.farm.base_cost)
        for i in range(p1):
            total += float(self.specs.farm.path1_costs[i])
        for i in range(p2):
            total += float(self.specs.farm.path2_costs[i])
        return total

    def farm_visible_sell_value(self, path1: int, path2: int) -> float:
        """Screen-legal sell value matching `Tower::visible_sell_value` (excludes hidden bank balance)."""
        return float(math.floor(self.farm_total_invested(path1, path2) * self.specs.sell_ratio))

    def farm_income_per_round(self, path1: int, path2: int) -> float:
        """Screen-legal per-round Banana Farm income matching `Tower::farm_income_per_round`."""
        p1 = max(0, min(4, int(path1)))
        p2 = max(0, min(4, int(path2)))
        if p2 >= 3:
            p1_idx = min(2, p1)
            if p2 >= 4:
                return float(self.specs.farm_bia_income_by_p1[p1_idx])
            return float(self.specs.farm_bank_income_by_p1[p1_idx])
        bunches = float(self.specs.farm_bunches_per_round[p1])
        val = float(self.specs.farm_value_per_bunch[p1])
        if p2 >= 2:
            val *= float(self.specs.farm_valuable_mult)
        return bunches * val

    def prune_econ_histories(self, max_age_s: float = 10.0) -> None:
        """Prune rolling farm-sell and visible-send event histories older than `max_age_s`."""
        now = self.time_s
        cutoff = max_age_s + 1e-3
        if self.opp_farm_sells_history:
            self.opp_farm_sells_history = [
                (ts, val) for (ts, val) in self.opp_farm_sells_history if (now - ts) <= cutoff
            ]
        if self.opp_sent_groups_history:
            self.opp_sent_groups_history = [
                (ts, cost) for (ts, cost) in self.opp_sent_groups_history if (now - ts) <= cutoff
            ]

    def record_opp_farm_sell(self, sell_value: float, time_s: Optional[float] = None) -> None:
        """Record a visibly sold opponent Banana Farm into the rolling 3s/10s sell history."""
        ts = self.time_s if time_s is None else float(time_s)
        self.opp_farm_sells_history.append((ts, max(0.0, float(sell_value))))

    def record_opp_visible_send(
        self,
        send_or_cost: Union[SendSpec, float],
        eco_delta: Optional[float] = None,
        time_s: Optional[float] = None,
    ) -> None:
        """
        Record an opponent-sent bloon group visibly spawned onto our track.
        Accepts either a `SendSpec` or `(send_cost, eco_delta)`.
        """
        ts = self.time_s if time_s is None else float(time_s)
        if isinstance(send_or_cost, SendSpec):
            cost = float(send_or_cost.cost)
            ed = float(send_or_cost.eco_delta) if eco_delta is None else float(eco_delta)
        else:
            cost = float(send_or_cost)
            ed = 0.0 if eco_delta is None else float(eco_delta)
        self.opp_sent_groups_history.append((ts, max(0.0, cost)))
        self.opp_cum_visible_eco_gain += ed

    def update_opp_towers(
        self,
        opp_towers: List[DetectedOppTower],
        match_radius: float = 36.0,
    ) -> None:
        """
        Update visible opponent towers and automatically log disappeared Banana Farms
        as screen-legal farm sell events in `opp_farm_sells_history`.
        """
        cur_farms = [t for t in opp_towers if t.kind == KIND_FARM]
        if self._prev_opp_farms:
            r2 = float(match_radius) * float(match_radius)
            used = [False] * len(cur_farms)
            for pf in self._prev_opp_farms:
                best_j = -1
                best_d2 = r2
                for j, cf in enumerate(cur_farms):
                    if used[j]:
                        continue
                    dx = pf.x - cf.x
                    dy = pf.y - cf.y
                    d2 = dx * dx + dy * dy
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_j = j
                if best_j >= 0:
                    used[best_j] = True
                else:
                    self.record_opp_farm_sell(self.farm_visible_sell_value(pf.path1, pf.path2))
        self.opp_towers = list(opp_towers)
        self._prev_opp_farms = cur_farms

    @staticmethod
    def compute_lead_frac_buckets(bloons: Sequence[DetectedBloon]) -> np.ndarray:
        """
        Compute exact 16-bucket per-bucket `lead_frac` in `[0.0, 1.0]` for a single track,
        matching `crates/btdb-sim/src/obs.rs::write_player_lead_frac_pair`.
        """
        out = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        if not bloons:
            return out
        counts = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        leads = np.zeros((TRACK_BUCKETS,), dtype=np.float32)
        for b in bloons:
            idx = max(0, min(TRACK_BUCKETS - 1, int(b.bucket)))
            c = float(max(0.0, b.count_est))
            if c <= 0.0:
                continue
            counts[idx] += c
            if int(b.kind) == BLOON_KIND_LEAD:
                leads[idx] += c
        nz = counts > 0.0
        out[nz] = leads[nz] / counts[nz]
        return out

    @classmethod
    def compute_extra_lead_frac_tail(
        cls,
        self_ai_bloons: Sequence[DetectedBloon],
        self_sent_bloons: Sequence[DetectedBloon],
        opp_ai_bloons: Sequence[DetectedBloon],
        opp_sent_bloons: Sequence[DetectedBloon],
    ) -> np.ndarray:
        """
        Build the exact 64-dim per-bucket `lead_frac` vector matching `obs.rs::write_extra_lead_frac_tail`:
          `[0..16) self_ai, [16..32) self_sent, [32..48) opp_ai, [48..64) opp_sent`.
        """
        out = np.zeros((OBS_EXTRA_LEAD_FRAC_DIM,), dtype=np.float32)
        out[0:TRACK_BUCKETS] = cls.compute_lead_frac_buckets(self_ai_bloons)
        out[TRACK_BUCKETS : 2 * TRACK_BUCKETS] = cls.compute_lead_frac_buckets(self_sent_bloons)
        out[2 * TRACK_BUCKETS : 3 * TRACK_BUCKETS] = cls.compute_lead_frac_buckets(opp_ai_bloons)
        out[3 * TRACK_BUCKETS : 4 * TRACK_BUCKETS] = cls.compute_lead_frac_buckets(opp_sent_bloons)
        return out

    def compute_screen_legal_econ_scalars(
        self,
        opp_towers: Optional[List[DetectedOppTower]] = None,
    ) -> np.ndarray:
        """
        Compute the exact 8 100% live-screen-legal opponent & own economic summary scalars
        matching `crates/btdb-sim/src/obs.rs::write_extra_econ_scalars`:
          0: `opp_visible_farm_income_per_round / 5000.0`
          1: `opp_visible_farm_sell_liquidity / 10000.0`
          2: `opp_farm_sold_last_3s / 5000.0`
          3: `opp_farm_sold_last_10s / 10000.0`
          4: `opp_visible_send_spend_last_6s / 5000.0`
          5: `opp_cum_visible_eco_gain / 1000.0`
          6: `own_farm_sell_liquidity / 10000.0`
          7: `own_farm_income_per_round / 5000.0`
        """
        o_towers = self.opp_towers if opp_towers is None else opp_towers
        now = self.time_s

        opp_farm_inc = 0.0
        opp_farm_liq = 0.0
        for ot in o_towers:
            if ot.kind == KIND_FARM:
                opp_farm_inc += self.farm_income_per_round(ot.path1, ot.path2)
                opp_farm_liq += self.farm_visible_sell_value(ot.path1, ot.path2)

        opp_sold_3s = 0.0
        opp_sold_10s = 0.0
        for ts, sell_val in self.opp_farm_sells_history:
            age = now - ts
            if -1e-4 <= age <= 10.0 + 1e-4:
                opp_sold_10s += sell_val
                if age <= 3.0 + 1e-4:
                    opp_sold_3s += sell_val

        opp_send_spend_6s = 0.0
        for ts, cost in self.opp_sent_groups_history:
            age = now - ts
            if -1e-4 <= age <= 6.0 + 1e-4:
                opp_send_spend_6s += cost

        own_farm_liq = 0.0
        own_farm_inc = 0.0
        for t in self.towers:
            if t.kind == KIND_FARM:
                own_farm_liq += math.floor(t.total_invested * self.specs.sell_ratio) + t.bank_balance
                own_farm_inc += self.farm_income_per_round(t.path1, t.path2)

        out = np.zeros((OBS_EXTRA_ECON_DIM,), dtype=np.float32)
        out[0] = float(np.clip(opp_farm_inc / 5000.0, 0.0, 10.0))
        out[1] = float(np.clip(opp_farm_liq / 10000.0, 0.0, 20.0))
        out[2] = float(np.clip(opp_sold_3s / 5000.0, 0.0, 20.0))
        out[3] = float(np.clip(opp_sold_10s / 10000.0, 0.0, 20.0))
        out[4] = float(np.clip(opp_send_spend_6s / 5000.0, 0.0, 20.0))
        out[5] = float(np.clip(self.opp_cum_visible_eco_gain / 1000.0, -5.0, 10.0))
        out[6] = float(np.clip(own_farm_liq / 10000.0, 0.0, 20.0))
        out[7] = float(np.clip(own_farm_inc / 5000.0, 0.0, 10.0))
        return out

    def build_extra_obs_tail(
        self,
        self_ai_bloons: Sequence[DetectedBloon],
        self_sent_bloons: Sequence[DetectedBloon],
        opp_ai_bloons: Sequence[DetectedBloon],
        opp_sent_bloons: Sequence[DetectedBloon],
        opp_towers: Optional[List[DetectedOppTower]] = None,
    ) -> np.ndarray:
        """Build the exact 72-dim Priority #3 extra observation tail (`64 lead_frac + 8 econ scalars`)."""
        out = np.zeros((OBS_EXTRA_DIM,), dtype=np.float32)
        out[:OBS_EXTRA_LEAD_FRAC_DIM] = self.compute_extra_lead_frac_tail(
            self_ai_bloons, self_sent_bloons, opp_ai_bloons, opp_sent_bloons
        )
        out[OBS_EXTRA_LEAD_FRAC_DIM:] = self.compute_screen_legal_econ_scalars(opp_towers=opp_towers)
        return out

    def _placement_cash_dropped(self, p: PendingExpectation, current_cash: float) -> bool:
        """Return True iff `current_cash` reflects an unambiguous cash spend for pending placement `p`."""
        eff_cash_before = float(p.cash_before) - float(p.other_spend)
        expected_cost = float(p.expected_cost)
        if expected_cost <= 0.0:
            return True
        expected_cash_after_spend = eff_cash_before - expected_cost
        min_drop = max(25.0, expected_cost * 0.5)
        return (current_cash <= expected_cash_after_spend) or ((eff_cash_before - current_cash) >= min_drop)

    def confirm_pending_placement_visual(
        self,
        pitch_bgr: Optional[Union[np.ndarray, float]] = None,
        ref_f32: Optional[np.ndarray] = None,
        track_mask: Optional[np.ndarray] = None,
        *,
        changed_frac: Optional[float] = None,
        bg_calibrated_live: bool = True,
        current_cash: Optional[float] = None,
    ) -> Union[Optional[str], bool]:
        """
        Visual confirmation / fast-rollback check for a pending tower placement.

        Supports BOTH:
          - Live image mode: `(pitch_bgr, ref_f32, track_mask=..., bg_calibrated_live=..., current_cash=...) -> Optional[str]`
          - Direct scalar mode: `(changed_frac: float, *, bg_calibrated_live=True, current_cash=None) -> bool`

        Safety gates (prevent ghost towers from uncalibrated visual noise):
          1. If `not bg_calibrated_live`: NEVER early-confirm (and never fast-rollback on uncalibrated diff).
          2. When `changed_frac >= 0.24` and HUD cash is available (`current_cash` or post-placement `p.last_hud_cash`):
             NEVER clear `self._pending` unless OCR cash actually dropped! Leave `self._pending` intact so
             the `0.90s` cash-verification check cleanly rolls back failed placements.
        """
        scalar_mode = (changed_frac is not None) or isinstance(
            pitch_bgr, (int, float, np.integer, np.floating)
        )
        if not bg_calibrated_live:
            return False if scalar_mode else None
        if not any(q.kind == "place" for q in self._pending_queue):
            return False if scalar_mode else None

        if scalar_mode:
            idx = next((i for i, q in enumerate(self._pending_queue) if q.kind == "place"), None)
            if idx is None:
                return False
            p = self._pending_queue[idx]
            tower = next((t for t in self.towers if t.tower_id == p.tower_id), None)
            if tower is None:
                return False
            cf = float(changed_frac) if changed_frac is not None else float(pitch_bgr)
            eff_cash = float(current_cash) if current_cash is not None else p.last_hud_cash
            if cf >= 0.24:
                if eff_cash is not None:
                    if not self._placement_cash_dropped(p, eff_cash):
                        return False
                    self._pending_queue.pop(idx)
                    self._confirm_pending_entry(p, unambiguous_drop=True)
                    self._on_pending_confirmed(p, start_idx=idx)
                else:
                    # Synthetic visual-only confirm without HUD cash -> keep cash_confirmed=False until verified!
                    tower.cash_confirmed = False
                    self._place_fail_counts[p.action_id] = 0
                    ci = p.cand_idx if p.cand_idx is not None else tower.cand_idx
                    if ci is not None:
                        self._v5_cand_miss_counts[(tower.kind, int(ci))] = 0
                    self._pending_queue.pop(idx)
                    self._on_pending_confirmed(p, start_idx=idx)
                return True
            if (self.time_s - p.created_time) >= (0.35 - 1e-6) and cf < 0.08:
                if eff_cash is not None and self._placement_cash_dropped(p, eff_cash):
                    self._pending_queue.pop(idx)
                    self._confirm_pending_entry(p, unambiguous_drop=True)
                    self._on_pending_confirmed(p, start_idx=idx)
                    return True
                self._pending_queue.pop(idx)
                self._on_pending_rolled_back(p, start_idx=idx)
                self._rollback_pending_placement(p)
                self._cascade_remove_tower_pending(p.tower_id)
                return False
            return False

        if pitch_bgr is None or ref_f32 is None:
            return None
        h, w = pitch_bgr.shape[:2]
        notes: List[str] = []
        idx = 0
        while idx < len(self._pending_queue):
            p = self._pending_queue[idx]
            if p.kind != "place":
                idx += 1
                continue
            tower = next((t for t in self.towers if t.tower_id == p.tower_id), None)
            if tower is None:
                idx += 1
                continue
            cx, cy = int(round(tower.x)), int(round(tower.y))
            x0, x1 = max(0, cx - 14), min(w, cx + 15)
            y0, y1 = max(0, cy - 14), min(h, cy + 15)
            if x1 <= x0 or y1 <= y0:
                idx += 1
                continue
            patch_diff = np.abs(pitch_bgr[y0:y1, x0:x1].astype(np.int16) - ref_f32[y0:y1, x0:x1]).sum(axis=2)
            if track_mask is not None:
                valid = track_mask[y0:y1, x0:x1] == 0
                if int(np.sum(valid)) >= 40:
                    cf = float(np.mean(patch_diff[valid] > 75))
                else:
                    cf = float(np.mean(patch_diff > 75))
            else:
                cf = float(np.mean(patch_diff > 75))

            eff_cash = float(current_cash) if current_cash is not None else p.last_hud_cash

            if cf >= 0.24:
                if eff_cash is not None:
                    if not self._placement_cash_dropped(p, eff_cash):
                        # OCR cash has NOT dropped -> refuse to early-confirm! Let 0.90s cash verification decide.
                        idx += 1
                        continue
                    self._pending_queue.pop(idx)
                    self._confirm_pending_entry(p, unambiguous_drop=True)
                    self._on_pending_confirmed(p, start_idx=idx)
                else:
                    # Synthetic visual-only confirm without HUD cash -> keep cash_confirmed=False until verified!
                    tower.cash_confirmed = False
                    self._place_fail_counts[p.action_id] = 0
                    ci = p.cand_idx if p.cand_idx is not None else tower.cand_idx
                    if ci is not None:
                        self._v5_cand_miss_counts[(tower.kind, int(ci))] = 0
                    self._pending_queue.pop(idx)
                    self._on_pending_confirmed(p, start_idx=idx)
                continue

            if (self.time_s - p.created_time) >= (0.35 - 1e-6) and cf < 0.08:
                # Do not fast-visual-rollback if OCR cash already confirmed the spend
                if eff_cash is not None and self._placement_cash_dropped(p, eff_cash):
                    self._pending_queue.pop(idx)
                    self._confirm_pending_entry(p, unambiguous_drop=True)
                    self._on_pending_confirmed(p, start_idx=idx)
                    continue
                # Grass is still completely empty -> fast rollback without waiting 0.90s (cascading queued upgrades)!
                self._pending_queue.pop(idx)
                self._on_pending_rolled_back(p, start_idx=idx)
                extra = self._rollback_pending_placement(p)
                n_casc = self._cascade_remove_tower_pending(p.tower_id)
                casc_txt = f" (+{n_casc} cascaded)" if n_casc > 0 else ""
                notes.append(f"Fast visual rollback phantom placement id={p.tower_id} (diff={cf:.2f}){casc_txt}{extra}")
                idx = 0
                continue

            idx += 1

        return "; ".join(notes) if notes else None

    def update_from_hud(self, hud: HudReading) -> Optional[str]:
        """Merge sanitized HUD OCR into state and reconcile any pending tower placement/upgrade."""
        note: Optional[str] = None
        if hud.is_practice_mode is not None:
            self.practice_mode = bool(hud.is_practice_mode)

        # Self-healing debounced lives tracker:
        # - Normal drop (<=30): 2 consecutive consistent/monotonically-falling frames
        # - Large drop (>30, e.g. fast leak or 150->3 OCR clip): 3 consecutive frames
        #   * Monotonic continuation (`0 < hud <= pending_cand`) and fatal drop (`hud == 0` with `pending_cand <= 15`)
        #     advance hits smoothly during fast leaks (>5 lives/tick) without freezing lives!
        # - Recovery/heal upward (<=150): 3 consecutive consistent frames recover from any transient OCR dip!
        if hud.lives_p0 is not None and 0 <= hud.lives_p0 <= 150:
            if hud.lives_p0 < self.lives_p0:
                self._heal_lives_p0_cand = None
                self._heal_lives_p0_hits = 0
                need = 3 if (self.lives_p0 - hud.lives_p0) > 30 else 2
                cand0 = self._pending_lives_p0_cand
                is_cont0 = cand0 is not None and (
                    abs(cand0 - hud.lives_p0) <= 5
                    or (0 < hud.lives_p0 <= cand0)
                    or (hud.lives_p0 == 0 and cand0 <= 15)
                )
                if is_cont0:
                    self._pending_lives_p0_hits += 1
                    self._pending_lives_p0_cand = hud.lives_p0
                else:
                    self._pending_lives_p0_cand = hud.lives_p0
                    self._pending_lives_p0_hits = 1
                if self._pending_lives_p0_hits >= need:
                    self.lives_p0 = hud.lives_p0
                    self._pending_lives_p0_cand = None
                    self._pending_lives_p0_hits = 0
            elif hud.lives_p0 > self.lives_p0:
                self._pending_lives_p0_cand = None
                self._pending_lives_p0_hits = 0
                if self._heal_lives_p0_cand is not None and abs(self._heal_lives_p0_cand - hud.lives_p0) <= 5:
                    self._heal_lives_p0_hits += 1
                    self._heal_lives_p0_cand = hud.lives_p0
                else:
                    self._heal_lives_p0_cand = hud.lives_p0
                    self._heal_lives_p0_hits = 1
                if self._heal_lives_p0_hits >= 3:
                    self.lives_p0 = hud.lives_p0
                    self._heal_lives_p0_cand = None
                    self._heal_lives_p0_hits = 0
            else:
                self._pending_lives_p0_cand = None
                self._pending_lives_p0_hits = 0
                self._heal_lives_p0_cand = None
                self._heal_lives_p0_hits = 0

        if hud.lives_p1 is not None and 0 <= hud.lives_p1 <= 150:
            if hud.lives_p1 < self.lives_p1:
                self._heal_lives_p1_cand = None
                self._heal_lives_p1_hits = 0
                need = 3 if (self.lives_p1 - hud.lives_p1) > 30 else 2
                cand1 = self._pending_lives_p1_cand
                is_cont1 = cand1 is not None and (
                    abs(cand1 - hud.lives_p1) <= 5
                    or (0 < hud.lives_p1 <= cand1)
                    or (hud.lives_p1 == 0 and cand1 <= 15)
                )
                if is_cont1:
                    self._pending_lives_p1_hits += 1
                    self._pending_lives_p1_cand = hud.lives_p1
                else:
                    self._pending_lives_p1_cand = hud.lives_p1
                    self._pending_lives_p1_hits = 1
                if self._pending_lives_p1_hits >= need:
                    self.lives_p1 = hud.lives_p1
                    self._pending_lives_p1_cand = None
                    self._pending_lives_p1_hits = 0
            elif hud.lives_p1 > self.lives_p1:
                self._pending_lives_p1_cand = None
                self._pending_lives_p1_hits = 0
                if self._heal_lives_p1_cand is not None and abs(self._heal_lives_p1_cand - hud.lives_p1) <= 5:
                    self._heal_lives_p1_hits += 1
                    self._heal_lives_p1_cand = hud.lives_p1
                else:
                    self._heal_lives_p1_cand = hud.lives_p1
                    self._heal_lives_p1_hits = 1
                if self._heal_lives_p1_hits >= 3:
                    self.lives_p1 = hud.lives_p1
                    self._heal_lives_p1_cand = None
                    self._heal_lives_p1_hits = 0
            else:
                self._pending_lives_p1_cand = None
                self._pending_lives_p1_hits = 0
                self._heal_lives_p1_cand = None
                self._heal_lives_p1_hits = 0

        if hud.in_pregame:
            if hud.timer_s is not None:
                self.pregame_remaining_s = max(0.5, 8.0 - hud.timer_s)
            else:
                self.pregame_remaining_s = max(self.pregame_remaining_s, 1.0)
            self._pending_round_cand = None
            self._pending_round_hits = 0
        elif hud.round_num is not None:
            self.pregame_remaining_s = 0.0
            # Monotonic round debounce:
            # - Normal +1 advance: 2 consecutive frames
            # - Larger +2..+4 jump (blocks 2-frame transition glitches like R1->R3 during R2): 3 consecutive frames
            if self.round_num < hud.round_num <= self.round_num + 4:
                if self._pending_round_cand == hud.round_num:
                    self._pending_round_hits += 1
                else:
                    self._pending_round_cand = hud.round_num
                    self._pending_round_hits = 1
                need_round_hits = 2 if (hud.round_num - self.round_num) == 1 else 3
                if self._pending_round_hits >= need_round_hits:
                    self.round_num = hud.round_num
                    self.round_start_time_s = self.time_s
                    self._pending_round_cand = None
                    self._pending_round_hits = 0
                    # Expire Red Hot Spikes older than 2 rounds
                    self.spike_piles_xyr = [
                        sp for sp in self.spike_piles_xyr if (self.round_num - sp[2]) < 2
                    ]
                    if not self.spike_piles_xyr:
                        self.active_spike_pierce = 0.0
                    # Update estimated Monkey Bank / BIA balances on round transition (exact parity with state.rs)
                    for t in self.towers:
                        if t.is_bank() and t.placed_round < self.round_num:
                            p1_idx = min(2, max(0, int(t.path1)))
                            if t.path2 == 3:
                                deposit = float(self.specs.farm_bank_income_by_p1[p1_idx])
                                rate = float(self.specs.farm_bank_interest_rate)
                                cap = float(self.specs.farm_bank_capacity)
                            else:
                                deposit = float(self.specs.farm_bia_income_by_p1[p1_idx])
                                rate = float(self.specs.farm_bia_interest_rate)
                                cap = float(self.specs.farm_bia_capacity)
                            t.bank_balance = min(cap, float(math.floor((t.bank_balance + deposit) * (1.0 + rate))))
            else:
                self._pending_round_cand = None
                self._pending_round_hits = 0

        if hud.timer_s is not None and hud.timer_s >= 0.0:
            # Sync clock forward cleanly if match timer OCR is valid
            if abs(hud.timer_s - self.time_s) <= 15.0 or self.time_s < 1.0:
                self.time_s = max(self.time_s, hud.timer_s)

        if hud.eco is not None and 0.0 <= hud.eco <= 25000.0:
            self.eco = hud.eco

        if hud.cash is not None:
            notes: List[str] = []
            if self._pending_queue:
                hud_cash_f = float(hud.cash)
                for q in self._pending_queue:
                    q.last_hud_cash = hud_cash_f
                while self._pending_queue:
                    p = self._pending_queue[0]
                    elapsed_p = self.time_s - p.created_time
                    crossed_eco = int(self.time_s // 6.0) > int(p.created_time // 6.0)
                    eff_cash_before = float(p.cash_before) - float(p.other_spend)
                    confirm_drop = max(25.0, float(p.expected_cost) * 0.5) if p.expected_cost > 0.0 else 0.0
                    # Fast FIFO confirmation: cash dropped enough to cover head entry (even across eco tick)
                    if hud_cash_f <= (eff_cash_before - confirm_drop):
                        self._pending_queue.pop(0)
                        self._confirm_pending_entry(p, unambiguous_drop=True)
                        self._on_pending_confirmed(p, start_idx=0)
                        continue
                    if elapsed_p >= (0.90 - 1e-6):
                        # Timeout verification: roll back if cash never dropped; cascade-purge upgrades if place failed.
                        # Guard against false eco-masked confirmation when time_s crosses a 6.0s boundary while
                        # HUD cash never moved (e.g. offside_right tick 440 at t=191.50s -> 192.70s).
                        eco_applicable = (
                            crossed_eco
                            and self.eco > 0.0
                            and not (
                                abs(hud_cash_f - eff_cash_before) <= 15.0
                                and abs(self.eco - float(p.expected_cost)) > 25.0
                            )
                        )
                        eco_pad = (self.eco + 40.0) if eco_applicable else 40.0
                        max_expected_cash = eff_cash_before + eco_pad - float(p.expected_cost) * 0.65
                        if hud_cash_f > max_expected_cash and p.expected_cost >= 90.0:
                            self._pending_queue.pop(0)
                            self._on_pending_rolled_back(p, start_idx=0)
                            rb_note = self._rollback_pending_entry(
                                p, hud_cash=hud_cash_f, eff_cash_before=eff_cash_before
                            )
                            if rb_note:
                                notes.append(rb_note)
                            continue
                        unambiguous_drop = (not crossed_eco) or self._placement_cash_dropped(p, hud_cash_f)
                        self._pending_queue.pop(0)
                        self._confirm_pending_entry(p, unambiguous_drop=unambiguous_drop)
                        self._on_pending_confirmed(p, start_idx=0)
                        continue
                    break
                # Mark remaining queued entries so any subsequent actions created after self.cash = hud.cash
                # know these entries' costs are not yet deducted from self.cash.
                for q in self._pending_queue:
                    q._hud_reset = True
            self.cash = hud.cash
            if notes:
                note = "; ".join(notes)

        return note

    def _tower_overlap_free(self, x: float, y: float, r: float) -> bool:
        for other in self.towers:
            min_d = r + other.footprint_radius(self.specs)
            dx = x - other.x
            dy = y - other.y
            if dx * dx + dy * dy < min_d * min_d:
                return False
        return True

    # ------------------------------------------------------------------
    # Monkey Farmer State Tracking & Optimal Placement (Track B2)
    # Kept strictly separate from `self.towers` so obs/masks stay 100% invariant.
    # ------------------------------------------------------------------

    def has_farmer_covering(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Return True iff any placed Monkey Farmer covers canonical `(x, y)` within `pickup_radius - margin`."""
        px = float(x)
        py = float(y)
        m = float(margin)
        for fx, fy, fr in self.farmers_xyr:
            if math.hypot(px - float(fx), py - float(fy)) <= (float(fr) - m):
                return True
        return False

    def register_farmer(
        self,
        x: float,
        y: float,
        pickup_radius: float = FARMER_PICKUP_RADIUS,
    ) -> Tuple[float, float, float]:
        """Record a placed Monkey Farmer separately from `self.towers` (zero obs/mask drift)."""
        entry = (float(x), float(y), float(pickup_radius))
        self.farmers_xyr.append(entry)
        return entry

    @staticmethod
    def _min_dist_to_polylines(x: float, y: float, polylines: Sequence) -> float:
        """Minimum Euclidean distance from `(x, y)` to any segment across `polylines`."""
        best_d2 = float("inf")
        for pl in polylines:
            arr = np.asarray(pl, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
                continue
            a = arr[:-1, :2]
            b = arr[1:, :2]
            ab = b - a
            ab_len2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
            apx = x - a[:, 0]
            apy = y - a[:, 1]
            t = np.where(ab_len2 > 1e-9, (apx * ab[:, 0] + apy * ab[:, 1]) / np.maximum(ab_len2, 1e-9), 0.0)
            t = np.clip(t, 0.0, 1.0)
            dx = x - (a[:, 0] + t * ab[:, 0])
            dy = y - (a[:, 1] + t * ab[:, 1])
            d2 = float(np.min(dx * dx + dy * dy))
            if d2 < best_d2:
                best_d2 = d2
        return math.sqrt(best_d2) if math.isfinite(best_d2) else float("inf")

    @staticmethod
    def _check_terrain_lut(lut: np.ndarray, x: float, y: float, radius: float) -> bool:
        """Verify center and perimeter samples at `radius` are legal land (>0) in a 2D terrain LUT."""
        h, w = lut.shape[:2]
        if h <= 0 or w <= 0:
            return False
        sx = float(w) / float(MAP_WIDTH)
        sy = float(h) / float(MAP_HEIGHT)
        pts = [(x, y)] + [
            (x + radius * math.cos(k * math.pi * 0.25), y + radius * math.sin(k * math.pi * 0.25))
            for k in range(8)
        ]
        for px, py in pts:
            ix = int(round(px * sx))
            iy = int(round(py * sy))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                return False
            if not bool(lut[iy, ix]):
                return False
        return True

    def find_farmer_placement_xy(
        self,
        farm_x: float,
        farm_y: float,
        map_profile=None,
    ) -> Optional[Tuple[float, float]]:
        """
        Find a clean legal land spot near `(farm_x, farm_y)` for a Monkey Farmer:
          - Searches rings at radii `38, 46, 56, 68, 82` px across 16 angles.
          - Stays strictly inside playfield `[22..458] x [34..610]`.
          - Clears all tracked towers (`dist >= tower_r + FARMER_FOOTPRINT_RADIUS + 4`)
            and existing farmers (`dist >= 2*FARMER_FOOTPRINT_RADIUS + 4`).
          - Verifies land legality via `map_profile.is_land_legal(...)` / terrain LUT if present,
            and verifies `>= 24px` track centerline clearance (`ai_paths + sent_paths`) when no
            explicit LUT check is available.
          - Prefers spots closer to the centroid of nearby non-bank farms / farm zone while
            maximizing clearance from track and towers.
        """
        fx0 = float(farm_x)
        fy0 = float(farm_y)
        mprof = map_profile if map_profile is not None else self.map_profile

        is_land_fn = getattr(mprof, "is_land_legal", None) if mprof is not None else None
        has_is_land_fn = callable(is_land_fn)
        terrain_lut: Optional[np.ndarray] = None
        if (not has_is_land_fn) and mprof is not None:
            for attr in ("terrain_lut", "land_mask", "land_lut"):
                cand_lut = getattr(mprof, attr, None)
                if isinstance(cand_lut, np.ndarray) and cand_lut.ndim == 2:
                    terrain_lut = cand_lut
                    break
        has_explicit_lut = has_is_land_fn or (terrain_lut is not None)

        track_polylines: List = []
        if mprof is not None:
            ai_p = getattr(mprof, "ai_paths", None)
            sent_p = getattr(mprof, "sent_paths", None)
            if ai_p:
                track_polylines.extend(ai_p)
            if sent_p:
                track_polylines.extend(sent_p)
        if not track_polylines:
            tpts = getattr(self.specs, "track_pts", None)
            if tpts is not None:
                track_polylines.append(tpts)

        # Compute target centroid of nearby non-bank farms / farm zone
        non_bank_farms = [t for t in self.towers if t.kind == KIND_FARM and not t.is_bank()]
        cluster_farms = [
            t for t in non_bank_farms
            if math.hypot(t.x - fx0, t.y - fy0) <= (1.5 * FARMER_PICKUP_RADIUS)
        ]
        if len(cluster_farms) >= 2:
            cent_x = sum(t.x for t in cluster_farms) / float(len(cluster_farms))
            cent_y = sum(t.y for t in cluster_farms) / float(len(cluster_farms))
        else:
            zone_pts: List[Tuple[float, float]] = [(fx0, fy0)]
            for i, (sx, sy) in enumerate(self.farm_slots):
                if i < len(self.farm_static_ok) and not self.farm_static_ok[i]:
                    continue
                if math.hypot(sx - fx0, sy - fy0) <= FARMER_PICKUP_RADIUS:
                    zone_pts.append((float(sx), float(sy)))
            cent_x = sum(p[0] for p in zone_pts) / float(len(zone_pts))
            cent_y = sum(p[1] for p in zone_pts) / float(len(zone_pts))

        farmer_r = float(FARMER_FOOTPRINT_RADIUS)
        min_farmer_d = 2.0 * farmer_r + 4.0
        radii = (38.0, 46.0, 56.0, 68.0, 82.0)
        angles = tuple((2.0 * math.pi * k) / 16.0 for k in range(16))

        best_xy: Optional[Tuple[float, float]] = None
        best_score = -1e18

        for rad in radii:
            for ang in angles:
                cx = fx0 + rad * math.cos(ang)
                cy = fy0 + rad * math.sin(ang)

                # Playfield bounds [22..458] x [34..610]
                if cx < 22.0 or cx > 458.0 or cy < 34.0 or cy > 610.0:
                    continue

                # Clear of all existing tracked towers
                tower_ok = True
                min_tower_clear = 40.0
                for t in self.towers:
                    req_d = float(t.footprint_radius(self.specs)) + farmer_r + 4.0
                    d = math.hypot(cx - t.x, cy - t.y)
                    if d < req_d:
                        tower_ok = False
                        break
                    clear = d - req_d
                    if clear < min_tower_clear:
                        min_tower_clear = clear
                if not tower_ok:
                    continue

                # Clear of all existing placed farmers
                farmer_ok = True
                for ex_fx, ex_fy, _ex_fr in self.farmers_xyr:
                    if math.hypot(cx - float(ex_fx), cy - float(ex_fy)) < min_farmer_d:
                        farmer_ok = False
                        break
                if not farmer_ok:
                    continue

                # Explicit land legality check when available
                if has_is_land_fn:
                    try:
                        legal = bool(is_land_fn(cx, cy, farmer_r))
                    except TypeError:
                        legal = bool(is_land_fn(cx, cy))
                    if not legal:
                        continue
                elif terrain_lut is not None:
                    if not self._check_terrain_lut(terrain_lut, cx, cy, farmer_r):
                        continue

                # Track centerline distance (required >= 24px when no explicit LUT check)
                track_dist = (
                    self._min_dist_to_polylines(cx, cy, track_polylines)
                    if track_polylines
                    else float("inf")
                )
                if (not has_explicit_lut) and track_polylines and track_dist < 24.0:
                    continue

                covered_farms = sum(
                    1
                    for t in non_bank_farms
                    if math.hypot(cx - t.x, cy - t.y) <= FARMER_PICKUP_RADIUS
                )
                d_centroid = math.hypot(cx - cent_x, cy - cent_y)
                d_farm = math.hypot(cx - fx0, cy - fy0)
                track_clear = min(track_dist, 60.0) if math.isfinite(track_dist) else 60.0
                score = (
                    25.0 * float(covered_farms)
                    - 0.8 * d_centroid
                    - 0.3 * d_farm
                    + 0.6 * track_clear
                    + 0.5 * min(min_tower_clear, 40.0)
                )
                if score > best_score:
                    best_score = score
                    best_xy = (float(cx), float(cy))

        return best_xy

    def next_farm_slot(self) -> Optional[Tuple[int, float, float]]:
        r = self.specs.farm.footprint_radius
        for i, (x, y) in enumerate(self.farm_slots):
            if i not in self._blocked_farm_slots and self.farm_static_ok[i] and self._tower_overlap_free(x, y, r):
                return i, x, y
        return None

    def pick_upgrade_target(self, kind: int, path: int) -> Optional[Tuple[TrackedTower, float]]:
        cash_eps = self.cash + 1e-4
        best: Optional[Tuple[TrackedTower, float, int]] = None
        for t in self.towers:
            if t.kind != kind:
                continue
            if self._upg_cooldown_until.get((t.tower_id, path), 0.0) > self.time_s:
                continue
            cost = t.upgrade_cost(path, self.specs)
            if cost is None or cost > cash_eps:
                continue
            tier = t.path1 if path == 0 else t.path2
            if best is None or tier > best[2]:
                best = (t, cost, tier)
        if best is None:
            return None
        return best[0], best[1]

    def pick_sell_target(self, kind: int) -> Optional[TrackedTower]:
        if kind == KIND_FARM:
            farms = [t for t in self.towers if t.kind == KIND_FARM]
            return min(farms, key=lambda t: t.total_invested) if farms else None
        if kind == KIND_DART:
            # Prefer selling a spent SMFC on cooldown, else cheapest Dart
            spent = [
                t for t in self.towers
                if t.kind == KIND_DART and t.path2 == 4 and t.ability_cd > 0.0 and t.smfc_rem <= 0.0
            ]
            if spent:
                return max(spent, key=lambda t: t.ability_cd)
            darts = [t for t in self.towers if t.kind == KIND_DART]
            return min(darts, key=lambda t: t.total_invested) if darts else None
        if kind == KIND_ACE:
            spent = [
                t for t in self.towers
                if t.kind == KIND_ACE and t.path2 == 4 and t.ability_cd > 0.0
            ]
            if spent:
                return max(spent, key=lambda t: t.ability_cd)
            aces = [t for t in self.towers if t.kind == KIND_ACE]
            return min(aces, key=lambda t: t.total_invested) if aces else None
        return None

    def pick_toggle_dart_target(self) -> Optional[TrackedTower]:
        if self.target_toggle_cd_s > 0.0:
            return None
        cands = [
            t for t in self.towers
            if t.kind == KIND_DART and t.path1 < 4 and (t.path1 >= 2 or t.path2 >= 2)
        ]
        if not cands:
            return None
        return max(cands, key=lambda t: t.total_invested)

    def compute_action_mask(self, allow_sends: Optional[bool] = None) -> np.ndarray:
        """Exact 63-action boolean legal mask matching crates/btdb-py/src/lib.rs."""
        mask = np.zeros((NUM_ACTIONS,), dtype=np.bool_)
        mask[0] = True
        cash_eps = self.cash + 1e-4

        # Block tower place/upgrade/sell while a previous placement/upgrade is still awaiting OCR cash confirmation
        # (prevents rapid phantom buy-upgrade-sell desync loops!)
        pending_lock = self._pending is not None

        if (not pending_lock) and len(self.towers) < MAX_OBS_TOWERS:
            if cash_eps >= self.specs.dart.base_cost:
                r = self.specs.dart.footprint_radius
                for i, (x, y) in enumerate(self.dart_zones):
                    if (
                        (1 + i) not in self._blocked_place_actions
                        and self.dart_static_ok[i]
                        and self._tower_overlap_free(x, y, r)
                    ):
                        mask[1 + i] = True
            if cash_eps >= self.specs.farm.base_cost and self.next_farm_slot() is not None:
                mask[17] = True
            if cash_eps >= self.specs.ace.base_cost:
                r = self.specs.ace.footprint_radius
                for i, (x, y) in enumerate(self.ace_zones):
                    if (
                        (18 + i) not in self._blocked_place_actions
                        and self.ace_static_ok[i]
                        and self._tower_overlap_free(x, y, r)
                    ):
                        mask[18 + i] = True

        # Upgrades 22..27
        if not pending_lock:
            mask[22] = self.pick_upgrade_target(KIND_DART, 0) is not None
            mask[23] = self.pick_upgrade_target(KIND_DART, 1) is not None
            mask[24] = self.pick_upgrade_target(KIND_FARM, 0) is not None
            mask[25] = self.pick_upgrade_target(KIND_FARM, 1) is not None
            mask[26] = self.pick_upgrade_target(KIND_ACE, 0) is not None
            mask[27] = self.pick_upgrade_target(KIND_ACE, 1) is not None

        # Sells 28, 29, 61 (1.5s live sell cooldown prevents frantic sell/rebuy jitter)
        can_sell = (not pending_lock) and self.sell_cd_s <= 0.0
        mask[28] = can_sell and any(t.kind == KIND_FARM for t in self.towers)
        mask[29] = can_sell and any(t.kind == KIND_DART for t in self.towers)
        mask[61] = can_sell and any(t.kind == KIND_ACE for t in self.towers)

        # Collect Bank (30), Cycle Ace Path (31), SMFC (32), GZ (33), Toggle Dart Target (62)
        mask[30] = any(t.is_bank() and t.bank_balance > 0.0 for t in self.towers)
        mask[31] = any(t.kind == KIND_ACE and t.ace_path_cd <= 0.0 for t in self.towers)
        mask[32] = any(t.kind == KIND_DART and t.path2 == 4 and t.ability_cd <= 0.0 for t in self.towers)
        mask[33] = any(t.kind == KIND_ACE and t.path2 == 4 and t.ability_cd <= 0.0 for t in self.towers)
        mask[62] = self.pick_toggle_dart_target() is not None

        # Boosts 34..35
        in_pregame = self.pregame_remaining_s > 0.0
        mask[34] = (not in_pregame) and self.tower_boosts_left > 0 and self.tower_boost_cd_s <= 0.0

        sends_enabled = (not self.practice_mode) if allow_sends is None else allow_sends
        mask[35] = (
            sends_enabled
            and (not in_pregame)
            and self.round_num >= 2
            and self.bloon_boosts_left > 0
            and self.bloon_boost_cd_s <= 0.0
        )

        # Bloon sends 36..58 (sends 0..22, cleanly pinned to NUM_ACTIONS=63 / NUM_SENDS=23)
        if sends_enabled and (not in_pregame) and len(self.send_queue) < MAX_SEND_QUEUE:
            for i, spec in enumerate(self.specs.sends[:NUM_SENDS]):
                act_id = 36 + i
                if spec.is_available(self.round_num) and self.send_cooldowns[i] <= 0.0 and cash_eps >= spec.cost:
                    mask[act_id] = True

        # Red Hot Spikes 59..60 (enforces 4.0s global power cooldown matching btdb-sim)
        can_spikes = (not in_pregame) and self.spikes_left > 0 and self.spikes_cd_s <= 0.0
        mask[59] = can_spikes
        mask[60] = can_spikes
        return mask

    def apply_action_optimistic(self, action_id: int) -> dict:
        """
        Update internal state tracker optimistically for `action_id` and return an execution
        plan dict describing the exact target tower/coordinates for `LiveExecutor`.
        """
        plan: dict = {"action_id": action_id, "type": "noop"}
        if action_id == 0:
            return plan

        cash_before = self.cash

        if 1 <= action_id <= 16:
            x, y = self.dart_zones[action_id - 1]
            cost = self.specs.dart.base_cost
            tid = self._next_tower_id
            self._next_tower_id += 1
            self.towers.append(
                TrackedTower(tid, KIND_DART, x, y, total_invested=cost, placed_round=self.round_num, placed_time=self.time_s)
            )
            self.cash = max(0.0, self.cash - cost)
            self.enqueue_pending(PendingExpectation("place", tid, cost, cash_before, self.time_s, action_id=action_id))
            return {"action_id": action_id, "type": "place", "kind": KIND_DART, "x": x, "y": y, "tower_id": tid}

        if action_id == 17:
            slot = self.next_farm_slot()
            if slot is None:
                return plan
            slot_idx, x, y = slot
            cost = self.specs.farm.base_cost
            tid = self._next_tower_id
            self._next_tower_id += 1
            self.towers.append(
                TrackedTower(tid, KIND_FARM, x, y, total_invested=cost, placed_round=self.round_num, placed_time=self.time_s)
            )
            self.cash = max(0.0, self.cash - cost)
            self.enqueue_pending(
                PendingExpectation("place", tid, cost, cash_before, self.time_s, action_id=17, farm_slot_idx=slot_idx)
            )
            return {"action_id": action_id, "type": "place", "kind": KIND_FARM, "x": x, "y": y, "tower_id": tid}

        if 18 <= action_id <= 21:
            x, y = self.ace_zones[action_id - 18]
            cost = self.specs.ace.base_cost
            tid = self._next_tower_id
            self._next_tower_id += 1
            self.towers.append(
                TrackedTower(
                    tid,
                    KIND_ACE,
                    x,
                    y,
                    total_invested=cost,
                    placed_round=self.round_num,
                    placed_time=self.time_s,
                    plane_x=float(x) + float(self.specs.ace_circle_radius),
                    plane_y=float(y),
                    ace_vel_x=0.0,
                    ace_vel_y=-1.0,
                )
            )
            self.cash = max(0.0, self.cash - cost)
            self.enqueue_pending(PendingExpectation("place", tid, cost, cash_before, self.time_s, action_id=action_id))
            return {"action_id": action_id, "type": "place", "kind": KIND_ACE, "x": x, "y": y, "tower_id": tid}

        if 22 <= action_id <= 27:
            mapping = {
                22: (KIND_DART, 0),
                23: (KIND_DART, 1),
                24: (KIND_FARM, 0),
                25: (KIND_FARM, 1),
                26: (KIND_ACE, 0),
                27: (KIND_ACE, 1),
            }
            kind, path = mapping[action_id]
            res = self.pick_upgrade_target(kind, path)
            if res is None:
                return plan
            t, cost = res
            prev_p1, prev_p2 = t.path1, t.path2
            auto_last = (kind == KIND_DART and path == 0 and t.path1 == 3)
            if path == 0:
                t.path1 += 1
            else:
                t.path2 += 1
            if auto_last:
                t.target_mode = 1  # Last
            t.total_invested += cost
            self.cash = max(0.0, self.cash - cost)
            self.sync_ability_order()
            self.enqueue_pending(
                PendingExpectation(
                    "upgrade", t.tower_id, cost, cash_before, self.time_s, action_id=action_id, prev_p1=prev_p1, prev_p2=prev_p2
                )
            )
            return {
                "action_id": action_id,
                "type": "upgrade",
                "kind": kind,
                "path": path,
                "x": t.x,
                "y": t.y,
                "tower_id": t.tower_id,
                "auto_last": auto_last,
            }

        if action_id in (28, 29, 61):
            kind = KIND_FARM if action_id == 28 else (KIND_DART if action_id == 29 else KIND_ACE)
            t = self.pick_sell_target(kind)
            if t is None:
                return plan
            self.towers = [x for x in self.towers if x.tower_id != t.tower_id]
            for p_idx in (0, 1):
                self._upg_fail_counts.pop((t.tower_id, p_idx), None)
                self._upg_cooldown_until.pop((t.tower_id, p_idx), None)
            self.sync_ability_order()
            self.cash += t.total_invested * self.specs.sell_ratio + t.bank_balance
            self.sell_cd_s = 1.5
            return {"action_id": action_id, "type": "sell", "kind": kind, "x": t.x, "y": t.y, "tower_id": t.tower_id}

        if action_id == 30:
            banks = [t for t in self.towers if t.is_bank() and t.bank_balance > 0.0]
            if not banks:
                return plan
            t = max(banks, key=lambda b: b.bank_balance)
            self.cash += t.bank_balance
            t.bank_balance = 0.0
            return {"action_id": action_id, "type": "collect_bank", "x": t.x, "y": t.y, "tower_id": t.tower_id}

        if action_id == 31:
            aces = [t for t in self.towers if t.kind == KIND_ACE and t.ace_path_cd <= 0.0]
            if not aces:
                return plan
            t = aces[0]
            t.set_ace_path((t.ace_path + 1) % 3)
            t.ace_path_cd = 1.5
            return {"action_id": action_id, "type": "cycle_ace", "x": t.x, "y": t.y, "tower_id": t.tower_id}

        if action_id == 32:
            for t in self.towers:
                if t.kind == KIND_DART and t.path2 == 4 and t.ability_cd <= 0.0:
                    t.ability_cd = self.specs.smfc_cd
                    t.smfc_rem = self.specs.smfc_dur
                    slot_idx = self.get_ability_slot("smfc")
                    return {
                        "action_id": action_id,
                        "type": "ability_smfc",
                        "tower_id": t.tower_id,
                        "ability_slot": slot_idx,
                        "ability_order": list(self.ability_order),
                    }
            return plan

        if action_id == 33:
            for t in self.towers:
                if t.kind == KIND_ACE and t.path2 == 4 and t.ability_cd <= 0.0:
                    t.ability_cd = self.specs.gz_cd
                    slot_idx = self.get_ability_slot("gz")
                    return {
                        "action_id": action_id,
                        "type": "ability_gz",
                        "tower_id": t.tower_id,
                        "ability_slot": slot_idx,
                        "ability_order": list(self.ability_order),
                    }
            return plan

        if action_id == 34 and self.tower_boosts_left > 0 and self.tower_boost_cd_s <= 0.0:
            prev_tb_left = self.tower_boosts_left
            prev_tb_act = self.tower_boost_active_s
            prev_tb_cd = self.tower_boost_cd_s
            prev_bb_cd = self.bloon_boost_cd_s
            prev_sp_cd = self.spikes_cd_s
            self.tower_boosts_left -= 1
            self.tower_boost_active_s = self.specs.tb_dur
            self.tower_boost_cd_s = self.specs.tb_cd
            self.bloon_boost_cd_s = max(self.bloon_boost_cd_s, self.specs.spikes_cd)
            self.spikes_cd_s = max(self.spikes_cd_s, self.specs.spikes_cd)
            return {
                "action_id": action_id,
                "type": "tower_boost",
                "prev_tower_boosts_left": prev_tb_left,
                "prev_tower_boost_active_s": prev_tb_act,
                "prev_tower_boost_cd_s": prev_tb_cd,
                "prev_bloon_boost_cd_s": prev_bb_cd,
                "prev_spikes_cd_s": prev_sp_cd,
            }

        if action_id == 35 and self.bloon_boosts_left > 0 and self.bloon_boost_cd_s <= 0.0:
            prev_bb_left = self.bloon_boosts_left
            prev_bb_act = self.bloon_boost_active_s
            prev_bb_cd = self.bloon_boost_cd_s
            prev_tb_cd = self.tower_boost_cd_s
            prev_sp_cd = self.spikes_cd_s
            self.bloon_boosts_left -= 1
            self.bloon_boost_active_s = self.specs.bb_dur
            self.bloon_boost_cd_s = self.specs.bb_cd
            self.tower_boost_cd_s = max(self.tower_boost_cd_s, self.specs.spikes_cd)
            self.spikes_cd_s = max(self.spikes_cd_s, self.specs.spikes_cd)
            return {
                "action_id": action_id,
                "type": "bloon_boost",
                "prev_bloon_boosts_left": prev_bb_left,
                "prev_bloon_boost_active_s": prev_bb_act,
                "prev_bloon_boost_cd_s": prev_bb_cd,
                "prev_tower_boost_cd_s": prev_tb_cd,
                "prev_spikes_cd_s": prev_sp_cd,
            }

        if 36 <= action_id <= 58:
            idx = action_id - 36
            spec = self.specs.sends[idx]
            self.cash = max(0.0, self.cash - spec.cost)
            self.record_pending_other_spend(spec.cost)
            # Match crates/btdb-sim/src/state.rs: only long-cooldown blimps (MOAB/BFB/ZOMG, cd >= 5.0s)
            # get a per-send cooldown; eco/rush sends queue sequentially in the shared 5-slot FIFO queue!
            self.enqueue_own_send(spec, idx)
            return {
                "action_id": action_id,
                "type": "send",
                "send_idx": idx,
                "spec": spec,
                "round_num": int(self.round_num),
            }

        if action_id in (59, 60) and self.spikes_left > 0 and self.spikes_cd_s <= 0.0:
            frac = 0.94 if action_id == 59 else 0.65
            if self.map_profile is not None:
                sx, sy = self.map_profile.point_at_frac(frac)
            else:
                sx, sy = self.specs.point_at_frac(frac)
            prev_sp_left = self.spikes_left
            prev_sp_cd = self.spikes_cd_s
            prev_pierce = self.active_spike_pierce
            prev_tb_cd = self.tower_boost_cd_s
            prev_bb_cd = self.bloon_boost_cd_s
            self.spikes_left -= 1
            self.spikes_cd_s = self.specs.spikes_cd
            self.tower_boost_cd_s = max(self.tower_boost_cd_s, self.specs.spikes_cd)
            self.bloon_boost_cd_s = max(self.bloon_boost_cd_s, self.specs.spikes_cd)
            self.active_spike_pierce = min(60.0, self.active_spike_pierce + 20.0)
            self.spike_piles_xyr.append((sx, sy, self.round_num))
            return {
                "action_id": action_id,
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

        if action_id == 62:
            t = self.pick_toggle_dart_target()
            if t is None:
                return plan
            # Cycle First(0) <-> Strong(3); BTDB1 tab order is First -> Last -> Close -> Strong
            prev = t.target_mode
            nxt = 0 if prev == 3 else 3
            tabs = (nxt - prev) % 4
            t.target_mode = nxt
            self.target_toggle_cd_s = 1.5
            return {"action_id": action_id, "type": "toggle_target", "x": t.x, "y": t.y, "tabs": tabs, "tower_id": t.tower_id}

        return plan

    def build_observation(
        self,
        bloon_hist_p0: np.ndarray,
        bloon_hist_p1: Optional[np.ndarray] = None,
        opp_towers: Optional[List[DetectedOppTower]] = None,
    ) -> np.ndarray:
        """Build exact 796-dim Sim-to-Real observation vector matching `crates/btdb-sim/src/obs.rs`."""
        obs = np.zeros((OBS_DIM,), dtype=np.float32)

        round_elapsed = max(0.0, self.time_s - self.round_start_time_s)
        eco_timer = 6.0 - (self.time_s % 6.0)

        obs[0] = min(2.0, self.round_num / 40.0)
        obs[1] = min(1.0, self.pregame_remaining_s / 8.0)
        obs[2] = min(2.0, round_elapsed / 30.0)
        obs[3] = 0.0  # masked in sim2real
        obs[4] = 0.0  # masked in sim2real
        obs[5] = max(0.0, min(1.0, eco_timer / 6.0))
        obs[6] = min(3.0, self.time_s / 600.0)

        obs[7] = math.log(max(0.0, self.cash) + 1.0) / 12.0
        obs[8] = min(2.0, max(0.0, self.eco) / 3000.0)
        obs[9] = min(1.5, max(0.0, self.lives_p0 / 150.0))
        obs[10] = self.tower_boosts_left / 3.0
        obs[11] = 1.0 if self.tower_boost_active_s > 0.0 else 0.0
        obs[12] = min(1.0, self.tower_boost_cd_s / max(self.specs.tb_cd, 1.0))
        obs[13] = self.bloon_boosts_left / 3.0
        obs[14] = 1.0 if self.bloon_boost_active_s > 0.0 else 0.0
        obs[15] = min(1.0, self.bloon_boost_cd_s / max(self.specs.bb_cd, 1.0))

        # Opponent globals (cash/eco/spikes masked to 0.0)
        obs[16] = 0.0
        obs[17] = 0.0
        obs[18] = min(1.5, max(0.0, self.lives_p1 / 150.0))
        obs[19] = self.opp_tower_boosts_left / 3.0
        obs[20] = 0.0
        obs[21] = self.opp_bloon_boosts_left / 3.0
        obs[22] = 0.0
        obs[23] = min(1.5, len(self.towers) / float(MAX_OBS_TOWERS))
        o_towers = opp_towers if opp_towers is not None else self.opp_towers
        obs[24] = min(1.5, len(o_towers) / float(MAX_OBS_TOWERS))
        obs[25] = self.spikes_left / 3.0
        obs[26] = min(1.0, self.active_spike_pierce / 60.0)
        obs[27] = 0.0

        # Bloon histograms [28..124] and [124..220]
        b_dim = TRACK_BUCKETS * BUCKET_FEAT_DIM
        obs[GLOBAL_FEAT_DIM : GLOBAL_FEAT_DIM + b_dim] = bloon_hist_p0[:b_dim]
        if bloon_hist_p1 is not None:
            obs[GLOBAL_FEAT_DIM + b_dim : GLOBAL_FEAT_DIM + 2 * b_dim] = bloon_hist_p1[:b_dim]

        # Own towers [220..508]
        t0_start = GLOBAL_FEAT_DIM + 2 * b_dim
        for slot, t in enumerate(self.towers[:MAX_OBS_TOWERS]):
            base = t0_start + slot * TOWER_FEAT_DIM
            obs[base] = 1.0
            obs[base + 1 + t.kind] = 1.0
            obs[base + 4] = t.x / MAP_WIDTH
            obs[base + 5] = t.y / MAP_HEIGHT
            obs[base + 6] = t.path1 * 0.25
            obs[base + 7] = t.path2 * 0.25
            obs[base + 8] = 1.0 if (t.has_activated_ability() and t.ability_cd <= 0.0) else 0.0
            obs[base + 9] = 1.0 if t.smfc_rem > 0.0 else 0.0
            if t.is_bank():
                cap = 20000.0 if t.path2 == 4 else 5000.0
                obs[base + 10] = min(1.0, t.bank_balance / cap)
            obs[base + 11] = t.target_mode / 3.0

        # Opponent towers [508..796] (private slots +8, +10, +11 stay 0.0 via sim2real_mask)
        t1_start = t0_start + MAX_OBS_TOWERS * TOWER_FEAT_DIM
        for slot, ot in enumerate(o_towers[:MAX_OBS_TOWERS]):
            base = t1_start + slot * TOWER_FEAT_DIM
            obs[base] = 1.0
            obs[base + 1 + ot.kind] = 1.0
            obs[base + 4] = ot.x / MAP_WIDTH
            obs[base + 5] = ot.y / MAP_HEIGHT
            obs[base + 6] = ot.path1 * 0.25
            obs[base + 7] = ot.path2 * 0.25

        obs *= self.sim2real_mask
        if not self.use_v3_obs:
            return obs

        # Append v3 tail: 6 map scalars + 20x10 candidate zone descriptors (with live occupied bit!)
        v3 = np.zeros((OBS_DIM + 6 + 200,), dtype=np.float32)
        v3[:OBS_DIM] = obs
        if self.map_profile is not None:
            v3[OBS_DIM : OBS_DIM + 6] = self.map_profile.map_scalars[:6]
            zf = self.map_profile.zone_feats.copy()  # (20, 10)
            dart_r = self.specs.dart.footprint_radius
            ace_r = self.specs.ace.footprint_radius
            for i, (zx, zy) in enumerate(self.dart_zones[:16]):
                if self.dart_static_ok[i]:
                    zf[i, 9] = 0.0 if self._tower_overlap_free(zx, zy, dart_r) else 1.0
            for i, (zx, zy) in enumerate(self.ace_zones[:4]):
                if self.ace_static_ok[i]:
                    zf[16 + i, 9] = 0.0 if self._tower_overlap_free(zx, zy, ace_r) else 1.0
            v3[OBS_DIM + 6 :] = zf.reshape(-1)
        return v3
