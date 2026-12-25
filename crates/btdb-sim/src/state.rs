use crate::action::{Action, ActionResult};
use crate::bloon::{
    Bloon, BloonStatusTable, DamageType, STATUS_BURNING, STATUS_FLOAT_MASK, STATUS_FROZEN,
    STATUS_PERMAFROST, STATUS_SLOWED, STATUS_STUNNED,
};
use crate::config::{BloonKind, GameConfig, RoundSpec, DT};
use crate::extra_towers;
use crate::map::OffsideMap;
use crate::projectile::{HitIdArena, HitIds, Projectile, ProjectileKind};
use crate::tower::{TargetMode, Tower, TowerKind};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::f32::consts::TAU;
use std::mem::MaybeUninit;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Winner {
    Player0,
    Player1,
    Draw,
}

/// Authentic BTDB1 Assault Mode single shared bloon-send queue limit (max 5 sends queued).
pub const MAX_SEND_QUEUE: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingSend {
    pub bloon: BloonKind,
    pub camo: bool,
    pub regrow: bool,
    pub remaining: u16,
    pub spacing_s: f32,
    pub timer_s: f32,
    /// Minimum duration this send holds the shared FIFO send queue before the next queued send starts.
    pub load_remaining_s: f32,
    /// Whether at least one bloon from this queued send group has already spawned on track.
    #[serde(default)]
    pub started: bool,
    /// Send cash cost recorded on enqueue (logged to receiver's visible send history on first spawn).
    #[serde(default)]
    pub send_cost: f32,
    /// Send eco delta recorded on enqueue (added to receiver's cumulative visible eco gain on first spawn).
    #[serde(default)]
    pub eco_delta: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoadSpikePile {
    pub x: f32,
    pub y: f32,
    pub dist: f32,
    pub pierce_left: u16,
    pub rounds_left: u8,
    pub dmg_type: DamageType,
    pub ceramic_bonus: i32,
    pub moab_bonus: i32,
    pub is_mine: bool,
}

fn default_slot_table() -> [u8; 24] {
    [u8::MAX; 24]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerState {
    pub cash: f32,
    pub eco: f32,
    pub lives: i32,
    pub towers: Vec<Tower>,
    /// Stable 24-slot observation table mapping `obs_slot -> index in self.towers` (`u8::MAX` = empty).
    #[serde(default = "default_slot_table")]
    pub slot_to_vec_idx: [u8; 24],
    pub bloons: Vec<Bloon>,
    /// Sparse cold Phase-2 status floats keyed by `bloon_id` (empty / 0B in pure DFA).
    pub bloon_statuses: BloonStatusTable,
    pub projectiles: Vec<Projectile>,
    /// Parallel hit-ID tracking kept in sync with `projectiles` (so `Projectile` is 64B = 1 cache line).
    pub proj_hits: Vec<HitIds>,
    /// Pooled zero-malloc overflow arena for >7-pierce projectiles (ODS, Juggernaut, Spike-o-pult).
    pub hit_id_arena: HitIdArena,
    pub spike_piles: Vec<RoadSpikePile>,
    pub send_cooldowns: [f32; 24],
    active_send_cd_mask: u32,
    pub towers_version: u32,
    pub towers_obs_version: u32,
    /// Queue of bloons being spawned onto THIS player's track by the opponent.
    pub incoming_sends: Vec<PendingSend>,
    pub tower_boosts_left: u8,
    pub tower_boost_active_s: f32,
    pub tower_boost_cooldown_s: f32,
    pub bloon_boosts_left: u8,
    pub bloon_boost_active_s: f32,
    pub bloon_boost_cooldown_s: f32,
    pub spikes_left: u8,
    pub spikes_cooldown_s: f32,
    pub sabo_remaining_s: f32,
    pub target_toggle_cd_s: f32,
    pub ace_path_toggle_cd_s: f32,
    pub next_entity_id: u32,
    pub next_ai_lane: u8,
    pub next_sent_lane: u8,
    pub total_pops: u64,
    pub total_sent_cost: f32,
    pub round_clear_timer_s: f32,
    pub cobra_count: u8,
    /// Monotonic counter incremented when the first bloon of each opponent-sent group spawns on track.
    #[serde(default)]
    pub sent_groups_spawned: u32,
    /// Rolling history `(time_s, visible_sell_val)` of this player's sold Banana Farms (pruned > 10.0s).
    #[serde(default)]
    pub farm_sells_history: Vec<(f32, f32)>,
    /// Rolling history `(time_s, send_cost)` of opponent-sent groups visibly spawned onto this player's track (pruned > 10.0s).
    #[serde(default)]
    pub sent_groups_history: Vec<(f32, f32)>,
    /// Cumulative visible eco delta from all opponent-sent groups visibly spawned onto this player's track.
    #[serde(default)]
    pub cum_visible_eco_gain: f32,
}

impl PlayerState {
    pub fn new(cfg: &GameConfig) -> Self {
        debug_assert!(cfg.sends.len() <= 24);
        Self {
            cash: cfg.rounds.starting_cash,
            eco: cfg.rounds.starting_eco,
            lives: cfg.rounds.starting_lives,
            towers: Vec::with_capacity(8),
            slot_to_vec_idx: [u8::MAX; 24],
            bloons: Vec::with_capacity(16),
            bloon_statuses: BloonStatusTable::new(),
            projectiles: Vec::with_capacity(8),
            proj_hits: Vec::with_capacity(8),
            hit_id_arena: HitIdArena::new(),
            spike_piles: Vec::new(),
            send_cooldowns: [0.0; 24],
            active_send_cd_mask: 0,
            towers_version: 0,
            towers_obs_version: 0,
            incoming_sends: Vec::new(),
            tower_boosts_left: cfg.towers.boosts.starting_tower_boosts,
            tower_boost_active_s: 0.0,
            tower_boost_cooldown_s: cfg.towers.boosts.tower_boost_initial_cooldown_s,
            bloon_boosts_left: cfg.towers.boosts.starting_bloon_boosts,
            bloon_boost_active_s: 0.0,
            bloon_boost_cooldown_s: 0.0,
            spikes_left: cfg.towers.boosts.starting_spikes,
            spikes_cooldown_s: 0.0,
            sabo_remaining_s: 0.0,
            target_toggle_cd_s: 0.0,
            ace_path_toggle_cd_s: 0.0,
            next_entity_id: 1,
            next_ai_lane: 0,
            next_sent_lane: 0,
            total_pops: 0,
            total_sent_cost: 0.0,
            round_clear_timer_s: 0.0,
            cobra_count: 0,
            sent_groups_spawned: 0,
            farm_sells_history: Vec::new(),
            sent_groups_history: Vec::new(),
            cum_visible_eco_gain: 0.0,
        }
    }

    /// Resets player state in-place, preserving Vec capacities for zero-alloc RL resets.
    pub fn reset(&mut self, cfg: &GameConfig) {
        self.cash = cfg.rounds.starting_cash;
        self.eco = cfg.rounds.starting_eco;
        self.lives = cfg.rounds.starting_lives;
        self.towers.clear();
        self.slot_to_vec_idx = [u8::MAX; 24];
        self.bloons.clear();
        self.bloon_statuses.clear();
        self.projectiles.clear();
        self.proj_hits.clear();
        self.hit_id_arena.reset();
        self.spike_piles.clear();
        // Trim oversized buffers from late-game R18-R32 spikes so 6144 parallel envs stay L3-resident!
        if self.towers.capacity() > 24 {
            self.towers.shrink_to(12);
        }
        if self.bloons.capacity() > 64 {
            self.bloons.shrink_to(16);
        }
        if self.projectiles.capacity() > 32 {
            self.projectiles.shrink_to(8);
        }
        if self.proj_hits.capacity() > 32 {
            self.proj_hits.shrink_to(8);
        }
        self.send_cooldowns = [0.0; 24];
        self.active_send_cd_mask = 0;
        self.towers_version = self.towers_version.wrapping_add(1);
        self.towers_obs_version = self.towers_obs_version.wrapping_add(1);
        self.incoming_sends.clear();
        self.tower_boosts_left = cfg.towers.boosts.starting_tower_boosts;
        self.tower_boost_active_s = 0.0;
        self.tower_boost_cooldown_s = cfg.towers.boosts.tower_boost_initial_cooldown_s;
        self.bloon_boosts_left = cfg.towers.boosts.starting_bloon_boosts;
        self.bloon_boost_active_s = 0.0;
        self.bloon_boost_cooldown_s = 0.0;
        self.spikes_left = cfg.towers.boosts.starting_spikes;
        self.spikes_cooldown_s = 0.0;
        self.sabo_remaining_s = 0.0;
        self.target_toggle_cd_s = 0.0;
        self.ace_path_toggle_cd_s = 0.0;
        self.next_entity_id = 1;
        self.next_ai_lane = 0;
        self.next_sent_lane = 0;
        self.total_pops = 0;
        self.total_sent_cost = 0.0;
        self.round_clear_timer_s = 0.0;
        self.cobra_count = 0;
        self.sent_groups_spawned = 0;
        self.farm_sells_history.clear();
        if self.farm_sells_history.capacity() > 32 {
            self.farm_sells_history.shrink_to(8);
        }
        self.sent_groups_history.clear();
        if self.sent_groups_history.capacity() > 32 {
            self.sent_groups_history.shrink_to(8);
        }
        self.cum_visible_eco_gain = 0.0;
    }

    #[inline(always)]
    pub fn has_active_send_cooldown(&self) -> bool {
        self.active_send_cd_mask != 0
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.wrapping_add(1).max(1);
        id
    }

    /// Inserts a tower into contiguous `self.towers` and assigns the lowest free `obs_slot` in `0..24`
    /// (or `u8::MAX` if all 24 obs slots are occupied). Maintains `slot_to_vec_idx` in O(1).
    #[inline]
    pub fn push_tower(&mut self, mut tower: Tower) -> usize {
        let vec_idx = self.towers.len();
        if let Some(slot) = self.slot_to_vec_idx.iter().position(|&idx| idx == u8::MAX) {
            tower.obs_slot = slot as u8;
            if vec_idx < 255 {
                self.slot_to_vec_idx[slot] = vec_idx as u8;
            }
        } else {
            tower.obs_slot = u8::MAX;
        }
        self.towers.push(tower);
        vec_idx
    }

    /// Removes the tower at `vec_idx` via `swap_remove`, freeing its `obs_slot` and updating the
    /// moved tail tower's `slot_to_vec_idx` entry in O(1) so NO surviving tower ever teleports slots!
    /// If any overflow tower (`obs_slot == u8::MAX`) exists, promotes the first one into the freed slot.
    #[inline]
    pub fn swap_remove_tower(&mut self, vec_idx: usize) -> Tower {
        let removed = self.towers.swap_remove(vec_idx);
        let freed_slot = if (removed.obs_slot as usize) < 24 {
            let s = removed.obs_slot as usize;
            self.slot_to_vec_idx[s] = u8::MAX;
            Some(s)
        } else {
            None
        };
        if vec_idx < self.towers.len() {
            let moved_slot = self.towers[vec_idx].obs_slot;
            if (moved_slot as usize) < 24 && vec_idx < 255 {
                self.slot_to_vec_idx[moved_slot as usize] = vec_idx as u8;
            }
        }
        if let Some(slot) = freed_slot {
            if let Some((ov_idx, ov_t)) = self
                .towers
                .iter_mut()
                .enumerate()
                .find(|(i, t)| *i < 255 && t.obs_slot == u8::MAX)
            {
                ov_t.obs_slot = slot as u8;
                self.slot_to_vec_idx[slot] = ov_idx as u8;
            }
        }
        removed
    }

    /// Looks up a tower by its stable `obs_slot` in `0..24` in O(1).
    #[inline]
    pub fn tower_by_slot(&self, slot: usize) -> Option<&Tower> {
        if slot >= 24 {
            return None;
        }
        let raw = self.slot_to_vec_idx[slot];
        if raw == u8::MAX {
            return None;
        }
        self.towers.get(raw as usize)
    }

    /// Mutable lookup of a tower by its stable `obs_slot` in `0..24` in O(1).
    #[inline]
    pub fn tower_by_slot_mut(&mut self, slot: usize) -> Option<&mut Tower> {
        if slot >= 24 {
            return None;
        }
        let raw = self.slot_to_vec_idx[slot];
        if raw == u8::MAX {
            return None;
        }
        self.towers.get_mut(raw as usize)
    }

    pub fn can_place_tower(&self, kind: TowerKind, x: f32, y: f32, map: &OffsideMap, cfg: &GameConfig) -> bool {
        let r = Tower::footprint_radius(kind, &cfg.towers);
        let static_ok = if kind.is_water_tower() {
            map.can_place_water_static(x, y, r)
        } else {
            map.can_place_static(x, y, r)
        };
        if !static_ok {
            return false;
        }
        for other in &self.towers {
            let min_dist = r + other.my_footprint(&cfg.towers);
            let dx = x - other.x;
            let dy = y - other.y;
            if dx * dx + dy * dy < min_dist * min_dist {
                return false;
            }
        }
        true
    }

    pub fn total_net_worth(&self, cfg: &GameConfig) -> f32 {
        let tower_val: f32 = self.towers.iter().map(|t| t.sell_value(&cfg.towers)).sum();
        self.cash + tower_val
    }
}

const MAX_INLINE_WAVES: usize = 8;

#[derive(Debug, Clone)]
pub struct MatchState {
    pub config: Arc<GameConfig>,
    pub map: Arc<OffsideMap>,
    pub players: [PlayerState; 2],
    pub tick: u64,
    pub time_s: f32,
    /// Countdown before Round 1 begins (8.0s in BTDB1; 0.0 for mid-game drills).
    pub pregame_remaining_s: f32,
    pub round: u32,
    round_spec_idx: Option<usize>,
    freeplay_round_spec: Option<RoundSpec>,
    pub round_elapsed_s: f32,
    pub round_all_spawned: bool,
    pub stall_timer_s: f32,
    pub eco_timer_s: f32,
    wave_cursors: [u16; MAX_INLINE_WAVES],
    pub winner: Option<Winner>,
}

/// Complete serializable snapshot of `MatchState` (excluding shared immutable `config` and `map`)
/// for exact fork/restore rollouts (e.g., 10k-fork critic audit & MCTS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchStateSnapshot {
    pub players: [PlayerState; 2],
    pub tick: u64,
    pub time_s: f32,
    pub pregame_remaining_s: f32,
    pub round: u32,
    pub round_spec_idx: Option<usize>,
    pub freeplay_round_spec: Option<RoundSpec>,
    pub round_elapsed_s: f32,
    pub round_all_spawned: bool,
    pub stall_timer_s: f32,
    pub eco_timer_s: f32,
    pub wave_cursors: [u16; MAX_INLINE_WAVES],
    pub winner: Option<Winner>,
}

impl MatchStateSnapshot {
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize MatchStateSnapshot: {e}"))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("deserialize MatchStateSnapshot: {e}"))
    }
}

impl MatchState {
    /// Captures an exact, deterministic snapshot of all mutable match state.
    pub fn snapshot(&self) -> MatchStateSnapshot {
        MatchStateSnapshot {
            players: self.players.clone(),
            tick: self.tick,
            time_s: self.time_s,
            pregame_remaining_s: self.pregame_remaining_s,
            round: self.round,
            round_spec_idx: self.round_spec_idx,
            freeplay_round_spec: self.freeplay_round_spec.clone(),
            round_elapsed_s: self.round_elapsed_s,
            round_all_spawned: self.round_all_spawned,
            stall_timer_s: self.stall_timer_s,
            eco_timer_s: self.eco_timer_s,
            wave_cursors: self.wave_cursors,
            winner: self.winner,
        }
    }

    /// Restores all mutable match state bit-for-bit from `snap`.
    pub fn restore(&mut self, snap: &MatchStateSnapshot) {
        self.players = snap.players.clone();
        for p in &mut self.players {
            if !p.towers.is_empty() && p.slot_to_vec_idx.iter().all(|&v| v == u8::MAX) {
                p.slot_to_vec_idx = [u8::MAX; 24];
                for (i, t) in p.towers.iter_mut().enumerate() {
                    if i < 24 {
                        t.obs_slot = i as u8;
                        p.slot_to_vec_idx[i] = i as u8;
                    } else {
                        t.obs_slot = u8::MAX;
                    }
                }
            }
        }
        self.tick = snap.tick;
        self.time_s = snap.time_s;
        self.pregame_remaining_s = snap.pregame_remaining_s;
        self.round = snap.round;
        self.round_spec_idx = snap.round_spec_idx;
        self.freeplay_round_spec = snap.freeplay_round_spec.clone();
        self.round_elapsed_s = snap.round_elapsed_s;
        self.round_all_spawned = snap.round_all_spawned;
        self.stall_timer_s = snap.stall_timer_s;
        self.eco_timer_s = snap.eco_timer_s;
        self.wave_cursors = snap.wave_cursors;
        self.winner = snap.winner;
    }

    #[inline(always)]
    fn current_round_spec_ref(&self) -> &RoundSpec {
        if let Some(idx) = self.round_spec_idx {
            &self.config.rounds.rounds[idx]
        } else {
            self.freeplay_round_spec.as_ref().expect("freeplay round spec")
        }
    }

    #[inline]
    fn load_round_spec(&mut self, round: u32) {
        if let Some(idx) = self.config.rounds.get_scripted_round_idx(round) {
            self.round_spec_idx = Some(idx);
            self.freeplay_round_spec = None;
        } else {
            self.round_spec_idx = None;
            self.freeplay_round_spec = Some(self.config.rounds.round_spec(round));
        }
        self.wave_cursors = [0; MAX_INLINE_WAVES];
    }

    pub fn new(config: Arc<GameConfig>, map: Arc<OffsideMap>) -> Self {
        Self::new_at_round(config, map, 1)
    }

    /// Starts a match at `start_round` (1 for normal match, or 11 / 17 / 21 for mid-game RL drills
    /// seeded with symmetric competitive Offside DFA boards & cash so agents learn R13/R18/R22 micro fast!).
    pub fn new_at_round(config: Arc<GameConfig>, map: Arc<OffsideMap>, start_round: u32) -> Self {
        let mut st = Self {
            players: [PlayerState::new(&config), PlayerState::new(&config)],
            eco_timer_s: config.rounds.eco_interval_s,
            round_spec_idx: None,
            freeplay_round_spec: None,
            wave_cursors: [0; MAX_INLINE_WAVES],
            config,
            map,
            tick: 0,
            time_s: 0.0,
            pregame_remaining_s: 0.0,
            round: 1,
            round_elapsed_s: 0.0,
            round_all_spawned: false,
            stall_timer_s: 0.0,
            winner: None,
        };
        st.reset_at_round(start_round);
        st
    }

    /// Swaps the active map and resets match state in-place to `start_round` (zero Vec re-alloc!).
    pub fn reset_with_map(&mut self, map: Arc<OffsideMap>, start_round: u32) {
        self.map = map;
        self.reset_at_round(start_round);
    }

    /// Resets match state in-place to `start_round`, reusing allocated Vec buffers.
    pub fn reset_at_round(&mut self, start_round: u32) {
        let round = start_round.max(1);
        self.round = round;
        self.load_round_spec(round);
        self.players[0].reset(&self.config);
        self.players[1].reset(&self.config);
        self.tick = 0;
        self.time_s = 0.0;
        self.eco_timer_s = self.config.rounds.eco_interval_s;
        self.round_elapsed_s = 0.0;
        self.round_all_spawned = false;
        self.stall_timer_s = 0.0;
        self.winner = None;
        self.pregame_remaining_s = if round == 1 {
            self.config.rounds.pregame_duration_s
        } else {
            0.0
        };

        // Seed realistic symmetric DFA mid-game boards for drill starts using this map's tactical zones
        if round >= 11 {
            let config = &self.config;
            let tz = &self.map.tactical_zones;
            for p in &mut self.players {
                p.tower_boost_cooldown_s = 0.0; // Mid-game drills start past initial 20s cooldown
            }
            let (base_cash, base_eco, target_plantations, add_jugg, add_ods) = match round {
                11..=15 => (2200.0, 420.0, 3usize, false, false),
                16..=19 => (4500.0, 620.0, 4usize, true, false),
                _ => (9500.0, 850.0, 5usize, true, true),
            };
            // Pick up to 2 highest-coverage valid Dart zones for Trip Dart + Juggernaut (stack-only, zero heap alloc!)
            let mut valid_darts = [(0usize, 0.0_f32); crate::map::NUM_DART_ZONES];
            let mut n_valid_darts = 0usize;
            for i in 0..tz.dart_valid.len() {
                if tz.dart_valid[i] {
                    valid_darts[n_valid_darts] = (i, tz.zone_feats[i][3] + tz.zone_feats[i][4]);
                    n_valid_darts += 1;
                }
            }
            valid_darts[..n_valid_darts].sort_by(|a, b| b.1.total_cmp(&a.1));
            let d0_pos = if n_valid_darts > 0 {
                tz.dart_zones[valid_darts[0].0]
            } else {
                [294.0, 256.0]
            };
            let jug_pos = if n_valid_darts >= 2 {
                tz.dart_zones[valid_darts[1].0]
            } else {
                d0_pos
            };
            let ace_pos = (0..tz.ace_valid.len())
                .find(|&i| tz.ace_valid[i])
                .map(|i| tz.ace_zones[i]);
            let mut valid_farms = [[0.0_f32; 2]; crate::map::NUM_FARM_SLOTS];
            let mut n_valid_farms = 0usize;
            for i in 0..tz.farm_valid.len() {
                if tz.farm_valid[i] {
                    valid_farms[n_valid_farms] = tz.farm_slots[i];
                    n_valid_farms += 1;
                }
            }
            let n_plantations = target_plantations.min(n_valid_farms);
            let missing_farms = target_plantations.saturating_sub(n_plantations) as f32;
            let cash = base_cash + missing_farms * 1200.0;
            let eco = base_eco + missing_farms * 140.0;

            for p in &mut self.players {
                p.cash = cash;
                p.eco = eco;
                // Opening 2-3 Trip Dart on prime map spot
                let id = p.alloc_id();
                let mut d0 = Tower::new(id, TowerKind::DartMonkey, d0_pos[0], d0_pos[1], &config.towers);
                d0.path1 = 2;
                d0.path2 = 3;
                d0.total_invested = 1050.0;
                p.push_tower(d0);

                // Banana Plantations (2-0 / 3-0) in legal map farm slots
                for &[fx, fy] in valid_farms[..n_plantations].iter() {
                    let fid = p.alloc_id();
                    let mut f = Tower::new(fid, TowerKind::BananaFarm, fx, fy, &config.towers);
                    f.path1 = if round >= 20 { 3 } else { 2 };
                    f.total_invested = if round >= 20 { 6100.0 } else { 2900.0 };
                    p.push_tower(f);
                }

                if add_jugg && n_valid_darts >= 2 {
                    let jid = p.alloc_id();
                    let mut j = Tower::new(jid, TowerKind::DartMonkey, jug_pos[0], jug_pos[1], &config.towers);
                    j.path1 = 4;
                    j.path2 = 2;
                    j.target_mode = TargetMode::Last;
                    j.total_invested = 2720.0;
                    p.push_tower(j);
                }

                if add_ods {
                    if let Some([ax, ay]) = ace_pos {
                        let aid = p.alloc_id();
                        let mut a = Tower::new(aid, TowerKind::MonkeyAce, ax, ay, &config.towers);
                        a.path1 = 2;
                        a.path2 = 3;
                        a.total_invested = 5700.0;
                        p.push_tower(a);
                    }
                }
            }
        }
    }

    pub fn is_done(&self) -> bool {
        self.winner.is_some()
    }

    /// Swaps Player 0 and Player 1 cleanly in-place (including all towers, bloons, rolling
    /// sell/send event histories, cumulative visible eco gain, and `winner`) so seat mirroring
    /// has exact `0.000000` skew across all observations.
    pub fn mirror_players(&mut self) {
        self.players.swap(0, 1);
        self.winner = self.winner.map(|w| match w {
            Winner::Player0 => Winner::Player1,
            Winner::Player1 => Winner::Player0,
            Winner::Draw => Winner::Draw,
        });
    }

    pub fn apply_action(&mut self, player_idx: usize, action: Action) -> ActionResult {
        if self.winner.is_some() {
            return ActionResult::RejectedInvalid;
        }
        match action {
            Action::Noop => ActionResult::Applied,
            Action::Place { kind, x, y } => {
                let cost = Tower::base_cost(kind, &self.config.towers);
                let p = &mut self.players[player_idx];
                if p.cash + 1e-4 < cost {
                    return ActionResult::RejectedInsufficientCash;
                }
                if !p.can_place_tower(kind, x, y, &self.map, &self.config) {
                    return ActionResult::RejectedPlacementBlocked;
                }
                p.cash -= cost;
                let id = p.alloc_id();
                let mut tower = Tower::new(id, kind, x, y, &self.config.towers);
                if kind == TowerKind::MonkeyAce {
                    // Deterministic splitmix64 phase/timer jitter so the GRU cannot memorize fixed
                    // pineapple drop spots along the flight path (still bit-exact across SIMD/scalar).
                    let mut z = (self.tick as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ ((player_idx as u64) << 48)
                        ^ ((id as u64) << 32)
                        ^ (x.to_bits() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        ^ (y.to_bits() as u64);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    let u0 = ((z & 0xFFFF_FFFF) as f32) / (u32::MAX as f32);
                    let u1 = (((z >> 32) & 0xFFFF_FFFF) as f32) / (u32::MAX as f32);
                    let phase = u0 * std::f32::consts::TAU;
                    let (ps, pc) = phase.sin_cos();
                    let r = self.config.towers.monkey_ace.circle_radius;
                    tower.flight_phase = phase;
                    tower.phase_cos = pc;
                    tower.phase_sin = ps;
                    tower.plane_x = x + r * pc;
                    tower.plane_y = y + r * ps;
                    tower.plane_dx = ps;
                    tower.plane_dy = -pc;
                    tower.pineapple_timer = u1 * self.config.towers.monkey_ace.pineapple_interval_s;
                }
                if kind == TowerKind::BananaFarm
                    && self.pregame_remaining_s <= 0.0
                    && self.round > 0
                    && self.round_elapsed_s > 0.0
                {
                    // Authentic BTDB1 rule: a Banana Farm placed mid-round only emits bunches
                    // scheduled AFTER placement — never retroactive bunches from earlier in the round!
                    let round_duration = self.current_round_spec_ref().spawn_end_s.max(8.0);
                    let round_frac = (self.round_elapsed_s / round_duration).clamp(0.0, 1.0);
                    let total_bunches = self.config.towers.banana_farm.bunches_per_round[0];
                    tower.bunches_emitted_this_round =
                        ((round_frac * total_bunches as f32).ceil() as u8).min(total_bunches);
                }
                self.players[player_idx].push_tower(tower);
                if kind == TowerKind::Cobra {
                    self.players[player_idx].cobra_count = self.players[player_idx].cobra_count.saturating_add(1);
                }
                self.players[player_idx].towers_version =
                    self.players[player_idx].towers_version.wrapping_add(1);
                self.players[player_idx].towers_obs_version =
                    self.players[player_idx].towers_obs_version.wrapping_add(1);
                if kind == TowerKind::MonkeyVillage
                    || kind == TowerKind::MonkeySub
                    || self.players[player_idx]
                        .towers
                        .iter()
                        .any(|t| t.kind == TowerKind::MonkeyVillage || (t.kind == TowerKind::MonkeySub && t.path1 >= 4))
                {
                    extra_towers::recompute_support_auras(
                        &mut self.players[player_idx].towers,
                        &self.config.towers,
                    );
                }
                ActionResult::Applied
            }
            Action::Upgrade { tower_id, path } => {
                let p = &mut self.players[player_idx];
                let Some(t_idx) = p.towers.iter().position(|t| t.id == tower_id) else {
                    return ActionResult::RejectedInvalid;
                };
                let Some(cost) = p.towers[t_idx].upgrade_cost(path, &self.config.towers) else {
                    return ActionResult::RejectedInvalid;
                };
                if p.cash + 1e-4 < cost {
                    return ActionResult::RejectedInsufficientCash;
                }
                p.cash -= cost;
                let upgraded_kind = p.towers[t_idx].kind;
                let was_bank = upgraded_kind == TowerKind::BananaFarm && p.towers[t_idx].path2 == 3;
                p.towers[t_idx].apply_upgrade(path, cost, &self.config.towers);
                p.towers_obs_version = p.towers_obs_version.wrapping_add(1);
                if upgraded_kind == TowerKind::MonkeyVillage || upgraded_kind == TowerKind::MonkeySub {
                    extra_towers::recompute_support_auras(&mut p.towers, &self.config.towers);
                }
                if self.pregame_remaining_s <= 0.0 && self.round > 0 && self.round_elapsed_s > 0.0 {
                    let round_duration = self.current_round_spec_ref().spawn_end_s.max(8.0);
                    let round_frac = (self.round_elapsed_s / round_duration).clamp(0.0, 1.0);
                    let t = &mut self.players[player_idx].towers[t_idx];
                    if t.kind == TowerKind::BananaFarm {
                        if path == 0 && !t.is_bank() {
                            let new_tot =
                                self.config.towers.banana_farm.bunches_per_round[t.path1 as usize];
                            let elapsed_bunches =
                                ((round_frac * new_tot as f32).ceil() as u8).min(new_tot);
                            t.bunches_emitted_this_round =
                                t.bunches_emitted_this_round.max(elapsed_bunches);
                        } else if !was_bank && path == 1 && t.path2 == 3 && self.round_elapsed_s > 0.5 {
                            // Bloons Wiki BTDB1 rule: x-2 -> x-3 Monkey Bank gives no deposit on the partial round it is upgraded.
                            t.bunches_emitted_this_round = 255;
                        } else if was_bank && path == 1 && t.path2 == 4 && self.round_elapsed_s > 0.5 {
                            // Mature x-3 Bank upgraded to x-4 BIA mid-round: keep x-3 Bank payout for this partial round,
                            // skipping only the extra BIA eco & BIA interest boost (unless already marked 255 from x-2 -> x-3 this round).
                            if t.bunches_emitted_this_round != 255 {
                                t.bunches_emitted_this_round = 254;
                            }
                        }
                    }
                }
                ActionResult::Applied
            }
            Action::Sell { tower_id } => {
                let time_s = self.time_s;
                let p = &mut self.players[player_idx];
                let Some(t_idx) = p.towers.iter().position(|t| t.id == tower_id) else {
                    return ActionResult::RejectedInvalid;
                };
                let sold_kind = p.towers[t_idx].kind;
                let val = p.towers[t_idx].sell_value(&self.config.towers);
                let vis_val = p.towers[t_idx].visible_sell_value(&self.config.towers);
                p.swap_remove_tower(t_idx);
                if sold_kind == TowerKind::BananaFarm {
                    p.farm_sells_history.push((time_s, vis_val));
                } else if sold_kind == TowerKind::Cobra {
                    p.cobra_count = p.cobra_count.saturating_sub(1);
                }
                p.towers_version = p.towers_version.wrapping_add(1);
                p.towers_obs_version = p.towers_obs_version.wrapping_add(1);
                if sold_kind == TowerKind::MonkeyVillage || sold_kind == TowerKind::MonkeySub {
                    extra_towers::recompute_support_auras(&mut p.towers, &self.config.towers);
                }
                p.cash += val;
                ActionResult::Applied
            }
            Action::SetTarget { tower_id, mode } => {
                let p = &mut self.players[player_idx];
                let Some(t) = p.towers.iter_mut().find(|t| t.id == tower_id) else {
                    return ActionResult::RejectedInvalid;
                };
                if t.target_cd_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                t.target_mode = mode;
                t.target_cd_s = 0.0;
                p.target_toggle_cd_s = 0.0;
                p.towers_obs_version = p.towers_obs_version.wrapping_add(1);
                ActionResult::Applied
            }
            Action::SetAcePath { tower_id, path } => {
                let p = &mut self.players[player_idx];
                let Some(t) = p.towers.iter_mut().find(|t| t.id == tower_id) else {
                    return ActionResult::RejectedInvalid;
                };
                if t.kind != TowerKind::MonkeyAce {
                    return ActionResult::RejectedInvalid;
                }
                if t.ace_path_cd_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                t.set_ace_path(path);
                t.ace_path_cd_s = self.config.towers.monkey_ace.path_switch_cooldown_s;
                ActionResult::Applied
            }
            Action::CollectBank { tower_id } => {
                let p = &mut self.players[player_idx];
                let Some(t) = p.towers.iter_mut().find(|t| t.id == tower_id) else {
                    return ActionResult::RejectedInvalid;
                };
                if !t.is_bank() || t.bank_balance <= 0.0 {
                    return ActionResult::RejectedInvalid;
                }
                p.cash += t.bank_balance;
                t.bank_balance = 0.0;
                p.towers_obs_version = p.towers_obs_version.wrapping_add(1);
                ActionResult::Applied
            }
            Action::ActivateAbility { tower_id } => {
                let res = self.activate_ability(player_idx, tower_id);
                if matches!(res, ActionResult::Applied) {
                    self.players[player_idx].towers_obs_version =
                        self.players[player_idx].towers_obs_version.wrapping_add(1);
                }
                res
            }
            Action::SendBloon { send_idx } => {
                if self.pregame_remaining_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let Some(spec) = self.config.sends.get(send_idx) else {
                    return ActionResult::RejectedInvalid;
                };
                let offensive_push_bonus = if self.players[player_idx].cobra_count > 0 {
                    self.players[player_idx]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::Cobra && t.path1 >= 4)
                        .count()
                        .min(3) as u32
                } else {
                    0
                };
                if !spec.is_available(self.round + offensive_push_bonus) {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let opp_idx = 1 - player_idx;
                if self.players[opp_idx].incoming_sends.len() >= MAX_SEND_QUEUE {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let sender = &mut self.players[player_idx];
                if sender.send_cooldowns[send_idx] > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                if sender.cash + 1e-4 < spec.cost {
                    return ActionResult::RejectedInsufficientCash;
                }
                sender.cash -= spec.cost;
                sender.eco = (sender.eco + spec.eco_delta).max(0.0);
                // Long-cooldown single blimps (MOAB/BFB/ZOMG, cd >= 5s) keep a dedicated per-send cooldown;
                // all eco/rush sends (including Spaced Pinks/Blacks/Whites/Leads) queue up to 5 slots sequentially in the FIFO queue!
                if spec.cooldown_s >= 5.0 {
                    sender.send_cooldowns[send_idx] = spec.cooldown_s;
                    if send_idx < 32 {
                        sender.active_send_cd_mask |= 1u32 << send_idx;
                    }
                }
                sender.total_sent_cost += spec.cost;

                let load_s = spec.cooldown_s.max((spec.count as f32) * spec.spacing_s);
                self.players[opp_idx].incoming_sends.push(PendingSend {
                    bloon: spec.bloon,
                    camo: spec.camo,
                    regrow: spec.regrow,
                    remaining: spec.count,
                    spacing_s: spec.spacing_s,
                    timer_s: 0.0,
                    load_remaining_s: load_s,
                    started: false,
                    send_cost: spec.cost,
                    eco_delta: spec.eco_delta,
                });
                ActionResult::Applied
            }
            Action::TowerBoost => {
                if self.pregame_remaining_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let bcfg = &self.config.towers.boosts;
                let p = &mut self.players[player_idx];
                if p.tower_boosts_left == 0 || p.tower_boost_cooldown_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let stim_red = if p.cobra_count > 0 {
                    let stim_cnt = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::Cobra && t.path1 >= 3)
                        .count() as f32;
                    stim_cnt * self.config.towers.extra.cobra.monkey_stim_cd_reduce_s
                } else {
                    0.0
                };
                p.tower_boosts_left -= 1;
                p.tower_boost_active_s = bcfg.tower_boost_duration_s;
                p.tower_boost_cooldown_s = (bcfg.tower_boost_cooldown_s - stim_red).max(15.0);
                // Authentic BTDB1 v6.5+ 4.0s global power cooldown floor across TowerBoost / BloonBoost / RoadSpikes
                p.bloon_boost_cooldown_s = p.bloon_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.spikes_cooldown_s = p.spikes_cooldown_s.max(bcfg.spikes_cooldown_s);
                ActionResult::Applied
            }
            Action::BloonBoost => {
                // In BTDB1 Assault Mode, Bloon Boost is locked during Pregame & Round 1
                if self.pregame_remaining_s > 0.0 || self.round < 2 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let bcfg = &self.config.towers.boosts;
                let p = &mut self.players[player_idx];
                if p.bloon_boosts_left == 0 || p.bloon_boost_cooldown_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let fin_red = if p.cobra_count > 0 {
                    let fin_cnt = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::Cobra && t.path2 >= 3)
                        .count() as f32;
                    fin_cnt * self.config.towers.extra.cobra.finish_him_cd_reduce_s
                } else {
                    0.0
                };
                p.bloon_boosts_left -= 1;
                p.bloon_boost_active_s = bcfg.bloon_boost_duration_s;
                p.bloon_boost_cooldown_s = (bcfg.bloon_boost_cooldown_s - fin_red).max(10.0);
                p.tower_boost_cooldown_s = p.tower_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.spikes_cooldown_s = p.spikes_cooldown_s.max(bcfg.spikes_cooldown_s);
                ActionResult::Applied
            }
            Action::PlaceSpikes { track_frac } => {
                if self.pregame_remaining_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let bcfg = &self.config.towers.boosts;
                let p = &mut self.players[player_idx];
                if p.spikes_left == 0 || p.spikes_cooldown_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let frac = track_frac.clamp(0.05, 0.98);
                let dist = frac * self.map.sent_path.total_length;
                let (x, y) = self.map.sent_path.sample_pos(dist);
                p.spikes_left -= 1;
                p.spikes_cooldown_s = bcfg.spikes_cooldown_s;
                p.tower_boost_cooldown_s = p.tower_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.bloon_boost_cooldown_s = p.bloon_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.spike_piles.push(RoadSpikePile {
                    x,
                    y,
                    dist,
                    pierce_left: bcfg.spikes_pierce,
                    rounds_left: bcfg.spikes_max_rounds,
                    dmg_type: DamageType::Shatter,
                    ceramic_bonus: 0,
                    moab_bonus: 0,
                    is_mine: false,
                });
                ActionResult::Applied
            }
            Action::PlaceSpikesAi { track_frac } => {
                if self.pregame_remaining_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let bcfg = &self.config.towers.boosts;
                let p = &mut self.players[player_idx];
                if p.spikes_left == 0 || p.spikes_cooldown_s > 0.0 {
                    return ActionResult::RejectedCooldownOrUnavailable;
                }
                let frac = track_frac.clamp(0.05, 0.98);
                let dist = frac * self.map.ai_path.total_length;
                let (x, y) = self.map.ai_path.sample_pos(dist);
                p.spikes_left -= 1;
                p.spikes_cooldown_s = bcfg.spikes_cooldown_s;
                p.tower_boost_cooldown_s = p.tower_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.bloon_boost_cooldown_s = p.bloon_boost_cooldown_s.max(bcfg.spikes_cooldown_s);
                p.spike_piles.push(RoadSpikePile {
                    x,
                    y,
                    dist,
                    pierce_left: bcfg.spikes_pierce,
                    rounds_left: bcfg.spikes_max_rounds,
                    dmg_type: DamageType::Shatter,
                    ceramic_bonus: 0,
                    moab_bonus: 0,
                    is_mine: false,
                });
                ActionResult::Applied
            }
        }
    }

    fn activate_ability(&mut self, player_idx: usize, tower_id: u32) -> ActionResult {
        let p = &mut self.players[player_idx];
        let Some(t_idx) = p.towers.iter().position(|t| t.id == tower_id) else {
            return ActionResult::RejectedInvalid;
        };
        let t_kind = p.towers[t_idx].kind;
        if !p.towers[t_idx].has_activated_ability() {
            return ActionResult::RejectedInvalid;
        }
        if p.towers[t_idx].ability_cooldown > 0.0 {
            return ActionResult::RejectedCooldownOrUnavailable;
        }

        match t_kind {
            TowerKind::DartMonkey => {
                // Super Monkey Fan Club: transforms up to 10 nearest Dart Monkeys within radius
                let dcfg = &self.config.towers.dart_monkey;
                let ox = p.towers[t_idx].x;
                let oy = p.towers[t_idx].y;
                p.towers[t_idx].ability_cooldown = dcfg.smfc_ability_cooldown_s;

                let r_sq = dcfg.smfc_radius * dcfg.smfc_radius;
                let mut candidates: Vec<(usize, f32)> = p
                    .towers
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.kind == TowerKind::DartMonkey && t.path1 < 3)
                    .map(|(i, t)| {
                        let dx = t.x - ox;
                        let dy = t.y - oy;
                        (i, dx * dx + dy * dy)
                    })
                    .filter(|(_, d2)| *d2 <= r_sq)
                    .collect();
                candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
                for (i, _) in candidates.into_iter().take(dcfg.smfc_max_targets) {
                    p.towers[i].smfc_remaining_s = dcfg.smfc_duration_s;
                }
                ActionResult::Applied
            }
            TowerKind::MonkeyAce => {
                // Ground Zero: 700 Normal damage to every bloon on player's side
                let acfg = &self.config.towers.monkey_ace;
                p.towers[t_idx].ability_cooldown = acfg.gz_ability_cooldown_s;
                let gz_dmg = acfg.gz_damage;

                let mut spawned_children = Vec::new();
                let mut total_pops = 0u64;
                let mut total_cash = 0i32;
                let mut next_id = p.next_entity_id;

                let mut i = 0;
                while i < p.bloons.len() {
                    let (pops, cash, alive) = p.bloons[i].apply_damage(
                        gz_dmg,
                        DamageType::Normal,
                        0,
                        &self.config.bloons,
                        &self.map,
                        &mut next_id,
                        &mut spawned_children,
                        &mut p.bloon_statuses,
                    );
                    total_pops += pops as u64;
                    total_cash += cash;
                    if !alive {
                        p.bloons.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
                p.next_entity_id = next_id;
                p.bloons.extend(spawned_children);
                p.towers[t_idx].pops += total_pops;
                p.total_pops += total_pops;
                p.cash += total_cash as f32;
                ActionResult::Applied
            }
            TowerKind::BananaFarm => ActionResult::RejectedInvalid,
            TowerKind::Cobra => {
                // Misdirection (0-4): sends strongest bloon in range (incl. Camo, up to BFB, NOT ZOMG!) to opponent's track!
                let ccfg = &self.config.towers.extra.cobra;
                let (cx, cy) = (p.towers[t_idx].x, p.towers[t_idx].y);
                let r2 = p.towers[t_idx].range(&self.config.towers).powi(2);
                let target = p
                    .bloons
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| {
                        if b.kind == BloonKind::Zomg {
                            return false;
                        }
                        let dx = b.x - cx;
                        let dy = b.y - cy;
                        dx * dx + dy * dy <= r2
                    })
                    .max_by(|(_, a), (_, b)| {
                        (a.kind as u8)
                            .cmp(&(b.kind as u8))
                            .then_with(|| a.dist.total_cmp(&b.dist))
                    })
                    .map(|(i, _)| i);
                let Some(bi) = target else {
                    return ActionResult::RejectedCooldownOrUnavailable;
                };
                let cd_mult = p.towers[t_idx].village_cd_mult;
                p.towers[t_idx].ability_cooldown = ccfg.misdirection_cooldown_s * cd_mult;
                let removed = p.bloons.swap_remove(bi);
                let opp_idx = 1 - player_idx;
                let opp = &mut self.players[opp_idx];
                let new_id = opp.alloc_id();
                let mut sent_b = Bloon::spawn(
                    new_id,
                    removed.kind,
                    removed.original_kind,
                    0.0,
                    true,
                    removed.camo,
                    removed.regrow,
                    removed.spawn_round,
                    &self.config.bloons,
                    &self.map,
                );
                sent_b.hp = removed.hp;
                opp.bloons.push(sent_b);
                ActionResult::Applied
            }
            _ => extra_towers::activate_extra_ability(p, t_idx, &self.config, &self.map),
        }
    }

    /// Advances the entire 2-player match by exactly 1 tick (1/60 s).
    pub fn step(&mut self, p0_actions: &[Action], p1_actions: &[Action]) {
        SPATIAL_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            let SpatialScratch { grid, scratch_children } = &mut *s;
            self.step_inner(p0_actions, p1_actions, grid, scratch_children);
        });
    }

    /// Advances 1 tick using a caller-held `SpatialScratch` (eliminates per-tick TLS borrows in batch loops).
    #[inline]
    pub fn step_with_scratch(
        &mut self,
        p0_actions: &[Action],
        p1_actions: &[Action],
        scratch: &mut SpatialScratch,
    ) {
        self.step_inner(p0_actions, p1_actions, &mut scratch.grid, &mut scratch.scratch_children);
    }

    #[inline]
    fn step_inner(
        &mut self,
        p0_actions: &[Action],
        p1_actions: &[Action],
        grid: &mut SpatialGrid,
        scratch_children: &mut Vec<Bloon>,
    ) {
        if self.winner.is_some() {
            return;
        }

        for &a in p0_actions {
            self.apply_action(0, a);
        }
        for &a in p1_actions {
            self.apply_action(1, a);
        }

        self.tick += 1;
        self.time_s += DT;

        let in_pregame = self.pregame_remaining_s > 0.0;
        if in_pregame {
            self.pregame_remaining_s = (self.pregame_remaining_s - DT).max(0.0);
        } else {
            self.round_elapsed_s += DT;
            // 1. Spawn natural AI waves symmetrically onto both players' tracks
            self.step_natural_spawns();
        }

        // 2. Tick timers, incoming player sends, farms, Ace flight, towers, projectiles, and bloons
        let opp_bloon_boost_active = [
            self.players[1].bloon_boost_active_s > 0.0,
            self.players[0].bloon_boost_active_s > 0.0,
        ];
        self.step_player(0, opp_bloon_boost_active[0], grid, scratch_children);
        self.step_player(1, opp_bloon_boost_active[1], grid, scratch_children);

        // 2b. COBRA 0-2 Attrition life-drain (cross-player, skipped during pregame & zero-cost if no COBRA!)
        if !in_pregame && (self.players[0].cobra_count > 0 || self.players[1].cobra_count > 0) {
            let attr_int = self.config.towers.extra.cobra.attrition_interval_s;
            for p_idx in 0..2 {
                if self.players[p_idx].cobra_count == 0 {
                    continue;
                }
                let mut stolen = 0i32;
                for t in &mut self.players[p_idx].towers {
                    if t.kind == TowerKind::Cobra && t.path2 >= 2 {
                        t.tertiary_timer += DT;
                        if t.tertiary_timer >= attr_int {
                            t.tertiary_timer -= attr_int;
                            stolen += 1;
                        }
                    }
                }
                if stolen > 0 {
                    self.players[1 - p_idx].lives -= stolen;
                    self.players[p_idx].lives += stolen;
                }
            }
        }

        // 3. Eco payout every 6.0 seconds (including first tick at 00:06 during Pregame!)
        self.eco_timer_s -= DT;
        if self.eco_timer_s <= 0.0 {
            self.eco_timer_s += self.config.rounds.eco_interval_s;
            for p in &mut self.players {
                p.cash += p.eco;
            }
        }

        // 4. Round progression (authentic BTDB1 anti-stall / max-stall logic)
        if !in_pregame {
            self.step_round_progression();
        }

        // 5. Win/loss check
        self.check_winner();
    }

    fn step_natural_spawns(&mut self) {
        if self.round_all_spawned {
            return;
        }
        let waves_len = self.current_round_spec_ref().waves.len();
        let n_ai_lanes = self.map.num_ai_lanes().max(1) as u8;
        let opp_adj = [
            if self.players[1].cobra_count > 0 {
                self.players[1].towers.iter().filter(|t| t.kind == TowerKind::Cobra && t.path1 >= 2).count()
            } else {
                0
            },
            if self.players[0].cobra_count > 0 {
                self.players[0].towers.iter().filter(|t| t.kind == TowerKind::Cobra && t.path1 >= 2).count()
            } else {
                0
            },
        ];
        let mut all_done = true;
        for w_idx in 0..waves_len {
            let wave = self.current_round_spec_ref().waves[w_idx].clone();
            let spawned = &mut self.wave_cursors[w_idx];
            while *spawned < wave.count {
                let spawn_t = wave.start_s + (*spawned as f32) * wave.spacing_s;
                if self.round_elapsed_s + 1e-6 >= spawn_t {
                    *spawned += 1;
                    let spawn_ord = *spawned;
                    for (p_idx, p) in self.players.iter_mut().enumerate() {
                        let id = p.alloc_id();
                        let lane = p.next_ai_lane % n_ai_lanes;
                        p.next_ai_lane = p.next_ai_lane.wrapping_add(1);
                        let mut b_kind = wave.bloon;
                        let mut b_camo = wave.camo;
                        let mut b_regrow = wave.regrow;
                        if opp_adj[p_idx] > 0 {
                            let every = 6usize.saturating_sub(opp_adj[p_idx]).max(2) as u16;
                            if spawn_ord % every == 0 && !self.config.bloons.get(b_kind).is_moab {
                                // Authentic BTDB1 Bloon Adjustment: +1 layer (up to Ceramic) + Camo/Regrow!
                                b_kind = match b_kind {
                                    BloonKind::Red => BloonKind::Blue,
                                    BloonKind::Blue => BloonKind::Green,
                                    BloonKind::Green => BloonKind::Yellow,
                                    BloonKind::Yellow => BloonKind::Pink,
                                    BloonKind::Pink => BloonKind::Black,
                                    BloonKind::Black | BloonKind::White | BloonKind::Lead => BloonKind::Zebra,
                                    BloonKind::Zebra => BloonKind::Rainbow,
                                    BloonKind::Rainbow => BloonKind::Ceramic,
                                    other => other,
                                };
                                if self.round >= 12 {
                                    b_camo = true;
                                }
                                if (spawn_ord / every) % 2 == 0 {
                                    b_regrow = true;
                                }
                            }
                        }
                        let b = Bloon::spawn_on_lane(
                            id,
                            b_kind,
                            b_kind,
                            0.0,
                            false,
                            lane,
                            b_camo,
                            b_regrow,
                            self.round,
                            &self.config.bloons,
                            &self.map,
                        );
                        p.bloons.push(b);
                    }
                } else {
                    break;
                }
            }
            if *spawned < wave.count {
                all_done = false;
            }
        }
        self.round_all_spawned = all_done;
    }

    fn step_player(
        &mut self,
        p_idx: usize,
        sent_bloons_boosted: bool,
        grid: &mut SpatialGrid,
        scratch_children: &mut Vec<Bloon>,
    ) {
        let cfg = &self.config;
        let map = &self.map;
        let round = self.round;
        let time_s = self.time_s;
        let in_pregame = self.pregame_remaining_s > 0.0;
        let round_duration = self.current_round_spec_ref().spawn_end_s.max(8.0);
        let round_frac = (self.round_elapsed_s / round_duration).clamp(0.0, 1.0);

        let p = &mut self.players[p_idx];

        // Prune stale (>10.0s) screen-legal rolling event histories (zero-cost branch when empty)
        if !p.farm_sells_history.is_empty() {
            p.farm_sells_history.retain(|&(t, _)| time_s - t <= 10.0 + 1e-3);
        }
        if !p.sent_groups_history.is_empty() {
            p.sent_groups_history.retain(|&(t, _)| time_s - t <= 10.0 + 1e-3);
        }

        // Timers & cooldowns (bitmask skips 23-element scan when no long send cooldown is active)
        if p.active_send_cd_mask != 0 {
            let mut m = p.active_send_cd_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                let cd = &mut p.send_cooldowns[idx];
                let next = (*cd - DT).max(0.0);
                *cd = next;
                if next <= 0.0 {
                    p.active_send_cd_mask &= !(1u32 << idx);
                }
            }
        }
        if p.tower_boost_active_s > 0.0 {
            p.tower_boost_active_s = (p.tower_boost_active_s - DT).max(0.0);
        }
        if !in_pregame && p.tower_boost_cooldown_s > 0.0 {
            p.tower_boost_cooldown_s = (p.tower_boost_cooldown_s - DT).max(0.0);
        }
        if p.bloon_boost_active_s > 0.0 {
            p.bloon_boost_active_s = (p.bloon_boost_active_s - DT).max(0.0);
        }
        if p.bloon_boost_cooldown_s > 0.0 {
            p.bloon_boost_cooldown_s = (p.bloon_boost_cooldown_s - DT).max(0.0);
        }
        if p.spikes_cooldown_s > 0.0 {
            p.spikes_cooldown_s = (p.spikes_cooldown_s - DT).max(0.0);
        }
        if p.sabo_remaining_s > 0.0 {
            p.sabo_remaining_s = (p.sabo_remaining_s - DT).max(0.0);
        }
        if p.target_toggle_cd_s > 0.0 {
            p.target_toggle_cd_s = (p.target_toggle_cd_s - DT).max(0.0);
        }
        if p.ace_path_toggle_cd_s > 0.0 {
            p.ace_path_toggle_cd_s = (p.ace_path_toggle_cd_s - DT).max(0.0);
        }

        // Incoming player-sent bloon queue: single shared FIFO queue (only front item spawns/loads!)
        if let Some(front) = p.incoming_sends.first_mut() {
            front.timer_s -= DT;
            front.load_remaining_s = (front.load_remaining_s - DT).max(0.0);
            while front.remaining > 0 && front.timer_s <= 0.0 {
                if !front.started {
                    front.started = true;
                    p.sent_groups_spawned = p.sent_groups_spawned.wrapping_add(1);
                    p.sent_groups_history.push((time_s, front.send_cost));
                    p.cum_visible_eco_gain += front.eco_delta;
                }
                let bloon = front.bloon;
                let camo = front.camo;
                let regrow = front.regrow;
                let spacing = front.spacing_s;
                front.remaining -= 1;
                front.timer_s += spacing;
                let id = p.next_entity_id;
                p.next_entity_id = p.next_entity_id.wrapping_add(1).max(1);
                let n_sent_lanes = map.num_sent_lanes().max(1) as u8;
                let lane = p.next_sent_lane % n_sent_lanes;
                p.next_sent_lane = p.next_sent_lane.wrapping_add(1);
                let mut b = Bloon::spawn_on_lane(
                    id,
                    bloon,
                    bloon,
                    0.0,
                    true,
                    lane,
                    camo,
                    regrow,
                    round,
                    &cfg.bloons,
                    map,
                );
                b.boosted = sent_bloons_boosted;
                p.bloons.push(b);
            }
            if front.remaining == 0 && front.load_remaining_s <= 0.0 {
                p.incoming_sends.remove(0);
            }
        }

        let boost_speed_mult = if p.tower_boost_active_s > 0.0 {
            cfg.towers.boosts.tower_boost_attack_speed_mult
        } else {
            1.0
        };

        let mut farm_cash_gain = 0.0_f32;
        let inv_cx = 8.0 / map.width;
        let inv_cy = 8.0 / map.height;

        let PlayerState {
            towers,
            bloons,
            bloon_statuses,
            projectiles,
            proj_hits,
            hit_id_arena,
            spike_piles,
            ..
        } = p;

        let mut cash_from_pops = 0i32;
        let mut total_pops_added = 0u64;
        let mut next_id = p.next_entity_id;

        if bloons.is_empty() {
            // Fast path when no bloons are on track (Pregame, between waves): skip spatial grid & collision completely!
            for tower in towers.iter_mut() {
                match tower.kind {
                    TowerKind::BananaFarm => {
                        if !tower.is_bank() {
                            let fcfg = &cfg.towers.banana_farm;
                            let total_bunches = fcfg.bunches_per_round[tower.path1 as usize];
                            let target_emitted = ((round_frac * total_bunches as f32).floor() as u8)
                                .min(total_bunches);
                            if target_emitted > tower.bunches_emitted_this_round {
                                let delta = target_emitted - tower.bunches_emitted_this_round;
                                tower.bunches_emitted_this_round = target_emitted;
                                let mut val = fcfg.value_per_bunch[tower.path1 as usize];
                                if tower.path2 >= 2 {
                                    val *= fcfg.valuable_bananas_mult;
                                }
                                farm_cash_gain += (delta as f32) * val;
                            }
                        }
                    }
                    TowerKind::DartMonkey => {
                        if tower.ability_cooldown > 0.0 {
                            tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
                        }
                        if tower.smfc_remaining_s > 0.0 {
                            tower.smfc_remaining_s = (tower.smfc_remaining_s - DT).max(0.0);
                        }
                        if tower.attack_timer > 0.0 {
                            tower.attack_timer = (tower.attack_timer - DT * boost_speed_mult).max(0.0);
                        }
                        if tower.target_cd_s > 0.0 {
                            tower.target_cd_s = (tower.target_cd_s - DT).max(0.0);
                        }
                    }
                    TowerKind::MonkeyAce => {
                        if tower.ability_cooldown > 0.0 {
                            tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
                        }
                        if tower.attack_timer > 0.0 {
                            tower.attack_timer -= DT * boost_speed_mult * tower.village_rate_mult;
                        }
                        if tower.ace_path_cd_s > 0.0 {
                            tower.ace_path_cd_s = (tower.ace_path_cd_s - DT).max(0.0);
                        }
                        tower.step_ace_flight(DT, cfg);
                        if tower.path2 >= 1 {
                            tower.pineapple_timer -= DT * boost_speed_mult * tower.village_rate_mult;
                            if tower.pineapple_timer <= 0.0 {
                                let acfg = &cfg.towers.monkey_ace;
                                tower.pineapple_timer += acfg.pineapple_interval_s;
                                projectiles.push(Projectile {
                                    kind: ProjectileKind::Pineapple,
                                    source_tower_id: tower.id,
                                    x: tower.plane_x,
                                    y: tower.plane_y,
                                    vx: 0.0,
                                    vy: 0.0,
                                    radius: 10.0,
                                    pierce_left: acfg.pineapple_pierce,
                                    damage: acfg.pineapple_damage,
                                    ceramic_bonus: 0,
                                    moab_bonus: 0,
                                    dmg_type: DamageType::Explosion,
                                    sees_camo: true,
                                    lifetime_s: acfg.pineapple_fuse_s,
                                    bounces_left: 0,
                                    homing_turn_rate: 0.0,
                                    blast_radius: acfg.pineapple_blast_radius,
                                    stun_s: 0.0,
                                    push_back_px: 0.0,
                                    split_count: 0,
                                    split_is_cluster: false,
                                });
                            }
                        }
                    }
                    TowerKind::SpikeFactory => {
                        extra_towers::step_spike_factory(tower, spike_piles, boost_speed_mult, cfg, map);
                    }
                    _ => {
                        let rm = boost_speed_mult * tower.village_rate_mult;
                        if tower.ability_cooldown > 0.0 {
                            tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
                        }
                        if tower.ability_active_s > 0.0 {
                            tower.ability_active_s = (tower.ability_active_s - DT).max(0.0);
                        }
                        if tower.attack_timer > 0.0 {
                            tower.attack_timer = (tower.attack_timer - DT * rm).max(0.0);
                        }
                        if tower.secondary_timer > 0.0 {
                            tower.secondary_timer = (tower.secondary_timer - DT * rm).max(0.0);
                        }
                        if tower.tertiary_timer > 0.0 && tower.kind != TowerKind::Cobra {
                            tower.tertiary_timer = (tower.tertiary_timer - DT * rm).max(0.0);
                        }
                    }
                }
            }

            // Advance remaining in-flight projectiles without any bloon collision checks
            if !projectiles.is_empty() {
                sync_proj_hits(projectiles.len(), proj_hits, hit_id_arena);
            }
            let mut pr_i = 0;
            while pr_i < projectiles.len() {
                let pr = &mut projectiles[pr_i];
                pr.lifetime_s -= DT;
                let remove_proj = if pr.kind == ProjectileKind::Pineapple {
                    pr.lifetime_s <= 0.0
                } else {
                    pr.x += pr.vx * DT;
                    pr.y += pr.vy * DT;
                    if pr.bounces_left > 0 {
                        let mut bounced = false;
                        if pr.x < pr.radius {
                            pr.x = pr.radius;
                            pr.vx = pr.vx.abs();
                            bounced = true;
                        } else if pr.x > map.width - pr.radius {
                            pr.x = map.width - pr.radius;
                            pr.vx = -pr.vx.abs();
                            bounced = true;
                        }
                        if pr.y < pr.radius {
                            pr.y = pr.radius;
                            pr.vy = pr.vy.abs();
                            bounced = true;
                        } else if pr.y > map.height - pr.radius {
                            pr.y = map.height - pr.radius;
                            pr.vy = -pr.vy.abs();
                            bounced = true;
                        }
                        if bounced {
                            pr.bounces_left -= 1;
                            unsafe { proj_hits.get_unchecked_mut(pr_i).clear() };
                        }
                    }
                    pr.pierce_left == 0
                        || pr.lifetime_s <= 0.0
                        || projectile_out_of_bounds(pr, map.width, map.height)
                };
                if remove_proj {
                    projectiles.swap_remove(pr_i);
                    proj_hits.swap_remove(pr_i).release(hit_id_arena);
                } else {
                    pr_i += 1;
                }
            }

            p.cash += farm_cash_gain;
            return;
        }

        // Active-bloons path: use L1-resident thread-local AVX2/AVX-512 SoA + 8x8 spatial grid (built lazily!)
        {
            let mut grid_built = false;
            let mut need_aura_recompute = false;
            let n_towers = towers.len();

            for t_idx in 0..n_towers {
                let kind = towers[t_idx].kind;
                match kind {
                    TowerKind::BananaFarm => {
                        let tower = &mut towers[t_idx];
                        if !tower.is_bank() {
                            let fcfg = &cfg.towers.banana_farm;
                            let total_bunches = fcfg.bunches_per_round[tower.path1 as usize];
                            let target_emitted = ((round_frac * total_bunches as f32).floor() as u8)
                                .min(total_bunches);
                            if target_emitted > tower.bunches_emitted_this_round {
                                let delta = target_emitted - tower.bunches_emitted_this_round;
                                tower.bunches_emitted_this_round = target_emitted;
                                let mut val = fcfg.value_per_bunch[tower.path1 as usize];
                                if tower.path2 >= 2 {
                                    val *= fcfg.valuable_bananas_mult;
                                }
                                farm_cash_gain += (delta as f32) * val;
                            }
                        }
                    }
                    TowerKind::DartMonkey => {
                        let tower = &mut towers[t_idx];
                        if tower.ability_cooldown > 0.0 {
                            tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
                        }
                        if tower.smfc_remaining_s > 0.0 {
                            tower.smfc_remaining_s = (tower.smfc_remaining_s - DT).max(0.0);
                        }
                        if tower.attack_timer > 0.0 {
                            tower.attack_timer -= DT * boost_speed_mult * tower.village_rate_mult;
                        }
                        if tower.target_cd_s > 0.0 {
                            tower.target_cd_s = (tower.target_cd_s - DT).max(0.0);
                        }
                        if tower.attack_timer <= 0.0 {
                            if !grid_built {
                                grid.build(bloons, cfg, inv_cx, inv_cy);
                                grid_built = true;
                            }
                            if let Some(target_idx) = select_target(tower, bloons, grid, cfg) {
                                let b = &bloons[target_idx];
                                let (tx, ty) = (b.x, b.y);
                                let mut shots = 0u32;
                                while tower.attack_timer <= 0.0 && shots < 4 {
                                    fire_dart_monkey(tower, tx, ty, cfg, projectiles);
                                    shots += 1;
                                }
                            } else {
                                tower.attack_timer = 0.0;
                            }
                        }
                    }
                    TowerKind::MonkeyAce => {
                        let tower = &mut towers[t_idx];
                        if tower.ability_cooldown > 0.0 {
                            tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
                        }
                        if tower.attack_timer > 0.0 {
                            tower.attack_timer -= DT * boost_speed_mult * tower.village_rate_mult;
                        }
                        if tower.ace_path_cd_s > 0.0 {
                            tower.ace_path_cd_s = (tower.ace_path_cd_s - DT).max(0.0);
                        }
                        tower.step_ace_flight(DT, cfg);
                        // Exploding Pineapple (x-1)
                        if tower.path2 >= 1 {
                            tower.pineapple_timer -= DT * boost_speed_mult * tower.village_rate_mult;
                            if tower.pineapple_timer <= 0.0 {
                                let acfg = &cfg.towers.monkey_ace;
                                tower.pineapple_timer += acfg.pineapple_interval_s;
                                projectiles.push(Projectile {
                                    kind: ProjectileKind::Pineapple,
                                    source_tower_id: tower.id,
                                    x: tower.plane_x,
                                    y: tower.plane_y,
                                    vx: 0.0,
                                    vy: 0.0,
                                    radius: 10.0,
                                    pierce_left: acfg.pineapple_pierce,
                                    damage: acfg.pineapple_damage,
                                    ceramic_bonus: 0,
                                    moab_bonus: 0,
                                    dmg_type: DamageType::Explosion,
                                    sees_camo: true, // Pineapples pop camo in BTDB1
                                    lifetime_s: acfg.pineapple_fuse_s,
                                    bounces_left: 0,
                                    homing_turn_rate: 0.0,
                                    blast_radius: acfg.pineapple_blast_radius,
                                    stun_s: 0.0,
                                    push_back_px: 0.0,
                                    split_count: 0,
                                    split_is_cluster: false,
                                });
                            }
                        }

                        let mut ace_shots = 0u32;
                        while tower.attack_timer <= 0.0 && ace_shots < 4 {
                            let before = projectiles.len();
                            fire_monkey_ace(tower, bloons, cfg, map, projectiles);
                            if projectiles.len() == before {
                                if tower.attack_timer <= 0.0 {
                                    tower.attack_timer = 0.0;
                                }
                                break;
                            }
                            ace_shots += 1;
                        }
                    }
                    TowerKind::SpikeFactory => {
                        extra_towers::step_spike_factory(
                            &mut towers[t_idx],
                            spike_piles,
                            boost_speed_mult,
                            cfg,
                            map,
                        );
                    }
                    _ => {
                        if !grid_built {
                            grid.build(bloons, cfg, inv_cx, inv_cy);
                            grid_built = true;
                        }
                        let (dp, dc, chg, grid_mutated) = extra_towers::step_extra_tower(
                            t_idx,
                            towers,
                            bloons,
                            grid,
                            projectiles,
                            scratch_children,
                            &mut next_id,
                            bloon_statuses,
                            boost_speed_mult,
                            cfg,
                            map,
                        );
                        total_pops_added += dp;
                        cash_from_pops += dc;
                        if chg {
                            need_aura_recompute = true;
                        }
                        if grid_mutated {
                            grid_built = false; // bloons mutated by instant AoE, pushback, or actual decamo
                        }
                    }
                }
            }
            if need_aura_recompute {
                extra_towers::recompute_support_auras(towers, &cfg.towers);
            }

            // Move projectiles & resolve collisions via exact-order AVX-512 SoA + 8x8 cell bitsets
            if !projectiles.is_empty() {
                sync_proj_hits(projectiles.len(), proj_hits, hit_id_arena);
                if !grid_built {
                    grid.build(bloons, cfg, inv_cx, inv_cy);
                }
                scratch_children.clear();
                let radii = &cfg.bloons.radius;
                let mut last_pop_src_id = 0u32;
                let mut last_pop_src_idx = usize::MAX;
                let mut shard_bursts = [(0.0_f32, 0.0_f32); 16];
                let mut sub_projs: [MaybeUninit<Projectile>; 16] =
                    unsafe { MaybeUninit::uninit().assume_init() };

                let mut pr_i = 0;
                while pr_i < projectiles.len() {
                let mut remove_proj = false;
                let mut sub_len = 0usize;
                let mut shard_bursts_len = 0usize;
                let pr = &mut projectiles[pr_i];
                let hits = unsafe { proj_hits.get_unchecked_mut(pr_i) };
                pr.lifetime_s -= DT;

                if pr.kind == ProjectileKind::Pineapple {
                    if pr.lifetime_s <= 0.0 {
                        let (bx, by, br, dmg, pierce, dmg_type, sees_camo, src_id) = (
                            pr.x,
                            pr.y,
                            pr.blast_radius,
                            pr.damage,
                            pr.pierce_left,
                            pr.dmg_type,
                            pr.sees_camo,
                            pr.source_tower_id,
                        );
                        if !bloons.is_empty() && pierce > 0 {
                            let proj_pops = resolve_blast_detonation(
                                bx,
                                by,
                                br,
                                dmg,
                                pierce,
                                dmg_type,
                                sees_camo,
                                bloons,
                                grid,
                                cfg,
                                map,
                                &mut next_id,
                                bloon_statuses,
                                scratch_children,
                                &mut cash_from_pops,
                            );
                            if proj_pops > 0 {
                                total_pops_added += proj_pops;
                                if src_id == last_pop_src_id && last_pop_src_idx < towers.len() {
                                    unsafe { towers.get_unchecked_mut(last_pop_src_idx).pops += proj_pops; }
                                } else if let Some(idx) = towers.iter().position(|t| t.id == src_id) {
                                    towers[idx].pops += proj_pops;
                                    last_pop_src_id = src_id;
                                    last_pop_src_idx = idx;
                                }
                            }
                        }
                        remove_proj = true;
                    }
                } else {
                    // Optional Neva-Miss / Spectre homing (outlined so straight-line darts stay lean!)
                    if pr.homing_turn_rate > 0.0 && !bloons.is_empty() {
                        step_projectile_homing(pr, hits, hit_id_arena, bloons, grid);
                    }

                    let old_x = pr.x;
                    let old_y = pr.y;
                    pr.x += pr.vx * DT;
                    pr.y += pr.vy * DT;

                    // Juggernaut wall bouncing off map edges (outlined cold path)
                    if pr.bounces_left > 0 {
                        step_projectile_wall_bounce(pr, hits, map.width, map.height);
                    }

                    // Swept segment-circle collision check against bloons
                    let mut detonated_bomb = false;
                    let mut airburst_hit: Option<(f32, f32, u8, u32, bool, DamageType)> = None;
                    if !bloons.is_empty() && pr.pierce_left > 0 {
                        let expand = pr.radius + grid.max_bloon_r;
                        let (seg_min_x, seg_max_x) = if old_x < pr.x {
                            (old_x - expand, pr.x + expand)
                        } else {
                            (pr.x - expand, old_x + expand)
                        };
                        let (seg_min_y, seg_max_y) = if old_y < pr.y {
                            (old_y - expand, pr.y + expand)
                        } else {
                            (pr.y - expand, old_y + expand)
                        };
                        if seg_max_x >= grid.min_x
                            && seg_min_x <= grid.max_x
                            && seg_max_y >= grid.min_y
                            && seg_min_y <= grid.max_y
                        {
                            let mut proj_pops = 0u64;
                            if grid.small_mode {
                                let abx = pr.x - old_x;
                                let aby = pr.y - old_y;
                                let mut inv_ab_len_sq = -1.0_f32;
                                let pr_r = pr.radius;
                                let sees_camo = pr.sees_camo;
                                let mut w = 0usize;
                                while (w << 6) < grid.len_small
                                    && pr.pierce_left > 0
                                    && !detonated_bomb
                                {
                                    let mut hit_bits = grid.swept_hit_mask_word(
                                        w,
                                        seg_min_x,
                                        seg_max_x,
                                        seg_min_y,
                                        seg_max_y,
                                        old_x,
                                        old_y,
                                        abx,
                                        aby,
                                        &mut inv_ab_len_sq,
                                        pr_r,
                                        sees_camo,
                                    );
                                    while hit_bits != 0 && pr.pierce_left > 0 {
                                        let tz = hit_bits.trailing_zeros() as usize;
                                        let bi = (w << 6) + tz;
                                        let b = unsafe { bloons.get_unchecked_mut(bi) };
                                        if hits.is_empty() || !hits.contains(b.id, hit_id_arena) {
                                            if pr.blast_radius > 0.0 {
                                                detonated_bomb = true;
                                                break;
                                            }
                                            let parent_id = b.id;
                                            let was_shard_frozen = extra_towers::has_ice_shards_trigger(b);
                                            let (bx_hit, by_hit) = (b.x, b.y);
                                            let prev_children = scratch_children.len();
                                            if pr.push_back_px > 0.0
                                                && !cfg.bloons.get(b.kind).is_moab
                                                && !b.is_immune(pr.dmg_type, &cfg.bloons)
                                            {
                                                b.dist = (b.dist - pr.push_back_px).max(0.0);
                                                let (nx, ny) = map.path_for_lane(b.is_sent, b.lane_idx).sample_pos(b.dist);
                                                b.x = nx;
                                                b.y = ny;
                                                grid.update_pos(bi, nx, ny, b.dist);
                                            }
                                            let (pops, cash, alive) = b.apply_damage_ext_inplace(
                                                pr.damage,
                                                pr.dmg_type,
                                                pr.ceramic_bonus,
                                                pr.moab_bonus,
                                                &cfg.bloons,
                                                map,
                                                &mut next_id,
                                                scratch_children,
                                                bloon_statuses,
                                            );
                                            if pops == 0 && pr.dmg_type == DamageType::Sharp {
                                                // Authentic BTDB1: Sharp projectiles clink off Lead/Frozen and break immediately.
                                                pr.pierce_left = 0;
                                            } else {
                                                if pr.split_count > 0 && pr.blast_radius == 0.0 {
                                                    airburst_hit = Some((bx_hit, by_hit, pr.split_count, pr.source_tower_id, pr.sees_camo, pr.dmg_type));
                                                    pr.split_count = 0;
                                                }
                                                if pr.pierce_left > 1 && pr.lifetime_s > 0.0 {
                                                    if alive {
                                                        hits.push(parent_id, hit_id_arena);
                                                    }
                                                    for ch in &scratch_children[prev_children..] {
                                                        hits.push(ch.id, hit_id_arena);
                                                    }
                                                }
                                                pr.pierce_left -= 1;
                                            }
                                            if pops > 0 {
                                                cash_from_pops += cash;
                                                proj_pops += pops as u64;
                                                if alive {
                                                    let nr = radii[b.kind as usize];
                                                    let tr = cfg.bloons.target_radius[b.kind as usize];
                                                    unsafe {
                                                        *grid.br.0.get_unchecked_mut(bi) = nr;
                                                        *grid.tbr.0.get_unchecked_mut(bi) = tr;
                                                        *grid.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                                                    }
                                                    if nr > grid.max_bloon_r {
                                                        grid.max_bloon_r = nr;
                                                    }
                                                    if tr > grid.max_target_r {
                                                        grid.max_target_r = tr;
                                                    }
                                                }
                                                if was_shard_frozen && shard_bursts_len < shard_bursts.len() {
                                                    shard_bursts[shard_bursts_len] = (bx_hit, by_hit);
                                                    shard_bursts_len += 1;
                                                }
                                            }
                                            if !alive {
                                                let old_last = bloons.len() - 1;
                                                bloons.swap_remove(bi);
                                                grid.on_swap_remove_small_word(
                                                    bi,
                                                    old_last,
                                                    w,
                                                    tz,
                                                    old_x,
                                                    old_y,
                                                    abx,
                                                    aby,
                                                    inv_ab_len_sq,
                                                    pr_r,
                                                    sees_camo,
                                                    &mut hit_bits,
                                                );
                                                continue;
                                            }
                                        }
                                        hit_bits &= !(1u64 << tz);
                                    }
                                    w += 1;
                                }
                            } else {
                                let proj_mask = grid_aabb_mask(
                                    seg_min_x, seg_max_x, seg_min_y, seg_max_y, inv_cx, inv_cy,
                                ) & grid.global_mask;
                                if proj_mask != 0 {
                                    let abx = pr.x - old_x;
                                    let aby = pr.y - old_y;
                                    let mut inv_ab_len_sq = -1.0_f32;
                                    let pr_r = pr.radius;
                                    let sees_camo = pr.sees_camo;

                                    let mut w = 0usize;
                                    while w < GRID_MAX_WORDS
                                        && (w << 6) < bloons.len()
                                        && pr.pierce_left > 0
                                        && !detonated_bomb
                                    {
                                        let mut bits = grid.gather_word(proj_mask, w);
                                        if !sees_camo {
                                            bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
                                        }
                                        while bits != 0 && pr.pierce_left > 0 {
                                            let tz = bits.trailing_zeros() as usize;
                                            let bi = (w << 6) + tz;
                                            let b_x = unsafe { *grid.bx.0.get_unchecked(bi) };
                                            let b_y = unsafe { *grid.by.0.get_unchecked(bi) };
                                            if b_x >= seg_min_x
                                                && b_x <= seg_max_x
                                                && b_y >= seg_min_y
                                                && b_y <= seg_max_y
                                            {
                                                let inv_ab2 = if inv_ab_len_sq < 0.0 {
                                                    let ab_len_sq = abx * abx + aby * aby;
                                                    let v = if ab_len_sq > 1e-8 { 1.0 / ab_len_sq } else { 0.0 };
                                                    inv_ab_len_sq = v;
                                                    v
                                                } else {
                                                    inv_ab_len_sq
                                                };
                                                let hit_r = pr_r + unsafe { *grid.br.0.get_unchecked(bi) };
                                                let apx = b_x - old_x;
                                                let apy = b_y - old_y;
                                                let d2 = if inv_ab2 == 0.0 {
                                                    apx * apx + apy * apy
                                                } else {
                                                    let t = ((apx * abx + apy * aby) * inv_ab2)
                                                        .clamp(0.0, 1.0);
                                                    let dx = apx - abx * t;
                                                    let dy = apy - aby * t;
                                                    dx * dx + dy * dy
                                                };
                                                if d2 <= hit_r * hit_r {
                                                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                                                    if hits.is_empty() || !hits.contains(b.id, hit_id_arena) {
                                                        if pr.blast_radius > 0.0 {
                                                            detonated_bomb = true;
                                                            break;
                                                        }
                                                        let parent_id = b.id;
                                                        let was_shard_frozen = extra_towers::has_ice_shards_trigger(b);
                                                        let (bx_hit, by_hit) = (b.x, b.y);
                                                        let prev_children = scratch_children.len();
                                                        if pr.push_back_px > 0.0
                                                            && !cfg.bloons.get(b.kind).is_moab
                                                            && !b.is_immune(pr.dmg_type, &cfg.bloons)
                                                        {
                                                            b.dist = (b.dist - pr.push_back_px).max(0.0);
                                                            let (nx, ny) = map.path_for_lane(b.is_sent, b.lane_idx).sample_pos(b.dist);
                                                            b.x = nx;
                                                            b.y = ny;
                                                            grid.update_pos(bi, nx, ny, b.dist);
                                                        }
                                                        let (pops, cash, alive) = b.apply_damage_ext_inplace(
                                                            pr.damage,
                                                            pr.dmg_type,
                                                            pr.ceramic_bonus,
                                                            pr.moab_bonus,
                                                            &cfg.bloons,
                                                            map,
                                                            &mut next_id,
                                                            scratch_children,
                                                            bloon_statuses,
                                                        );
                                                        if pops == 0 && pr.dmg_type == DamageType::Sharp {
                                                            // Authentic BTDB1: Sharp projectiles clink off Lead/Frozen and break immediately.
                                                            pr.pierce_left = 0;
                                                        } else {
                                                            if pr.split_count > 0 && pr.blast_radius == 0.0 {
                                                                airburst_hit = Some((bx_hit, by_hit, pr.split_count, pr.source_tower_id, pr.sees_camo, pr.dmg_type));
                                                                pr.split_count = 0;
                                                            }
                                                            if pr.pierce_left > 1 && pr.lifetime_s > 0.0 {
                                                                if alive {
                                                                    hits.push(parent_id, hit_id_arena);
                                                                }
                                                                for ch in &scratch_children[prev_children..] {
                                                                    hits.push(ch.id, hit_id_arena);
                                                                }
                                                            }
                                                            pr.pierce_left -= 1;
                                                        }
                                                        if pops > 0 {
                                                            cash_from_pops += cash;
                                                            proj_pops += pops as u64;
                                                            if alive {
                                                                let nr = radii[b.kind as usize];
                                                                let tr = cfg.bloons.target_radius[b.kind as usize];
                                                                unsafe {
                                                                    *grid.br.0.get_unchecked_mut(bi) = nr;
                                                                    *grid.tbr.0.get_unchecked_mut(bi) = tr;
                                                                    *grid.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                                                                }
                                                                if nr > grid.max_bloon_r {
                                                                    grid.max_bloon_r = nr;
                                                                }
                                                                if tr > grid.max_target_r {
                                                                    grid.max_target_r = tr;
                                                                }
                                                            }
                                                            if was_shard_frozen && shard_bursts_len < shard_bursts.len() {
                                                                shard_bursts[shard_bursts_len] = (bx_hit, by_hit);
                                                                shard_bursts_len += 1;
                                                            }
                                                        }
                                                        if !alive {
                                                            let old_last = bloons.len() - 1;
                                                            bloons.swap_remove(bi);
                                                            grid.on_swap_remove_large_in_word(
                                                                bi,
                                                                old_last,
                                                                w,
                                                                tz,
                                                                proj_mask,
                                                                sees_camo,
                                                                bloons,
                                                                radii,
                                                                &cfg.bloons.target_radius,
                                                                &mut bits,
                                                            );
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                            bits &= !(1u64 << tz);
                                        }
                                        w += 1;
                                    }

                                    // Overflow fallback for >512 bloons
                                    let mut bi = GRID_MAX_BLOONS;
                                    if bi < bloons.len() && pr.pierce_left > 0 && !detonated_bomb {
                                        let inv_ab2 = if inv_ab_len_sq < 0.0 {
                                            let ab_len_sq = abx * abx + aby * aby;
                                            if ab_len_sq > 1e-8 { 1.0 / ab_len_sq } else { 0.0 }
                                        } else {
                                            inv_ab_len_sq
                                        };
                                        while bi < bloons.len() && pr.pierce_left > 0 && !detonated_bomb {
                                            let b = &mut bloons[bi];
                                            if b.x < seg_min_x
                                                || b.x > seg_max_x
                                                || b.y < seg_min_y
                                                || b.y > seg_max_y
                                                || (b.camo && !sees_camo)
                                                || (!hits.is_empty() && hits.contains(b.id, hit_id_arena))
                                            {
                                                bi += 1;
                                                continue;
                                            }
                                            let b_rad = radii[b.kind as usize];
                                            let hit_r = pr_r + b_rad;
                                            let apx = b.x - old_x;
                                            let apy = b.y - old_y;
                                            let d2 = if inv_ab2 == 0.0 {
                                                apx * apx + apy * apy
                                            } else {
                                                let t = ((apx * abx + apy * aby) * inv_ab2)
                                                    .clamp(0.0, 1.0);
                                                let dx = apx - abx * t;
                                                let dy = apy - aby * t;
                                                dx * dx + dy * dy
                                            };
                                            if d2 <= hit_r * hit_r {
                                                if pr.blast_radius > 0.0 {
                                                    detonated_bomb = true;
                                                    break;
                                                }
                                                let parent_id = b.id;
                                                let prev_children = scratch_children.len();
                                                if pr.pierce_left > 1 {
                                                    hits.push(parent_id, hit_id_arena);
                                                }
                                                let (pops, cash, alive) = b.apply_damage_ext_inplace(
                                                    pr.damage,
                                                    pr.dmg_type,
                                                    pr.ceramic_bonus,
                                                    pr.moab_bonus,
                                                    &cfg.bloons,
                                                    map,
                                                    &mut next_id,
                                                    scratch_children,
                                                    bloon_statuses,
                                                );
                                                if pops == 0 && pr.dmg_type == DamageType::Sharp {
                                                    pr.pierce_left = 0;
                                                } else {
                                                    if pr.pierce_left > 1 {
                                                        for ch in &scratch_children[prev_children..] {
                                                            if ch.id != parent_id {
                                                                hits.push(ch.id, hit_id_arena);
                                                            }
                                                        }
                                                    }
                                                    pr.pierce_left -= 1;
                                                }
                                                if pops > 0 {
                                                    cash_from_pops += cash;
                                                    proj_pops += pops as u64;
                                                }
                                                if !alive {
                                                    bloons.swap_remove(bi);
                                                    grid.on_swap_remove_overflow(bi);
                                                    continue;
                                                }
                                            }
                                            bi += 1;
                                        }
                                    }
                                }
                            }

                            if proj_pops > 0 {
                                total_pops_added += proj_pops;
                                let src_id = pr.source_tower_id;
                                if src_id == last_pop_src_id && last_pop_src_idx < towers.len() {
                                    unsafe { towers.get_unchecked_mut(last_pop_src_idx).pops += proj_pops; }
                                } else if let Some(idx) = towers.iter().position(|t| t.id == src_id) {
                                    towers[idx].pops += proj_pops;
                                    last_pop_src_id = src_id;
                                    last_pop_src_idx = idx;
                                }
                            }
                        }
                    }
                    if let Some((ax, ay, cnt, src_id, scamo, dt_sub)) = airburst_hit {
                        for k in 0..cnt {
                            if sub_len >= sub_projs.len() {
                                break;
                            }
                            let ang = (k as f32 / cnt as f32) * TAU;
                            sub_projs[sub_len].write(Projectile {
                                kind: ProjectileKind::Dart,
                                source_tower_id: src_id,
                                x: ax,
                                y: ay,
                                vx: ang.cos() * 480.0,
                                vy: ang.sin() * 480.0,
                                radius: 4.0,
                                pierce_left: cfg.towers.extra.monkey_sub.airburst_split_pierce,
                                damage: 1,
                                ceramic_bonus: 0,
                                moab_bonus: 0,
                                dmg_type: dt_sub,
                                sees_camo: scamo,
                                lifetime_s: 0.22,
                                bounces_left: 0,
                                homing_turn_rate: 0.0,
                                blast_radius: 0.0,
                                stun_s: 0.0,
                                push_back_px: 0.0,
                                split_count: 0,
                                split_is_cluster: false,
                            });
                            sub_len += 1;
                        }
                    }
                    if detonated_bomb {
                        let (bx, by, br, dmg, moab_b, pierce, dmg_type, sees_camo, stun_s, split_n, split_cl, src_id) = (
                            pr.x,
                            pr.y,
                            pr.blast_radius,
                            pr.damage,
                            pr.moab_bonus,
                            pr.pierce_left,
                            pr.dmg_type,
                            pr.sees_camo,
                            pr.stun_s,
                            pr.split_count,
                            pr.split_is_cluster,
                            pr.source_tower_id,
                        );
                        if !bloons.is_empty() && pierce > 0 {
                            let proj_pops = resolve_blast_detonation_ext(
                                bx,
                                by,
                                br,
                                dmg,
                                moab_b,
                                stun_s,
                                pierce,
                                dmg_type,
                                sees_camo,
                                bloons,
                                grid,
                                cfg,
                                map,
                                &mut next_id,
                                bloon_statuses,
                                scratch_children,
                                &mut cash_from_pops,
                            );
                            if proj_pops > 0 {
                                total_pops_added += proj_pops;
                                if src_id == last_pop_src_id && last_pop_src_idx < towers.len() {
                                    unsafe { towers.get_unchecked_mut(last_pop_src_idx).pops += proj_pops; }
                                } else if let Some(idx) = towers.iter().position(|t| t.id == src_id) {
                                    towers[idx].pops += proj_pops;
                                    last_pop_src_id = src_id;
                                    last_pop_src_idx = idx;
                                }
                            }
                        }
                        if split_n > 0 {
                            for k in 0..split_n {
                                if sub_len >= sub_projs.len() {
                                    break;
                                }
                                let ang = (k as f32 / split_n as f32) * TAU;
                                sub_projs[sub_len].write(Projectile {
                                    kind: if split_cl { ProjectileKind::Bomb } else { ProjectileKind::Frag },
                                    source_tower_id: src_id,
                                    x: bx + ang.cos() * 8.0,
                                    y: by + ang.sin() * 8.0,
                                    vx: ang.cos() * 340.0,
                                    vy: ang.sin() * 340.0,
                                    radius: 5.0,
                                    pierce_left: if split_cl { 8 } else { 1 },
                                    damage: 1,
                                    ceramic_bonus: 0,
                                    moab_bonus: 0,
                                    dmg_type: if split_cl { DamageType::Explosion } else { DamageType::Sharp },
                                    sees_camo,
                                    lifetime_s: if split_cl { 0.14 } else { 0.25 },
                                    bounces_left: 0,
                                    homing_turn_rate: 0.0,
                                    blast_radius: if split_cl { 28.0 } else { 0.0 },
                                    stun_s: 0.0,
                                    push_back_px: 0.0,
                                    split_count: 0,
                                    split_is_cluster: false,
                                });
                                sub_len += 1;
                            }
                        }
                        remove_proj = true;
                    } else if pr.pierce_left == 0
                        || pr.lifetime_s <= 0.0
                        || projectile_out_of_bounds(pr, map.width, map.height)
                    {
                        remove_proj = true;
                    }
                    if shard_bursts_len > 0 {
                        for &(sx, sy) in &shard_bursts[..shard_bursts_len] {
                            let (sp, sc) = extra_towers::trigger_ice_shards_burst(
                                sx, sy, bloons, scratch_children, &mut next_id, bloon_statuses, cfg, map,
                            );
                            total_pops_added += sp;
                            cash_from_pops += sc;
                        }
                        grid.build(bloons, cfg, inv_cx, inv_cy);
                    }
                }

                if sub_len > 0 {
                    for s_idx in 0..sub_len {
                        projectiles.push(unsafe { sub_projs[s_idx].assume_init_read() });
                        proj_hits.push(HitIds::new());
                    }
                }

                if remove_proj {
                    projectiles.swap_remove(pr_i);
                    proj_hits.swap_remove(pr_i).release(hit_id_arena);
                } else {
                    pr_i += 1;
                }

                // Flush popped children immediately after each projectile so multi-dart volleys
                // (Triple Darts, ODS, SMFC, Spectre) hit freshly spawned child layers on the same tick!
                if !scratch_children.is_empty() {
                    let start_idx = bloons.len();
                    bloons.extend(scratch_children.drain(..));
                    grid.insert_range(bloons, start_idx, cfg);
                }
            }
            }
        }

        p.next_entity_id = next_id;
        p.total_pops += total_pops_added;
        p.cash += farm_cash_gain + cash_from_pops as f32;

        if p.bloons.is_empty() {
            return;
        }

        // Move bloons, check Red Hot Spikes collisions, tick regrow, and apply leaks
        let map_speed_scale = map.effective_red_speed(cfg.bloons.red_speed_px_per_s)
            / cfg.bloons.red_speed_px_per_s.max(1e-6);
        let round_speed_scale = crate::config::RoundsConfig::speed_scale(round) * map_speed_scale;
        let bloon_boost_mult = cfg.towers.boosts.bloon_boost_speed_mult;
        let speed_dt = &cfg.bloons.speed_dt;
        let rbe_lut = &cfg.bloons.rbe;
        let rad_lut = &cfg.bloons.radius;
        let same_paths = map.same_paths;

        let spike_r = cfg.towers.boosts.spikes_radius;
        let sabo_active = p.sabo_remaining_s > 0.0;
        let burn_tick_interval = cfg.towers.extra.mortar_tower.burny_tick_s;
        let mut spike_cash = 0i32;
        let mut spike_pops = 0u64;
        let mut next_id_s = p.next_entity_id;

        let PlayerState {
            bloons,
            bloon_statuses,
            spike_piles,
            lives,
            ..
        } = p;
        scratch_children.clear();

        let mut bi = 0;
        if spike_piles.is_empty() {
            // Hot path: hoisted path-variant loops with single-branch common-case bloon advance!
            let ai_path = &map.ai_path;
            let sent_path = &map.sent_path;
            let ai_len = ai_path.total_length;
            let sent_len = sent_path.total_length;
            let single_same = map.single_lane && same_paths;
            let single_split = map.single_lane && !same_paths;

            #[cold]
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            fn step_bloon_special(
                b: &mut Bloon,
                step_dist: &mut f32,
                bloon_boost_mult: f32,
                sabo_active: bool,
                burn_tick_interval: f32,
                cfg: &GameConfig,
                map: &OffsideMap,
                next_id_s: &mut u32,
                statuses: &mut BloonStatusTable,
                scratch_children: &mut Vec<Bloon>,
                spike_pops: &mut u64,
                spike_cash: &mut i32,
            ) -> bool {
                if b.boosted {
                    *step_dist *= bloon_boost_mult;
                }
                let has_float = (b.status_flags & STATUS_FLOAT_MASK) != 0;
                if has_float || (b.status_flags & STATUS_PERMAFROST) != 0 || sabo_active {
                    let mut st = if has_float {
                        statuses.get_copied(b.id)
                    } else {
                        Default::default()
                    };
                    if (b.status_flags & STATUS_FROZEN) != 0 {
                        st.freeze_s -= DT;
                        if st.freeze_s <= 0.0 {
                            st.freeze_s = 0.0;
                            b.status_flags &= !STATUS_FROZEN;
                        }
                    }
                    if (b.status_flags & STATUS_STUNNED) != 0 {
                        st.stun_s -= DT;
                        if st.stun_s <= 0.0 {
                            st.stun_s = 0.0;
                            b.status_flags &= !STATUS_STUNNED;
                        }
                    }
                    if (b.status_flags & STATUS_SLOWED) != 0 {
                        st.slow_s -= DT;
                        if st.slow_s <= 0.0 {
                            st.slow_s = 0.0;
                            st.slow_mult = 1.0;
                            b.status_flags &= !STATUS_SLOWED;
                        }
                    }
                    if (b.status_flags & (STATUS_FROZEN | STATUS_STUNNED)) != 0 {
                        *step_dist = 0.0;
                    } else {
                        let mut slow = 1.0_f32;
                        if (b.status_flags & STATUS_SLOWED) != 0 {
                            slow = slow.min(st.slow_mult);
                        }
                        if (b.status_flags & STATUS_PERMAFROST) != 0 {
                            slow = slow.min(0.50);
                        }
                        if sabo_active {
                            slow = slow.min(0.50);
                        }
                        *step_dist *= slow;
                    }
                    if (b.status_flags & STATUS_BURNING) != 0 {
                        st.burn_s -= DT;
                        st.burn_tick_s -= DT;
                        let mut burn_tick = false;
                        if st.burn_tick_s <= 0.0 {
                            st.burn_tick_s += burn_tick_interval;
                            burn_tick = true;
                        }
                        if st.burn_s <= 0.0 {
                            st.burn_s = 0.0;
                            b.status_flags &= !STATUS_BURNING;
                        }
                        if burn_tick {
                            statuses.set(b.id, st);
                            let (bpops, bcash, alive) = b.apply_damage(
                                1,
                                DamageType::Fire,
                                0,
                                &cfg.bloons,
                                map,
                                next_id_s,
                                scratch_children,
                                statuses,
                            );
                            *spike_pops += bpops as u64;
                            *spike_cash += bcash;
                            if !alive {
                                return true; // died_burn
                            }
                            if (b.status_flags & STATUS_FLOAT_MASK) == 0 {
                                statuses.remove(b.id);
                            }
                        } else if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            statuses.set(b.id, st);
                        } else {
                            statuses.remove(b.id);
                        }
                    } else if has_float {
                        if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            statuses.set(b.id, st);
                        } else {
                            statuses.remove(b.id);
                        }
                    }
                }
                if b.regrow && (b.kind as u8) < (b.original_kind as u8) {
                    b.regrow_timer -= DT;
                    if b.regrow_timer <= 0.0 {
                        b.regrow_timer += cfg.bloons.regrow_interval_s;
                        if let Some(parent) = b.kind.regrow_parent() {
                            if (parent as u8) <= (b.original_kind as u8) {
                                b.kind = parent;
                                b.hp = cfg.bloons.get(parent).hp;
                            }
                        }
                    }
                }
                false
            }

            if single_same {
                while bi < bloons.len() {
                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                    let k_idx = b.kind as usize;
                    let mut step_dist = speed_dt[k_idx] * round_speed_scale;
                    let active_regrow = (b.regrow && (b.kind as u8) < (b.original_kind as u8)) as u8;
                    if (b.status_flags | (b.boosted as u8) | active_regrow) != 0 || sabo_active {
                        if step_bloon_special(
                            b, &mut step_dist, bloon_boost_mult, sabo_active, burn_tick_interval,
                            cfg, map, &mut next_id_s, bloon_statuses, scratch_children, &mut spike_pops, &mut spike_cash,
                        ) {
                            bloons.swap_remove(bi);
                            continue;
                        }
                    }
                    let ndist = b.dist + step_dist;
                    b.dist = ndist;
                    if ndist >= ai_len {
                        *lives -= rbe_lut[k_idx];
                        if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            bloon_statuses.remove(b.id);
                        }
                        bloons.swap_remove(bi);
                        continue;
                    }
                    let (nx, ny) = ai_path.sample_pos_inbounds(ndist);
                    b.x = nx;
                    b.y = ny;
                    bi += 1;
                }
            } else if single_split {
                while bi < bloons.len() {
                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                    let k_idx = b.kind as usize;
                    let mut step_dist = speed_dt[k_idx] * round_speed_scale;
                    let active_regrow = (b.regrow && (b.kind as u8) < (b.original_kind as u8)) as u8;
                    if (b.status_flags | (b.boosted as u8) | active_regrow) != 0 || sabo_active {
                        if step_bloon_special(
                            b, &mut step_dist, bloon_boost_mult, sabo_active, burn_tick_interval,
                            cfg, map, &mut next_id_s, bloon_statuses, scratch_children, &mut spike_pops, &mut spike_cash,
                        ) {
                            bloons.swap_remove(bi);
                            continue;
                        }
                    }
                    let ndist = b.dist + step_dist;
                    b.dist = ndist;
                    let (path, plen) = if !b.is_sent { (ai_path, ai_len) } else { (sent_path, sent_len) };
                    if ndist >= plen {
                        *lives -= rbe_lut[k_idx];
                        if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            bloon_statuses.remove(b.id);
                        }
                        bloons.swap_remove(bi);
                        continue;
                    }
                    let (nx, ny) = path.sample_pos_inbounds(ndist);
                    b.x = nx;
                    b.y = ny;
                    bi += 1;
                }
            } else {
                while bi < bloons.len() {
                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                    let k_idx = b.kind as usize;
                    let mut step_dist = speed_dt[k_idx] * round_speed_scale;
                    let active_regrow = (b.regrow && (b.kind as u8) < (b.original_kind as u8)) as u8;
                    if (b.status_flags | (b.boosted as u8) | active_regrow) != 0 || sabo_active {
                        if step_bloon_special(
                            b, &mut step_dist, bloon_boost_mult, sabo_active, burn_tick_interval,
                            cfg, map, &mut next_id_s, bloon_statuses, scratch_children, &mut spike_pops, &mut spike_cash,
                        ) {
                            bloons.swap_remove(bi);
                            continue;
                        }
                    }
                    let ndist = b.dist + step_dist;
                    b.dist = ndist;
                    let path = map.path_for_lane(b.is_sent, b.lane_idx);
                    if ndist >= path.total_length {
                        *lives -= rbe_lut[k_idx];
                        if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            bloon_statuses.remove(b.id);
                        }
                        bloons.swap_remove(bi);
                        continue;
                    }
                    let (nx, ny) = path.sample_pos_inbounds(ndist);
                    b.x = nx;
                    b.y = ny;
                    bi += 1;
                }
            }
        } else {
            // Precompute AABB of all active spike piles (expanded by max possible hit radius) to skip 95%+ of bloons!
            let max_sp_pad = spike_r + 36.0;
            let mut sp_min_x = f32::INFINITY;
            let mut sp_max_x = f32::NEG_INFINITY;
            let mut sp_min_y = f32::INFINITY;
            let mut sp_max_y = f32::NEG_INFINITY;
            for sp in spike_piles.iter() {
                sp_min_x = sp_min_x.min(sp.x);
                sp_max_x = sp_max_x.max(sp.x);
                sp_min_y = sp_min_y.min(sp.y);
                sp_max_y = sp_max_y.max(sp.y);
            }
            sp_min_x -= max_sp_pad;
            sp_max_x += max_sp_pad;
            sp_min_y -= max_sp_pad;
            sp_max_y += max_sp_pad;
            let mut mine_blasts = [(0.0_f32, 0.0_f32); 8];
            while bi < bloons.len() {
                let b = &mut bloons[bi];
                let k_idx = b.kind as usize;
                let mut step_dist = speed_dt[k_idx] * round_speed_scale;
                if b.boosted {
                    step_dist *= bloon_boost_mult;
                }
                let has_float = (b.status_flags & STATUS_FLOAT_MASK) != 0;
                if has_float || (b.status_flags & STATUS_PERMAFROST) != 0 || sabo_active {
                    let mut st = if has_float {
                        bloon_statuses.get_copied(b.id)
                    } else {
                        Default::default()
                    };
                    if (b.status_flags & STATUS_FROZEN) != 0 {
                        st.freeze_s -= DT;
                        if st.freeze_s <= 0.0 {
                            st.freeze_s = 0.0;
                            b.status_flags &= !STATUS_FROZEN;
                        }
                    }
                    if (b.status_flags & STATUS_STUNNED) != 0 {
                        st.stun_s -= DT;
                        if st.stun_s <= 0.0 {
                            st.stun_s = 0.0;
                            b.status_flags &= !STATUS_STUNNED;
                        }
                    }
                    if (b.status_flags & STATUS_SLOWED) != 0 {
                        st.slow_s -= DT;
                        if st.slow_s <= 0.0 {
                            st.slow_s = 0.0;
                            st.slow_mult = 1.0;
                            b.status_flags &= !STATUS_SLOWED;
                        }
                    }
                    if (b.status_flags & (STATUS_FROZEN | STATUS_STUNNED)) != 0 {
                        step_dist = 0.0;
                    } else {
                        let mut slow = 1.0_f32;
                        if (b.status_flags & STATUS_SLOWED) != 0 {
                            slow = slow.min(st.slow_mult);
                        }
                        if (b.status_flags & STATUS_PERMAFROST) != 0 {
                            slow = slow.min(0.50);
                        }
                        if sabo_active {
                            slow = slow.min(0.50);
                        }
                        step_dist *= slow;
                    }
                    if (b.status_flags & STATUS_BURNING) != 0 {
                        st.burn_s -= DT;
                        st.burn_tick_s -= DT;
                        let mut burn_tick = false;
                        if st.burn_tick_s <= 0.0 {
                            st.burn_tick_s += burn_tick_interval;
                            burn_tick = true;
                        }
                        if st.burn_s <= 0.0 {
                            st.burn_s = 0.0;
                            b.status_flags &= !STATUS_BURNING;
                        }
                        if burn_tick {
                            bloon_statuses.set(b.id, st);
                            let (bpops, bcash, alive) = b.apply_damage(
                                1,
                                DamageType::Fire,
                                0,
                                &cfg.bloons,
                                map,
                                &mut next_id_s,
                                scratch_children,
                                bloon_statuses,
                            );
                            spike_pops += bpops as u64;
                            spike_cash += bcash;
                            if !alive {
                                bloons.swap_remove(bi);
                                continue;
                            }
                            if (b.status_flags & STATUS_FLOAT_MASK) == 0 {
                                bloon_statuses.remove(b.id);
                            }
                        } else if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            bloon_statuses.set(b.id, st);
                        } else {
                            bloon_statuses.remove(b.id);
                        }
                    } else if has_float {
                        if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                            bloon_statuses.set(b.id, st);
                        } else {
                            bloon_statuses.remove(b.id);
                        }
                    }
                }
                b.dist += step_dist;

                // Regrow mechanic
                if b.regrow && (b.kind as u8) < (b.original_kind as u8) {
                    b.regrow_timer -= DT;
                    if b.regrow_timer <= 0.0 {
                        b.regrow_timer += cfg.bloons.regrow_interval_s;
                        if let Some(parent) = b.kind.regrow_parent() {
                            if (parent as u8) <= (b.original_kind as u8) {
                                b.kind = parent;
                                b.hp = cfg.bloons.get(parent).hp;
                            }
                        }
                    }
                }

                let path = map.path_for_lane(b.is_sent, b.lane_idx);
                if b.dist >= path.total_length {
                    let leak = rbe_lut[k_idx];
                    *lives -= leak;
                    if (b.status_flags & STATUS_FLOAT_MASK) != 0 {
                        bloon_statuses.remove(b.id);
                    }
                    bloons.swap_remove(bi);
                    continue;
                }
                let (nx, ny) = path.sample_pos_inbounds(b.dist);
                b.x = nx;
                b.y = ny;

                // Check Red Hot Spikes & Spike Factory piles (AABB fast-reject skips 95%+ of bloons!)
                let mut killed_by_spikes = false;
                let mut mine_blasts_len = 0usize;
                if !spike_piles.is_empty()
                    && b.x >= sp_min_x
                    && b.x <= sp_max_x
                    && b.y >= sp_min_y
                    && b.y <= sp_max_y
                {
                    let b_rad = rad_lut[b.kind as usize];
                    let hit_r = spike_r + b_rad;
                    let hit_r2 = hit_r * hit_r;
                    let mut sp_i = 0;
                    while sp_i < spike_piles.len() {
                        let dx = b.x - spike_piles[sp_i].x;
                        let dy = b.y - spike_piles[sp_i].y;
                        if dx * dx + dy * dy <= hit_r2
                            && spike_piles[sp_i].pierce_left > 0
                            && !b.is_immune(spike_piles[sp_i].dmg_type, &cfg.bloons)
                        {
                            let sp = &mut spike_piles[sp_i];
                            let per_spike = 1
                                + if b.kind == BloonKind::Ceramic { sp.ceramic_bonus } else { 0 }
                                + if cfg.bloons.is_moab[b.kind as usize] { sp.moab_bonus } else { 0 };
                            let needed = ((b.hp.max(1) + per_spike - 1) / per_spike.max(1)) as u16;
                            let consumed = sp.pierce_left.min(needed.max(1));
                            let base_dmg = consumed as i32;
                            let ceram_bonus = base_dmg * sp.ceramic_bonus;
                            let moab_bonus = base_dmg * sp.moab_bonus;
                            let dt_sp = sp.dmg_type;
                            let is_mine = sp.is_mine;
                            let (mx, my) = (sp.x, sp.y);
                            sp.pierce_left -= consumed;
                            let (pops, cash, alive) = b.apply_damage_ext(
                                base_dmg,
                                dt_sp,
                                ceram_bonus,
                                moab_bonus,
                                &cfg.bloons,
                                map,
                                &mut next_id_s,
                                scratch_children,
                                bloon_statuses,
                            );
                            spike_pops += pops as u64;
                            spike_cash += cash;
                            if sp.pierce_left == 0 {
                                if is_mine && mine_blasts_len < mine_blasts.len() {
                                    mine_blasts[mine_blasts_len] = (mx, my);
                                    mine_blasts_len += 1;
                                }
                                spike_piles.swap_remove(sp_i);
                            } else {
                                sp_i += 1;
                            }
                            if !alive {
                                killed_by_spikes = true;
                                break;
                            }
                        } else {
                            sp_i += 1;
                        }
                    }
                }

                if killed_by_spikes {
                    bloons.swap_remove(bi);
                } else {
                    bi += 1;
                }
                if mine_blasts_len > 0 {
                    for &(mx, my) in &mine_blasts[..mine_blasts_len] {
                        let (mp, mc) = extra_towers::trigger_spiked_mine_blast(
                            mx, my, bloons, scratch_children, &mut next_id_s, bloon_statuses, cfg, map,
                        );
                        spike_pops += mp;
                        spike_cash += mc;
                    }
                    bi = bi.min(bloons.len());
                }
            }
        }
        if !scratch_children.is_empty() {
            bloons.extend(scratch_children.drain(..));
        }
        p.next_entity_id = next_id_s;
        p.total_pops += spike_pops;
        p.cash += spike_cash as f32;
    }

    fn step_round_progression(&mut self) {
        if !self.round_all_spawned {
            return;
        }
        self.stall_timer_s += DT;

        // Authentic BTDB1 anti-stall: if EITHER player clears all their natural AI bloons
        // from the current round, start the post-clear countdown for round advancement.
        let mut either_cleared = false;
        for p in &mut self.players {
            let has_natural = p.bloons.iter().any(|b| !b.is_sent);
            if !has_natural {
                p.round_clear_timer_s += DT;
                if p.round_clear_timer_s >= self.config.rounds.post_clear_delay_s {
                    either_cleared = true;
                }
            } else {
                p.round_clear_timer_s = 0.0;
            }
        }

        if either_cleared || self.stall_timer_s >= self.config.rounds.max_stall_after_spawn_s {
            self.advance_round();
        }
    }

    fn advance_round(&mut self) {
        // Settle end-of-round Banana Farm payouts & Monkey Bank / BIA compound interest + BIA eco bonus
        let fcfg = &self.config.towers.banana_farm;
        for p in &mut self.players {
            let mut end_cash = 0.0_f32;
            let mut end_eco = 0.0_f32;
            for t in &mut p.towers {
                if t.kind == TowerKind::BananaFarm {
                    if t.is_bank() {
                        if t.bunches_emitted_this_round == 255 {
                            // Upgraded x-2 -> x-3 Monkey Bank mid-round: skip first partial-round deposit.
                            t.bunches_emitted_this_round = 0;
                            continue;
                        }
                        let skip_bia_bonus = t.bunches_emitted_this_round == 254;
                        t.bunches_emitted_this_round = 0;
                        let p1_idx = (t.path1 as usize).min(2);
                        let (deposit, rate, cap) = if t.path2 >= 4 && !skip_bia_bonus {
                            end_eco += fcfg.bia_eco_per_round;
                            (
                                fcfg.bia_income_by_p1[p1_idx],
                                fcfg.bia_interest_rate,
                                fcfg.bia_capacity,
                            )
                        } else {
                            end_eco += fcfg.bank_eco_per_round;
                            (
                                fcfg.bank_income_by_p1[p1_idx],
                                fcfg.bank_interest_rate,
                                fcfg.bank_capacity,
                            )
                        };
                        t.bank_balance = ((t.bank_balance + deposit) * (1.0 + rate))
                            .floor()
                            .min(cap);
                    } else {
                        let total_bunches = fcfg.bunches_per_round[t.path1 as usize];
                        if t.bunches_emitted_this_round < total_bunches {
                            let rem = total_bunches - t.bunches_emitted_this_round;
                            let mut val = fcfg.value_per_bunch[t.path1 as usize];
                            if t.path2 >= 2 {
                                val *= fcfg.valuable_bananas_mult;
                            }
                            end_cash += (rem as f32) * val;
                        }
                        t.bunches_emitted_this_round = 0;
                    }
                } else if t.kind == TowerKind::Cobra && t.path1 >= 1 {
                    // Authentic BTDB1 Wired Funds: +($70 + round) passive income per round!
                    end_cash += self.config.towers.extra.cobra.wired_funds_base_cash + self.round as f32;
                }
            }
            p.cash += end_cash;
            p.eco += end_eco;
            p.round_clear_timer_s = 0.0;
            // Red Hot Spikes disappear after 2 rounds!
            p.spike_piles.retain_mut(|sp| {
                sp.rounds_left = sp.rounds_left.saturating_sub(1);
                sp.rounds_left > 0
            });
        }

        self.round += 1;
        self.round_elapsed_s = 0.0;
        self.round_all_spawned = false;
        self.stall_timer_s = 0.0;
        self.load_round_spec(self.round);
    }

    fn check_winner(&mut self) {
        let p0_dead = self.players[0].lives <= 0;
        let p1_dead = self.players[1].lives <= 0;
        if p0_dead && p1_dead {
            self.winner = Some(Winner::Draw);
        } else if p0_dead {
            self.winner = Some(Winner::Player1);
        } else if p1_dead {
            self.winner = Some(Winner::Player0);
        } else if self.round > self.config.rounds.max_round {
            self.winner = Some(Winner::Draw);
        }
    }
}

#[inline(always)]
fn projectile_out_of_bounds(pr: &Projectile, map_w: f32, map_h: f32) -> bool {
    if pr.homing_turn_rate > 0.0 {
        pr.x < -220.0 || pr.x > map_w + 220.0 || pr.y < -220.0 || pr.y > map_h + 220.0
    } else {
        (pr.x < 0.0 && pr.vx <= 0.0)
            || (pr.x > map_w && pr.vx >= 0.0)
            || (pr.y < 0.0 && pr.vy <= 0.0)
            || (pr.y > map_h && pr.vy >= 0.0)
            || pr.x < -300.0
            || pr.x > map_w + 300.0
            || pr.y < -300.0
            || pr.y > map_h + 300.0
    }
}

#[inline]
fn sync_proj_hits(proj_len: usize, proj_hits: &mut Vec<HitIds>, arena: &mut HitIdArena) {
    let hit_len = proj_hits.len();
    if proj_len > hit_len {
        proj_hits.resize(proj_len, HitIds::new());
    } else if proj_len < hit_len {
        for h in &mut proj_hits[proj_len..] {
            h.release(arena);
        }
        proj_hits.truncate(proj_len);
    }
}

const GRID_MAX_WORDS: usize = 8; // 8 * 64 = 512 bloons directly indexed in L1 SoA + 8x8 bitsets
const GRID_MAX_BLOONS: usize = GRID_MAX_WORDS * 64;
const SMALL_WORDS: usize = 8; // 8 * 64 = 512 bloons in L1-resident AVX-512 SoA (zero cell_occ build/clear!)
const SMALL_LIMIT: usize = SMALL_WORDS * 64;

#[repr(align(64))]
struct AlignedSoA([f32; GRID_MAX_BLOONS]);

#[repr(align(64))]
struct AlignedSoAU8([u8; GRID_MAX_BLOONS]);

#[allow(dead_code)]
#[repr(align(32))]
struct CamoInfLut([[f32; 8]; 256]);

#[allow(dead_code)]
const fn build_camo_inf_lut() -> CamoInfLut {
    let mut tbl = [[0.0_f32; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut lane = 0usize;
        while lane < 8 {
            if ((mask >> lane) & 1) != 0 {
                tbl[mask][lane] = f32::INFINITY;
            }
            lane += 1;
        }
        mask += 1;
    }
    CamoInfLut(tbl)
}

#[allow(dead_code)]
static CAMO_INF_LUT: CamoInfLut = build_camo_inf_lut();

pub(crate) struct SpatialGrid {
    // L1-resident SoA arrays (8 KB total) shared across BOTH small_mode (<=64) and large_mode (<=512)
    bx: AlignedSoA,
    by: AlignedSoA,
    bdist: AlignedSoA,
    br: AlignedSoA,
    tbr: AlignedSoA,
    bkind: AlignedSoAU8,
    len_small: usize,
    camo_mask: [u64; GRID_MAX_WORDS],
    any_camo: bool,
    pub(crate) small_mode: bool,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,

    // Exact-order 8x8 per-cell bitsets for > 64 bloons
    cell_occ: [[u64; GRID_MAX_WORDS]; 64],
    bloon_cells: Vec<u8>,
    dirty_cells: u64,
    dirty_words: usize,
    global_mask: u64,
    max_bloon_r: f32,
    max_target_r: f32,
    inv_cx: f32,
    inv_cy: f32,
}

impl SpatialGrid {
    fn new() -> Self {
        Self {
            bx: AlignedSoA([f32::INFINITY; GRID_MAX_BLOONS]),
            by: AlignedSoA([f32::INFINITY; GRID_MAX_BLOONS]),
            bdist: AlignedSoA([0.0; GRID_MAX_BLOONS]),
            br: AlignedSoA([0.0; GRID_MAX_BLOONS]),
            tbr: AlignedSoA([0.0; GRID_MAX_BLOONS]),
            bkind: AlignedSoAU8([0; GRID_MAX_BLOONS]),
            len_small: 0,
            camo_mask: [0; GRID_MAX_WORDS],
            any_camo: false,
            small_mode: true,
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
            cell_occ: [[0; GRID_MAX_WORDS]; 64],
            bloon_cells: Vec::with_capacity(256),
            dirty_cells: 0,
            dirty_words: 0,
            global_mask: 0,
            max_bloon_r: 0.0,
            max_target_r: 0.0,
            inv_cx: 0.0,
            inv_cy: 0.0,
        }
    }

    #[inline]
    fn clear_cell_occ(&mut self) {
        let mut d = self.dirty_cells;
        if d != 0 {
            let dw = self.dirty_words;
            while d != 0 {
                let c = d.trailing_zeros() as usize;
                d &= d - 1;
                let row = unsafe { self.cell_occ.get_unchecked_mut(c) };
                for w in 0..dw {
                    unsafe {
                        *row.get_unchecked_mut(w) = 0;
                    }
                }
            }
            self.dirty_cells = 0;
            self.dirty_words = 0;
        }
    }

    #[inline]
    fn build(&mut self, bloons: &[Bloon], cfg: &GameConfig, inv_cx: f32, inv_cy: f32) {
        let n = bloons.len();
        self.inv_cx = inv_cx;
        self.inv_cy = inv_cy;
        let radii = &cfg.bloons.radius;
        let target_radii = &cfg.bloons.target_radius;

        if n <= SMALL_LIMIT {
            self.small_mode = true;
            self.len_small = n;
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut max_r = 0.0_f32;
            let mut max_tr = 0.0_f32;
            let mut cmask = [0u64; SMALL_WORDS];
            let mut any_c = 0u64;

            for (i, b) in bloons.iter().enumerate() {
                let x = b.x;
                let y = b.y;
                let r = radii[b.kind as usize];
                let tr = target_radii[b.kind as usize];
                unsafe {
                    *self.bx.0.get_unchecked_mut(i) = x;
                    *self.by.0.get_unchecked_mut(i) = y;
                    *self.bdist.0.get_unchecked_mut(i) = b.dist;
                    *self.br.0.get_unchecked_mut(i) = r;
                    *self.tbr.0.get_unchecked_mut(i) = tr;
                    *self.bkind.0.get_unchecked_mut(i) = b.kind as u8;
                }
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
                if r > max_r { max_r = r; }
                if tr > max_tr { max_tr = tr; }
                let cb = b.camo as u64;
                any_c |= cb;
                unsafe {
                    *cmask.get_unchecked_mut(i >> 6) |= cb << (i & 63);
                }
            }
            let padded = (n + 15) & !15;
            for i in n..padded {
                unsafe {
                    *self.bx.0.get_unchecked_mut(i) = f32::INFINITY;
                    *self.by.0.get_unchecked_mut(i) = f32::INFINITY;
                    *self.br.0.get_unchecked_mut(i) = 0.0;
                    *self.tbr.0.get_unchecked_mut(i) = 0.0;
                }
            }
            self.min_x = min_x;
            self.max_x = max_x;
            self.min_y = min_y;
            self.max_y = max_y;
            self.max_bloon_r = max_r;
            self.max_target_r = max_tr;
            self.camo_mask[..SMALL_WORDS].copy_from_slice(&cmask);
            self.any_camo = any_c != 0;
            return;
        }

        self.build_grid_large(bloons, cfg, inv_cx, inv_cy);
    }

    fn build_grid_large(&mut self, bloons: &[Bloon], cfg: &GameConfig, inv_cx: f32, inv_cy: f32) {
        self.clear_cell_occ();
        self.small_mode = false;
        self.global_mask = 0;
        self.bloon_cells.clear();
        self.camo_mask = [0; GRID_MAX_WORDS];

        let n = bloons.len();
        if self.bloon_cells.capacity() < n {
            self.bloon_cells.reserve(n - self.bloon_cells.len());
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_r = 0.0_f32;
        let mut max_tr = 0.0_f32;
        let mut gmask = 0u64;
        let mut any_c = 0u64;
        let radii = &cfg.bloons.radius;
        let target_radii = &cfg.bloons.target_radius;
        for (bi, b) in bloons.iter().enumerate() {
            let x = b.x;
            let y = b.y;
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
            let r = radii[b.kind as usize];
            let tr = target_radii[b.kind as usize];
            if r > max_r { max_r = r; }
            if tr > max_tr { max_tr = tr; }
            let c = grid_cell_idx(x, y, inv_cx, inv_cy);
            self.bloon_cells.push(c as u8);
            let bit = 1u64 << c;
            gmask |= bit;
            if bi < GRID_MAX_BLOONS {
                let w = bi >> 6;
                let bbit = 1u64 << (bi & 63);
                let cb = b.camo as u64;
                any_c |= cb;
                unsafe {
                    *self.bx.0.get_unchecked_mut(bi) = x;
                    *self.by.0.get_unchecked_mut(bi) = y;
                    *self.bdist.0.get_unchecked_mut(bi) = b.dist;
                    *self.br.0.get_unchecked_mut(bi) = r;
                    *self.tbr.0.get_unchecked_mut(bi) = tr;
                    *self.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                    *self.camo_mask.get_unchecked_mut(w) |= cb << (bi & 63);
                    *self.cell_occ.get_unchecked_mut(c).get_unchecked_mut(w) |= bbit;
                }
            }
        }
        self.min_x = min_x;
        self.max_x = max_x;
        self.min_y = min_y;
        self.max_y = max_y;
        self.global_mask = gmask;
        self.dirty_cells = gmask;
        self.dirty_words = ((n + 63) >> 6).min(GRID_MAX_WORDS);
        self.max_bloon_r = max_r;
        self.max_target_r = max_tr;
        self.any_camo = any_c != 0;
    }

    #[inline]
    fn insert_range(&mut self, bloons: &[Bloon], start_idx: usize, cfg: &GameConfig) {
        let n = bloons.len();
        let radii = &cfg.bloons.radius;
        let target_radii = &cfg.bloons.target_radius;
        if self.small_mode {
            if n <= SMALL_LIMIT {
                for bi in start_idx..n {
                    let b = unsafe { bloons.get_unchecked(bi) };
                    let x = b.x;
                    let y = b.y;
                    let r = radii[b.kind as usize];
                    let tr = target_radii[b.kind as usize];
                    let bw = bi >> 6;
                    let bbit = 1u64 << (bi & 63);
                    unsafe {
                        *self.bx.0.get_unchecked_mut(bi) = x;
                        *self.by.0.get_unchecked_mut(bi) = y;
                        *self.bdist.0.get_unchecked_mut(bi) = b.dist;
                        *self.br.0.get_unchecked_mut(bi) = r;
                        *self.tbr.0.get_unchecked_mut(bi) = tr;
                        *self.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                    }
                    if x < self.min_x { self.min_x = x; }
                    if x > self.max_x { self.max_x = x; }
                    if y < self.min_y { self.min_y = y; }
                    if y > self.max_y { self.max_y = y; }
                    if r > self.max_bloon_r { self.max_bloon_r = r; }
                    if tr > self.max_target_r { self.max_target_r = tr; }
                    if b.camo {
                        unsafe {
                            *self.camo_mask.get_unchecked_mut(bw) |= bbit;
                        }
                        self.any_camo = true;
                    } else {
                        unsafe {
                            *self.camo_mask.get_unchecked_mut(bw) &= !bbit;
                        }
                    }
                }
                let padded = (n + 15) & !15;
                for i in n..padded {
                    unsafe {
                        *self.bx.0.get_unchecked_mut(i) = f32::INFINITY;
                        *self.by.0.get_unchecked_mut(i) = f32::INFINITY;
                        *self.br.0.get_unchecked_mut(i) = 0.0;
                        *self.tbr.0.get_unchecked_mut(i) = 0.0;
                    }
                }
                self.len_small = n;
                return;
            } else {
                self.build_grid_large(bloons, cfg, self.inv_cx, self.inv_cy);
                return;
            }
        }

        for bi in start_idx..n {
            let b = unsafe { bloons.get_unchecked(bi) };
            let x = b.x;
            let y = b.y;
            if x < self.min_x { self.min_x = x; }
            if x > self.max_x { self.max_x = x; }
            if y < self.min_y { self.min_y = y; }
            if y > self.max_y { self.max_y = y; }
            let r = radii[b.kind as usize];
            let tr = target_radii[b.kind as usize];
            if r > self.max_bloon_r { self.max_bloon_r = r; }
            if tr > self.max_target_r { self.max_target_r = tr; }
            let c = grid_cell_idx(x, y, self.inv_cx, self.inv_cy);
            self.bloon_cells.push(c as u8);
            let bit = 1u64 << c;
            self.global_mask |= bit;
            self.dirty_cells |= bit;
            if bi < GRID_MAX_BLOONS {
                let w = bi >> 6;
                let bbit = 1u64 << (bi & 63);
                unsafe {
                    *self.bx.0.get_unchecked_mut(bi) = x;
                    *self.by.0.get_unchecked_mut(bi) = y;
                    *self.bdist.0.get_unchecked_mut(bi) = b.dist;
                    *self.br.0.get_unchecked_mut(bi) = r;
                    *self.tbr.0.get_unchecked_mut(bi) = tr;
                    *self.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                    *self.cell_occ.get_unchecked_mut(c).get_unchecked_mut(w) |= bbit;
                    if b.camo {
                        *self.camo_mask.get_unchecked_mut(w) |= bbit;
                        self.any_camo = true;
                    } else {
                        *self.camo_mask.get_unchecked_mut(w) &= !bbit;
                    }
                }
            }
        }
        let nw = ((n + 63) >> 6).min(GRID_MAX_WORDS);
        if nw > self.dirty_words {
            self.dirty_words = nw;
        }
    }

    #[inline]
    fn update_pos(&mut self, bi: usize, nx: f32, ny: f32, ndist: f32) {
        if bi < GRID_MAX_BLOONS {
            unsafe {
                *self.bx.0.get_unchecked_mut(bi) = nx;
                *self.by.0.get_unchecked_mut(bi) = ny;
                *self.bdist.0.get_unchecked_mut(bi) = ndist;
            }
            if !self.small_mode {
                let old_c = unsafe { *self.bloon_cells.get_unchecked(bi) } as usize;
                let new_c = grid_cell_idx(nx, ny, self.inv_cx, self.inv_cy);
                if new_c != old_c {
                    let w = bi >> 6;
                    let bbit = 1u64 << (bi & 63);
                    let cbit = 1u64 << new_c;
                    unsafe {
                        *self.cell_occ.get_unchecked_mut(old_c).get_unchecked_mut(w) &= !bbit;
                        *self.cell_occ.get_unchecked_mut(new_c).get_unchecked_mut(w) |= bbit;
                        *self.bloon_cells.get_unchecked_mut(bi) = new_c as u8;
                    }
                    self.global_mask |= cbit;
                    self.dirty_cells |= cbit;
                }
            }
        }
        if nx < self.min_x { self.min_x = nx; }
        if nx > self.max_x { self.max_x = nx; }
        if ny < self.min_y { self.min_y = ny; }
        if ny > self.max_y { self.max_y = ny; }
    }

    /// Fused AVX-512 AABB + exact swept segment-circle collision test for 1 word of 64 bloons `[w*64..w*64+64)`.
    /// Broadcasts AABB bounds once, returns 0 immediately if AABB is empty (zero division / swept math),
    /// and runs exact AVX-512 swept test only on 16-bloon chunks that overlap the AABB!
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn swept_hit_mask_word(
        &self,
        w: usize,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
        old_x: f32,
        old_y: f32,
        abx: f32,
        aby: f32,
        inv_ab_len_sq: &mut f32,
        pr_r: f32,
        sees_camo: bool,
    ) -> u64 {
        let base = w << 6;
        let cnt = (self.len_small - base).min(64);
        let cmask = if sees_camo { 0u64 } else { unsafe { *self.camo_mask.get_unchecked(w) } };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use std::arch::x86_64::*;
            let vmin_x = _mm512_set1_ps(min_x);
            let vmax_x = _mm512_set1_ps(max_x);
            let vmin_y = _mm512_set1_ps(min_y);
            let vmax_y = _mm512_set1_ps(max_y);
            let bx_ptr = self.bx.0.as_ptr().add(base);
            let by_ptr = self.by.0.as_ptr().add(base);
            let br_ptr = self.br.0.as_ptr().add(base);

            let padded = (cnt + 15) & !15;
            let mut out = 0u64;
            let mut off = 0usize;
            while off < padded {
                let x = _mm512_load_ps(bx_ptr.add(off));
                let y = _mm512_load_ps(by_ptr.add(off));
                let m = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, vmin_x)
                    & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x, vmax_x)
                    & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(y, vmin_y)
                    & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(y, vmax_y)
                    & !((cmask >> off) as u16);
                if m != 0 {
                    let inv_ab2 = if *inv_ab_len_sq < 0.0 {
                        let ab2 = abx * abx + aby * aby;
                        let v = if ab2 > 1e-8 { 1.0 / ab2 } else { 0.0 };
                        *inv_ab_len_sq = v;
                        v
                    } else {
                        *inv_ab_len_sq
                    };
                    let apx = _mm512_sub_ps(x, _mm512_set1_ps(old_x));
                    let apy = _mm512_sub_ps(y, _mm512_set1_ps(old_y));
                    let d2 = if inv_ab2 == 0.0 {
                        _mm512_fmadd_ps(apx, apx, _mm512_mul_ps(apy, apy))
                    } else {
                        let vabx = _mm512_set1_ps(abx);
                        let vaby = _mm512_set1_ps(aby);
                        let dot = _mm512_fmadd_ps(apx, vabx, _mm512_mul_ps(apy, vaby));
                        let t = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(dot, _mm512_set1_ps(inv_ab2)), _mm512_setzero_ps()),
                            _mm512_set1_ps(1.0),
                        );
                        let dx = _mm512_fnmadd_ps(vabx, t, apx);
                        let dy = _mm512_fnmadd_ps(vaby, t, apy);
                        _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy))
                    };
                    let hr = _mm512_add_ps(_mm512_set1_ps(pr_r), _mm512_load_ps(br_ptr.add(off)));
                    let h = _mm512_mask_cmp_ps_mask::<_CMP_LE_OQ>(m, d2, _mm512_mul_ps(hr, hr));
                    out |= (h as u64) << off;
                }
                off += 16;
            }
            return out;
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            let mut cand = self.aabb_mask_word(w, min_x, max_x, min_y, max_y, sees_camo);
            if cand == 0 {
                return 0;
            }
            let inv_ab2 = if *inv_ab_len_sq < 0.0 {
                let ab2 = abx * abx + aby * aby;
                let v = if ab2 > 1e-8 { 1.0 / ab2 } else { 0.0 };
                *inv_ab_len_sq = v;
                v
            } else {
                *inv_ab_len_sq
            };
            let mut out = 0u64;
            while cand != 0 {
                let tz = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let bi = base + tz;
                let apx = unsafe { *self.bx.0.get_unchecked(bi) } - old_x;
                let apy = unsafe { *self.by.0.get_unchecked(bi) } - old_y;
                let d2 = if inv_ab2 == 0.0 {
                    apx * apx + apy * apy
                } else {
                    let t = ((apx * abx + apy * aby) * inv_ab2).clamp(0.0, 1.0);
                    let dx = apx - abx * t;
                    let dy = apy - aby * t;
                    dx * dx + dy * dy
                };
                let hr = pr_r + unsafe { *self.br.0.get_unchecked(bi) };
                if d2 <= hr * hr {
                    out |= 1u64 << tz;
                }
            }
            let _ = (cnt, cmask);
            out
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn on_swap_remove_small_word(
        &mut self,
        bi: usize,
        old_last: usize,
        w: usize,
        tz: usize,
        old_x: f32,
        old_y: f32,
        abx: f32,
        aby: f32,
        inv_ab_len_sq: f32,
        pr_r: f32,
        sees_camo: bool,
        hit_bits: &mut u64,
    ) {
        let lw = old_last >> 6;
        let lbit_idx = old_last & 63;
        if bi != old_last {
            let lx = unsafe { *self.bx.0.get_unchecked(old_last) };
            let ly = unsafe { *self.by.0.get_unchecked(old_last) };
            let ld = unsafe { *self.bdist.0.get_unchecked(old_last) };
            let lr = unsafe { *self.br.0.get_unchecked(old_last) };
            let ltr = unsafe { *self.tbr.0.get_unchecked(old_last) };
            let lk = unsafe { *self.bkind.0.get_unchecked(old_last) };
            unsafe {
                *self.bx.0.get_unchecked_mut(bi) = lx;
                *self.by.0.get_unchecked_mut(bi) = ly;
                *self.bdist.0.get_unchecked_mut(bi) = ld;
                *self.br.0.get_unchecked_mut(bi) = lr;
                *self.tbr.0.get_unchecked_mut(bi) = ltr;
                *self.bkind.0.get_unchecked_mut(bi) = lk;
            }
            let moved_camo = (unsafe { *self.camo_mask.get_unchecked(lw) } >> lbit_idx) & 1;
            unsafe {
                *self.camo_mask.get_unchecked_mut(lw) &= !(1u64 << lbit_idx);
                let cw = self.camo_mask.get_unchecked_mut(w);
                *cw = (*cw & !(1u64 << tz)) | (moved_camo << tz);
            }
            if lw == w {
                let moved_hit = (*hit_bits >> lbit_idx) & 1;
                *hit_bits &= !(1u64 << lbit_idx);
                *hit_bits = (*hit_bits & !(1u64 << tz)) | (moved_hit << tz);
            } else {
                let mut still_hits = sees_camo || moved_camo == 0;
                if still_hits {
                    let apx = lx - old_x;
                    let apy = ly - old_y;
                    let d2 = if inv_ab_len_sq == 0.0 {
                        apx * apx + apy * apy
                    } else {
                        let t = ((apx * abx + apy * aby) * inv_ab_len_sq).clamp(0.0, 1.0);
                        let dx = apx - abx * t;
                        let dy = apy - aby * t;
                        dx * dx + dy * dy
                    };
                    let hr = pr_r + lr;
                    still_hits = d2 <= hr * hr;
                }
                if !still_hits {
                    *hit_bits &= !(1u64 << tz);
                }
            }
        } else {
            unsafe {
                *self.camo_mask.get_unchecked_mut(w) &= !(1u64 << tz);
            }
            *hit_bits &= !(1u64 << tz);
        }
        unsafe {
            *self.bx.0.get_unchecked_mut(old_last) = f32::INFINITY;
            *self.by.0.get_unchecked_mut(old_last) = f32::INFINITY;
            *self.br.0.get_unchecked_mut(old_last) = 0.0;
            *self.tbr.0.get_unchecked_mut(old_last) = 0.0;
        }
        self.len_small = old_last;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn on_swap_remove_small_aabb_word(
        &mut self,
        bi: usize,
        old_last: usize,
        w: usize,
        tz: usize,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
        sees_camo: bool,
        cand_bits: &mut u64,
    ) {
        let lw = old_last >> 6;
        let lbit_idx = old_last & 63;
        if bi != old_last {
            let lx = unsafe { *self.bx.0.get_unchecked(old_last) };
            let ly = unsafe { *self.by.0.get_unchecked(old_last) };
            let ld = unsafe { *self.bdist.0.get_unchecked(old_last) };
            let lr = unsafe { *self.br.0.get_unchecked(old_last) };
            let ltr = unsafe { *self.tbr.0.get_unchecked(old_last) };
            let lk = unsafe { *self.bkind.0.get_unchecked(old_last) };
            unsafe {
                *self.bx.0.get_unchecked_mut(bi) = lx;
                *self.by.0.get_unchecked_mut(bi) = ly;
                *self.bdist.0.get_unchecked_mut(bi) = ld;
                *self.br.0.get_unchecked_mut(bi) = lr;
                *self.tbr.0.get_unchecked_mut(bi) = ltr;
                *self.bkind.0.get_unchecked_mut(bi) = lk;
            }
            let moved_camo = (unsafe { *self.camo_mask.get_unchecked(lw) } >> lbit_idx) & 1;
            unsafe {
                *self.camo_mask.get_unchecked_mut(lw) &= !(1u64 << lbit_idx);
                let cw = self.camo_mask.get_unchecked_mut(w);
                *cw = (*cw & !(1u64 << tz)) | (moved_camo << tz);
            }
            if lw == w {
                let moved_in = (*cand_bits >> lbit_idx) & 1;
                *cand_bits &= !(1u64 << lbit_idx);
                *cand_bits = (*cand_bits & !(1u64 << tz)) | (moved_in << tz);
            } else {
                let in_box = lx >= min_x
                    && lx <= max_x
                    && ly >= min_y
                    && ly <= max_y
                    && (sees_camo || moved_camo == 0);
                if !in_box {
                    *cand_bits &= !(1u64 << tz);
                }
            }
        } else {
            unsafe {
                *self.camo_mask.get_unchecked_mut(w) &= !(1u64 << tz);
            }
            *cand_bits &= !(1u64 << tz);
        }
        unsafe {
            *self.bx.0.get_unchecked_mut(old_last) = f32::INFINITY;
            *self.by.0.get_unchecked_mut(old_last) = f32::INFINITY;
            *self.br.0.get_unchecked_mut(old_last) = 0.0;
            *self.tbr.0.get_unchecked_mut(old_last) = 0.0;
        }
        self.len_small = old_last;
    }

    #[inline(always)]
    fn aabb_mask_word(
        &self,
        w: usize,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
        sees_camo: bool,
    ) -> u64 {
        let base = w << 6;
        let rem = self.len_small - base;
        let cnt = rem.min(64);
        if w == 0 && cnt == 1 {
            let x = self.bx.0[0];
            let y = self.by.0[0];
            let hit = x >= min_x
                && x <= max_x
                && y >= min_y
                && y <= max_y
                && (sees_camo || (self.camo_mask[0] & 1) == 0);
            return hit as u64;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let mut mask = unsafe {
            use std::arch::x86_64::*;
            let vmin_x = _mm512_set1_ps(min_x);
            let vmax_x = _mm512_set1_ps(max_x);
            let vmin_y = _mm512_set1_ps(min_y);
            let vmax_y = _mm512_set1_ps(max_y);
            let bx_ptr = self.bx.0.as_ptr().add(base);
            let by_ptr = self.by.0.as_ptr().add(base);
            let x0 = _mm512_load_ps(bx_ptr);
            let y0 = _mm512_load_ps(by_ptr);
            let m0 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x0, vmin_x)
                & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x0, vmax_x)
                & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(y0, vmin_y)
                & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(y0, vmax_y);
            let mut acc = m0 as u64;
            if cnt > 16 {
                let padded = (cnt + 15) & !15;
                let mut off = 16usize;
                while off < padded {
                    let x = _mm512_load_ps(bx_ptr.add(off));
                    let y = _mm512_load_ps(by_ptr.add(off));
                    let m = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, vmin_x)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(x, vmax_x)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(y, vmin_y)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(y, vmax_y);
                    acc |= (m as u64) << off;
                    off += 16;
                }
            }
            acc
        };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512f")))]
        let mut mask = unsafe {
            use std::arch::x86_64::*;
            let vmin_x = _mm256_set1_ps(min_x);
            let vmax_x = _mm256_set1_ps(max_x);
            let vmin_y = _mm256_set1_ps(min_y);
            let vmax_y = _mm256_set1_ps(max_y);
            let bx_ptr = self.bx.0.as_ptr().add(base);
            let by_ptr = self.by.0.as_ptr().add(base);
            let x0 = _mm256_load_ps(bx_ptr);
            let y0 = _mm256_load_ps(by_ptr);
            let cx0 = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(x0, vmin_x),
                _mm256_cmp_ps::<_CMP_LE_OQ>(x0, vmax_x),
            );
            let cy0 = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GE_OQ>(y0, vmin_y),
                _mm256_cmp_ps::<_CMP_LE_OQ>(y0, vmax_y),
            );
            let mut acc = _mm256_movemask_ps(_mm256_and_ps(cx0, cy0)) as u32 as u64;
            if cnt > 8 {
                let padded = (cnt + 7) & !7;
                let mut off = 8usize;
                while off < padded {
                    let x = _mm256_load_ps(bx_ptr.add(off));
                    let y = _mm256_load_ps(by_ptr.add(off));
                    let cx = _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(x, vmin_x),
                        _mm256_cmp_ps::<_CMP_LE_OQ>(x, vmax_x),
                    );
                    let cy = _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(y, vmin_y),
                        _mm256_cmp_ps::<_CMP_LE_OQ>(y, vmax_y),
                    );
                    let bits8 = _mm256_movemask_ps(_mm256_and_ps(cx, cy)) as u32 as u64;
                    acc |= bits8 << off;
                    off += 8;
                }
            }
            acc
        };
        #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx2", target_feature = "avx512f"))))]
        let mut mask = {
            let mut acc = 0u64;
            for i in 0..cnt {
                let x = self.bx.0[base + i];
                let y = self.by.0[base + i];
                if x >= min_x && x <= max_x && y >= min_y && y <= max_y {
                    acc |= 1u64 << i;
                }
            }
            acc
        };
        if !sees_camo {
            mask &= !unsafe { *self.camo_mask.get_unchecked(w) };
        }
        mask
    }

    #[inline(always)]
    fn range_mask_word(&self, w: usize, tx: f32, ty: f32, max_r2: f32, sees_camo: bool) -> u64 {
        let base = w << 6;
        let rem = self.len_small - base;
        let cnt = rem.min(64);
        if w == 0 && cnt == 1 {
            let dx = self.bx.0[0] - tx;
            let dy = self.by.0[0] - ty;
            let hit = (dx * dx + dy * dy <= max_r2) && (sees_camo || (self.camo_mask[0] & 1) == 0);
            return hit as u64;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        let mut mask = unsafe {
            use std::arch::x86_64::*;
            let vtx = _mm512_set1_ps(tx);
            let vty = _mm512_set1_ps(ty);
            let vr2 = _mm512_set1_ps(max_r2);
            let bx_ptr = self.bx.0.as_ptr().add(base);
            let by_ptr = self.by.0.as_ptr().add(base);
            let dx0 = _mm512_sub_ps(_mm512_load_ps(bx_ptr), vtx);
            let dy0 = _mm512_sub_ps(_mm512_load_ps(by_ptr), vty);
            let d2_0 = _mm512_fmadd_ps(dx0, dx0, _mm512_mul_ps(dy0, dy0));
            let mut acc = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2_0, vr2) as u64;
            if cnt > 16 {
                let padded = (cnt + 15) & !15;
                let mut off = 16usize;
                while off < padded {
                    let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vtx);
                    let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vty);
                    let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                    acc |= (_mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2) as u64) << off;
                    off += 16;
                }
            }
            acc
        };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512f")))]
        let mut mask = unsafe {
            use std::arch::x86_64::*;
            let vtx = _mm256_set1_ps(tx);
            let vty = _mm256_set1_ps(ty);
            let vr2 = _mm256_set1_ps(max_r2);
            let bx_ptr = self.bx.0.as_ptr().add(base);
            let by_ptr = self.by.0.as_ptr().add(base);
            let dx0 = _mm256_sub_ps(_mm256_load_ps(bx_ptr), vtx);
            let dy0 = _mm256_sub_ps(_mm256_load_ps(by_ptr), vty);
            let d2_0 = _mm256_fmadd_ps(dx0, dx0, _mm256_mul_ps(dy0, dy0));
            let mut acc = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2_0, vr2)) as u32 as u64;
            if cnt > 8 {
                let padded = (cnt + 7) & !7;
                let mut off = 8usize;
                while off < padded {
                    let dx = _mm256_sub_ps(_mm256_load_ps(bx_ptr.add(off)), vtx);
                    let dy = _mm256_sub_ps(_mm256_load_ps(by_ptr.add(off)), vty);
                    let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                    let bits8 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d2, vr2)) as u32 as u64;
                    acc |= bits8 << off;
                    off += 8;
                }
            }
            acc
        };
        #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx2", target_feature = "avx512f"))))]
        let mut mask = {
            let mut acc = 0u64;
            for i in 0..cnt {
                let dx = self.bx.0[base + i] - tx;
                let dy = self.by.0[base + i] - ty;
                if dx * dx + dy * dy <= max_r2 {
                    acc |= 1u64 << i;
                }
            }
            acc
        };
        if !sees_camo {
            mask &= !unsafe { *self.camo_mask.get_unchecked(w) };
        }
        mask
    }

    #[inline(always)]
    fn gather_word(&self, mut mask: u64, w: usize) -> u64 {
        let mut acc = 0u64;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            acc |= unsafe { *self.cell_occ.get_unchecked(c).get_unchecked(w) };
        }
        acc
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn on_swap_remove_large_in_word(
        &mut self,
        bi: usize,
        old_last: usize,
        w: usize,
        tz: usize,
        query_mask: u64,
        sees_camo: bool,
        bloons_after_swap: &[Bloon],
        radii: &[f32; 14],
        target_radii: &[f32; 14],
        bits: &mut u64,
    ) {
        let dead_c = unsafe { *self.bloon_cells.get_unchecked(bi) } as usize;
        let bit_tz = 1u64 << tz;
        unsafe {
            *self.cell_occ.get_unchecked_mut(dead_c).get_unchecked_mut(w) &= !bit_tz;
        }
        if bi != old_last {
            let last_c = unsafe { *self.bloon_cells.get_unchecked(old_last) } as usize;
            unsafe {
                *self.bloon_cells.get_unchecked_mut(bi) = last_c as u8;
            }
            let moved_camo: u64;
            if old_last < GRID_MAX_BLOONS {
                let lw = old_last >> 6;
                let lbit_idx = old_last & 63;
                let lbit = 1u64 << lbit_idx;
                unsafe {
                    *self.bx.0.get_unchecked_mut(bi) = *self.bx.0.get_unchecked(old_last);
                    *self.by.0.get_unchecked_mut(bi) = *self.by.0.get_unchecked(old_last);
                    *self.bdist.0.get_unchecked_mut(bi) = *self.bdist.0.get_unchecked(old_last);
                    *self.br.0.get_unchecked_mut(bi) = *self.br.0.get_unchecked(old_last);
                    *self.tbr.0.get_unchecked_mut(bi) = *self.tbr.0.get_unchecked(old_last);
                    *self.bkind.0.get_unchecked_mut(bi) = *self.bkind.0.get_unchecked(old_last);
                    *self.cell_occ.get_unchecked_mut(last_c).get_unchecked_mut(lw) &= !lbit;
                    moved_camo = (*self.camo_mask.get_unchecked(lw) >> lbit_idx) & 1;
                    *self.camo_mask.get_unchecked_mut(lw) &= !lbit;
                }
                if lw == w {
                    *bits &= !lbit;
                }
            } else {
                let mb = unsafe { bloons_after_swap.get_unchecked(bi) };
                moved_camo = mb.camo as u64;
                unsafe {
                    *self.bx.0.get_unchecked_mut(bi) = mb.x;
                    *self.by.0.get_unchecked_mut(bi) = mb.y;
                    *self.bdist.0.get_unchecked_mut(bi) = mb.dist;
                    *self.br.0.get_unchecked_mut(bi) = radii[mb.kind as usize];
                    *self.tbr.0.get_unchecked_mut(bi) = target_radii[mb.kind as usize];
                    *self.bkind.0.get_unchecked_mut(bi) = mb.kind as u8;
                }
            }
            unsafe {
                let cw = self.camo_mask.get_unchecked_mut(w);
                *cw = (*cw & !bit_tz) | (moved_camo << tz);
                *self.cell_occ.get_unchecked_mut(last_c).get_unchecked_mut(w) |= bit_tz;
            }
            if (query_mask & (1u64 << last_c)) == 0 || (!sees_camo && moved_camo != 0) {
                *bits &= !bit_tz;
            }
        } else {
            unsafe {
                *self.camo_mask.get_unchecked_mut(w) &= !bit_tz;
            }
            *bits &= !bit_tz;
        }
        self.bloon_cells.pop();
    }

    #[inline]
    pub(crate) fn select_center_target_small(
        &self,
        bloons: &[Bloon],
        tx: f32,
        ty: f32,
        r: f32,
        sees_camo: bool,
        strong: bool,
    ) -> Option<usize> {
        if !self.small_mode || self.len_small == 0 {
            return None;
        }
        if tx + r < self.min_x || tx - r > self.max_x || ty + r < self.min_y || ty - r > self.max_y {
            return None;
        }
        let r2 = r * r;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if !strong {
            unsafe {
                use std::arch::x86_64::*;
                let vtx = _mm512_set1_ps(tx);
                let vty = _mm512_set1_ps(ty);
                let vr2 = _mm512_set1_ps(r2);
                let bx_ptr = self.bx.0.as_ptr();
                let by_ptr = self.by.0.as_ptr();
                let bd_ptr = self.bdist.0.as_ptr();
                let padded = (self.len_small + 15) & !15;
                let step_v = _mm512_set1_epi32(16);
                let mut cur_idx_v = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                let mut v_best = _mm512_set1_ps(-1.0_f32);
                let mut v_best_idx = _mm512_set1_epi32(i32::MAX);
                let mut off = 0usize;
                while off < padded {
                    let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vtx);
                    let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vty);
                    let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                    let mut k = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2);
                    if !sees_camo {
                        let cw = *self.camo_mask.get_unchecked(off >> 6);
                        k &= !((cw >> (off & 63)) as u16);
                    }
                    if k != 0 {
                        let bd = _mm512_load_ps(bd_ptr.add(off));
                        let better = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(k, bd, v_best);
                        v_best = _mm512_mask_mov_ps(v_best, better, bd);
                        v_best_idx = _mm512_mask_mov_epi32(v_best_idx, better, cur_idx_v);
                    }
                    cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                    off += 16;
                }
                let max_val = _mm512_reduce_max_ps(v_best);
                if max_val == -1.0_f32 {
                    return None;
                }
                let eq = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v_best, _mm512_set1_ps(max_val));
                return Some(_mm512_mask_reduce_min_epi32(eq, v_best_idx) as usize);
            }
        }
        let num_w = (self.len_small + 63) >> 6;
        let mut best_idx: Option<usize> = None;
        let mut best_dist = -1.0_f32;
        let mut best_rank = -1i32;
        for w in 0..num_w {
            let mut bits = self.range_mask_word(w, tx, ty, r2, sees_camo);
            let base = w << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let i = base + tz;
                if strong {
                    let rank = unsafe { *self.bkind.0.get_unchecked(i) } as i32;
                    let dist = unsafe { *self.bdist.0.get_unchecked(i) };
                    if rank > best_rank || (rank == best_rank && dist > best_dist) {
                        best_rank = rank;
                        best_dist = dist;
                        best_idx = Some(i);
                    }
                } else {
                    let dist = unsafe { *self.bdist.0.get_unchecked(i) };
                    if dist > best_dist {
                        best_dist = dist;
                        best_idx = Some(i);
                    }
                }
            }
        }
        let _ = bloons;
        best_idx
    }

    #[inline(always)]
    fn on_swap_remove_overflow(&mut self, bi: usize) {
        self.bloon_cells.swap_remove(bi);
    }
}

/// Opaque per-thread scratch space for `MatchState::step_with_scratch`.
pub struct SpatialScratch {
    grid: SpatialGrid,
    scratch_children: Vec<Bloon>,
}

impl SpatialScratch {
    pub fn new() -> Self {
        Self {
            grid: SpatialGrid::new(),
            scratch_children: Vec::with_capacity(64),
        }
    }
}

impl Default for SpatialScratch {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static SPATIAL_SCRATCH: RefCell<SpatialScratch> = RefCell::new(SpatialScratch::new());
}

#[inline(always)]
fn grid_cell_idx(x: f32, y: f32, inv_cx: f32, inv_cy: f32) -> usize {
    let cx = ((x * inv_cx) as i32).clamp(0, 7) as usize;
    let cy = ((y * inv_cy) as i32).clamp(0, 7) as usize;
    (cy << 3) | cx
}

#[inline(always)]
fn grid_aabb_mask(
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    inv_cx: f32,
    inv_cy: f32,
) -> u64 {
    let x0 = ((min_x * inv_cx) as i32).clamp(0, 7) as u32;
    let x1 = ((max_x * inv_cx) as i32).clamp(0, 7) as u32;
    let y0 = ((min_y * inv_cy) as i32).clamp(0, 7) as u32;
    let y1 = ((max_y * inv_cy) as i32).clamp(0, 7) as u32;
    let x_cols = (((1u64 << (x1 - x0 + 1)) - 1) << x0) * 0x0101_0101_0101_0101u64;
    let y_bytes = (u64::MAX >> ((7 - (y1 - y0)) * 8)) << (y0 * 8);
    x_cols & y_bytes
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_blast_detonation(
    bx: f32,
    by: f32,
    br: f32,
    dmg: i32,
    pierce: u16,
    dmg_type: DamageType,
    sees_camo: bool,
    bloons: &mut Vec<Bloon>,
    grid: &mut SpatialGrid,
    cfg: &GameConfig,
    map: &OffsideMap,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    scratch_children: &mut Vec<Bloon>,
    cash_from_pops: &mut i32,
) -> u64 {
    resolve_blast_detonation_ext(
        bx,
        by,
        br,
        dmg,
        0,
        0.0,
        pierce,
        dmg_type,
        sees_camo,
        bloons,
        grid,
        cfg,
        map,
        next_id,
        statuses,
        scratch_children,
        cash_from_pops,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn resolve_blast_detonation_ext(
    bx: f32,
    by: f32,
    br: f32,
    dmg: i32,
    moab_bonus: i32,
    stun_s: f32,
    pierce: u16,
    dmg_type: DamageType,
    sees_camo: bool,
    bloons: &mut Vec<Bloon>,
    grid: &mut SpatialGrid,
    cfg: &GameConfig,
    map: &OffsideMap,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    scratch_children: &mut Vec<Bloon>,
    cash_from_pops: &mut i32,
) -> u64 {
    let expand = br + grid.max_bloon_r;
    let min_x = bx - expand;
    let max_x = bx + expand;
    let min_y = by - expand;
    let max_y = by + expand;
    if max_x < grid.min_x || min_x > grid.max_x || max_y < grid.min_y || min_y > grid.max_y {
        return 0;
    }

    let radii = &cfg.bloons.radius;
    let mut rem = pierce;
    let mut proj_pops = 0u64;

    if grid.small_mode {
        let mut w = 0usize;
        while (w << 6) < grid.len_small && rem > 0 {
            let mut cand_bits = grid.aabb_mask_word(w, min_x, max_x, min_y, max_y, sees_camo);
            while cand_bits != 0 && rem > 0 {
                let tz = cand_bits.trailing_zeros() as usize;
                let bi = (w << 6) + tz;
                let b_x = unsafe { *grid.bx.0.get_unchecked(bi) };
                let b_y = unsafe { *grid.by.0.get_unchecked(bi) };
                let dx = b_x - bx;
                let dy = b_y - by;
                let hit_r = br + unsafe { *grid.br.0.get_unchecked(bi) };
                if dx * dx + dy * dy <= hit_r * hit_r {
                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                    let prev_ch = scratch_children.len();
                    let (pops, cash, alive) = b.apply_damage_ext_inplace(
                        dmg,
                        dmg_type,
                        0,
                        moab_bonus,
                        &cfg.bloons,
                        map,
                        next_id,
                        scratch_children,
                        statuses,
                    );
                    if pops > 0 {
                        rem -= 1;
                        *cash_from_pops += cash;
                        proj_pops += pops as u64;
                        if alive {
                            let nr = radii[b.kind as usize];
                            let tr = cfg.bloons.target_radius[b.kind as usize];
                            unsafe {
                                *grid.br.0.get_unchecked_mut(bi) = nr;
                                *grid.tbr.0.get_unchecked_mut(bi) = tr;
                                *grid.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                            }
                            if nr > grid.max_bloon_r {
                                grid.max_bloon_r = nr;
                            }
                            if tr > grid.max_target_r {
                                grid.max_target_r = tr;
                            }
                        }
                        if stun_s > 0.0 {
                            if alive {
                                b.apply_stun(stun_s, &cfg.bloons, statuses);
                            }
                            for ch in &mut scratch_children[prev_ch..] {
                                ch.apply_stun(stun_s, &cfg.bloons, statuses);
                            }
                        }
                    }
                    if !alive {
                        let old_last = bloons.len() - 1;
                        bloons.swap_remove(bi);
                        grid.on_swap_remove_small_aabb_word(
                            bi,
                            old_last,
                            w,
                            tz,
                            min_x,
                            max_x,
                            min_y,
                            max_y,
                            sees_camo,
                            &mut cand_bits,
                        );
                        continue;
                    }
                }
                cand_bits &= !(1u64 << tz);
            }
            w += 1;
        }
        return proj_pops;
    }

    let blast_mask =
        grid_aabb_mask(min_x, max_x, min_y, max_y, grid.inv_cx, grid.inv_cy) & grid.global_mask;
    if blast_mask == 0 {
        return 0;
    }

    let mut w = 0usize;
    while w < GRID_MAX_WORDS && (w << 6) < bloons.len() && rem > 0 {
        let mut bits = grid.gather_word(blast_mask, w);
        if !sees_camo {
            bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
        }
        while bits != 0 && rem > 0 {
            let tz = bits.trailing_zeros() as usize;
            let bi = (w << 6) + tz;
            let b_x = unsafe { *grid.bx.0.get_unchecked(bi) };
            let b_y = unsafe { *grid.by.0.get_unchecked(bi) };
            if b_x >= min_x && b_x <= max_x && b_y >= min_y && b_y <= max_y {
                let dx = b_x - bx;
                let dy = b_y - by;
                let hit_r = br + unsafe { *grid.br.0.get_unchecked(bi) };
                if dx * dx + dy * dy <= hit_r * hit_r {
                    let b = unsafe { bloons.get_unchecked_mut(bi) };
                    let prev_ch = scratch_children.len();
                    let (pops, cash, alive) = b.apply_damage_ext_inplace(
                        dmg,
                        dmg_type,
                        0,
                        moab_bonus,
                        &cfg.bloons,
                        map,
                        next_id,
                        scratch_children,
                        statuses,
                    );
                    if pops > 0 {
                        rem -= 1;
                        *cash_from_pops += cash;
                        proj_pops += pops as u64;
                        if alive {
                            let nr = radii[b.kind as usize];
                            let tr = cfg.bloons.target_radius[b.kind as usize];
                            unsafe {
                                *grid.br.0.get_unchecked_mut(bi) = nr;
                                *grid.tbr.0.get_unchecked_mut(bi) = tr;
                                *grid.bkind.0.get_unchecked_mut(bi) = b.kind as u8;
                            }
                            if nr > grid.max_bloon_r {
                                grid.max_bloon_r = nr;
                            }
                            if tr > grid.max_target_r {
                                grid.max_target_r = tr;
                            }
                        }
                        if stun_s > 0.0 {
                            if alive {
                                b.apply_stun(stun_s, &cfg.bloons, statuses);
                            }
                            for ch in &mut scratch_children[prev_ch..] {
                                ch.apply_stun(stun_s, &cfg.bloons, statuses);
                            }
                        }
                    }
                    if !alive {
                        let old_last = bloons.len() - 1;
                        bloons.swap_remove(bi);
                        grid.on_swap_remove_large_in_word(
                            bi,
                            old_last,
                            w,
                            tz,
                            blast_mask,
                            sees_camo,
                            bloons,
                            radii,
                            &cfg.bloons.target_radius,
                            &mut bits,
                        );
                        continue;
                    }
                }
            }
            bits &= !(1u64 << tz);
        }
        w += 1;
    }

    let mut bi = GRID_MAX_BLOONS;
    while bi < bloons.len() && rem > 0 {
        let b = &mut bloons[bi];
        if b.x < min_x || b.x > max_x || b.y < min_y || b.y > max_y || (b.camo && !sees_camo) {
            bi += 1;
            continue;
        }
        let b_rad = radii[b.kind as usize];
        let dx = b.x - bx;
        let dy = b.y - by;
        let hit_r = br + b_rad;
        if dx * dx + dy * dy <= hit_r * hit_r {
            let prev_ch = scratch_children.len();
            let (pops, cash, alive) = b.apply_damage_ext(
                dmg,
                dmg_type,
                0,
                moab_bonus,
                &cfg.bloons,
                map,
                next_id,
                scratch_children,
                statuses,
            );
            if pops > 0 {
                rem -= 1;
                *cash_from_pops += cash;
                proj_pops += pops as u64;
                if stun_s > 0.0 {
                    if alive {
                        b.apply_stun(stun_s, &cfg.bloons, statuses);
                    } else {
                        for ch in &mut scratch_children[prev_ch..] {
                            ch.apply_stun(stun_s, &cfg.bloons, statuses);
                        }
                    }
                }
            }
            if !alive {
                bloons.swap_remove(bi);
                grid.on_swap_remove_overflow(bi);
                continue;
            }
        }
        bi += 1;
    }

    proj_pops
}

#[cold]
#[inline(never)]
fn step_projectile_wall_bounce(pr: &mut Projectile, hits: &mut HitIds, map_w: f32, map_h: f32) {
    let mut bounced = false;
    if pr.x < pr.radius {
        pr.x = pr.radius;
        pr.vx = pr.vx.abs();
        bounced = true;
    } else if pr.x > map_w - pr.radius {
        pr.x = map_w - pr.radius;
        pr.vx = -pr.vx.abs();
        bounced = true;
    }
    if pr.y < pr.radius {
        pr.y = pr.radius;
        pr.vy = pr.vy.abs();
        bounced = true;
    } else if pr.y > map_h - pr.radius {
        pr.y = map_h - pr.radius;
        pr.vy = -pr.vy.abs();
        bounced = true;
    }
    if bounced {
        pr.bounces_left -= 1;
        hits.clear();
    }
}

#[cold]
#[inline(never)]
fn step_projectile_homing(
    pr: &mut Projectile,
    hits: &HitIds,
    arena: &HitIdArena,
    bloons: &[Bloon],
    grid: &SpatialGrid,
) {
    if let Some((best_dx, best_dy, best_d2)) = find_homing_target(pr, hits, arena, bloons, grid) {
        if best_d2 > 1e-12 {
            let vx = pr.vx;
            let vy = pr.vy;
            let v2 = vx * vx + vy * vy;
            let dot = vx * best_dx + vy * best_dy;
            let cross = vx * best_dy - vy * best_dx;
            let (sin_mt, cos_mt) = if (DT - (1.0 / 20.0)).abs() < 1e-6 {
                if pr.homing_turn_rate == 10.5 {
                    (0.501213_f32, 0.865324_f32)
                } else if pr.homing_turn_rate == 11.0 {
                    (0.52268726_f32, 0.8525245_f32)
                } else if pr.homing_turn_rate == 4.0 {
                    (0.19866933_f32, 0.9800666_f32)
                } else if pr.homing_turn_rate == 10.0 {
                    (0.47942555_f32, 0.87758255_f32)
                } else if pr.homing_turn_rate == 28.0 {
                    (0.98544973_f32, 0.16996714_f32)
                } else if pr.homing_turn_rate == 14.0 {
                    (0.6442177_f32, 0.7648422_f32)
                } else if pr.homing_turn_rate == 6.0 {
                    (0.29552022_f32, 0.9553365_f32)
                } else {
                    (pr.homing_turn_rate * DT).sin_cos()
                }
            } else {
                (pr.homing_turn_rate * DT).sin_cos()
            };
            if dot > 0.0 && dot * dot >= (cos_mt * cos_mt) * v2 * best_d2 {
                let x = best_d2 / v2.max(1.0);
                #[cfg(target_arch = "x86_64")]
                let scale = unsafe {
                    use std::arch::x86_64::*;
                    let vx = _mm_set_ss(x);
                    let y = _mm_cvtss_f32(_mm_rsqrt_ss(vx));
                    y * (1.5 - 0.5 * x * y * y)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let scale = (1.0 / x).sqrt();
                pr.vx = best_dx * scale;
                pr.vy = best_dy * scale;
            } else {
                let s = if cross >= 0.0 { sin_mt } else { -sin_mt };
                pr.vx = vx * cos_mt - vy * s;
                pr.vy = vx * s + vy * cos_mt;
            }
        }
    }
}

/// Exact nearest unhit bloon search: AVX2 SIMD reduction for <=64 bloons, 3x3-first spatial grid for >64.
#[inline]
fn find_homing_target(
    pr: &Projectile,
    hits: &HitIds,
    arena: &HitIdArena,
    bloons: &[Bloon],
    grid: &SpatialGrid,
) -> Option<(f32, f32, f32)> {
    let px = pr.x;
    let py = pr.y;
    let sees_camo = pr.sees_camo;

    if grid.small_mode {
        let n = grid.len_small;
        if n == 0 {
            return None;
        }
        if n <= 4 {
            let no_hits = hits.is_empty();
            let mut best_d2 = f32::INFINITY;
            let mut best_dx = 0.0_f32;
            let mut best_dy = 0.0_f32;
            let cmask = grid.camo_mask[0];
            for i in 0..n {
                if !sees_camo && ((cmask >> i) & 1) != 0 {
                    continue;
                }
                let dx = unsafe { *grid.bx.0.get_unchecked(i) } - px;
                let dy = unsafe { *grid.by.0.get_unchecked(i) } - py;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2
                    && (no_hits || !hits.contains(unsafe { bloons.get_unchecked(i).id }, arena))
                {
                    best_d2 = d2;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
            if best_d2.is_finite() {
                return Some((best_dx, best_dy, best_d2));
            }
            return None;
        }
        let no_hits = hits.is_empty();
        #[allow(unused_variables)]
        let filter_camo = !sees_camo && grid.any_camo;

        // Optimistic AVX-512 nearest-bloon reduction up to 256 bloons (16 floats/iter + native k-mask camo filtering!)
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let best_bi = unsafe {
                use std::arch::x86_64::*;
                let vpx = _mm512_set1_ps(px);
                let vpy = _mm512_set1_ps(py);
                let vinf = _mm512_set1_ps(f32::INFINITY);
                let bx_ptr = grid.bx.0.as_ptr();
                let by_ptr = grid.by.0.as_ptr();
                let dx0 = _mm512_sub_ps(_mm512_load_ps(bx_ptr), vpx);
                let dy0 = _mm512_sub_ps(_mm512_load_ps(by_ptr), vpy);
                let mut best_d2_v = _mm512_fmadd_ps(dx0, dx0, _mm512_mul_ps(dy0, dy0));
                if filter_camo {
                    let cb0 = (grid.camo_mask[0] & 0xFFFF) as u16;
                    if cb0 != 0 {
                        best_d2_v = _mm512_mask_mov_ps(best_d2_v, cb0, vinf);
                    }
                }
                let mut best_idx_v = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                if n > 16 {
                    let padded = (n + 15) & !15;
                    let step_v = _mm512_set1_epi32(16);
                    let mut cur_idx_v = _mm512_add_epi32(best_idx_v, step_v);
                    let mut off = 16usize;
                    if !filter_camo {
                        while off < padded {
                            let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vpx);
                            let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vpy);
                            let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                            let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(d2, best_d2_v);
                            best_d2_v = _mm512_mask_mov_ps(best_d2_v, lt, d2);
                            best_idx_v = _mm512_mask_mov_epi32(best_idx_v, lt, cur_idx_v);
                            cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                            off += 16;
                        }
                    } else {
                        while off < padded {
                            let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vpx);
                            let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vpy);
                            let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                            let cw = *grid.camo_mask.get_unchecked(off >> 6);
                            let non_camo = !((cw >> (off & 63)) as u16);
                            let lt = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(non_camo, d2, best_d2_v);
                            best_d2_v = _mm512_mask_mov_ps(best_d2_v, lt, d2);
                            best_idx_v = _mm512_mask_mov_epi32(best_idx_v, lt, cur_idx_v);
                            cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                            off += 16;
                        }
                    }
                }
                // Exact 16 -> 8 -> 4 -> 2 -> 1 horizontal min + lowest-index tie break
                let d_lo8 = _mm512_castps512_ps256(best_d2_v);
                let d_hi8 = _mm512_extractf32x8_ps::<1>(best_d2_v);
                let i_lo8 = _mm512_castsi512_si256(best_idx_v);
                let i_hi8 = _mm512_extracti32x8_epi32::<1>(best_idx_v);
                let take_hi8 = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(d_hi8, d_lo8),
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(d_hi8, d_lo8),
                        _mm256_castsi256_ps(_mm256_cmpgt_epi32(i_lo8, i_hi8)),
                    ),
                );
                let d8 = _mm256_blendv_ps(d_lo8, d_hi8, take_hi8);
                let i8 = _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(i_lo8),
                    _mm256_castsi256_ps(i_hi8),
                    take_hi8,
                ));

                let d_lo = _mm256_castps256_ps128(d8);
                let d_hi = _mm256_extractf128_ps::<1>(d8);
                let i_lo = _mm256_castsi256_si128(i8);
                let i_hi = _mm256_extracti128_si256::<1>(i8);
                let take_hi = _mm_or_ps(
                    _mm_cmplt_ps(d_hi, d_lo),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d_hi, d_lo),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i_lo, i_hi)),
                    ),
                );
                let d4 = _mm_blendv_ps(d_lo, d_hi, take_hi);
                let i4 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i_lo),
                    _mm_castsi128_ps(i_hi),
                    take_hi,
                ));

                let d4_hi = _mm_movehl_ps(d4, d4);
                let i4_hi = _mm_unpackhi_epi64(i4, i4);
                let take_hi2 = _mm_or_ps(
                    _mm_cmplt_ps(d4_hi, d4),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d4_hi, d4),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i4, i4_hi)),
                    ),
                );
                let d2 = _mm_blendv_ps(d4, d4_hi, take_hi2);
                let i2 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i4),
                    _mm_castsi128_ps(i4_hi),
                    take_hi2,
                ));

                let d2_hi = _mm_shuffle_ps::<0x55>(d2, d2);
                let i2_hi = _mm_shuffle_epi32::<0x55>(i2);
                let take_hi1 = _mm_or_ps(
                    _mm_cmplt_ps(d2_hi, d2),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d2_hi, d2),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i2, i2_hi)),
                    ),
                );
                let d1 = _mm_blendv_ps(d2, d2_hi, take_hi1);
                let i1 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i2),
                    _mm_castsi128_ps(i2_hi),
                    take_hi1,
                ));
                if _mm_cvtss_f32(d1).is_finite() {
                    _mm_cvtsi128_si32(i1) as usize
                } else {
                    usize::MAX
                }
            };
            if best_bi < n {
                if no_hits || !hits.contains(unsafe { bloons.get_unchecked(best_bi).id }, arena) {
                    let dx = unsafe { *grid.bx.0.get_unchecked(best_bi) } - px;
                    let dy = unsafe { *grid.by.0.get_unchecked(best_bi) } - py;
                    return Some((dx, dy, dx * dx + dy * dy));
                }
            } else {
                return None;
            }
        }

        // Optimistic AVX2+FMA nearest-bloon reduction up to 256 bloons (EVEN with camo filtering via CAMO_INF_LUT!)
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f")))]
        {
            let best_bi = unsafe {
                use std::arch::x86_64::*;
                let vpx = _mm256_set1_ps(px);
                let vpy = _mm256_set1_ps(py);
                let bx_ptr = grid.bx.0.as_ptr();
                let by_ptr = grid.by.0.as_ptr();
                let dx0 = _mm256_sub_ps(_mm256_load_ps(bx_ptr), vpx);
                let dy0 = _mm256_sub_ps(_mm256_load_ps(by_ptr), vpy);
                let mut best_d2_v = _mm256_fmadd_ps(dx0, dx0, _mm256_mul_ps(dy0, dy0));
                if filter_camo {
                    let cb0 = (grid.camo_mask[0] & 0xFF) as usize;
                    if cb0 != 0 {
                        best_d2_v = _mm256_max_ps(
                            best_d2_v,
                            _mm256_load_ps(CAMO_INF_LUT.0.get_unchecked(cb0).as_ptr()),
                        );
                    }
                }
                let mut best_idx_v = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                if n > 8 {
                    let padded = (n + 7) & !7;
                    let step_v = _mm256_set1_epi32(8);
                    let mut cur_idx_v = _mm256_add_epi32(best_idx_v, step_v);
                    let mut off = 8usize;
                    if !filter_camo {
                        while off < padded {
                            let dx = _mm256_sub_ps(_mm256_load_ps(bx_ptr.add(off)), vpx);
                            let dy = _mm256_sub_ps(_mm256_load_ps(by_ptr.add(off)), vpy);
                            let d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                            let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(d2, best_d2_v);
                            best_d2_v = _mm256_blendv_ps(best_d2_v, d2, lt);
                            best_idx_v = _mm256_castps_si256(_mm256_blendv_ps(
                                _mm256_castsi256_ps(best_idx_v),
                                _mm256_castsi256_ps(cur_idx_v),
                                lt,
                            ));
                            cur_idx_v = _mm256_add_epi32(cur_idx_v, step_v);
                            off += 8;
                        }
                    } else {
                        while off < padded {
                            let dx = _mm256_sub_ps(_mm256_load_ps(bx_ptr.add(off)), vpx);
                            let dy = _mm256_sub_ps(_mm256_load_ps(by_ptr.add(off)), vpy);
                            let mut d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
                            let cw = *grid.camo_mask.get_unchecked(off >> 6);
                            let cb = ((cw >> (off & 63)) & 0xFF) as usize;
                            if cb != 0 {
                                d2 = _mm256_max_ps(
                                    d2,
                                    _mm256_load_ps(CAMO_INF_LUT.0.get_unchecked(cb).as_ptr()),
                                );
                            }
                            let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(d2, best_d2_v);
                            best_d2_v = _mm256_blendv_ps(best_d2_v, d2, lt);
                            best_idx_v = _mm256_castps_si256(_mm256_blendv_ps(
                                _mm256_castsi256_ps(best_idx_v),
                                _mm256_castsi256_ps(cur_idx_v),
                                lt,
                            ));
                            cur_idx_v = _mm256_add_epi32(cur_idx_v, step_v);
                            off += 8;
                        }
                    }
                }
                // Branchless in-register 8 -> 4 -> 2 -> 1 horizontal min + exact lowest-index tie break
                let d_lo = _mm256_castps256_ps128(best_d2_v);
                let d_hi = _mm256_extractf128_ps::<1>(best_d2_v);
                let i_lo = _mm256_castsi256_si128(best_idx_v);
                let i_hi = _mm256_extracti128_si256::<1>(best_idx_v);
                let take_hi = _mm_or_ps(
                    _mm_cmplt_ps(d_hi, d_lo),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d_hi, d_lo),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i_lo, i_hi)),
                    ),
                );
                let d4 = _mm_blendv_ps(d_lo, d_hi, take_hi);
                let i4 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i_lo),
                    _mm_castsi128_ps(i_hi),
                    take_hi,
                ));

                let d4_hi = _mm_movehl_ps(d4, d4);
                let i4_hi = _mm_unpackhi_epi64(i4, i4);
                let take_hi2 = _mm_or_ps(
                    _mm_cmplt_ps(d4_hi, d4),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d4_hi, d4),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i4, i4_hi)),
                    ),
                );
                let d2 = _mm_blendv_ps(d4, d4_hi, take_hi2);
                let i2 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i4),
                    _mm_castsi128_ps(i4_hi),
                    take_hi2,
                ));

                let d2_hi = _mm_shuffle_ps::<0x55>(d2, d2);
                let i2_hi = _mm_shuffle_epi32::<0x55>(i2);
                let take_hi1 = _mm_or_ps(
                    _mm_cmplt_ps(d2_hi, d2),
                    _mm_and_ps(
                        _mm_cmpeq_ps(d2_hi, d2),
                        _mm_castsi128_ps(_mm_cmpgt_epi32(i2, i2_hi)),
                    ),
                );
                let d1 = _mm_blendv_ps(d2, d2_hi, take_hi1);
                let i1 = _mm_castps_si128(_mm_blendv_ps(
                    _mm_castsi128_ps(i2),
                    _mm_castsi128_ps(i2_hi),
                    take_hi1,
                ));
                if _mm_cvtss_f32(d1).is_finite() {
                    _mm_cvtsi128_si32(i1) as usize
                } else {
                    usize::MAX
                }
            };
            if best_bi < n {
                if no_hits || !hits.contains(unsafe { bloons.get_unchecked(best_bi).id }, arena) {
                    let dx = unsafe { *grid.bx.0.get_unchecked(best_bi) } - px;
                    let dy = unsafe { *grid.by.0.get_unchecked(best_bi) } - py;
                    return Some((dx, dy, dx * dx + dy * dy));
                }
            } else {
                return None;
            }
        }

        // Scalar fallback (only reached if the closest bloon was already hit by this projectile)
        let mut best_d2 = f32::INFINITY;
        let mut best_bi = usize::MAX;
        let num_w = (n + 63) >> 6;
        for w in 0..num_w {
            let base = w << 6;
            let cnt = (n - base).min(64);
            let mut valid_mask = if cnt == 64 { u64::MAX } else { (1u64 << cnt) - 1 };
            if !sees_camo {
                valid_mask &= !unsafe { *grid.camo_mask.get_unchecked(w) };
            }
            while valid_mask != 0 {
                let tz = valid_mask.trailing_zeros() as usize;
                valid_mask &= valid_mask - 1;
                let bi = base + tz;
                let dx = unsafe { *grid.bx.0.get_unchecked(bi) } - px;
                let dy = unsafe { *grid.by.0.get_unchecked(bi) } - py;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    if no_hits || !hits.contains(unsafe { bloons.get_unchecked(bi).id }, arena) {
                        best_d2 = d2;
                        best_bi = bi;
                    }
                }
            }
        }
        if best_bi != usize::MAX {
            let dx = unsafe { *grid.bx.0.get_unchecked(best_bi) } - px;
            let dy = unsafe { *grid.by.0.get_unchecked(best_bi) } - py;
            return Some((dx, dy, best_d2));
        }
        return None;
    }

    let n = bloons.len();
    let num_words = ((n + 63) >> 6).min(GRID_MAX_WORDS);
    let no_hits = hits.is_empty();

    let mut best_d2 = f32::INFINITY;
    let mut best_bi = usize::MAX;
    let mut best_dx = 0.0_f32;
    let mut best_dy = 0.0_f32;

    let pcx = ((px * grid.inv_cx) as i32).clamp(0, 7);
    let pcy = ((py * grid.inv_cy) as i32).clamp(0, 7);
    let x0 = (pcx - 1).max(0) as u32;
    let x1 = (pcx + 1).min(7) as u32;
    let y0 = (pcy - 1).max(0) as u32;
    let y1 = (pcy + 1).min(7) as u32;
    let x_cols = (((1u64 << (x1 - x0 + 1)) - 1) << x0) * 0x0101_0101_0101_0101u64;
    let y_bytes = (u64::MAX >> ((7 - (y1 - y0)) * 8)) << (y0 * 8);
    let near_mask = (x_cols & y_bytes) & grid.global_mask;

    if near_mask != 0 {
        for w in 0..num_words {
            let mut bits = grid.gather_word(near_mask, w);
            if !sees_camo {
                bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
            }
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let bi = (w << 6) + tz;
                let dx = unsafe { *grid.bx.0.get_unchecked(bi) } - px;
                let dy = unsafe { *grid.by.0.get_unchecked(bi) } - py;
                let d2 = dx * dx + dy * dy;
                if (d2 < best_d2 || (d2 == best_d2 && bi < best_bi))
                    && (no_hits || !hits.contains(unsafe { bloons.get_unchecked(bi).id }, arena))
                {
                    best_d2 = d2;
                    best_bi = bi;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
    }

    let rem_mask = if best_bi != usize::MAX {
        let r = best_d2.sqrt();
        grid_aabb_mask(px - r, px + r, py - r, py + r, grid.inv_cx, grid.inv_cy)
            & grid.global_mask
            & !near_mask
    } else {
        grid.global_mask & !near_mask
    };

    if rem_mask != 0 {
        for w in 0..num_words {
            let mut bits = grid.gather_word(rem_mask, w);
            if !sees_camo {
                bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
            }
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let bi = (w << 6) + tz;
                let dx = unsafe { *grid.bx.0.get_unchecked(bi) } - px;
                let dy = unsafe { *grid.by.0.get_unchecked(bi) } - py;
                let d2 = dx * dx + dy * dy;
                if (d2 < best_d2 || (d2 == best_d2 && bi < best_bi))
                    && (no_hits || !hits.contains(unsafe { bloons.get_unchecked(bi).id }, arena))
                {
                    best_d2 = d2;
                    best_bi = bi;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
    }

    if n > GRID_MAX_BLOONS {
        for (offset, b) in bloons[GRID_MAX_BLOONS..].iter().enumerate() {
            if b.camo && !sees_camo {
                continue;
            }
            let dx = b.x - px;
            let dy = b.y - py;
            let d2 = dx * dx + dy * dy;
            let bi = GRID_MAX_BLOONS + offset;
            if (d2 < best_d2 || (d2 == best_d2 && bi < best_bi))
                && (no_hits || !hits.contains(b.id, arena))
            {
                best_d2 = d2;
                best_bi = bi;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    if best_bi != usize::MAX {
        Some((best_dx, best_dy, best_d2))
    } else {
        None
    }
}

/// Authentic BTDB1 targeting hitbox radii (`cfg.bloons.target_radius` / `grid.tbr`):
///  - Non-MOAB bloons use `0.45x` visual sprite radius (Red ~8.1px .. Ceramic ~11.25px),
///    empirically bracketed on live BTDB1 v6.24 Offside Sandbox (0-3 Dart reaches 137.2px, misses 141.0px).
///  - MOAB-class blimps use `1.00x` hull radius (MOAB 57px, BFB 66px, ZOMG 75px),
///    empirically verified in Gate 0 Sandbox Check 4 (0-0 Dart targets MOAB at 176-185px broadside, 195-200px tail-on).
fn select_target(
    tower: &Tower,
    bloons: &[Bloon],
    grid: &SpatialGrid,
    cfg: &GameConfig,
) -> Option<usize> {
    let range = tower.range(&cfg.towers);
    let max_eff_r = range + grid.max_target_r;
    let tx = tower.x;
    let ty = tower.y;
    if tx + max_eff_r < grid.min_x
        || tx - max_eff_r > grid.max_x
        || ty + max_eff_r < grid.min_y
        || ty - max_eff_r > grid.max_y
    {
        return None;
    }

    let max_eff_r_sq = max_eff_r * max_eff_r;
    let min_eff_r = range + cfg.bloons.min_target_radius;
    let min_eff_r_sq = min_eff_r * min_eff_r;
    let sees_camo = tower.detects_camo();
    let target_radii = &cfg.bloons.target_radius;

    if grid.small_mode {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            use std::arch::x86_64::*;
            let padded = (grid.len_small + 15) & !15;
            match tower.target_mode {
                TargetMode::First => unsafe {
                    let vtx = _mm512_set1_ps(tx);
                    let vty = _mm512_set1_ps(ty);
                    let vrange = _mm512_set1_ps(range);
                    let bx_ptr = grid.bx.0.as_ptr();
                    let by_ptr = grid.by.0.as_ptr();
                    let tbr_ptr = grid.tbr.0.as_ptr();
                    let bd_ptr = grid.bdist.0.as_ptr();
                    let step_v = _mm512_set1_epi32(16);
                    let mut cur_idx_v =
                        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                    let mut v_best = _mm512_set1_ps(f32::NEG_INFINITY);
                    let mut v_best_idx = _mm512_set1_epi32(i32::MAX);
                    let mut off = 0usize;
                    while off < padded {
                        let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vtx);
                        let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vty);
                        let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                        let eff_r = _mm512_add_ps(_mm512_load_ps(tbr_ptr.add(off)), vrange);
                        let eff_r2 = _mm512_mul_ps(eff_r, eff_r);
                        let mut k = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, eff_r2);
                        if !sees_camo {
                            let cw = *grid.camo_mask.get_unchecked(off >> 6);
                            k &= !((cw >> (off & 63)) as u16);
                        }
                        if k != 0 {
                            let bd = _mm512_load_ps(bd_ptr.add(off));
                            let better = _mm512_mask_cmp_ps_mask::<_CMP_GT_OQ>(k, bd, v_best);
                            v_best = _mm512_mask_mov_ps(v_best, better, bd);
                            v_best_idx = _mm512_mask_mov_epi32(v_best_idx, better, cur_idx_v);
                        }
                        cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                        off += 16;
                    }
                    let max_val = _mm512_reduce_max_ps(v_best);
                    if max_val == f32::NEG_INFINITY {
                        return None;
                    }
                    let eq = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v_best, _mm512_set1_ps(max_val));
                    return Some(_mm512_mask_reduce_min_epi32(eq, v_best_idx) as usize);
                },
                TargetMode::Last => unsafe {
                    let vtx = _mm512_set1_ps(tx);
                    let vty = _mm512_set1_ps(ty);
                    let vrange = _mm512_set1_ps(range);
                    let bx_ptr = grid.bx.0.as_ptr();
                    let by_ptr = grid.by.0.as_ptr();
                    let tbr_ptr = grid.tbr.0.as_ptr();
                    let bd_ptr = grid.bdist.0.as_ptr();
                    let step_v = _mm512_set1_epi32(16);
                    let mut cur_idx_v =
                        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                    let mut v_best = _mm512_set1_ps(f32::INFINITY);
                    let mut v_best_idx = _mm512_set1_epi32(i32::MAX);
                    let mut off = 0usize;
                    while off < padded {
                        let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vtx);
                        let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vty);
                        let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                        let eff_r = _mm512_add_ps(_mm512_load_ps(tbr_ptr.add(off)), vrange);
                        let eff_r2 = _mm512_mul_ps(eff_r, eff_r);
                        let mut k = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, eff_r2);
                        if !sees_camo {
                            let cw = *grid.camo_mask.get_unchecked(off >> 6);
                            k &= !((cw >> (off & 63)) as u16);
                        }
                        if k != 0 {
                            let bd = _mm512_load_ps(bd_ptr.add(off));
                            let better = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(k, bd, v_best);
                            v_best = _mm512_mask_mov_ps(v_best, better, bd);
                            v_best_idx = _mm512_mask_mov_epi32(v_best_idx, better, cur_idx_v);
                        }
                        cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                        off += 16;
                    }
                    let min_val = _mm512_reduce_min_ps(v_best);
                    if min_val == f32::INFINITY {
                        return None;
                    }
                    let eq = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v_best, _mm512_set1_ps(min_val));
                    return Some(_mm512_mask_reduce_min_epi32(eq, v_best_idx) as usize);
                },
                TargetMode::Close => unsafe {
                    let vtx = _mm512_set1_ps(tx);
                    let vty = _mm512_set1_ps(ty);
                    let vrange = _mm512_set1_ps(range);
                    let bx_ptr = grid.bx.0.as_ptr();
                    let by_ptr = grid.by.0.as_ptr();
                    let tbr_ptr = grid.tbr.0.as_ptr();
                    let step_v = _mm512_set1_epi32(16);
                    let mut cur_idx_v =
                        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                    let mut v_best = _mm512_set1_ps(f32::INFINITY);
                    let mut v_best_idx = _mm512_set1_epi32(i32::MAX);
                    let mut off = 0usize;
                    while off < padded {
                        let dx = _mm512_sub_ps(_mm512_load_ps(bx_ptr.add(off)), vtx);
                        let dy = _mm512_sub_ps(_mm512_load_ps(by_ptr.add(off)), vty);
                        let d2 = _mm512_fmadd_ps(dx, dx, _mm512_mul_ps(dy, dy));
                        let eff_r = _mm512_add_ps(_mm512_load_ps(tbr_ptr.add(off)), vrange);
                        let eff_r2 = _mm512_mul_ps(eff_r, eff_r);
                        let mut k = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, eff_r2);
                        if !sees_camo {
                            let cw = *grid.camo_mask.get_unchecked(off >> 6);
                            k &= !((cw >> (off & 63)) as u16);
                        }
                        if k != 0 {
                            let better = _mm512_mask_cmp_ps_mask::<_CMP_LT_OQ>(k, d2, v_best);
                            v_best = _mm512_mask_mov_ps(v_best, better, d2);
                            v_best_idx = _mm512_mask_mov_epi32(v_best_idx, better, cur_idx_v);
                        }
                        cur_idx_v = _mm512_add_epi32(cur_idx_v, step_v);
                        off += 16;
                    }
                    let min_val = _mm512_reduce_min_ps(v_best);
                    if min_val == f32::INFINITY {
                        return None;
                    }
                    let eq = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v_best, _mm512_set1_ps(min_val));
                    return Some(_mm512_mask_reduce_min_epi32(eq, v_best_idx) as usize);
                },
                TargetMode::Strong => {
                    let num_w = (grid.len_small + 63) >> 6;
                    let mut best_idx: Option<usize> = None;
                    let mut best_score = f32::NEG_INFINITY;
                    for w in 0..num_w {
                        let mut bits = grid.range_mask_word(w, tx, ty, max_eff_r_sq, sees_camo);
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let i = base + tz;
                            let bkind = unsafe { *grid.bkind.0.get_unchecked(i) };
                            let bdist = unsafe { *grid.bdist.0.get_unchecked(i) };
                            let score = (bkind as f32) * 10000.0 + bdist;
                            if score <= best_score {
                                continue;
                            }
                            let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                            let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                            let d2 = dx * dx + dy * dy;
                            if d2 > min_eff_r_sq {
                                let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                                if d2 > eff_r * eff_r {
                                    continue;
                                }
                            }
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                    return best_idx;
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            let num_w = (grid.len_small + 63) >> 6;
            let mut best_idx: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            match tower.target_mode {
                TargetMode::First => {
                    for w in 0..num_w {
                        let mut bits = grid.range_mask_word(w, tx, ty, max_eff_r_sq, sees_camo);
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let i = base + tz;
                            let dist = unsafe { *grid.bdist.0.get_unchecked(i) };
                            if dist <= best_score {
                                continue;
                            }
                            let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                            let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                            let d2 = dx * dx + dy * dy;
                            if d2 > min_eff_r_sq {
                                let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                                if d2 > eff_r * eff_r {
                                    continue;
                                }
                            }
                            best_score = dist;
                            best_idx = Some(i);
                        }
                    }
                }
                TargetMode::Last => {
                    for w in 0..num_w {
                        let mut bits = grid.range_mask_word(w, tx, ty, max_eff_r_sq, sees_camo);
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let i = base + tz;
                            let score = -unsafe { *grid.bdist.0.get_unchecked(i) };
                            if score <= best_score {
                                continue;
                            }
                            let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                            let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                            let d2 = dx * dx + dy * dy;
                            if d2 > min_eff_r_sq {
                                let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                                if d2 > eff_r * eff_r {
                                    continue;
                                }
                            }
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                }
                TargetMode::Close => {
                    for w in 0..num_w {
                        let mut bits = grid.range_mask_word(w, tx, ty, max_eff_r_sq, sees_camo);
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let i = base + tz;
                            let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                            let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                            let d2 = dx * dx + dy * dy;
                            let score = -d2;
                            if score <= best_score {
                                continue;
                            }
                            if d2 > min_eff_r_sq {
                                let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                                if d2 > eff_r * eff_r {
                                    continue;
                                }
                            }
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                }
                TargetMode::Strong => {
                    for w in 0..num_w {
                        let mut bits = grid.range_mask_word(w, tx, ty, max_eff_r_sq, sees_camo);
                        let base = w << 6;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let i = base + tz;
                            let b = unsafe { bloons.get_unchecked(i) };
                            let score = (b.kind as u8 as f32) * 10000.0 + b.dist;
                            if score <= best_score {
                                continue;
                            }
                            let dx = b.x - tx;
                            let dy = b.y - ty;
                            let d2 = dx * dx + dy * dy;
                            if d2 > min_eff_r_sq {
                                let eff_r = range + target_radii[b.kind as usize];
                                if d2 > eff_r * eff_r {
                                    continue;
                                }
                            }
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                }
            }
            return best_idx;
        }
    }

    let tower_mask = grid_aabb_mask(
        tx - max_eff_r,
        tx + max_eff_r,
        ty - max_eff_r,
        ty + max_eff_r,
        grid.inv_cx,
        grid.inv_cy,
    ) & grid.global_mask;
    if tower_mask == 0 {
        return None;
    }

    let n = bloons.len();
    let num_words = ((n + 63) >> 6).min(GRID_MAX_WORDS);

    let mut best_idx: Option<usize> = None;
    let mut best_score = f32::NEG_INFINITY;

    match tower.target_mode {
        TargetMode::First => {
            for w in 0..num_words {
                let mut bits = grid.gather_word(tower_mask, w);
                if !sees_camo {
                    bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let i = (w << 6) + tz;
                    let dist = unsafe { *grid.bdist.0.get_unchecked(i) };
                    if dist <= best_score {
                        continue;
                    }
                    let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                    let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = dist;
                    best_idx = Some(i);
                }
            }
            if n > GRID_MAX_BLOONS {
                for (off, b) in bloons[GRID_MAX_BLOONS..].iter().enumerate() {
                    if b.dist <= best_score || (b.camo && !sees_camo) {
                        continue;
                    }
                    let dx = b.x - tx;
                    let dy = b.y - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + target_radii[b.kind as usize];
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = b.dist;
                    best_idx = Some(GRID_MAX_BLOONS + off);
                }
            }
        }
        TargetMode::Last => {
            for w in 0..num_words {
                let mut bits = grid.gather_word(tower_mask, w);
                if !sees_camo {
                    bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let i = (w << 6) + tz;
                    let score = -unsafe { *grid.bdist.0.get_unchecked(i) };
                    if score <= best_score {
                        continue;
                    }
                    let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                    let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(i);
                }
            }
            if n > GRID_MAX_BLOONS {
                for (off, b) in bloons[GRID_MAX_BLOONS..].iter().enumerate() {
                    let score = -b.dist;
                    if score <= best_score || (b.camo && !sees_camo) {
                        continue;
                    }
                    let dx = b.x - tx;
                    let dy = b.y - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + target_radii[b.kind as usize];
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(GRID_MAX_BLOONS + off);
                }
            }
        }
        TargetMode::Close => {
            for w in 0..num_words {
                let mut bits = grid.gather_word(tower_mask, w);
                if !sees_camo {
                    bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let i = (w << 6) + tz;
                    let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                    let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                    let d2 = dx * dx + dy * dy;
                    let score = -d2;
                    if score <= best_score || d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(i);
                }
            }
            if n > GRID_MAX_BLOONS {
                for (off, b) in bloons[GRID_MAX_BLOONS..].iter().enumerate() {
                    if b.camo && !sees_camo {
                        continue;
                    }
                    let dx = b.x - tx;
                    let dy = b.y - ty;
                    let d2 = dx * dx + dy * dy;
                    let score = -d2;
                    if score <= best_score || d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + target_radii[b.kind as usize];
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(GRID_MAX_BLOONS + off);
                }
            }
        }
        TargetMode::Strong => {
            for w in 0..num_words {
                let mut bits = grid.gather_word(tower_mask, w);
                if !sees_camo {
                    bits &= !unsafe { *grid.camo_mask.get_unchecked(w) };
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let i = (w << 6) + tz;
                    let dx = unsafe { *grid.bx.0.get_unchecked(i) } - tx;
                    let dy = unsafe { *grid.by.0.get_unchecked(i) } - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    let bkind = unsafe { *grid.bkind.0.get_unchecked(i) };
                    let bdist = unsafe { *grid.bdist.0.get_unchecked(i) };
                    let score = (bkind as f32) * 10000.0 + bdist;
                    if score <= best_score {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + unsafe { *grid.tbr.0.get_unchecked(i) };
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(i);
                }
            }
            if n > GRID_MAX_BLOONS {
                for (off, b) in bloons[GRID_MAX_BLOONS..].iter().enumerate() {
                    let score = (b.kind as u8 as f32) * 10000.0 + b.dist;
                    if score <= best_score || (b.camo && !sees_camo) {
                        continue;
                    }
                    let dx = b.x - tx;
                    let dy = b.y - ty;
                    let d2 = dx * dx + dy * dy;
                    if d2 > max_eff_r_sq {
                        continue;
                    }
                    if d2 > min_eff_r_sq {
                        let eff_r = range + target_radii[b.kind as usize];
                        if d2 > eff_r * eff_r {
                            continue;
                        }
                    }
                    best_score = score;
                    best_idx = Some(GRID_MAX_BLOONS + off);
                }
            }
        }
    }
    best_idx
}

fn fire_dart_monkey(
    tower: &mut Tower,
    tx: f32,
    ty: f32,
    cfg: &GameConfig,
    out: &mut Vec<Projectile>,
) {
    let dcfg = &cfg.towers.dart_monkey;
    let dx = tx - tower.x;
    let dy = ty - tower.y;
    let d2 = dx * dx + dy * dy;
    let (c, s) = if d2 > 1e-12 {
        let inv_d = 1.0 / d2.sqrt();
        (dx * inv_d, dy * inv_d)
    } else {
        (1.0, 0.0)
    };
    let sees_camo = tower.detects_camo();
    let v_pierce = tower.village_pierce_bonus;
    let sharp_dmg = if tower.village_mib {
        DamageType::Normal
    } else {
        DamageType::Sharp
    };

    if tower.smfc_remaining_s > 0.0 {
        tower.attack_timer += dcfg.smfc_attack_cooldown_s;
        let pierce = if tower.path2 >= 2 {
            dcfg.razor_sharp_pierce
        } else if tower.path2 >= 1 {
            dcfg.sharp_shots_pierce
        } else {
            dcfg.smfc_pierce
        } + v_pierce;
        let spd = dcfg.base_projectile_speed * 1.35;
        out.push(Projectile {
            kind: ProjectileKind::Dart,
            source_tower_id: tower.id,
            x: tower.x,
            y: tower.y,
            vx: spd * c,
            vy: spd * s,
            radius: dcfg.base_projectile_radius,
            pierce_left: pierce,
            damage: dcfg.smfc_damage,
            ceramic_bonus: 0,
            moab_bonus: 0,
            dmg_type: sharp_dmg,
            sees_camo,
            lifetime_s: dcfg.base_projectile_lifetime_s * 1.25,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        return;
    }

    if tower.path1 >= 4 {
        // Juggernaut (+1/+3 pierce from path2 Sharp/Razor crosspath per Bloons Wiki)
        tower.attack_timer = (tower.attack_timer + dcfg.juggernaut_cooldown_s).max(0.0);
        let jugg_pierce = dcfg.juggernaut_pierce
            + if tower.path2 >= 2 {
                3
            } else if tower.path2 == 1 {
                1
            } else {
                0
            }
            + v_pierce;
        out.push(Projectile {
            kind: ProjectileKind::JuggernautBall,
            source_tower_id: tower.id,
            x: tower.x,
            y: tower.y,
            vx: dcfg.juggernaut_projectile_speed * c,
            vy: dcfg.juggernaut_projectile_speed * s,
            radius: dcfg.juggernaut_projectile_radius,
            pierce_left: jugg_pierce,
            damage: dcfg.juggernaut_damage,
            ceramic_bonus: dcfg.juggernaut_ceramic_bonus,
            moab_bonus: 0,
            dmg_type: if tower.village_mib { DamageType::Normal } else { DamageType::Shatter },
            sees_camo,
            lifetime_s: dcfg.juggernaut_lifetime_s,
            bounces_left: dcfg.juggernaut_max_bounces,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        return;
    }

    if tower.path1 == 3 {
        // Spike-o-pult (+1/+3 pierce from path2 Sharp/Razor crosspath matching 4-x Juggernaut)
        tower.attack_timer = (tower.attack_timer + dcfg.spikeopult_cooldown_s).max(0.0);
        let spult_pierce = dcfg.spikeopult_pierce
            + if tower.path2 >= 2 {
                3
            } else if tower.path2 == 1 {
                1
            } else {
                0
            }
            + v_pierce;
        out.push(Projectile {
            kind: ProjectileKind::SpikeBall,
            source_tower_id: tower.id,
            x: tower.x,
            y: tower.y,
            vx: dcfg.spikeopult_projectile_speed * c,
            vy: dcfg.spikeopult_projectile_speed * s,
            radius: dcfg.spikeopult_projectile_radius,
            pierce_left: spult_pierce,
            damage: dcfg.spikeopult_damage,
            ceramic_bonus: 0,
            moab_bonus: 0,
            dmg_type: sharp_dmg,
            sees_camo,
            lifetime_s: dcfg.spikeopult_lifetime_s,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        return;
    }

    // Standard Dart or Triple Darts (x-3 / x-4)
    let pierce = if tower.path2 >= 2 {
        dcfg.razor_sharp_pierce
    } else if tower.path2 >= 1 {
        dcfg.sharp_shots_pierce
    } else {
        dcfg.base_pierce
    } + v_pierce;
    let lifetime_mult = if tower.path1 >= 2 {
        1.50
    } else if tower.path1 == 1 {
        1.25
    } else {
        1.0
    };
    let dart_lifetime = dcfg.base_projectile_lifetime_s * lifetime_mult;

    if tower.path2 >= 3 {
        tower.attack_timer = (tower.attack_timer + dcfg.triple_dart_cooldown_s).max(0.0);
        let (ss, cs) = if dcfg.triple_dart_spread_deg == 14.0 {
            (0.2419219_f32, 0.9702957_f32)
        } else {
            dcfg.triple_dart_spread_deg.to_radians().sin_cos()
        };
        let dirs = [
            (c * cs + s * ss, s * cs - c * ss),
            (c, s),
            (c * cs - s * ss, s * cs + c * ss),
        ];
        for (dc, ds) in dirs {
            out.push(Projectile {
                kind: ProjectileKind::Dart,
                source_tower_id: tower.id,
                x: tower.x,
                y: tower.y,
                vx: dcfg.base_projectile_speed * dc,
                vy: dcfg.base_projectile_speed * ds,
                radius: dcfg.base_projectile_radius,
                pierce_left: pierce,
                damage: dcfg.base_damage,
                ceramic_bonus: 0,
                moab_bonus: 0,
                dmg_type: sharp_dmg,
                sees_camo,
                lifetime_s: dart_lifetime,
                bounces_left: 0,
                homing_turn_rate: 0.0,
                blast_radius: 0.0,
                stun_s: 0.0,
                push_back_px: 0.0,
                split_count: 0,
                split_is_cluster: false,
            });
        }
    } else {
        tower.attack_timer = (tower.attack_timer + dcfg.base_attack_cooldown_s).max(0.0);
        out.push(Projectile {
            kind: ProjectileKind::Dart,
            source_tower_id: tower.id,
            x: tower.x,
            y: tower.y,
            vx: dcfg.base_projectile_speed * c,
            vy: dcfg.base_projectile_speed * s,
            radius: dcfg.base_projectile_radius,
            pierce_left: pierce,
            damage: dcfg.base_damage,
            ceramic_bonus: 0,
            moab_bonus: 0,
            dmg_type: sharp_dmg,
            sees_camo,
            lifetime_s: dart_lifetime,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
    }
}

fn fire_monkey_ace(
    tower: &mut Tower,
    bloons: &[Bloon],
    cfg: &GameConfig,
    map: &OffsideMap,
    out: &mut Vec<Projectile>,
) {
    let acfg = &cfg.towers.monkey_ace;
    let sees_camo = tower.detects_camo();
    let v_pierce = tower.village_pierce_bonus;
    let sharp_dmg = if tower.village_mib {
        DamageType::Normal
    } else {
        DamageType::Sharp
    };

    if tower.path1 >= 4 {
        // Spectre: alternates rapid targeted darts and bombs toward First bloon
        let mut best_b: Option<&Bloon> = None;
        let mut best_dist = f32::NEG_INFINITY;
        for b in bloons {
            if (!b.camo || sees_camo) && b.dist >= best_dist {
                best_dist = b.dist;
                best_b = Some(b);
            }
        }
        let Some(b) = best_b else {
            return;
        };
        tower.attack_timer += acfg.spectre_attack_cooldown_s;
        let dx = b.x - tower.plane_x;
        let dy = b.y - tower.plane_y;
        let d2 = dx * dx + dy * dy;
        let (c, s) = if d2 > 1e-12 {
            let inv_d = 1.0 / d2.sqrt();
            (dx * inv_d, dy * inv_d)
        } else {
            (1.0, 0.0)
        };
        let is_bomb = tower.spectre_next_bomb;
        tower.spectre_next_bomb = !tower.spectre_next_bomb;

        if is_bomb {
            out.push(Projectile {
                kind: ProjectileKind::SpectreBomb,
                source_tower_id: tower.id,
                x: tower.plane_x,
                y: tower.plane_y,
                vx: acfg.spectre_projectile_speed * c,
                vy: acfg.spectre_projectile_speed * s,
                radius: 7.0,
                pierce_left: acfg.spectre_bomb_pierce + v_pierce,
                damage: acfg.spectre_bomb_damage,
                ceramic_bonus: 0,
                moab_bonus: 0,
                dmg_type: DamageType::Normal, // BTD5/BTDB1 Spectre bombs pop Black, Zebra, AND Lead!
                sees_camo,
                lifetime_s: 1.5,
                bounces_left: 0,
                homing_turn_rate: 4.0,
                blast_radius: acfg.spectre_bomb_radius,
                stun_s: 0.0,
                push_back_px: 0.0,
                split_count: 0,
                split_is_cluster: false,
            });
        } else {
            out.push(Projectile {
                kind: ProjectileKind::SpectreDart,
                source_tower_id: tower.id,
                x: tower.plane_x,
                y: tower.plane_y,
                vx: acfg.spectre_projectile_speed * c,
                vy: acfg.spectre_projectile_speed * s,
                radius: 5.0,
                pierce_left: acfg.spectre_dart_pierce + v_pierce,
                damage: acfg.spectre_dart_damage,
                ceramic_bonus: 0,
                moab_bonus: 0,
                dmg_type: sharp_dmg,
                sees_camo,
                lifetime_s: 1.5,
                bounces_left: 0,
                homing_turn_rate: 4.0,
                blast_radius: 0.0,
                stun_s: 0.0,
                push_back_px: 0.0,
                split_count: 0,
                split_is_cluster: false,
            });
        }
        return;
    }

    // Exact BTDB1 Ace firing:
    // Path 1: 1-x Rapid Fire, 2-x Sharper Darts (+4 pierce), 3-x Neva-Miss (10 seeking darts), 4-x Spectre
    // Path 2: x-1 Pineapple, x-2 Spy Plane (camo), x-3 ODS (16 darts, 13 base pierce), x-4 Ground Zero
    let is_ods = tower.path2 >= 3;
    let is_neva_miss = tower.path1 == 3;

    let count = if is_ods {
        acfg.ods_dart_count
    } else if is_neva_miss {
        acfg.neva_miss_dart_count
    } else {
        acfg.base_dart_count
    };

    let mut cd = if is_ods {
        acfg.ods_cooldown_s
    } else if is_neva_miss {
        acfg.neva_miss_cooldown_s
    } else {
        acfg.base_attack_cooldown_s
    };
    // Note: 3-0 Neva-Miss already requires 1-0 Rapid Fire; its 1.20s cooldown (v6.13 buff from 1.43s)
    // is the post-Rapid-Fire interval and must NOT be multiplied by rapid_fire_mult a second time!
    if tower.path1 >= 1 && !is_neva_miss {
        cd *= if is_ods {
            acfg.ods_rapid_fire_mult
        } else {
            acfg.rapid_fire_mult
        };
    }
    tower.attack_timer = (tower.attack_timer + cd).max(0.0);

    // Live BTDB1 v6.24 Gate 0 Check 2 verified: off-pitch Aces STILL fire full radial volleys
    // inward onto the pitch; outward-moving darts are culled by `projectile_out_of_bounds`.
    let _ = map;

    let mut pierce = if is_ods {
        acfg.ods_dart_pierce
    } else {
        acfg.base_dart_pierce
    };
    if tower.path1 >= 2 {
        pierce += acfg.sharper_darts_pierce_bonus;
    }
    pierce += v_pierce;

    let homing = if is_neva_miss {
        acfg.neva_miss_turn_rate
    } else {
        0.0
    };

    let (s_step, c_step) = match count {
        8 => (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
        10 => (0.58778524_f32, 0.809017_f32),
        16 => (0.38268343_f32, 0.9238795_f32),
        _ => (TAU / count as f32).sin_cos(),
    };
    let (mut c, mut s) = tower.plane_dir_cos_sin();
    out.reserve(count as usize);
    for _ in 0..count {
        out.push(Projectile {
            kind: ProjectileKind::Dart,
            source_tower_id: tower.id,
            x: tower.plane_x,
            y: tower.plane_y,
            vx: acfg.dart_speed * c,
            vy: acfg.dart_speed * s,
            radius: acfg.dart_radius,
            pierce_left: pierce,
            damage: acfg.dart_damage,
            ceramic_bonus: 0,
            moab_bonus: 0,
            dmg_type: sharp_dmg,
            sees_camo,
            lifetime_s: acfg.dart_lifetime_s,
            bounces_left: 0,
            homing_turn_rate: homing,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        let nc = c * c_step - s * s_step;
        let ns = s * c_step + c * s_step;
        c = nc;
        s = ns;
    }
}

#[cfg(test)]
mod bank_bia_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_mature_bank_to_bia_mid_round_keeps_bank_payout_without_bia_eco() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data dir"));
        let map = Arc::new(OffsideMap::from_config(&cfg.map));
        let mut st = MatchState::new(cfg.clone(), map);
        st.pregame_remaining_s = 0.0;
        st.round = 5;
        st.round_elapsed_s = 0.0;
        st.players[0].cash = 50_000.0;
        let eco_before = st.players[0].eco;

        // Place a Banana Farm and upgrade to 2-3 Bank at round_elapsed_s = 0.0 (start of round)
        let mut farm = Tower::new(1, TowerKind::BananaFarm, 100.0, 100.0, &cfg.towers);
        farm.path1 = 2;
        farm.path2 = 3;
        farm.bank_balance = 1000.0;
        farm.bunches_emitted_this_round = 0;
        st.players[0].push_tower(farm);

        // Advance mid-round (round_elapsed_s > 0.5) and upgrade mature 2-3 Bank -> 2-4 BIA
        st.round_elapsed_s = 4.0;
        let res = st.apply_action(0, Action::Upgrade { tower_id: 1, path: 1 });
        assert_eq!(res, ActionResult::Applied);
        assert_eq!(st.players[0].towers[0].path2, 4);
        assert_eq!(st.players[0].towers[0].bunches_emitted_this_round, 254);

        // End of this partial round: must receive x-3 Bank deposit + interest + x-3 Bank +$30 eco,
        // NOT forfeit payout, and NOT receive +$80 BIA eco!
        st.advance_round();
        let fcfg = &cfg.towers.banana_farm;
        let expected_bank_bal = ((1000.0 + fcfg.bank_income_by_p1[2]) * (1.0 + fcfg.bank_interest_rate))
            .floor()
            .min(fcfg.bank_capacity);
        assert!(
            (st.players[0].towers[0].bank_balance - expected_bank_bal).abs() < 1e-3,
            "Expected x-3 Bank payout {}, got {}",
            expected_bank_bal,
            st.players[0].towers[0].bank_balance
        );
        let expected_eco_bank = eco_before + fcfg.bank_eco_per_round;
        assert!(
            (st.players[0].eco - expected_eco_bank).abs() < 1e-3,
            "Mid-round x-3 -> x-4 BIA must award x-3 Bank +$30 eco ({expected_eco_bank}), NOT BIA +$80 (got {})",
            st.players[0].eco
        );
        assert_eq!(st.players[0].towers[0].bunches_emitted_this_round, 0);

        // Next full round: must receive full BIA deposit + BIA interest + BIA +$80 eco (without double-counting Bank +$30)!
        st.advance_round();
        let expected_bia_bal = ((expected_bank_bal + fcfg.bia_income_by_p1[2]) * (1.0 + fcfg.bia_interest_rate))
            .floor()
            .min(fcfg.bia_capacity);
        assert!(
            (st.players[0].towers[0].bank_balance - expected_bia_bal).abs() < 1e-3,
            "Expected full BIA payout {}, got {}",
            expected_bia_bal,
            st.players[0].towers[0].bank_balance
        );
        let expected_eco_after_bia = expected_eco_bank + fcfg.bia_eco_per_round;
        assert!(
            (st.players[0].eco - expected_eco_after_bia).abs() < 1e-3,
            "Expected BIA eco +{} (total {}), got {}",
            fcfg.bia_eco_per_round,
            expected_eco_after_bia,
            st.players[0].eco
        );
    }
}
