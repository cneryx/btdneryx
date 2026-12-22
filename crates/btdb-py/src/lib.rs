use btdb_sim::bots::{
    find_best_spot, Bot, DfaStandardBot, FarmAllOutBot, GrandmasterDfaBot, GreedyExploiterBot,
    MetaLoadout, MetaLoadoutBot, ProFarmBot,
};
use btdb_sim::obs::f32_slice_to_bf16;
use btdb_sim::{
    extract_global_scalars_into, extract_global_scalars_p1_from_p0_bf16,
    extract_observation_into, extract_observation_into_bf16_cached,
    extract_observation_v3_into, extract_observations_both_into,
    extract_observations_both_into_bf16, AceFlightPath, Action, BattleMap, GameConfig,
    LiveCoarseMasks, MapConfig, MatchState, OffsideMap, ReplayFile, SpatialScratch,
    TacticalZones, TargetMode, TowerKind, Winner, GLOBAL_FEAT_DIM, NUM_ACE_ZONES, NUM_DART_ZONES,
    NUM_FARM_SLOTS, NUM_PLACE_ZONES, OBS_DIM, SPATIAL_CELLS, SPATIAL_FEAT_DIM, SPATIAL_FINE_CELLS,
    SPATIAL_FINE_H, SPATIAL_FINE_W, SPATIAL_H, SPATIAL_W, SPATIAL_WORDS, TICK_HZ,
    V3_MAP_SCALAR_DIM, V3_OBS_DIM, V3_ZONES_DIM, V3_ZONE_COUNT, V3_ZONE_FEAT_DIM, V4_OBS_DIM,
    ZONE_FEAT_DIM,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

thread_local! {
    static WORKER_SCRATCH: RefCell<SpatialScratch> = RefCell::new(SpatialScratch::new());
}

/// 63-action high-ceiling discrete action space for Offside Boosts-Only DFA:
///   0        : Noop
///   1..=16   : Place Dart Monkey at 16 tactical Offside zones (entrance anti-stall, straightaways, bends, goal)
///   17       : Place Banana Farm in next tightest legal Offside packing slot
///   18..=21  : Place Monkey Ace at 4 Offside runway zones
///   22       : Upgrade Dart Path 1 (Long Range -> Eyesight -> Spike-o-pult -> Juggernaut)
///   23       : Upgrade Dart Path 2 (Sharp -> Razor -> Triple Darts -> SMFC)
///   24       : Upgrade Farm Path 1 (More -> Plantation -> Republic -> Factory)
///   25       : Upgrade Farm Path 2 (Long Life -> Valuable -> Bank -> BIA)
///   26       : Upgrade Ace Path 1 (Rapid Fire -> Sharper Darts -> Neva-Miss -> Spectre)
///   27       : Upgrade Ace Path 2 (Pineapple -> Spy Plane -> Operation: Dart Storm -> Ground Zero)
///   28       : Sell cheapest Banana Farm (emergency micro-sell for GZ / SMFC / counter-rush)
///   29       : Sell weakest Dart Monkey
///   30       : Collect fullest Monkey Bank / BIA
///   31       : Cycle best microable Ace flight path (Circle -> FigInf -> Fig8, per-tower 0.20s cooldown)
///   32       : Activate ready Super Monkey Fan Club
///   33       : Activate ready Ground Zero
///   34       : Tower Boost
///   35       : Bloon Boost
///   36..=58  : Send Bloon (23 exact Mobile/Steam Assault Mode sends from data/sends.toml)
///   59       : Place Red Hot Spikes near goal exit (track_frac = 0.94)
///   60       : Place Red Hot Spikes mid-track (track_frac = 0.65)
///   61       : Sell Monkey Ace (prefers a Ground Zero on cooldown for real GZ buy-nuke-sell micro!)
///   62       : Toggle highest-tier non-Juggernaut Dart Monkey targeting (First <-> Strong, 1.5s cooldown)
pub const NUM_ACTIONS: usize = 63;
pub const NUM_SENDS: usize = 23;
pub const SPATIAL_NUM_TYPES: usize = 45;
pub const V3_TAIL_DIM: usize = V3_MAP_SCALAR_DIM + V3_ZONES_DIM; // 206
pub const V3_P1_COMPACT_DIM: usize = GLOBAL_FEAT_DIM + V3_ZONE_COUNT; // 48 (28 globals + 20 occ flags)

/// Precomputed static map validity + geometric tactical zones + pre-encoded v3 tail + per-round send bitmasks.
#[derive(Clone)]
struct StaticPlacementCache {
    zones: TacticalZones,
    round_send_mask: [u32; 48],
    freeplay_send_mask: u32,
    send_costs: [f32; NUM_SENDS],
    dart_valid_mask: u16,
    ace_valid_mask: u8,
    v3_tail_f32: [f32; V3_TAIL_DIM],
    v3_tail_bf16: [u16; V3_TAIL_DIM],
}

impl StaticPlacementCache {
    fn from_zones(map: &BattleMap, zones: TacticalZones, cfg: &GameConfig) -> Self {
        let mut round_send_mask = [0u32; 48];
        for r in 0..48 {
            let mut m = 0u32;
            for (i, spec) in cfg.sends.iter().enumerate().take(NUM_SENDS) {
                if spec.is_available(r as u32) {
                    m |= 1u32 << i;
                }
            }
            round_send_mask[r] = m;
        }
        let mut freeplay_send_mask = 0u32;
        let mut send_costs = [f32::INFINITY; NUM_SENDS];
        for (i, spec) in cfg.sends.iter().enumerate().take(NUM_SENDS) {
            send_costs[i] = spec.cost;
            if spec.is_available(100) {
                freeplay_send_mask |= 1u32 << i;
            }
        }
        let mut dart_valid_mask = 0u16;
        for (i, &v) in zones.dart_valid.iter().enumerate() {
            if v {
                dart_valid_mask |= 1u16 << i;
            }
        }
        let mut ace_valid_mask = 0u8;
        for (i, &v) in zones.ace_valid.iter().enumerate() {
            if v {
                ace_valid_mask |= 1u8 << i;
            }
        }

        // Precompute static v3 tail (6 map scalars + 20x10 static zone descriptors with occ=0.0) in both f32 & bf16!
        let mut v3_tail_f32 = [0.0_f32; V3_TAIL_DIM];
        let red_spd = cfg.bloons.red_speed_px_per_s.max(1.0);
        v3_tail_f32[0] = (map.ai_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
        v3_tail_f32[1] = (map.sent_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
        v3_tail_f32[2] = (map.num_ai_lanes() as f32 * 0.25).clamp(0.0, 2.0);
        v3_tail_f32[3] = map.water_frac.clamp(0.0, 1.0);
        v3_tail_f32[4] = (zones.max_farm_slots as f32 * (1.0 / 16.0)).clamp(0.0, 1.0);
        v3_tail_f32[5] = if map.same_paths { 1.0 } else { 0.0 };
        for zi in 0..NUM_PLACE_ZONES {
            let base = V3_MAP_SCALAR_DIM + zi * V3_ZONE_FEAT_DIM;
            v3_tail_f32[base..base + V3_ZONE_FEAT_DIM].copy_from_slice(&zones.zone_feats[zi]);
        }
        let mut v3_tail_bf16 = [0u16; V3_TAIL_DIM];
        f32_slice_to_bf16(&v3_tail_f32, &mut v3_tail_bf16);

        Self {
            zones,
            round_send_mask,
            freeplay_send_mask,
            send_costs,
            dart_valid_mask,
            ace_valid_mask,
            v3_tail_f32,
            v3_tail_bf16,
        }
    }

    fn new(map: &OffsideMap, cfg: &GameConfig) -> Self {
        Self::from_zones(map, map.tactical_zones.clone(), cfg)
    }

    #[inline(always)]
    fn sends_for_round(&self, round: u32) -> u32 {
        let r = round as usize;
        if r < self.round_send_mask.len() {
            self.round_send_mask[r]
        } else {
            self.freeplay_send_mask
        }
    }
}

struct MapEntry {
    map: Arc<BattleMap>,
    cache: StaticPlacementCache,
}

#[inline]
fn tower_overlap_free(
    towers: &[btdb_sim::tower::Tower],
    x: f32,
    y: f32,
    r: f32,
    tcfg: &btdb_sim::config::TowersConfig,
) -> bool {
    for other in towers {
        let min_dist = r + other.my_footprint(tcfg);
        let dx = x - other.x;
        let dy = y - other.y;
        if dx * dx + dy * dy < min_dist * min_dist {
            return false;
        }
    }
    true
}

#[inline]
fn next_farm_slot_cached(
    state: &MatchState,
    player_idx: usize,
    cache: &StaticPlacementCache,
) -> Option<(f32, f32)> {
    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    let farm_r = tcfg.banana_farm.footprint_radius;
    for (i, &[x, y]) in cache.zones.farm_slots.iter().enumerate() {
        if cache.zones.farm_valid[i] && tower_overlap_free(&p.towers, x, y, farm_r, tcfg) {
            return Some((x, y));
        }
    }
    find_best_spot(state, player_idx, TowerKind::BananaFarm, 80.0, 80.0)
}

fn pick_upgrade_target(
    state: &MatchState,
    player_idx: usize,
    kind: TowerKind,
    path: u8,
) -> Option<(u32, f32)> {
    let p = &state.players[player_idx];
    let cfg = &state.config.towers;
    let cash_eps = p.cash + 1e-4;
    // Prefer upgrading the highest-tier AFFORDABLE eligible tower first
    // (so owning one 0-3 Trip Dart or 2-0 Plantation never locks out upgrading a 2nd Dart/Farm!)
    p.towers
        .iter()
        .filter(|t| t.kind == kind)
        .filter_map(|t| {
            let cost = t.upgrade_cost(path, cfg)?;
            if cost > cash_eps {
                return None;
            }
            let cur_tier = if path == 0 { t.path1 } else { t.path2 };
            Some((t.id, cost, cur_tier))
        })
        .max_by_key(|&(_, _, tier)| tier)
        .map(|(id, cost, _)| (id, cost))
}

#[inline]
fn decode_action_cached(
    state: &MatchState,
    player_idx: usize,
    action_id: usize,
    cache: &StaticPlacementCache,
    mask_cache: Option<&mut PlayerMaskCache>,
) -> Action {
    let p = &state.players[player_idx];
    match action_id {
        0 => Action::Noop,
        1..=16 => {
            let [x, y] = cache.zones.dart_zones[action_id - 1];
            Action::Place {
                kind: TowerKind::DartMonkey,
                x,
                y,
            }
        }
        17 => {
            let spot = if let Some(mc) = mask_cache {
                if p.towers.len() < 24 && p.cash + 1e-4 >= state.config.towers.banana_farm.base_cost
                {
                    mc.ensure_farm_fresh(state, player_idx, cache);
                    mc.next_farm_spot
                } else {
                    None
                }
            } else {
                next_farm_slot_cached(state, player_idx, cache)
            };
            if let Some((x, y)) = spot {
                Action::Place {
                    kind: TowerKind::BananaFarm,
                    x,
                    y,
                }
            } else {
                Action::Noop
            }
        }
        18..=21 => {
            let [x, y] = cache.zones.ace_zones[action_id - 18];
            Action::Place {
                kind: TowerKind::MonkeyAce,
                x,
                y,
            }
        }
        22 => pick_upgrade_target(state, player_idx, TowerKind::DartMonkey, 0)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 0 })
            .unwrap_or(Action::Noop),
        23 => pick_upgrade_target(state, player_idx, TowerKind::DartMonkey, 1)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 1 })
            .unwrap_or(Action::Noop),
        24 => pick_upgrade_target(state, player_idx, TowerKind::BananaFarm, 0)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 0 })
            .unwrap_or(Action::Noop),
        25 => pick_upgrade_target(state, player_idx, TowerKind::BananaFarm, 1)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 1 })
            .unwrap_or(Action::Noop),
        26 => pick_upgrade_target(state, player_idx, TowerKind::MonkeyAce, 0)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 0 })
            .unwrap_or(Action::Noop),
        27 => pick_upgrade_target(state, player_idx, TowerKind::MonkeyAce, 1)
            .map(|(id, _)| Action::Upgrade { tower_id: id, path: 1 })
            .unwrap_or(Action::Noop),
        28 => p
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::BananaFarm)
            .min_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
            .map(|t| Action::Sell { tower_id: t.id })
            .unwrap_or(Action::Noop),
        29 => p
            .towers
            .iter()
            .filter(|t| {
                t.kind == TowerKind::DartMonkey
                    && t.path2 == 4
                    && t.ability_cooldown > 0.0
                    && t.smfc_remaining_s <= 0.0
            })
            .max_by(|a, b| a.ability_cooldown.total_cmp(&b.ability_cooldown))
            .or_else(|| {
                p.towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::DartMonkey)
                    .min_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
            })
            .map(|t| Action::Sell { tower_id: t.id })
            .unwrap_or(Action::Noop),
        30 => p
            .towers
            .iter()
            .filter(|t| t.is_bank() && t.bank_balance > 0.0)
            .max_by(|a, b| a.bank_balance.total_cmp(&b.bank_balance))
            .map(|t| Action::CollectBank { tower_id: t.id })
            .unwrap_or(Action::Noop),
        31 => p
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::MonkeyAce && t.ace_path_cd_s <= 0.0)
            .max_by_key(|t| {
                // Prioritize highest-value microable Ace: Spectre > ODS > Neva-Miss > other non-GZ > GZ
                let prio = if t.path1 >= 4 {
                    4u8
                } else if t.path2 == 3 {
                    3u8
                } else if t.path1 == 3 {
                    2u8
                } else if t.path2 < 4 {
                    1u8
                } else {
                    0u8
                };
                (prio, t.path1, t.path2)
            })
            .map(|t| {
                // Authentic BTDB1 3 Ace flight paths: Circle, FigureInfinite, FigureEight
                let next_path = match t.flight_path {
                    AceFlightPath::Circle => AceFlightPath::FigureInfinite,
                    AceFlightPath::FigureInfinite => AceFlightPath::FigureEight,
                    AceFlightPath::FigureEight | AceFlightPath::CenteredPath => AceFlightPath::Circle,
                };
                Action::SetAcePath {
                    tower_id: t.id,
                    path: next_path,
                }
            })
            .unwrap_or(Action::Noop),
        32 => p
            .towers
            .iter()
            .find(|t| t.kind == TowerKind::DartMonkey && t.path2 == 4 && t.ability_cooldown <= 0.0)
            .map(|t| Action::ActivateAbility { tower_id: t.id })
            .unwrap_or(Action::Noop),
        33 => p
            .towers
            .iter()
            .find(|t| t.kind == TowerKind::MonkeyAce && t.path2 == 4 && t.ability_cooldown <= 0.0)
            .map(|t| Action::ActivateAbility { tower_id: t.id })
            .unwrap_or(Action::Noop),
        34 => Action::TowerBoost,
        35 => Action::BloonBoost,
        36..=58 => Action::SendBloon {
            send_idx: action_id - 36,
        },
        59 => Action::PlaceSpikes { track_frac: 0.94 },
        60 => Action::PlaceSpikes { track_frac: 0.65 },
        61 => p
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 == 4 && t.ability_cooldown > 0.0)
            .max_by(|a, b| a.ability_cooldown.total_cmp(&b.ability_cooldown))
            .or_else(|| {
                p.towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::MonkeyAce)
                    .min_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
            })
            .map(|t| Action::Sell { tower_id: t.id })
            .unwrap_or(Action::Noop),
        62 => p
            .towers
            .iter()
            .filter(|t| {
                t.kind == TowerKind::DartMonkey
                    && t.path1 < 4
                    && (t.path1 >= 2 || t.path2 >= 2)
                    && p.target_toggle_cd_s <= 0.0
            })
            .max_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
            .map(|t| {
                let next_mode = if t.target_mode == TargetMode::Strong {
                    TargetMode::First
                } else {
                    TargetMode::Strong
                };
                Action::SetTarget {
                    tower_id: t.id,
                    mode: next_mode,
                }
            })
            .unwrap_or(Action::Noop),
        _ => Action::Noop,
    }
}

pub fn decode_action(state: &MatchState, player_idx: usize, action_id: usize) -> Action {
    let cache = StaticPlacementCache::new(&state.map, &state.config);
    decode_action_cached(state, player_idx, action_id, &cache, None)
}

const TF_HAS_DART: u8 = 1 << 0;
const TF_HAS_FARM: u8 = 1 << 1;
const TF_HAS_ACE: u8 = 1 << 2;
const TF_HAS_TARGET_DART: u8 = 1 << 3;
const TF_HAS_BANK: u8 = 1 << 4;
const TF_HAS_SMFC: u8 = 1 << 5;
const TF_HAS_GZ: u8 = 1 << 6;

/// Per-player cached placement validity, zone occupancy bitmasks, and tower upgrade thresholds
/// keyed by `PlayerState::towers_version` / `towers_obs_version`.
/// Eliminates ~95% of tower-overlap & upgrade-cost scans on RL steps!
#[derive(Clone, Copy)]
struct PlayerMaskCache {
    occ_version: u32,
    farm_version: u32,
    upg_version: u32,
    upg_valid: bool,
    tower_flags: u8,
    dart_free_mask: u16,
    ace_free_mask: u8,
    dart_occ_mask: u16,
    ace_occ_mask: u8,
    min_upg_cost: [f32; 6],
    next_farm_spot: Option<(f32, f32)>,
}

impl PlayerMaskCache {
    #[inline]
    fn empty() -> Self {
        Self {
            occ_version: u32::MAX,
            farm_version: u32::MAX,
            upg_version: u32::MAX,
            upg_valid: false,
            tower_flags: 0,
            dart_free_mask: 0,
            ace_free_mask: 0,
            dart_occ_mask: 0,
            ace_occ_mask: 0,
            min_upg_cost: [f32::INFINITY; 6],
            next_farm_spot: None,
        }
    }

    #[inline]
    fn ensure_upg_fresh(&mut self, state: &MatchState, player_idx: usize) {
        let p = &state.players[player_idx];
        if self.upg_valid && self.upg_version == p.towers_obs_version {
            return;
        }
        self.upg_valid = true;
        self.upg_version = p.towers_obs_version;
        let tcfg = &state.config.towers;
        let mut flags = 0u8;
        let mut mins = [f32::INFINITY; 6];
        for t in &p.towers {
            let base_k = match t.kind {
                TowerKind::DartMonkey => {
                    flags |= TF_HAS_DART;
                    if t.path2 == 4 {
                        flags |= TF_HAS_SMFC;
                    }
                    if t.path1 < 4 && (t.path1 >= 2 || t.path2 >= 2) {
                        flags |= TF_HAS_TARGET_DART;
                    }
                    0usize
                }
                TowerKind::BananaFarm => {
                    flags |= TF_HAS_FARM;
                    if t.is_bank() {
                        flags |= TF_HAS_BANK;
                    }
                    2usize
                }
                TowerKind::MonkeyAce => {
                    flags |= TF_HAS_ACE;
                    if t.path2 == 4 {
                        flags |= TF_HAS_GZ;
                    }
                    4usize
                }
                _ => continue,
            };
            if let Some(cost) = t.upgrade_cost(0, tcfg) {
                if cost < mins[base_k] {
                    mins[base_k] = cost;
                }
            }
            if let Some(cost) = t.upgrade_cost(1, tcfg) {
                if cost < mins[base_k + 1] {
                    mins[base_k + 1] = cost;
                }
            }
        }
        self.tower_flags = flags;
        self.min_upg_cost = mins;
    }

    #[inline]
    fn ensure_occ_fresh(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        static_cache: &StaticPlacementCache,
    ) {
        let p = &state.players[player_idx];
        if self.occ_version == p.towers_version {
            return;
        }
        self.occ_version = p.towers_version;
        let tcfg = &state.config.towers;
        let dart_r = tcfg.dart_monkey.footprint_radius;
        let mut dm = 0u16;
        for (i, &[x, y]) in static_cache.zones.dart_zones.iter().enumerate() {
            if static_cache.zones.dart_valid[i] && tower_overlap_free(&p.towers, x, y, dart_r, tcfg) {
                dm |= 1u16 << i;
            }
        }
        self.dart_free_mask = dm;
        self.dart_occ_mask = static_cache.dart_valid_mask & !dm;

        let ace_r = tcfg.monkey_ace.footprint_radius;
        let mut am = 0u8;
        for (i, &[x, y]) in static_cache.zones.ace_zones.iter().enumerate() {
            if static_cache.zones.ace_valid[i] && tower_overlap_free(&p.towers, x, y, ace_r, tcfg) {
                am |= 1u8 << i;
            }
        }
        self.ace_free_mask = am;
        self.ace_occ_mask = static_cache.ace_valid_mask & !am;
    }

    #[inline]
    fn ensure_farm_fresh(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        static_cache: &StaticPlacementCache,
    ) {
        let p = &state.players[player_idx];
        if self.farm_version == p.towers_version {
            return;
        }
        self.farm_version = p.towers_version;
        if p.towers.len() >= 24 {
            self.next_farm_spot = None;
            return;
        }
        self.next_farm_spot = next_farm_slot_cached(state, player_idx, static_cache);
    }
}

#[inline]
fn compute_action_mask_cached_into(
    state: &MatchState,
    player_idx: usize,
    static_cache: &StaticPlacementCache,
    mask_cache: &mut PlayerMaskCache,
    mask: &mut [bool],
) {
    debug_assert!(mask.len() >= NUM_ACTIONS);
    mask[..NUM_ACTIONS].fill(false);
    mask[0] = true; // Noop always legal

    let p = &state.players[player_idx];
    let cfg = &state.config;
    let tcfg = &cfg.towers;
    let cash_eps = p.cash + 1e-4;

    if p.towers.len() < 24 && cash_eps >= tcfg.dart_monkey.base_cost {
        mask_cache.ensure_occ_fresh(state, player_idx, static_cache);
        // 1..=16: Place Dart Monkey
        let mut dm = mask_cache.dart_free_mask;
        while dm != 0 {
            let i = dm.trailing_zeros() as usize;
            dm &= dm - 1;
            mask[1 + i] = true;
        }

        // 17: Place Banana Farm
        if cash_eps >= tcfg.banana_farm.base_cost {
            mask_cache.ensure_farm_fresh(state, player_idx, static_cache);
            if mask_cache.next_farm_spot.is_some() {
                mask[17] = true;
            }
        }

        // 18..=21: Place Monkey Ace
        if cash_eps >= tcfg.monkey_ace.base_cost {
            let mut am = mask_cache.ace_free_mask;
            while am != 0 {
                let i = am.trailing_zeros() as usize;
                am &= am - 1;
                mask[18 + i] = true;
            }
        }
    }

    // 22..=33, 61..=62: Cached tower presence + min upgrade costs (zero tower scan on ~97% of steps!)
    mask_cache.ensure_upg_fresh(state, player_idx);
    let tf = mask_cache.tower_flags;
    if tf != 0 {
        mask[29] = (tf & TF_HAS_DART) != 0;
        mask[28] = (tf & TF_HAS_FARM) != 0;
        mask[61] = (tf & TF_HAS_ACE) != 0;
        mask[62] = (tf & TF_HAS_TARGET_DART) != 0 && p.target_toggle_cd_s <= 0.0;
        for k in 0..6 {
            if cash_eps >= mask_cache.min_upg_cost[k] {
                mask[22 + k] = true;
            }
        }
        let check_ace_path = (tf & TF_HAS_ACE) != 0;
        let check_dyn = (tf & (TF_HAS_SMFC | TF_HAS_GZ | TF_HAS_BANK)) != 0 || check_ace_path;
        if check_dyn {
            for t in &p.towers {
                match t.kind {
                    TowerKind::DartMonkey => {
                        if t.path2 == 4 && t.ability_cooldown <= 0.0 {
                            mask[32] = true;
                        }
                    }
                    TowerKind::BananaFarm => {
                        if t.is_bank() && t.bank_balance > 0.0 {
                            mask[30] = true;
                        }
                    }
                    TowerKind::MonkeyAce => {
                        if check_ace_path && t.ace_path_cd_s <= 0.0 {
                            mask[31] = true;
                        }
                        if t.path2 == 4 && t.ability_cooldown <= 0.0 {
                            mask[33] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 34..=35: Boosts (locked during Pregame; Tower Boost has 20s initial cd / 40s cd; Bloon Boost R2+ / 40s cd)
    let in_pregame = state.pregame_remaining_s > 0.0;
    mask[34] = !in_pregame && p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0;
    mask[35] = !in_pregame
        && state.round >= 2
        && p.bloon_boosts_left > 0
        && p.bloon_boost_cooldown_s <= 0.0;

    // 36..=58: Bloon sends (blocked in Pregame & Round 1; single shared queue max 5 sends)
    let opp = &state.players[1 - player_idx];
    if !in_pregame && opp.incoming_sends.len() < btdb_sim::state::MAX_SEND_QUEUE {
        let mut avail = static_cache.sends_for_round(state.round);
        let costs = &static_cache.send_costs;
        if !p.has_active_send_cooldown() {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    unsafe { *mask.get_unchecked_mut(36 + i) = true; }
                }
            }
        } else {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if p.send_cooldowns[i] <= 0.0 && cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    unsafe { *mask.get_unchecked_mut(36 + i) = true; }
                }
            }
        }
    }

    // 59..=60: Red Hot Spikes (3 uses, locked during Pregame)
    let can_spikes = !in_pregame && p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0;
    mask[59] = can_spikes;
    mask[60] = can_spikes;
}

#[inline]
fn compute_action_mask_into(
    state: &MatchState,
    player_idx: usize,
    cache: &StaticPlacementCache,
    mask: &mut [bool],
) {
    let mut tmp_cache = PlayerMaskCache::empty();
    compute_action_mask_cached_into(state, player_idx, cache, &mut tmp_cache, mask);
}

pub fn compute_action_mask(state: &MatchState, player_idx: usize) -> [bool; NUM_ACTIONS] {
    let cache = StaticPlacementCache::new(&state.map, &state.config);
    let mut mask = [false; NUM_ACTIONS];
    compute_action_mask_into(state, player_idx, &cache, &mut mask);
    mask
}

enum OpponentKind {
    ExternalPolicy,
    ScriptedMacro(DfaStandardBot),
    ScriptedAgro(DfaStandardBot),
    ScriptedProFarm(ProFarmBot),
    ScriptedFarmAllOut(FarmAllOutBot),
    ScriptedGreedy(GreedyExploiterBot),
    ScriptedGrandmaster(GrandmasterDfaBot),
    ScriptedMeta(MetaLoadoutBot),
}

struct EnvSlot {
    state: MatchState,
    opponent: OpponentKind,
    bot_act_buf: Vec<Action>,
    mask_cache: [PlayerMaskCache; 2],
    /// Lazily allocated compact 464-byte live coarse spatial masks for v4 unrestricted placement (zero cost in v3!).
    live_coarse: [Option<LiveCoarseMasks>; 2],
    spatial_ver: [u32; 2],
    map_idx: usize,
    rng_state: u64,
    start_round: u32,
    prev_round: u32,
    /// Safe write-skip cache for static v3 tail in pinned obs_p0 (keyed by output row ptr + map + occ bits).
    last_v3_bf16_ptr: usize,
    last_v3_bf16_map: usize,
    last_v3_bf16_dart_occ: u16,
    last_v3_bf16_ace_occ: u8,
    /// Safe write-skip cache for P1 compact zone occupancy in pinned obs_p1.
    last_p1_occ_ptr: usize,
    last_p1_dart_occ: u16,
    last_p1_ace_occ: u8,
    last_obs_bf16_ptr: usize,
    last_towers_obs_ver: [u32; 2],
    last_towers_dynamic: [bool; 2],
}

impl EnvSlot {
    fn new(
        cfg: Arc<GameConfig>,
        map_pool: &[MapEntry],
        init_map_idx: usize,
        slot_seed: u64,
        mode: u8,
        start_round: u32,
    ) -> Self {
        let map = map_pool[init_map_idx].map.clone();
        let state = MatchState::new_at_round(cfg.clone(), map, start_round);
        let opponent = match mode {
            1 => OpponentKind::ScriptedMacro(DfaStandardBot::new(false)),
            2 => OpponentKind::ScriptedAgro(DfaStandardBot::new(true)),
            5 => OpponentKind::ScriptedProFarm(ProFarmBot::new()),
            6 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmIce, true)),
            7 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::TackFarmWiz, true)),
            8 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoatFarmWiz, true)),
            9 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmMortar, true)),
            11 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::CobraBombMortar, true)),
            12 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliFarmIce, true)),
            13 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoomerFarmSub, true)),
            14 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaIceVillage, true)),
            15 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliIceVillage, true)),
            17 => OpponentKind::ScriptedFarmAllOut(FarmAllOutBot::new_with_seed(slot_seed)),
            19 => OpponentKind::ScriptedGreedy(GreedyExploiterBot::new_with_seed(slot_seed)),
            21 => OpponentKind::ScriptedGrandmaster(GrandmasterDfaBot::new_with_seed(slot_seed)),
            _ => OpponentKind::ExternalPolicy,
        };
        let mut z = slot_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self {
            start_round,
            prev_round: state.round,
            state,
            opponent,
            bot_act_buf: Vec::with_capacity(8),
            mask_cache: [PlayerMaskCache::empty(); 2],
            live_coarse: [None, None],
            spatial_ver: [u32::MAX; 2],
            map_idx: init_map_idx,
            rng_state: z.max(1),
            last_v3_bf16_ptr: 0,
            last_v3_bf16_map: usize::MAX,
            last_v3_bf16_dart_occ: u16::MAX,
            last_v3_bf16_ace_occ: u8::MAX,
            last_p1_occ_ptr: 0,
            last_p1_dart_occ: u16::MAX,
            last_p1_ace_occ: u8::MAX,
            last_obs_bf16_ptr: 0,
            last_towers_obs_ver: [u32::MAX; 2],
            last_towers_dynamic: [true; 2],
        }
    }

    #[inline]
    fn next_rand_map(&mut self, pool_len: usize) -> usize {
        if pool_len <= 1 {
            return 0;
        }
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x as usize) % pool_len
    }

    /// Zero-allocation in-place reset preserving Vec capacities inside MatchState.
    /// When `map_pool.len() > 1`, rotates to a fresh map from `map_pool`!
    #[inline]
    fn reset_in_place(
        &mut self,
        _cfg: &GameConfig,
        map_pool: &[MapEntry],
        mode: u8,
        start_round: u32,
        rotate_map: bool,
    ) {
        self.start_round = start_round;
        if rotate_map && map_pool.len() > 1 {
            let next_m = self.next_rand_map(map_pool.len());
            self.map_idx = next_m;
            self.state.reset_with_map(map_pool[next_m].map.clone(), start_round);
        } else {
            self.state.reset_at_round(start_round);
        }
        self.mask_cache = [PlayerMaskCache::empty(); 2];
        self.spatial_ver = [u32::MAX; 2];
        if let Some(lc) = self.live_coarse[0].as_mut() {
            lc.invalidate();
        }
        if let Some(lc) = self.live_coarse[1].as_mut() {
            lc.invalidate();
        }
        self.last_obs_bf16_ptr = 0;
        self.last_p1_occ_ptr = 0;
        match (mode, &mut self.opponent) {
            (1, OpponentKind::ScriptedMacro(bot)) => bot.reset(),
            (2, OpponentKind::ScriptedAgro(bot)) => bot.reset(),
            (5, OpponentKind::ScriptedProFarm(bot)) => bot.reset(),
            (6, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::NinjaFarmIce => bot.reset(),
            (7, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::TackFarmWiz => bot.reset(),
            (8, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::BoatFarmWiz => bot.reset(),
            (9, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::NinjaFarmMortar => bot.reset(),
            (11, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::CobraBombMortar => bot.reset(),
            (12, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::HeliFarmIce => bot.reset(),
            (13, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::BoomerFarmSub => bot.reset(),
            (14, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::NinjaIceVillage => bot.reset(),
            (15, OpponentKind::ScriptedMeta(bot)) if bot.loadout == MetaLoadout::HeliIceVillage => bot.reset(),
            (17, OpponentKind::ScriptedFarmAllOut(bot)) => bot.reset(),
            (19, OpponentKind::ScriptedGreedy(bot)) => bot.reset(),
            (21, OpponentKind::ScriptedGrandmaster(bot)) => bot.reset(),
            (1, _) => self.opponent = OpponentKind::ScriptedMacro(DfaStandardBot::new(false)),
            (2, _) => self.opponent = OpponentKind::ScriptedAgro(DfaStandardBot::new(true)),
            (5, _) => self.opponent = OpponentKind::ScriptedProFarm(ProFarmBot::new()),
            (6, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmIce, true)),
            (7, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::TackFarmWiz, true)),
            (8, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoatFarmWiz, true)),
            (9, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmMortar, true)),
            (11, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::CobraBombMortar, true)),
            (12, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliFarmIce, true)),
            (13, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoomerFarmSub, true)),
            (14, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaIceVillage, true)),
            (15, _) => self.opponent = OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliIceVillage, true)),
            (17, _) => self.opponent = OpponentKind::ScriptedFarmAllOut(FarmAllOutBot::new_with_seed(self.rng_state)),
            (19, _) => self.opponent = OpponentKind::ScriptedGreedy(GreedyExploiterBot::new_with_seed(self.rng_state)),
            (21, _) => self.opponent = OpponentKind::ScriptedGrandmaster(GrandmasterDfaBot::new_with_seed(self.rng_state)),
            (_, OpponentKind::ExternalPolicy) => {}
            _ => self.opponent = OpponentKind::ExternalPolicy,
        }
        self.bot_act_buf.clear();
        self.prev_round = self.state.round;
    }

    /// Advances this slot by `frame_skip` ticks and computes rewards/done/reset.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_slot(
        &mut self,
        a0: i64,
        a1: i64,
        mode: u8,
        frame_skip: usize,
        max_ticks: u64,
        shaping: f32,
        need_r1: bool,
        cfg: &GameConfig,
        map_pool: &[MapEntry],
        scratch: &mut SpatialScratch,
    ) -> (f32, f32, bool, i32, i32, u16) {
        let cache = &map_pool[self.map_idx].cache;
        let act0 = decode_action_cached(
            &self.state,
            0,
            a0.max(0) as usize,
            cache,
            Some(&mut self.mask_cache[0]),
        );
        let mut p0_buf = [Action::Noop; 2];
        let mut p0_len = 0usize;
        if !matches!(act0, Action::Noop) {
            p0_buf[0] = act0;
            p0_len = 1;
        }

        // Auto-set Juggernaut targeting to Last for straightaway pierce value
        if let Action::Upgrade { tower_id, path: 0 } = act0 {
            if let Some(t) = self.state.players[0].towers.iter().find(|t| t.id == tower_id) {
                if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                    p0_buf[p0_len] = Action::SetTarget {
                        tower_id,
                        mode: TargetMode::Last,
                    };
                    p0_len += 1;
                }
            }
        }

        let mut p1_ext_buf = [Action::Noop; 2];
        let mut p1_ext_len = 0usize;
        let is_external = matches!(self.opponent, OpponentKind::ExternalPolicy);
        if is_external {
            let act1 = decode_action_cached(
                &self.state,
                1,
                a1.max(0) as usize,
                cache,
                Some(&mut self.mask_cache[1]),
            );
            if !matches!(act1, Action::Noop) {
                p1_ext_buf[0] = act1;
                p1_ext_len = 1;
            }
            // Symmetric auto-Last on Juggernaut upgrade for P1 external policy too
            if let Action::Upgrade { tower_id, path: 0 } = act1 {
                if let Some(t) = self.state.players[1].towers.iter().find(|t| t.id == tower_id) {
                    if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                        p1_ext_buf[p1_ext_len] = Action::SetTarget {
                            tower_id,
                            mode: TargetMode::Last,
                        };
                        p1_ext_len += 1;
                    }
                }
            }
        }

        for t in 0..frame_skip {
            if self.state.is_done() || self.state.tick >= max_ticks {
                break;
            }
            if t == 0 {
                if is_external {
                    self.state.step_with_scratch(&p0_buf[..p0_len], &p1_ext_buf[..p1_ext_len], scratch);
                } else {
                    match &mut self.opponent {
                        OpponentKind::ScriptedMacro(bot) | OpponentKind::ScriptedAgro(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedProFarm(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedFarmAllOut(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedGreedy(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedGrandmaster(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedMeta(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ExternalPolicy => {}
                    }
                    self.state.step_with_scratch(&p0_buf[..p0_len], &self.bot_act_buf, scratch);
                }
            } else {
                // Fair 4 Hz decision rate for BOTH RL and scripted opponents (no 60 Hz bot spam!)
                self.state.step_with_scratch(&[], &[], scratch);
            }
        }

        let timed_out = self.state.tick >= max_ticks && !self.state.is_done();
        let done = self.state.is_done() || timed_out;

        // Pure zero-sum terminal win/loss reward!
        // Winning with 1 life == winning with 150 lives (no lives-margin penalty, no chip-damage bonus,
        // no net-worth anti-rush bias, no timeout lives tiebreaker!).
        let cur_round = self.state.round;
        let mut r0 = 0.0_f32;
        let mut r1 = 0.0_f32;
        if shaping > 0.0 {
            // Optional legacy scratch-only round progression hint (never lives or net worth!)
            let dr = cur_round.saturating_sub(self.prev_round) as f32;
            r0 += shaping * (dr * 0.05);
            if need_r1 {
                r1 += shaping * (dr * 0.05);
            }
        }
        self.prev_round = cur_round;

        let mut win_code = 0i32;

        let work: u16;
        if done {
            // If a match ever hits max_ticks without a KO, treat it as a true Draw (never break ties by lives!).
            let winner = self.state.winner.unwrap_or(Winner::Draw);
            match winner {
                Winner::Player0 => {
                    r0 += 10.0;
                    r1 -= 10.0;
                    win_code = 1;
                }
                Winner::Player1 => {
                    r0 -= 10.0;
                    r1 += 10.0;
                    win_code = -1;
                }
                Winner::Draw => {}
            }
            self.reset_in_place(cfg, map_pool, mode, self.start_round, true);
            work = if self.start_round >= 17 { 32 } else if self.start_round >= 11 { 16 } else { 0 };
        } else {
            let p0s = &self.state.players[0];
            let p1s = &self.state.players[1];
            let b0 = p0s.bloons.len();
            let p0 = p0s.projectiles.len();
            let b1 = p1s.bloons.len();
            let p1 = p1s.projectiles.len();
            let t_cnt = p0s.towers.len() + p1s.towers.len();
            let mut extra_t = 0usize;
            for t in &p0s.towers {
                if !matches!(
                    t.kind,
                    TowerKind::DartMonkey | TowerKind::BananaFarm | TowerKind::MonkeyAce
                ) {
                    extra_t += 1;
                }
            }
            for t in &p1s.towers {
                if !matches!(
                    t.kind,
                    TowerKind::DartMonkey | TowerKind::BananaFarm | TowerKind::MonkeyAce
                ) {
                    extra_t += 1;
                }
            }
            let bot_w = match self.opponent {
                OpponentKind::ScriptedMeta(_) => 24,
                OpponentKind::ScriptedProFarm(_)
                | OpponentKind::ScriptedFarmAllOut(_)
                | OpponentKind::ScriptedGreedy(_)
                | OpponentKind::ScriptedGrandmaster(_) => 12,
                OpponentKind::ScriptedMacro(_) | OpponentKind::ScriptedAgro(_) => 6,
                OpponentKind::ExternalPolicy => 0,
            };
            let w = (b0 + b1)
                + ((p0 + p1) << 1)
                + ((b0 * p0 + b1 * p1) >> 4)
                + (t_cnt << 1)
                + (extra_t << 2)
                + bot_w;
            work = w.min(u16::MAX as usize) as u16;
        }

        (r0, r1, done, cur_round as i32, win_code, work)
    }
}

/// Wrapper to safely pass non-overlapping mutable buffer pointers into Rayon parallel loops.
#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    unsafe fn slice_mut<'a>(&self, offset: usize, len: usize) -> &'a mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }

    #[inline]
    unsafe fn write_at(&self, offset: usize, val: T) {
        *self.0.add(offset) = val;
    }

    #[inline]
    unsafe fn get_mut<'a>(&self, offset: usize) -> &'a mut T {
        &mut *self.0.add(offset)
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T: Copy> SendConstPtr<T> {
    #[inline]
    unsafe fn read_at(&self, offset: usize) -> T {
        *self.0.add(offset)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum P1Layout {
    None,
    Compact, // rows == num_external_p1 (indexed by slot_to_ext_idx[idx])
    Full,    // rows == num_envs (indexed by idx)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum P1ObsWidth {
    V2Full,     // OBS_DIM (796)
    V3Full,     // V3_OBS_DIM (1002)
    GlobalOnly, // GLOBAL_FEAT_DIM (28); GPU reconstructs swapped 768 features from obs_p0!
    V3Compact,  // V3_P1_COMPACT_DIM (48 = 28 globals + 20 zone occ flags); GPU reconstructs full 1002-dim P1 obs!
}

#[inline(always)]
fn write_v3_tail_f32_cached(
    cache: &StaticPlacementCache,
    mask_cache: &PlayerMaskCache,
    out: &mut [f32],
) {
    out[..V3_TAIL_DIM].copy_from_slice(&cache.v3_tail_f32);
    let mut dm = mask_cache.dart_occ_mask;
    while dm != 0 {
        let zi = dm.trailing_zeros() as usize;
        dm &= dm - 1;
        out[V3_MAP_SCALAR_DIM + zi * V3_ZONE_FEAT_DIM + 9] = 1.0;
    }
    let mut am = mask_cache.ace_occ_mask;
    while am != 0 {
        let ai = am.trailing_zeros() as usize;
        am &= am - 1;
        out[V3_MAP_SCALAR_DIM + (NUM_DART_ZONES + ai) * V3_ZONE_FEAT_DIM + 9] = 1.0;
    }
}

#[inline(always)]
fn write_v3_tail_bf16_cached(
    cache: &StaticPlacementCache,
    mask_cache: &PlayerMaskCache,
    out: &mut [u16],
) {
    const BF16_ONE: u16 = 0x3F80;
    out[..V3_TAIL_DIM].copy_from_slice(&cache.v3_tail_bf16);
    let mut dm = mask_cache.dart_occ_mask;
    while dm != 0 {
        let zi = dm.trailing_zeros() as usize;
        dm &= dm - 1;
        out[V3_MAP_SCALAR_DIM + zi * V3_ZONE_FEAT_DIM + 9] = BF16_ONE;
    }
    let mut am = mask_cache.ace_occ_mask;
    while am != 0 {
        let ai = am.trailing_zeros() as usize;
        am &= am - 1;
        out[V3_MAP_SCALAR_DIM + (NUM_DART_ZONES + ai) * V3_ZONE_FEAT_DIM + 9] = BF16_ONE;
    }
}

#[inline(always)]
fn write_v3_occ_f32(mask_cache: &PlayerMaskCache, out: &mut [f32]) {
    out[..V3_ZONE_COUNT].fill(0.0);
    let mut dm = mask_cache.dart_occ_mask;
    while dm != 0 {
        let zi = dm.trailing_zeros() as usize;
        dm &= dm - 1;
        out[zi] = 1.0;
    }
    let mut am = mask_cache.ace_occ_mask;
    while am != 0 {
        let ai = am.trailing_zeros() as usize;
        am &= am - 1;
        out[NUM_DART_ZONES + ai] = 1.0;
    }
}

#[inline(always)]
fn write_v3_occ_bf16(mask_cache: &PlayerMaskCache, out: &mut [u16]) {
    const BF16_ONE: u16 = 0x3F80;
    out[..V3_ZONE_COUNT].fill(0);
    let mut dm = mask_cache.dart_occ_mask;
    while dm != 0 {
        let zi = dm.trailing_zeros() as usize;
        dm &= dm - 1;
        out[zi] = BF16_ONE;
    }
    let mut am = mask_cache.ace_occ_mask;
    while am != 0 {
        let ai = am.trailing_zeros() as usize;
        am &= am - 1;
        out[NUM_DART_ZONES + ai] = BF16_ONE;
    }
}

#[inline]
fn extract_pair_f32(
    slot: &mut EnvSlot,
    cache: &StaticPlacementCache,
    use_v3_obs: bool,
    o0_row: &mut [f32],
    p1_width: P1ObsWidth,
    o1_row: Option<&mut [f32]>,
) {
    if use_v3_obs {
        slot.mask_cache[0].ensure_occ_fresh(&slot.state, 0, cache);
    }
    match o1_row {
        None => {
            if use_v3_obs {
                extract_observation_into(&slot.state, 0, &mut o0_row[..OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[0], &mut o0_row[OBS_DIM..V3_OBS_DIM]);
            } else {
                extract_observation_into(&slot.state, 0, o0_row);
            }
        }
        Some(o1) => match (use_v3_obs, p1_width) {
            (false, P1ObsWidth::V2Full) => {
                extract_observations_both_into(&slot.state, o0_row, o1);
            }
            (false, P1ObsWidth::GlobalOnly) => {
                extract_observation_into(&slot.state, 0, o0_row);
                extract_global_scalars_into(&slot.state, 1, o1);
            }
            (false, P1ObsWidth::V3Compact) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observation_into(&slot.state, 0, o0_row);
                extract_global_scalars_into(&slot.state, 1, &mut o1[..GLOBAL_FEAT_DIM]);
                write_v3_occ_f32(&slot.mask_cache[1], &mut o1[GLOBAL_FEAT_DIM..V3_P1_COMPACT_DIM]);
            }
            (false, P1ObsWidth::V3Full) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observations_both_into(&slot.state, o0_row, &mut o1[..OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[1], &mut o1[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::V3Full) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observations_both_into(&slot.state, &mut o0_row[..OBS_DIM], &mut o1[..OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[0], &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[1], &mut o1[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::V3Compact) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observation_into(&slot.state, 0, &mut o0_row[..OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[0], &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                extract_global_scalars_into(&slot.state, 1, &mut o1[..GLOBAL_FEAT_DIM]);
                write_v3_occ_f32(&slot.mask_cache[1], &mut o1[GLOBAL_FEAT_DIM..V3_P1_COMPACT_DIM]);
            }
            (true, P1ObsWidth::V2Full) => {
                extract_observations_both_into(&slot.state, &mut o0_row[..OBS_DIM], o1);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[0], &mut o0_row[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::GlobalOnly) => {
                extract_observation_into(&slot.state, 0, &mut o0_row[..OBS_DIM]);
                write_v3_tail_f32_cached(cache, &slot.mask_cache[0], &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                extract_global_scalars_into(&slot.state, 1, o1);
            }
        },
    }
}

#[inline(always)]
fn write_v3_occ_bf16_skip_cached(slot: &mut EnvSlot, out: &mut [u16]) {
    let ptr = out.as_ptr() as usize;
    let d_occ = slot.mask_cache[1].dart_occ_mask;
    let a_occ = slot.mask_cache[1].ace_occ_mask;
    if slot.last_p1_occ_ptr == ptr
        && slot.last_p1_dart_occ == d_occ
        && slot.last_p1_ace_occ == a_occ
    {
        return;
    }
    write_v3_occ_bf16(&slot.mask_cache[1], out);
    slot.last_p1_occ_ptr = ptr;
    slot.last_p1_dart_occ = d_occ;
    slot.last_p1_ace_occ = a_occ;
}

#[inline(always)]
fn write_v3_tail_bf16_skip_cached(
    slot: &mut EnvSlot,
    cache: &StaticPlacementCache,
    out: &mut [u16],
) {
    let ptr = out.as_ptr() as usize;
    let map_idx = slot.map_idx;
    let d_occ = slot.mask_cache[0].dart_occ_mask;
    let a_occ = slot.mask_cache[0].ace_occ_mask;
    if slot.last_v3_bf16_ptr == ptr
        && slot.last_v3_bf16_map == map_idx
        && slot.last_v3_bf16_dart_occ == d_occ
        && slot.last_v3_bf16_ace_occ == a_occ
    {
        return;
    }
    write_v3_tail_bf16_cached(cache, &slot.mask_cache[0], out);
    slot.last_v3_bf16_ptr = ptr;
    slot.last_v3_bf16_map = map_idx;
    slot.last_v3_bf16_dart_occ = d_occ;
    slot.last_v3_bf16_ace_occ = a_occ;
}

#[inline(always)]
fn extract_p0_obs_bf16_skip_towers(slot: &mut EnvSlot, out: &mut [u16]) {
    let ptr = out.as_ptr() as usize;
    let same_buf = slot.last_obs_bf16_ptr == ptr;
    let v0 = slot.state.players[0].towers_obs_version;
    let v1 = slot.state.players[1].towers_obs_version;
    let mode0 = if same_buf && slot.last_towers_obs_ver[0] == v0 {
        if slot.last_towers_dynamic[0] { 2 } else { 1 }
    } else {
        0
    };
    let mode1 = if same_buf && slot.last_towers_obs_ver[1] == v1 {
        if slot.last_towers_dynamic[1] { 2 } else { 1 }
    } else {
        0
    };
    let (dyn0, dyn1) = extract_observation_into_bf16_cached(&slot.state, out, mode0, mode1);
    slot.last_obs_bf16_ptr = ptr;
    if mode0 != 1 {
        slot.last_towers_obs_ver[0] = v0;
        slot.last_towers_dynamic[0] = dyn0;
    }
    if mode1 != 1 {
        slot.last_towers_obs_ver[1] = v1;
        slot.last_towers_dynamic[1] = dyn1;
    }
}

#[inline]
fn extract_pair_bf16(
    slot: &mut EnvSlot,
    cache: &StaticPlacementCache,
    use_v3_obs: bool,
    o0_row: &mut [u16],
    p1_width: P1ObsWidth,
    o1_row: Option<&mut [u16]>,
) {
    if use_v3_obs {
        slot.mask_cache[0].ensure_occ_fresh(&slot.state, 0, cache);
    }
    match o1_row {
        None => {
            if use_v3_obs {
                extract_p0_obs_bf16_skip_towers(slot, &mut o0_row[..OBS_DIM]);
                write_v3_tail_bf16_skip_cached(slot, cache, &mut o0_row[OBS_DIM..V3_OBS_DIM]);
            } else {
                extract_p0_obs_bf16_skip_towers(slot, o0_row);
            }
        }
        Some(o1) => match (use_v3_obs, p1_width) {
            (false, P1ObsWidth::V2Full) => {
                extract_observations_both_into_bf16(&slot.state, o0_row, o1);
            }
            (false, P1ObsWidth::GlobalOnly) => {
                extract_p0_obs_bf16_skip_towers(slot, o0_row);
                extract_global_scalars_p1_from_p0_bf16(&slot.state, &o0_row[..GLOBAL_FEAT_DIM], o1);
            }
            (false, P1ObsWidth::V3Compact) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_p0_obs_bf16_skip_towers(slot, o0_row);
                extract_global_scalars_p1_from_p0_bf16(&slot.state, &o0_row[..GLOBAL_FEAT_DIM], &mut o1[..GLOBAL_FEAT_DIM]);
                write_v3_occ_bf16_skip_cached(slot, &mut o1[GLOBAL_FEAT_DIM..V3_P1_COMPACT_DIM]);
            }
            (false, P1ObsWidth::V3Full) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observations_both_into_bf16(&slot.state, o0_row, &mut o1[..OBS_DIM]);
                write_v3_tail_bf16_cached(cache, &slot.mask_cache[1], &mut o1[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::V3Full) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_observations_both_into_bf16(&slot.state, &mut o0_row[..OBS_DIM], &mut o1[..OBS_DIM]);
                write_v3_tail_bf16_skip_cached(slot, cache, &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                write_v3_tail_bf16_cached(cache, &slot.mask_cache[1], &mut o1[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::V3Compact) => {
                slot.mask_cache[1].ensure_occ_fresh(&slot.state, 1, cache);
                extract_p0_obs_bf16_skip_towers(slot, &mut o0_row[..OBS_DIM]);
                write_v3_tail_bf16_skip_cached(slot, cache, &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                extract_global_scalars_p1_from_p0_bf16(&slot.state, &o0_row[..GLOBAL_FEAT_DIM], &mut o1[..GLOBAL_FEAT_DIM]);
                write_v3_occ_bf16_skip_cached(slot, &mut o1[GLOBAL_FEAT_DIM..V3_P1_COMPACT_DIM]);
            }
            (true, P1ObsWidth::V2Full) => {
                // Fast v3-vs-v2 cross-play (e.g. evaluating v3 against frozen v2_boosts_768_c25.pt!)
                extract_observations_both_into_bf16(&slot.state, &mut o0_row[..OBS_DIM], o1);
                write_v3_tail_bf16_skip_cached(slot, cache, &mut o0_row[OBS_DIM..V3_OBS_DIM]);
            }
            (true, P1ObsWidth::GlobalOnly) => {
                extract_p0_obs_bf16_skip_towers(slot, &mut o0_row[..OBS_DIM]);
                write_v3_tail_bf16_skip_cached(slot, cache, &mut o0_row[OBS_DIM..V3_OBS_DIM]);
                extract_global_scalars_p1_from_p0_bf16(&slot.state, &o0_row[..GLOBAL_FEAT_DIM], o1);
            }
        },
    }
}

#[derive(Clone, Copy)]
struct ScalarOut {
    idx: usize,
    map_idx: i64,
    r0: f32,
    cur_round: i32,
    win_code: i32,
    work: u16,
    done: bool,
}

/// Vectorized multi-threaded BTDB1 DFA RL environment (supports both v2 Offside and v3 Multi-Map!).
#[pyclass]
pub struct VecOffsideEnv {
    config: Arc<GameConfig>,
    map_pool: Vec<MapEntry>,
    use_v3_obs: bool,
    obs_dim_val: usize,
    envs: Vec<EnvSlot>,
    env_modes: Vec<u8>,
    env_start_rounds: Vec<u32>,
    /// Flat L1-resident work estimates (6 KB for 3072 envs instead of 2.7 MB strided EnvSlot scan!).
    last_work: Vec<u16>,
    /// Execution permutation placing heavy late-game envs at front so Rayon avoids tail stragglers.
    exec_order: Vec<usize>,
    /// Reusable per-Rayon-thread scalar output buffers to eliminate false sharing on pinned host arrays & `last_work`.
    scalar_bufs: Vec<Vec<ScalarOut>>,
    external_p1_mask: Vec<bool>,
    external_p1_indices: Vec<i64>,
    slot_to_ext_idx: Vec<usize>,
    frame_skip: usize,
    max_ticks: u64,
    shaping_weight: f32,
}

fn assign_start_rounds(num_envs: usize, drill_mix: bool) -> Vec<u32> {
    if !drill_mix {
        return vec![1; num_envs];
    }
    // 85% Round 1 full matches (keeps R1 sharp while preventing shorter drills from dominating completed episodes!),
    // 5% R11 (R13 Rainbow drill), 5% R17 (R18/R20 MOAB/BFB drill), 5% R21 (R22 ZOMG/GZ drill)
    (0..num_envs)
        .map(|i| {
            let bucket = (i * 20) / num_envs.max(1);
            match bucket {
                0..=16 => 1,
                17 => 11,
                18 => 17,
                _ => 21,
            }
        })
        .collect()
}

fn assign_modes(num_envs: usize, mode: u8) -> Vec<u8> {
    (0..num_envs)
        .map(|i| match mode {
            3 => {
                // Curriculum mix: 40% ProFarmBot (5), 30% MacroBot (1), 30% AgroBot (2)
                match i % 10 {
                    0..=3 => 5,
                    4..=6 => 1,
                    _ => 2,
                }
            }
            4 => {
                // Elite League mix: 68.75% PFSP League (0), 18.75% ProFarmBot (5), 6.25% MacroBot (1), 6.25% AgroBot (2)
                match i % 16 {
                    11..=13 => 5,
                    14 => 1,
                    15 => 2,
                    _ => 0,
                }
            }
            10 => {
                // Phase-3 Multi-Loadout League mix (interleaved every 4th slot so every drill_mix
                // bucket gets an exact 75% Neural / 25% Scripted-Bot split):
                //   - 24/32 (75.0%): External neural policies (37.5% Dual-SP + 37.5% PFSP in train_ppo.py)
                //   -  8/32 (25.0%): Anti-forgetting & R10-Jugg/Farm macro bots:
                //       4/32 (12.50%) ProFarmBot (5) — authentic DFA Farm + R10 Juggernaut + R13/R18 punisher
                //       2/32 ( 6.25%) Hardest Meta Bots: NFI(6), NFM(9), BFW(8), BFS(13)
                //       2/32 ( 6.25%) All 9 Meta Bots anti-forgetting rotation
                const HARD_META: [u8; 4] = [6, 9, 14, 12];
                const ALL_META: [u8; 9] = [6, 7, 8, 9, 11, 12, 13, 14, 15];
                let slot = i % 32;
                if (slot & 3) != 3 {
                    0
                } else {
                    let b_idx = slot >> 2; // 0..8
                    let blk = i / 32;
                    match b_idx {
                        0 | 4 => 5,  // 2/32 (6.25%) ProFarmBot
                        2 | 6 => 17, // 2/32 (6.25%) FarmAllOutBot (farms, defends tight, sells Farms to R13/R15/R18 all-out!)
                        1 | 5 => HARD_META[(blk * 2 + usize::from(b_idx == 5)) % HARD_META.len()],
                        _ => ALL_META[(blk * 2 + usize::from(b_idx == 7)) % ALL_META.len()],
                    }
                }
            }
            16 => {
                // Hard-Bot Stage-1 mix (episode-length-balanced 25/25/25/25 periodic schedule!):
                // Because ProFarm/FarmAllOut macro games take ~1.7x longer (R15-R19) than R10-R11 games,
                // allocating 50% of env slots to ProFarm+FarmAllOut yields an exact ~37% / 31.5% / 31.5%
                // completed-episode balance across Macro Farm/All-Out, Hard Meta Bots, and Neural SP/PFSP!
                //   - 8/32 (25.0%): External neural opponents (SP/PFSP)
                //   - 8/32 (25.0%): ProFarmBot (5)
                //   - 8/32 (25.0%): FarmAllOutBot (17) — sells Farms on R13/R15/R18 for Bloon-Boosted All-Outs!
                //   - 8/32 (25.0%): Hardest Meta Bots: 2x NFM(9), 2x HFI(12), 1x NFI(6), 1x NIV(14), 1x CBM(11), 1x TFW(7)
                const HARD_META: [u8; 8] = [6, 9, 14, 12, 9, 11, 12, 7];
                let slot = i % 32;
                match slot & 3 {
                    0 => 0,
                    1 => 5,
                    2 => 17,
                    _ => HARD_META[slot >> 2],
                }
            }
            18 => {
                // DFA Macro & All-Out Lab mix (exact 50/50 External vs DFA Farm/All-Out Bots across all drill buckets!):
                //   - 2/4 (50.0%): External neural opponents (25% Dual-SP + 25% PFSP in train_ppo.py)
                //   - 1/4 (25.0%): ProFarmBot (5) — tight defense + greedy Farms + R13/R18/R20/R22+ punisher
                //   - 1/4 (25.0%): FarmAllOutBot (17) — farms hard, keeps defense, sells Farms on R13/R15/R18 All-Outs!
                match i % 4 {
                    0 | 2 => 0,
                    1 => 5,
                    _ => 17,
                }
            }
            20 => {
                // v4.4 Rebalanced Unrestricted Spatial League Mix (anti-R8-churn):
                //   - 12/32 (37.50%): External neural policies (Dual-SP + PFSP; N=3072 -> L=3648 w/ league, 4224 w/o, both %8==0)
                //   -  4/32 (12.50%): ProFarmBot (5) — tight defense + greedy Farms + R13/R18/R20/R22+ punisher
                //   -  4/32 (12.50%): FarmAllOutBot (17) — farms hard + sells Farms on R13/R15/R18 All-Outs
                //   -  4/32 (12.50%): Hardened GreedyExploiterBot (19) — minimal 2x 0-3 + Plantations + R7-R8 rush defense + Jugg
                //   -  8/32 (25.00%): All 9 Meta Bots weighted 2x toward hard Meta Bots (NFM/NFI/NIV/BFS)
                const WEIGHTED_META: [u8; 13] = [9, 6, 14, 13, 9, 6, 14, 13, 7, 8, 11, 12, 15];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    0 | 3 | 5 | 8 | 11 | 13 | 16 | 19 | 21 | 24 | 27 | 29 => 0, // 12/32 External
                    1 | 9 | 17 | 25 => 5,                                       //  4/32 ProFarmBot
                    2 | 10 | 18 | 26 => 17,                                     //  4/32 FarmAllOutBot
                    4 | 12 | 20 | 28 => 19,                                     //  4/32 GreedyExploiterBot
                    6 => WEIGHTED_META[(blk * 8 + 0) % WEIGHTED_META.len()],
                    7 => WEIGHTED_META[(blk * 8 + 1) % WEIGHTED_META.len()],
                    14 => WEIGHTED_META[(blk * 8 + 2) % WEIGHTED_META.len()],
                    15 => WEIGHTED_META[(blk * 8 + 3) % WEIGHTED_META.len()],
                    22 => WEIGHTED_META[(blk * 8 + 4) % WEIGHTED_META.len()],
                    23 => WEIGHTED_META[(blk * 8 + 5) % WEIGHTED_META.len()],
                    30 => WEIGHTED_META[(blk * 8 + 6) % WEIGHTED_META.len()],
                    _ => WEIGHTED_META[(blk * 8 + 7) % WEIGHTED_META.len()],
                }
            }
            22 => {
                // v4.5 Grandmaster Spatial Lab Mix (forces real 2-0/3-0/4-2 Farming + GZ + Middle-Arch Defense):
                //   - 10/32 (31.25%): External neural policies (Live SP + PFSP League)
                //   - 10/32 (31.25%): GrandmasterDfaBot (21) — middle-arch 2-3 opener, Plantations/Republics/BRFs,
                //                     2x GZ sell-rebuy, immune to 0-0 Farm tricks, R13/R18/R20/R22+ punisher
                //   -  3/32 ( 9.38%): Hardened GreedyExploiterBot (19) — minimal 2x 0-3 + Plantations + R7-R8 rush defense
                //   -  3/32 ( 9.38%): ProFarmBot (5) — baseline DFA farmer
                //   -  2/32 ( 6.25%): FarmAllOutBot (17) — sells Farms on R13/R15/R18 All-Outs
                //   -  4/32 (12.50%): Hardest Meta Bots (NIV/NFI/NFM/BFS 2x + HFI/TFW/CBM/BFW/HIV anti-forgetting)
                const WEIGHTED_META: [u8; 13] = [14, 6, 9, 13, 14, 6, 9, 13, 12, 7, 11, 8, 15];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    0 | 3 | 6 | 10 | 13 | 16 | 19 | 22 | 26 | 29 => 0,  // 10/32 External
                    1 | 4 | 7 | 11 | 14 | 17 | 20 | 23 | 27 | 30 => 21, // 10/32 GrandmasterDfaBot
                    2 | 12 | 24 => 19,                                   //  3/32 GreedyExploiterBot
                    5 | 18 | 28 => 5,                                    //  3/32 ProFarmBot
                    8 | 21 => 17,                                        //  2/32 FarmAllOutBot
                    9 => WEIGHTED_META[(blk * 4 + 0) % WEIGHTED_META.len()],
                    15 => WEIGHTED_META[(blk * 4 + 1) % WEIGHTED_META.len()],
                    25 => WEIGHTED_META[(blk * 4 + 2) % WEIGHTED_META.len()],
                    _ => WEIGHTED_META[(blk * 4 + 3) % WEIGHTED_META.len()],
                }
            }
            23 => {
                // v4.6 Self-Play-Heavy Grandmaster League Mix (pushes R18 mirrors -> R22-R30+ macro!):
                //   - 20/32 (62.50%): External neural policies (Live SP + PFSP League; N=3072 -> L=4032 w/ dual-sp, %8==0)
                //   -  6/32 (18.75%): Hardened GrandmasterDfaBot v6 (21) — middle-arch 2-3, BRFs/BIA, R20/R22+ punisher
                //   -  2/32 ( 6.25%): Hardened GreedyExploiterBot (19) — minimal 2x 0-3 + Plantations
                //   -  1/32 ( 3.125%): ProFarmBot (5) — baseline DFA macro
                //   -  1/32 ( 3.125%): FarmAllOutBot (17) — R13/R15/R18 Bloon-Boosted sell-all rusher
                //   -  2/32 ( 6.25%): Hardest Meta Bots anti-forgetting rotation (NIV/NFI/NFM/BFS 2x + all others)
                const WEIGHTED_META: [u8; 13] = [14, 6, 9, 13, 14, 6, 9, 13, 12, 7, 11, 8, 15];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    1 | 6 | 11 | 17 | 22 | 27 => 21,                              //  6/32 GrandmasterDfaBot
                    3 | 19 => 19,                                                 //  2/32 GreedyExploiterBot
                    9 => 5,                                                       //  1/32 ProFarmBot
                    25 => 17,                                                     //  1/32 FarmAllOutBot
                    14 => WEIGHTED_META[(blk * 2 + 0) % WEIGHTED_META.len()],     //  1/32 Meta A
                    30 => WEIGHTED_META[(blk * 2 + 1) % WEIGHTED_META.len()],     //  1/32 Meta B
                    _ => 0,                                                       // 20/32 External Neural
                }
            }
            24 => {
                // v4.7 Pure Self-Play-Dominant Grandmaster League Mix (85.7% Neural SP/PFSP w/ dual-sp!):
                //   - 24/32 (75.00%): External neural policies (N=3072 -> L=5376 w/ dual-sp, %8==0)
                //   -  4/32 (12.50%): Hardened GrandmasterDfaBot v8 (21) — R13-proof, middle-arch 2-3, BRFs/BIA
                //   -  1/32 ( 3.125%): Hardened GreedyExploiterBot (19)
                //   -  1/32 ( 3.125%): ProFarmBot (5)
                //   -  2/32 ( 6.25%): Weighted Hard Meta Bots anti-forgetting rotation
                const WEIGHTED_META: [u8; 13] = [14, 6, 9, 13, 14, 6, 9, 13, 12, 7, 11, 8, 15];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    3 | 11 | 19 | 27 => 21,                                       //  4/32 GrandmasterDfaBot v8
                    7 => 19,                                                      //  1/32 GreedyExploiterBot
                    23 => 5,                                                      //  1/32 ProFarmBot
                    15 => WEIGHTED_META[(blk * 2 + 0) % WEIGHTED_META.len()],     //  1/32 Meta A
                    31 => WEIGHTED_META[(blk * 2 + 1) % WEIGHTED_META.len()],     //  1/32 Meta B
                    _ => 0,                                                       // 24/32 External Neural
                }
            }
            25 => {
                // v4.8 Pure-Bot Hard Gauntlet (0% Self-Play — forces Mid-W defense, Farms & Ace before SP!):
                //   - 8/32 (25.0%): GrandmasterDfaBot v8 (21) — Mid-W Dart, Under-W Ace, BRFs/BIA, R20+ punisher
                //   - 8/32 (25.0%): GreedyExploiterBot (19) — minimal R1-R8 defense + Plantation snowball + rushes
                //   - 4/32 (12.5%): ProFarmBot (5) — baseline anchor
                //   - 4/32 (12.5%): FarmAllOutBot (17) — R13/R15/R18 Bloon-Boosted sell-all rusher
                //   - 8/32 (25.0%): Weighted Hard Meta Bots (NFM/NFI/HFI/TFW/CBM/NIV — crushes weak corner Darts!)
                const WEIGHTED_META: [u8; 13] = [9, 6, 12, 7, 14, 11, 9, 6, 12, 7, 13, 8, 15];
                let slot = i % 32;
                let blk = i / 32;
                match slot & 3 {
                    0 => 21,                                                      // 8/32 GrandmasterDfaBot v8
                    1 => 19,                                                      // 8/32 GreedyExploiterBot
                    2 => if (slot & 4) == 0 { 5 } else { 17 },                    // 4/32 ProFarm + 4/32 FAO
                    _ => WEIGHTED_META[(blk * 8 + (slot >> 2)) % WEIGHTED_META.len()], // 8/32 Hard Meta
                }
            }
            other => other,
        })
        .collect()
}

fn build_external_p1_maps(env_modes: &[u8]) -> (Vec<bool>, Vec<i64>, Vec<usize>) {
    let n = env_modes.len();
    let mut mask = Vec::with_capacity(n);
    let mut indices = Vec::with_capacity(n);
    let mut slot_to_ext = vec![usize::MAX; n];
    for (i, &m) in env_modes.iter().enumerate() {
        let is_ext = m == 0;
        mask.push(is_ext);
        if is_ext {
            slot_to_ext[i] = indices.len();
            indices.push(i as i64);
        }
    }
    (mask, indices, slot_to_ext)
}

impl VecOffsideEnv {
    /// Forward-preserving L1-resident O(N) partition over `self.last_work` (6 KB in L1!):
    /// places heavy late-game envs (`work >= 120`) at the front (processed 1-by-1) and light envs
    /// in ascending index order behind them (preserving forward hardware stream prefetching!).
    #[inline]
    fn partition_exec_order(&mut self) -> usize {
        const HEAVY_THRESH: u16 = 120;
        let work = &self.last_work;
        let n = work.len();
        let mut n_heavy = 0usize;
        for &w in work {
            n_heavy += usize::from(w >= HEAVY_THRESH);
        }
        let mut h = 0usize;
        let mut l = n_heavy;
        let order = &mut self.exec_order;
        for (i, &w) in work.iter().enumerate() {
            if w >= HEAVY_THRESH {
                unsafe { *order.get_unchecked_mut(h) = i; }
                h += 1;
            } else {
                unsafe { *order.get_unchecked_mut(l) = i; }
                l += 1;
            }
        }
        let _ = n;
        if n_heavy > 1 {
            order[..n_heavy].sort_unstable_by(|&a, &b| unsafe {
                work.get_unchecked(b).cmp(work.get_unchecked(a))
            });
        }
        n_heavy
    }
}

fn validate_p1_obs_mask<'py, T: numpy::Element>(
    obs_p1: Option<&mut PyReadwriteArray2<'py, T>>,
    mask_p1: Option<&mut PyReadwriteArray2<'py, bool>>,
    n: usize,
    n_ext: usize,
) -> PyResult<(P1Layout, P1ObsWidth, usize, SendMutPtr<T>, SendMutPtr<bool>)> {
    match (obs_p1, mask_p1) {
        (None, None) => Ok((
            P1Layout::None,
            P1ObsWidth::V2Full,
            0,
            SendMutPtr(std::ptr::null_mut()),
            SendMutPtr(std::ptr::null_mut()),
        )),
        (Some(o1), Some(m1)) => {
            let rows = o1.shape()[0];
            let cols = o1.shape()[1];
            let width = if cols == OBS_DIM {
                P1ObsWidth::V2Full
            } else if cols == V3_OBS_DIM {
                P1ObsWidth::V3Full
            } else if cols == GLOBAL_FEAT_DIM {
                P1ObsWidth::GlobalOnly
            } else if cols == V3_P1_COMPACT_DIM {
                P1ObsWidth::V3Compact
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "obs_p1 cols must be {OBS_DIM}, {V3_OBS_DIM}, {GLOBAL_FEAT_DIM}, or {V3_P1_COMPACT_DIM}, got {cols}"
                )));
            };
            if m1.shape() != [rows, NUM_ACTIONS] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "obs_p1 / mask_p1 shape mismatch",
                ));
            }
            let layout = if rows == 0 {
                if n_ext != 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "obs_p1/mask_p1 have 0 rows but num_external_p1 > 0",
                    ));
                }
                P1Layout::None
            } else if rows == n_ext {
                P1Layout::Compact
            } else if rows == n {
                P1Layout::Full
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "obs_p1 rows must be 0, num_external_p1 ({n_ext}), or num_envs ({n}), got {rows}"
                )));
            };
            Ok((
                layout,
                width,
                cols,
                SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                SendMutPtr(m1.as_slice_mut()?.as_mut_ptr()),
            ))
        }
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "obs_p1 and mask_p1 must both be provided or both None",
        )),
    }
}

#[pymethods]
impl VecOffsideEnv {
    #[new]
    #[pyo3(signature = (data_dir, num_envs=64, frame_skip=5, max_ticks=20000, mode=0, shaping_weight=0.0, drill_mix=true, map_paths=None, num_synthetic_maps=0, use_v3_obs=false, use_legacy_offside_zones=true))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        data_dir: String,
        num_envs: usize,
        frame_skip: usize,
        max_ticks: u64,
        mode: u8, // 0 = self-play, 1 = MacroBot, 2 = AgroBot, 3 = 50/50 scripted, 4 = 75% league + 25% scripted
        shaping_weight: f32,
        drill_mix: bool,
        map_paths: Option<Vec<String>>,
        num_synthetic_maps: usize,
        use_v3_obs: bool,
        use_legacy_offside_zones: bool,
    ) -> PyResult<Self> {
        let cfg = Arc::new(
            GameConfig::load_from_dir(PathBuf::from(data_dir))
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?,
        );
        let dart_r = cfg.towers.dart_monkey.footprint_radius;
        let ace_r = cfg.towers.monkey_ace.footprint_radius;
        let farm_r = cfg.towers.banana_farm.footprint_radius;

        let mut map_pool: Vec<MapEntry> = Vec::new();
        if let Some(paths) = map_paths {
            for p in paths {
                let mcfg = MapConfig::load_from_file(&p)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
                let map = Arc::new(BattleMap::from_config_with_radii(&mcfg, dart_r, ace_r, farm_r));
                let cache = StaticPlacementCache::new(&map, &cfg);
                map_pool.push(MapEntry { map, cache });
            }
        }
        if map_pool.is_empty() {
            let map = Arc::new(BattleMap::from_config_with_radii(&cfg.map, dart_r, ace_r, farm_r));
            let zones = if use_legacy_offside_zones && num_synthetic_maps == 0 {
                map.compute_offside_legacy_zones(dart_r, ace_r, farm_r)
            } else {
                map.tactical_zones.clone()
            };
            let cache = StaticPlacementCache::from_zones(&map, zones, &cfg);
            map_pool.push(MapEntry { map, cache });
        }
        for s in 0..num_synthetic_maps {
            let smap = Arc::new(BattleMap::generate_synthetic(
                1000 + s as u64,
                dart_r,
                ace_r,
                farm_r,
            ));
            let cache = StaticPlacementCache::new(&smap, &cfg);
            map_pool.push(MapEntry { map: smap, cache });
        }

        let obs_dim_val = if use_v3_obs { V3_OBS_DIM } else { OBS_DIM };
        let env_modes = assign_modes(num_envs, mode);
        let env_start_rounds = assign_start_rounds(num_envs, drill_mix);
        let mut exec_order: Vec<usize> = (0..num_envs).collect();
        exec_order.sort_by(|&a, &b| env_start_rounds[b].cmp(&env_start_rounds[a]).then_with(|| a.cmp(&b)));
        let (external_p1_mask, external_p1_indices, slot_to_ext_idx) =
            build_external_p1_maps(&env_modes);
        let pool_len = map_pool.len();
        let mut envs = Vec::with_capacity(num_envs);
        let mut last_work = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let sr = env_start_rounds[i];
            last_work.push(if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 });
            envs.push(EnvSlot::new(
                cfg.clone(),
                &map_pool,
                i % pool_len,
                (i as u64).wrapping_add(1),
                env_modes[i],
                sr,
            ));
        }

        Ok(Self {
            config: cfg,
            map_pool,
            use_v3_obs,
            obs_dim_val,
            envs,
            env_modes,
            env_start_rounds,
            last_work,
            exec_order,
            scalar_bufs: Vec::new(),
            external_p1_mask,
            external_p1_indices,
            slot_to_ext_idx,
            frame_skip: frame_skip.max(1),
            max_ticks,
            shaping_weight,
        })
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim_val
    }

    #[getter]
    pub fn num_maps(&self) -> usize {
        self.map_pool.len()
    }

    pub fn map_names(&self) -> Vec<String> {
        self.map_pool.iter().map(|e| e.map.name.clone()).collect()
    }

    /// Returns static `(num_maps, 20, 10)` float32 zone geometric descriptors (with `occ=0.0`)
    /// matching `obs[:, V3_ZONE_START:V3_ZONE_START+200]` for every legal placement action.
    pub fn map_zone_table<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        let nm = self.map_pool.len();
        let mut flat = Vec::with_capacity(nm * NUM_PLACE_ZONES * ZONE_FEAT_DIM);
        for entry in &self.map_pool {
            for zf in &entry.cache.zones.zone_feats {
                flat.extend_from_slice(zf);
            }
        }
        PyArray1::from_vec(py, flat)
            .reshape([nm, NUM_PLACE_ZONES, ZONE_FEAT_DIM])
            .unwrap()
    }

    #[getter]
    pub fn num_actions(&self) -> usize {
        NUM_ACTIONS
    }

    #[getter]
    pub fn num_external_p1(&self) -> usize {
        self.external_p1_indices.len()
    }

    #[getter]
    pub fn external_p1_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.external_p1_mask)
    }

    pub fn external_p1_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.external_p1_indices)
    }

    pub fn start_rounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        let v: Vec<i32> = self.env_start_rounds.iter().map(|&r| r as i32).collect();
        PyArray1::from_vec(py, v)
    }

    pub fn env_modes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_slice(py, &self.env_modes)
    }

    pub fn set_shaping_weight(&mut self, w: f32) {
        self.shaping_weight = w;
    }

    pub fn set_mode(&mut self, mode: u8) {
        self.env_modes = assign_modes(self.envs.len(), mode);
        let (mask, indices, slot_to_ext) = build_external_p1_maps(&self.env_modes);
        self.external_p1_mask = mask;
        self.external_p1_indices = indices;
        self.slot_to_ext_idx = slot_to_ext;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        for (i, slot) in self.envs.iter_mut().enumerate() {
            let sr = self.env_start_rounds[i];
            slot.reset_in_place(cfg, map_pool, self.env_modes[i], sr, false);
            self.last_work[i] = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
        }
    }

    /// Zero-allocation reset directly into preallocated contiguous numpy arrays (e.g. pinned torch buffers).
    /// `obs_p1` may be `None`, `(0, ...)`, `(n_ext, 796/1002/28/48)`, or `(n, 796/1002/28/48)`.
    #[pyo3(signature = (obs_p0, mask_p0, obs_p1=None, mask_p1=None, map_ids=None))]
    pub fn reset_into<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_p0: PyReadwriteArray2<'py, f32>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut obs_p1: Option<PyReadwriteArray2<'py, f32>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;

        if obs_p0.shape() != [n, obs_dim] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "obs_p0 must have shape ({n}, {obs_dim}), got {:?}",
                obs_p0.shape()
            )));
        }
        if mask_p0.shape() != [n, NUM_ACTIONS] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "mask_p0 must have shape ({n}, {NUM_ACTIONS}), got {:?}",
                mask_p0.shape()
            )));
        }

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let m0_ptr = SendMutPtr(mask_p0.as_slice_mut()?.as_mut_ptr());
        let (p1_layout, p1_width, p1_cols, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "map_ids must have length {n}, got {:?}",
                        arr.shape()
                    )));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        for (w, &sr) in self.last_work.iter_mut().zip(start_rounds.iter()) {
            *w = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
        }
        let slot_to_ext = &self.slot_to_ext_idx;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, map_pool, modes[idx], start_rounds[idx], false);
                    if has_map_ids {
                        unsafe {
                            map_id_ptr.write_at(idx, slot.map_idx as i64);
                        }
                    }
                    let cache = &map_pool[slot.map_idx].cache;
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    compute_action_mask_cached_into(
                        &slot.state,
                        0,
                        cache,
                        &mut slot.mask_cache[0],
                        m0_row,
                    );

                    match p1_layout {
                        P1Layout::None => {
                            extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, None);
                        }
                        P1Layout::Compact => {
                            let ext_i = slot_to_ext[idx];
                            if ext_i != usize::MAX {
                                let m1_row =
                                    unsafe { m1_ptr.slice_mut(ext_i * NUM_ACTIONS, NUM_ACTIONS) };
                                compute_action_mask_cached_into(
                                    &slot.state,
                                    1,
                                    cache,
                                    &mut slot.mask_cache[1],
                                    m1_row,
                                );
                                let o1_row =
                                    unsafe { o1_ptr.slice_mut(ext_i * p1_cols, p1_cols) };
                                extract_pair_f32(
                                    slot,
                                    cache,
                                    use_v3,
                                    o0_row,
                                    p1_width,
                                    Some(o1_row),
                                );
                            } else {
                                extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, None);
                            }
                        }
                        P1Layout::Full => {
                            let m1_row =
                                unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                            if slot_to_ext[idx] != usize::MAX {
                                compute_action_mask_cached_into(
                                    &slot.state,
                                    1,
                                    cache,
                                    &mut slot.mask_cache[1],
                                    m1_row,
                                );
                                let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_cols, p1_cols) };
                                extract_pair_f32(
                                    slot,
                                    cache,
                                    use_v3,
                                    o0_row,
                                    p1_width,
                                    Some(o1_row),
                                );
                            } else {
                                extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, None);
                                m1_row.fill(false);
                                m1_row[0] = true;
                            }
                        }
                    }
                });
        });

        Ok(())
    }

    /// Zero-allocation reset directly into preallocated bf16 (`uint16`) numpy arrays (pinned torch.bfloat16 views).
    #[pyo3(signature = (obs_p0, mask_p0, obs_p1=None, mask_p1=None, map_ids=None))]
    pub fn reset_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;

        if obs_p0.shape() != [n, obs_dim] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "obs_p0 must have shape ({n}, {obs_dim}), got {:?}",
                obs_p0.shape()
            )));
        }
        if mask_p0.shape() != [n, NUM_ACTIONS] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "mask_p0 must have shape ({n}, {NUM_ACTIONS}), got {:?}",
                mask_p0.shape()
            )));
        }

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let m0_ptr = SendMutPtr(mask_p0.as_slice_mut()?.as_mut_ptr());
        let (p1_layout, p1_width, p1_cols, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "map_ids must have length {n}, got {:?}",
                        arr.shape()
                    )));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        for (w, &sr) in self.last_work.iter_mut().zip(start_rounds.iter()) {
            *w = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
        }
        let slot_to_ext = &self.slot_to_ext_idx;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, map_pool, modes[idx], start_rounds[idx], false);
                    if has_map_ids {
                        unsafe {
                            map_id_ptr.write_at(idx, slot.map_idx as i64);
                        }
                    }
                    let cache = &map_pool[slot.map_idx].cache;
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    compute_action_mask_cached_into(
                        &slot.state,
                        0,
                        cache,
                        &mut slot.mask_cache[0],
                        m0_row,
                    );

                    match p1_layout {
                        P1Layout::None => {
                            extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None);
                        }
                        P1Layout::Compact => {
                            let ext_i = slot_to_ext[idx];
                            if ext_i != usize::MAX {
                                let m1_row =
                                    unsafe { m1_ptr.slice_mut(ext_i * NUM_ACTIONS, NUM_ACTIONS) };
                                compute_action_mask_cached_into(
                                    &slot.state,
                                    1,
                                    cache,
                                    &mut slot.mask_cache[1],
                                    m1_row,
                                );
                                let o1_row =
                                    unsafe { o1_ptr.slice_mut(ext_i * p1_cols, p1_cols) };
                                extract_pair_bf16(
                                    slot,
                                    cache,
                                    use_v3,
                                    o0_row,
                                    p1_width,
                                    Some(o1_row),
                                );
                            } else {
                                extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None);
                            }
                        }
                        P1Layout::Full => {
                            let m1_row =
                                unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                            if slot_to_ext[idx] != usize::MAX {
                                compute_action_mask_cached_into(
                                    &slot.state,
                                    1,
                                    cache,
                                    &mut slot.mask_cache[1],
                                    m1_row,
                                );
                                let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_cols, p1_cols) };
                                extract_pair_bf16(
                                    slot,
                                    cache,
                                    use_v3,
                                    o0_row,
                                    p1_width,
                                    Some(o1_row),
                                );
                            } else {
                                extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None);
                                m1_row.fill(false);
                                m1_row[0] = true;
                            }
                        }
                    }
                });
        });

        Ok(())
    }

    /// Zero-allocation fused parallel step writing directly into caller's preallocated buffers.
    /// Supports full `(rows, 796/1002)`, global-only `(rows, 28)`, and v3-compact `(rows, 48)` `obs_p1` layouts.
    /// Returns `done_count` (number of envs that finished an episode on this step).
    #[pyo3(signature = (actions_p0, actions_p1, obs_p0, mask_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, mask_p1=None, map_ids=None))]
    pub fn step_into<'py>(
        &mut self,
        py: Python<'py>,
        actions_p0: PyReadonlyArray1<'py, i64>,
        actions_p1: Option<PyReadonlyArray1<'py, i64>>,
        mut obs_p0: PyReadwriteArray2<'py, f32>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut rew_p0: PyReadwriteArray1<'py, f32>,
        mut dones_f32: PyReadwriteArray1<'py, f32>,
        mut rounds: PyReadwriteArray1<'py, i32>,
        mut winners: PyReadwriteArray1<'py, i32>,
        mut obs_p1: Option<PyReadwriteArray2<'py, f32>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<usize> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();

        let a0_slice = actions_p0.as_slice()?;
        if a0_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actions_p0 length must be {n}, got {}",
                a0_slice.len()
            )));
        }
        let a0_ptr = SendConstPtr(a0_slice.as_ptr());

        let (a1_layout, a1_ptr) = match actions_p1.as_ref() {
            None => {
                if n_ext > 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "actions_p1 required when num_external_p1 > 0",
                    ));
                }
                (P1Layout::None, SendConstPtr(std::ptr::null()))
            }
            Some(a1_arr) => {
                let s = a1_arr.as_slice()?;
                if n_ext == 0 {
                    (P1Layout::None, SendConstPtr(std::ptr::null()))
                } else if s.len() == n_ext {
                    (P1Layout::Compact, SendConstPtr(s.as_ptr()))
                } else if s.len() == n {
                    (P1Layout::Full, SendConstPtr(s.as_ptr()))
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "actions_p1 length must be num_external_p1 ({n_ext}) or num_envs ({n}), got {}",
                        s.len()
                    )));
                }
            }
        };

        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;
        if obs_p0.shape() != [n, obs_dim] || mask_p0.shape() != [n, NUM_ACTIONS] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "obs_p0 or mask_p0 shape mismatch",
            ));
        }
        if rew_p0.shape() != [n]
            || dones_f32.shape() != [n]
            || rounds.shape() != [n]
            || winners.shape() != [n]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rew_p0 / dones_f32 / rounds / winners length mismatch",
            ));
        }

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let m0_ptr = SendMutPtr(mask_p0.as_slice_mut()?.as_mut_ptr());
        let r0_ptr = SendMutPtr(rew_p0.as_slice_mut()?.as_mut_ptr());
        let done_ptr = SendMutPtr(dones_f32.as_slice_mut()?.as_mut_ptr());
        let rnd_ptr = SendMutPtr(rounds.as_slice_mut()?.as_mut_ptr());
        let win_ptr = SendMutPtr(winners.as_slice_mut()?.as_mut_ptr());

        let (p1_out_layout, p1_width, p1_cols, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "map_ids must have length {n}, got {:?}",
                        arr.shape()
                    )));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let n_threads = rayon::current_num_threads().max(1);
        if self.scalar_bufs.len() < n_threads {
            let cap = (n / n_threads) + 64;
            self.scalar_bufs.resize_with(n_threads, || Vec::with_capacity(cap));
        }
        for b in &mut self.scalar_bufs {
            b.clear();
        }
        let bufs_ptr = SendMutPtr(self.scalar_bufs.as_mut_ptr());

        py.allow_threads(|| {
            let cursor = AtomicUsize::new(0);
            rayon::broadcast(|ctx| {
                let tid = ctx.index();
                debug_assert!(tid < n_threads);
                let local_buf = unsafe { bufs_ptr.get_mut(tid) };
                WORKER_SCRATCH.with(|cell| {
                let mut scratch_guard = cell.borrow_mut();
                let scratch = &mut *scratch_guard;
                loop {
                    let cur = cursor.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let rem = n - cur;
                    let chunk = if cur < n_heavy {
                        1
                    } else if rem > 256 {
                        16
                    } else if rem > 96 {
                        8
                    } else if rem > 32 {
                        4
                    } else {
                        1
                    };
                    let pos = cursor.fetch_add(chunk, Ordering::Relaxed);
                    if pos >= n {
                        break;
                    }
                    let end = (pos + chunk).min(n);
                    for &idx in &exec_order[pos..end] {
                        let slot = unsafe { envs_ptr.get_mut(idx) };
                        let a0 = unsafe { a0_ptr.read_at(idx) };
                        let ext_i = slot_to_ext[idx];
                        let a1 = match a1_layout {
                            P1Layout::None => 0,
                            P1Layout::Compact => {
                                if ext_i != usize::MAX {
                                    unsafe { a1_ptr.read_at(ext_i) }
                                } else {
                                    0
                                }
                            }
                            P1Layout::Full => unsafe { a1_ptr.read_at(idx) },
                        };

                        let (r0, _r1, done, cur_round, win_code, work) = slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, false, cfg,
                            map_pool, scratch,
                        );

                        local_buf.push(ScalarOut {
                            idx,
                            map_idx: slot.map_idx as i64,
                            r0,
                            cur_round,
                            win_code,
                            work,
                            done,
                        });

                        let cache = &map_pool[slot.map_idx].cache;
                        let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                        let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                        compute_action_mask_cached_into(
                            &slot.state,
                            0,
                            cache,
                            &mut slot.mask_cache[0],
                            m0_row,
                        );

                        match p1_out_layout {
                            P1Layout::None => {
                                extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, None);
                            }
                            P1Layout::Compact => {
                                if ext_i != usize::MAX {
                                    let m1_row = unsafe {
                                        m1_ptr.slice_mut(ext_i * NUM_ACTIONS, NUM_ACTIONS)
                                    };
                                    compute_action_mask_cached_into(
                                        &slot.state,
                                        1,
                                        cache,
                                        &mut slot.mask_cache[1],
                                        m1_row,
                                    );
                                    let o1_row =
                                        unsafe { o1_ptr.slice_mut(ext_i * p1_cols, p1_cols) };
                                    extract_pair_f32(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        Some(o1_row),
                                    );
                                } else {
                                    extract_pair_f32(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        None,
                                    );
                                }
                            }
                            P1Layout::Full => {
                                let m1_row =
                                    unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                                if ext_i != usize::MAX {
                                    compute_action_mask_cached_into(
                                        &slot.state,
                                        1,
                                        cache,
                                        &mut slot.mask_cache[1],
                                        m1_row,
                                    );
                                    let o1_row =
                                        unsafe { o1_ptr.slice_mut(idx * p1_cols, p1_cols) };
                                    extract_pair_f32(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        Some(o1_row),
                                    );
                                } else {
                                    extract_pair_f32(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        None,
                                    );
                                    m1_row.fill(false);
                                    m1_row[0] = true;
                                }
                            }
                        }
                    }
                }
                });
            });
        });

        let mut done_count = 0usize;
        for buf in &mut self.scalar_bufs {
            for s in buf.drain(..) {
                unsafe {
                    *self.last_work.get_unchecked_mut(s.idx) = s.work;
                    r0_ptr.write_at(s.idx, s.r0);
                    done_ptr.write_at(s.idx, if s.done { 1.0 } else { 0.0 });
                    rnd_ptr.write_at(s.idx, s.cur_round);
                    win_ptr.write_at(s.idx, s.win_code);
                    if has_map_ids {
                        map_id_ptr.write_at(s.idx, s.map_idx);
                    }
                }
                done_count += usize::from(s.done);
            }
        }

        Ok(done_count)
    }

    /// Zero-allocation fused parallel step writing IEEE RNE bf16 (`uint16`) observations directly into pinned RAM.
    #[pyo3(signature = (actions_p0, actions_p1, obs_p0, mask_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, mask_p1=None, map_ids=None))]
    pub fn step_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        actions_p0: PyReadonlyArray1<'py, i64>,
        actions_p1: Option<PyReadonlyArray1<'py, i64>>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut rew_p0: PyReadwriteArray1<'py, f32>,
        mut dones_f32: PyReadwriteArray1<'py, f32>,
        mut rounds: PyReadwriteArray1<'py, i32>,
        mut winners: PyReadwriteArray1<'py, i32>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<usize> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;

        let a0_slice = actions_p0.as_slice()?;
        if a0_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actions_p0 length must be {n}, got {}",
                a0_slice.len()
            )));
        }
        let a0_ptr = SendConstPtr(a0_slice.as_ptr());

        let (a1_layout, a1_ptr) = match actions_p1.as_ref() {
            None => {
                if n_ext > 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "actions_p1 required when num_external_p1 > 0",
                    ));
                }
                (P1Layout::None, SendConstPtr(std::ptr::null()))
            }
            Some(a1_arr) => {
                let s = a1_arr.as_slice()?;
                if n_ext == 0 {
                    (P1Layout::None, SendConstPtr(std::ptr::null()))
                } else if s.len() == n_ext {
                    (P1Layout::Compact, SendConstPtr(s.as_ptr()))
                } else if s.len() == n {
                    (P1Layout::Full, SendConstPtr(s.as_ptr()))
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "actions_p1 length must be num_external_p1 ({n_ext}) or num_envs ({n}), got {}",
                        s.len()
                    )));
                }
            }
        };

        if obs_p0.shape() != [n, obs_dim] || mask_p0.shape() != [n, NUM_ACTIONS] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "obs_p0 or mask_p0 shape mismatch",
            ));
        }
        if rew_p0.shape() != [n]
            || dones_f32.shape() != [n]
            || rounds.shape() != [n]
            || winners.shape() != [n]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rew_p0 / dones_f32 / rounds / winners length mismatch",
            ));
        }

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let m0_ptr = SendMutPtr(mask_p0.as_slice_mut()?.as_mut_ptr());
        let r0_ptr = SendMutPtr(rew_p0.as_slice_mut()?.as_mut_ptr());
        let done_ptr = SendMutPtr(dones_f32.as_slice_mut()?.as_mut_ptr());
        let rnd_ptr = SendMutPtr(rounds.as_slice_mut()?.as_mut_ptr());
        let win_ptr = SendMutPtr(winners.as_slice_mut()?.as_mut_ptr());

        let (p1_out_layout, p1_width, p1_cols, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "map_ids must have length {n}, got {:?}",
                        arr.shape()
                    )));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let n_threads = rayon::current_num_threads().max(1);
        if self.scalar_bufs.len() < n_threads {
            let cap = (n / n_threads) + 64;
            self.scalar_bufs.resize_with(n_threads, || Vec::with_capacity(cap));
        }
        for b in &mut self.scalar_bufs {
            b.clear();
        }
        let bufs_ptr = SendMutPtr(self.scalar_bufs.as_mut_ptr());

        py.allow_threads(|| {
            let cursor = AtomicUsize::new(0);
            rayon::broadcast(|ctx| {
                let tid = ctx.index();
                debug_assert!(tid < n_threads);
                let local_buf = unsafe { bufs_ptr.get_mut(tid) };
                WORKER_SCRATCH.with(|cell| {
                let mut scratch_guard = cell.borrow_mut();
                let scratch = &mut *scratch_guard;
                loop {
                    let cur = cursor.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let rem = n - cur;
                    let chunk = if cur < n_heavy {
                        1
                    } else if rem > 256 {
                        16
                    } else if rem > 96 {
                        8
                    } else if rem > 32 {
                        4
                    } else {
                        1
                    };
                    let pos = cursor.fetch_add(chunk, Ordering::Relaxed);
                    if pos >= n {
                        break;
                    }
                    let end = (pos + chunk).min(n);
                    for &idx in &exec_order[pos..end] {
                        let slot = unsafe { envs_ptr.get_mut(idx) };
                        let a0 = unsafe { a0_ptr.read_at(idx) };
                        let ext_i = slot_to_ext[idx];
                        let a1 = match a1_layout {
                            P1Layout::None => 0,
                            P1Layout::Compact => {
                                if ext_i != usize::MAX {
                                    unsafe { a1_ptr.read_at(ext_i) }
                                } else {
                                    0
                                }
                            }
                            P1Layout::Full => unsafe { a1_ptr.read_at(idx) },
                        };

                        let (r0, _r1, done, cur_round, win_code, work) = slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, false, cfg,
                            map_pool, scratch,
                        );

                        local_buf.push(ScalarOut {
                            idx,
                            map_idx: slot.map_idx as i64,
                            r0,
                            cur_round,
                            win_code,
                            work,
                            done,
                        });

                        let cache = &map_pool[slot.map_idx].cache;
                        let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                        let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                        compute_action_mask_cached_into(
                            &slot.state,
                            0,
                            cache,
                            &mut slot.mask_cache[0],
                            m0_row,
                        );

                        match p1_out_layout {
                            P1Layout::None => {
                                extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None);
                            }
                            P1Layout::Compact => {
                                if ext_i != usize::MAX {
                                    let m1_row = unsafe {
                                        m1_ptr.slice_mut(ext_i * NUM_ACTIONS, NUM_ACTIONS)
                                    };
                                    compute_action_mask_cached_into(
                                        &slot.state,
                                        1,
                                        cache,
                                        &mut slot.mask_cache[1],
                                        m1_row,
                                    );
                                    let o1_row =
                                        unsafe { o1_ptr.slice_mut(ext_i * p1_cols, p1_cols) };
                                    extract_pair_bf16(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        Some(o1_row),
                                    );
                                } else {
                                    extract_pair_bf16(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        None,
                                    );
                                }
                            }
                            P1Layout::Full => {
                                let m1_row =
                                    unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                                if ext_i != usize::MAX {
                                    compute_action_mask_cached_into(
                                        &slot.state,
                                        1,
                                        cache,
                                        &mut slot.mask_cache[1],
                                        m1_row,
                                    );
                                    let o1_row =
                                        unsafe { o1_ptr.slice_mut(idx * p1_cols, p1_cols) };
                                    extract_pair_bf16(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        Some(o1_row),
                                    );
                                } else {
                                    extract_pair_bf16(
                                        slot,
                                        cache,
                                        use_v3,
                                        o0_row,
                                        p1_width,
                                        None,
                                    );
                                    m1_row.fill(false);
                                    m1_row[0] = true;
                                }
                            }
                        }
                    }
                }
                });
            });
        });

        let mut done_count = 0usize;
        for buf in &mut self.scalar_bufs {
            for s in buf.drain(..) {
                unsafe {
                    *self.last_work.get_unchecked_mut(s.idx) = s.work;
                    r0_ptr.write_at(s.idx, s.r0);
                    done_ptr.write_at(s.idx, if s.done { 1.0 } else { 0.0 });
                    rnd_ptr.write_at(s.idx, s.cur_round);
                    win_ptr.write_at(s.idx, s.win_code);
                    if has_map_ids {
                        map_id_ptr.write_at(s.idx, s.map_idx);
                    }
                }
                done_count += usize::from(s.done);
            }
        }

        Ok(done_count)
    }

    /// Backwards-compatible reset returning `(obs_p0, mask_p0, obs_p1, mask_p1)` in a single fused Rayon pass.
    pub fn reset<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
    ) {
        let n = self.envs.len();
        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;

        let mut o0_flat = vec![0.0_f32; n * obs_dim];
        let mut m0_flat = vec![false; n * NUM_ACTIONS];
        let mut o1_flat = vec![0.0_f32; n * obs_dim];
        let mut m1_flat = vec![false; n * NUM_ACTIONS];

        let o0_ptr = SendMutPtr(o0_flat.as_mut_ptr());
        let m0_ptr = SendMutPtr(m0_flat.as_mut_ptr());
        let o1_ptr = SendMutPtr(o1_flat.as_mut_ptr());
        let m1_ptr = SendMutPtr(m1_flat.as_mut_ptr());
        let p1_width = if use_v3 { P1ObsWidth::V3Full } else { P1ObsWidth::V2Full };

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, map_pool, modes[idx], start_rounds[idx], false);
                    let cache = &map_pool[slot.map_idx].cache;
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let o1_row = unsafe { o1_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    let m1_row = unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, Some(o1_row));
                    compute_action_mask_into(&slot.state, 0, cache, m0_row);
                    compute_action_mask_into(&slot.state, 1, cache, m1_row);
                });
        });

        (
            PyArray1::from_vec(py, o0_flat).reshape([n, obs_dim]).unwrap(),
            PyArray1::from_vec(py, m0_flat).reshape([n, NUM_ACTIONS]).unwrap(),
            PyArray1::from_vec(py, o1_flat).reshape([n, obs_dim]).unwrap(),
            PyArray1::from_vec(py, m1_flat).reshape([n, NUM_ACTIONS]).unwrap(),
        )
    }

    /// Backwards-compatible parallel step returning `(obs_p0, mask_p0, obs_p1, mask_p1, rew_p0, rew_p1, dones, rounds, winners)`
    /// using a single fused Rayon pass + zero-copy flat array ownership transfer.
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions_p0: PyReadonlyArray1<'py, i64>,
        actions_p1: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<bool>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>, // 0 = none/draw, 1 = P0 win, -1 = P1 win
    )> {
        let a0_slice = actions_p0.as_slice()?;
        let a1_slice = actions_p1.as_slice()?;
        let n = self.envs.len();
        let obs_dim = self.obs_dim_val;
        let use_v3 = self.use_v3_obs;
        if a0_slice.len() != n || a1_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Action array length must equal num_envs",
            ));
        }

        let a0_ptr = SendConstPtr(a0_slice.as_ptr());
        let a1_ptr = SendConstPtr(a1_slice.as_ptr());

        let mut o0_flat = vec![0.0_f32; n * obs_dim];
        let mut m0_flat = vec![false; n * NUM_ACTIONS];
        let mut o1_flat = vec![0.0_f32; n * obs_dim];
        let mut m1_flat = vec![false; n * NUM_ACTIONS];
        let mut r0_vec = vec![0.0_f32; n];
        let mut r1_vec = vec![0.0_f32; n];
        let mut dones_vec = vec![false; n];
        let mut rounds_vec = vec![0_i32; n];
        let mut winners_vec = vec![0_i32; n];

        let o0_ptr = SendMutPtr(o0_flat.as_mut_ptr());
        let m0_ptr = SendMutPtr(m0_flat.as_mut_ptr());
        let o1_ptr = SendMutPtr(o1_flat.as_mut_ptr());
        let m1_ptr = SendMutPtr(m1_flat.as_mut_ptr());
        let r0_ptr = SendMutPtr(r0_vec.as_mut_ptr());
        let r1_ptr = SendMutPtr(r1_vec.as_mut_ptr());
        let done_ptr = SendMutPtr(dones_vec.as_mut_ptr());
        let rnd_ptr = SendMutPtr(rounds_vec.as_mut_ptr());
        let win_ptr = SendMutPtr(winners_vec.as_mut_ptr());

        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let p1_width = if use_v3 { P1ObsWidth::V3Full } else { P1ObsWidth::V2Full };

        py.allow_threads(|| {
            exec_order
                .par_iter()
                .with_max_len(1)
                .for_each(|&idx| {
                    let slot = unsafe { envs_ptr.get_mut(idx) };
                    let a0 = unsafe { a0_ptr.read_at(idx) };
                    let a1 = unsafe { a1_ptr.read_at(idx) };
                    let (r0, r1, done, cur_round, win_code, _work) = WORKER_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, true, cfg,
                            map_pool, &mut scratch,
                        )
                    });
                    unsafe {
                        r0_ptr.write_at(idx, r0);
                        r1_ptr.write_at(idx, r1);
                        done_ptr.write_at(idx, done);
                        rnd_ptr.write_at(idx, cur_round);
                        win_ptr.write_at(idx, win_code);
                    }
                    let cache = &map_pool[slot.map_idx].cache;
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let o1_row = unsafe { o1_ptr.slice_mut(idx * obs_dim, obs_dim) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    let m1_row = unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    extract_pair_f32(slot, cache, use_v3, o0_row, p1_width, Some(o1_row));
                    compute_action_mask_into(&slot.state, 0, cache, m0_row);
                    compute_action_mask_into(&slot.state, 1, cache, m1_row);
                });
        });

        Ok((
            PyArray1::from_vec(py, o0_flat).reshape([n, obs_dim]).unwrap(),
            PyArray1::from_vec(py, m0_flat).reshape([n, NUM_ACTIONS]).unwrap(),
            PyArray1::from_vec(py, o1_flat).reshape([n, obs_dim]).unwrap(),
            PyArray1::from_vec(py, m1_flat).reshape([n, NUM_ACTIONS]).unwrap(),
            PyArray1::from_vec(py, r0_vec),
            PyArray1::from_vec(py, r1_vec),
            PyArray1::from_vec(py, dones_vec),
            PyArray1::from_vec(py, rounds_vec),
            PyArray1::from_vec(py, winners_vec),
        ))
    }

    /// Runs a single recorded match (with a Python callback vs MacroBot=1, AgroBot=2, ProFarmBot=5) and saves JSON!
    pub fn export_eval_replay(
        &self,
        py: Python<'_>,
        policy_fn: PyObject,
        opponent_mode: u8, // 1 = MacroBot, 2 = AgroBot, 5 = ProFarmBot
        out_path: String,
    ) -> PyResult<(u32, i32, String)> {
        let entry = &self.map_pool[0];
        let mut st = MatchState::new(self.config.clone(), entry.map.clone());
        let mut std_bot = DfaStandardBot::new(opponent_mode == 2);
        let mut pro_bot = ProFarmBot::new();
        let opp_name = if opponent_mode == 5 { pro_bot.name() } else { std_bot.name() };
        let sample_every = 6u64;
        let mut replay =
            ReplayFile::new(&st, TICK_HZ / sample_every as f32, "PPO-Offside-AI", opp_name);
        replay.push_frame(&st);

        let mut bot_acts = Vec::with_capacity(8);
        let mut ticks_since_act = self.frame_skip;
        while !st.is_done() && st.tick < self.max_ticks {
            let mut p0_buf = [Action::Noop; 1];
            let mut p0_len = 0usize;
            if ticks_since_act >= self.frame_skip {
                ticks_since_act = 0;
                let mut obs = vec![0.0_f32; self.obs_dim_val];
                if self.use_v3_obs {
                    extract_observation_v3_into(&st, 0, &entry.cache.zones, &mut obs);
                } else {
                    extract_observation_into(&st, 0, &mut obs);
                }
                let mut mask = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 0, &entry.cache, &mut mask);
                let obs_arr = PyArray1::from_vec(py, obs);
                let mask_arr = PyArray1::from_vec(py, mask);
                let act_id: usize = policy_fn.call1(py, (obs_arr, mask_arr))?.extract(py)?;
                let act = decode_action_cached(&st, 0, act_id, &entry.cache, None);
                if !matches!(act, Action::Noop) {
                    p0_buf[0] = act;
                    p0_len = 1;
                }
            }
            if opponent_mode == 5 {
                pro_bot.decide_into(&st, 1, &mut bot_acts);
            } else {
                std_bot.decide_into(&st, 1, &mut bot_acts);
            }
            st.step(&p0_buf[..p0_len], &bot_acts);
            ticks_since_act += 1;

            if st.tick % sample_every == 0 {
                replay.push_frame(&st);
            }
        }
        replay.winner = st.winner;
        replay.push_frame(&st);
        replay
            .save_json(&out_path)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

        let win_str = format!("{:?}", st.winner);
        Ok((st.round, st.players[0].lives, win_str))
    }

    /// Runs a single recorded AI-vs-AI match from `start_round` and saves a viewer-ready JSON replay!
    #[pyo3(signature = (p0_fn, p1_fn, out_path, start_round=1, p0_name="PPO-P0", p1_name="PPO-P1"))]
    pub fn export_selfplay_replay(
        &self,
        py: Python<'_>,
        p0_fn: PyObject,
        p1_fn: PyObject,
        out_path: String,
        start_round: u32,
        p0_name: &str,
        p1_name: &str,
    ) -> PyResult<(u32, i32, i32, String)> {
        let entry = &self.map_pool[0];
        let mut st = MatchState::new_at_round(self.config.clone(), entry.map.clone(), start_round);
        let sample_every = 6u64;
        let mut replay = ReplayFile::new(&st, TICK_HZ / sample_every as f32, p0_name, p1_name);
        replay.push_frame(&st);

        let mut ticks_since_act = self.frame_skip;
        while !st.is_done() && st.tick < self.max_ticks {
            let mut p0_buf = [Action::Noop; 2];
            let mut p0_len = 0usize;
            let mut p1_buf = [Action::Noop; 2];
            let mut p1_len = 0usize;
            if ticks_since_act >= self.frame_skip {
                ticks_since_act = 0;
                let mut obs0 = vec![0.0_f32; self.obs_dim_val];
                let mut obs1 = vec![0.0_f32; self.obs_dim_val];
                if self.use_v3_obs {
                    extract_observation_v3_into(&st, 0, &entry.cache.zones, &mut obs0);
                    extract_observation_v3_into(&st, 1, &entry.cache.zones, &mut obs1);
                } else {
                    extract_observation_into(&st, 0, &mut obs0);
                    extract_observation_into(&st, 1, &mut obs1);
                }
                let mut mask0 = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 0, &entry.cache, &mut mask0);
                let act0_id: usize = p0_fn
                    .call1(py, (PyArray1::from_vec(py, obs0), PyArray1::from_vec(py, mask0)))?
                    .extract(py)?;
                let act0 = decode_action_cached(&st, 0, act0_id, &entry.cache, None);
                if !matches!(act0, Action::Noop) {
                    p0_buf[0] = act0;
                    p0_len = 1;
                    if let Action::Upgrade { tower_id, path: 0 } = act0 {
                        if let Some(t) = st.players[0].towers.iter().find(|t| t.id == tower_id) {
                            if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                                p0_buf[1] = Action::SetTarget { tower_id, mode: TargetMode::Last };
                                p0_len = 2;
                            }
                        }
                    }
                }

                let mut mask1 = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 1, &entry.cache, &mut mask1);
                let act1_id: usize = p1_fn
                    .call1(py, (PyArray1::from_vec(py, obs1), PyArray1::from_vec(py, mask1)))?
                    .extract(py)?;
                let act1 = decode_action_cached(&st, 1, act1_id, &entry.cache, None);
                if !matches!(act1, Action::Noop) {
                    p1_buf[0] = act1;
                    p1_len = 1;
                    if let Action::Upgrade { tower_id, path: 0 } = act1 {
                        if let Some(t) = st.players[1].towers.iter().find(|t| t.id == tower_id) {
                            if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                                p1_buf[1] = Action::SetTarget { tower_id, mode: TargetMode::Last };
                                p1_len = 2;
                            }
                        }
                    }
                }
            }
            st.step(&p0_buf[..p0_len], &p1_buf[..p1_len]);
            ticks_since_act += 1;

            if st.tick % sample_every == 0 {
                replay.push_frame(&st);
            }
        }
        replay.winner = st.winner;
        replay.push_frame(&st);
        replay
            .save_json(&out_path)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

        let win_str = format!("{:?}", st.winner);
        Ok((st.round, st.players[0].lives, st.players[1].lives, win_str))
    }

    /// Queries `ProFarmBot v5` on P0 of every env slot and maps its chosen action into the exact
    /// 63-action discrete RL action space (verified legal against the current action mask).
    pub fn expert_profarm_actions<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let map_pool = &self.map_pool;
        let acts: Vec<i64> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .map(|slot| {
                    let cache = &map_pool[slot.map_idx].cache;
                    let mut mask = [false; NUM_ACTIONS];
                    compute_action_mask_cached_into(
                        &slot.state,
                        0,
                        cache,
                        &mut slot.mask_cache[0],
                        &mut mask,
                    );
                    let mut bot = ProFarmBot::new();
                    let mut raw_acts = Vec::with_capacity(4);
                    bot.decide_into(&slot.state, 0, &mut raw_acts);
                    map_profarm_actions_to_discrete(&slot.state, 0, &raw_acts, &mask, &cache.zones)
                        as i64
                })
                .collect()
        });
        PyArray1::from_vec(py, acts)
    }

    /// Returns static `(num_maps, 1200, 10)` float32 neutral coarse geometric features for v4 Spatial Policy.
    pub fn map_spatial_table<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        let nm = self.map_pool.len();
        let mut flat = Vec::with_capacity(nm * SPATIAL_CELLS * SPATIAL_FEAT_DIM);
        for entry in &self.map_pool {
            for cf in &entry.map.spatial_grid.cell_feats {
                flat.extend_from_slice(cf);
            }
        }
        PyArray1::from_vec(py, flat)
            .reshape([nm, SPATIAL_CELLS, SPATIAL_FEAT_DIM])
            .unwrap()
    }

    /// Returns static `(num_maps, 3, 1200)` int64 view of u64 fine legality bitmasks for GPU fine-mask computation.
    pub fn map_spatial_fine_static<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<i64>> {
        let nm = self.map_pool.len();
        let mut flat = Vec::with_capacity(nm * 3 * SPATIAL_CELLS);
        for entry in &self.map_pool {
            for slot in 0..3 {
                for &bits in &entry.map.spatial_grid.fine_static[slot] {
                    flat.push(bits as i64);
                }
            }
        }
        PyArray1::from_vec(py, flat)
            .reshape([nm, 3, SPATIAL_CELLS])
            .unwrap()
    }

    /// Returns static `(num_maps, 4)` float32 `[cell_w, cell_h, sub_w, sub_h]` grid geometry per map.
    pub fn map_spatial_geometry<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let nm = self.map_pool.len();
        let mut flat = Vec::with_capacity(nm * 4);
        for entry in &self.map_pool {
            let sg = &entry.map.spatial_grid;
            flat.push(sg.cell_w);
            flat.push(sg.cell_h);
            flat.push(sg.sub_w);
            flat.push(sg.sub_h);
        }
        PyArray1::from_vec(py, flat)
            .reshape([nm, 4])
            .unwrap()
    }

    /// Zero-allocation reset writing v4 bf16 obs `(N, 802)`, action-type masks `(N, 45)`,
    /// and optional packed coarse legality bitmasks `(N, 3, 19)` `u64` for `[Dart, Farm, Ace]`.
    /// `obs_p1` accepts either full `(rows, 802)` or compact 28-dim globals `(rows, 28)`!
    #[pyo3(signature = (obs_p0, type_mask_p0, coarse_bits_p0=None, obs_p1=None, type_mask_p1=None, coarse_bits_p1=None, map_ids=None))]
    pub fn reset_spatial_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut type_mask_p0: PyReadwriteArray2<'py, bool>,
        mut coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        if obs_p0.shape() != [n, V4_OBS_DIM]
            || type_mask_p0.shape() != [n, SPATIAL_NUM_TYPES]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "reset_spatial_into_bf16 p0 buffer shape mismatch",
            ));
        }
        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(cb0) => {
                if cb0.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "reset_spatial_into_bf16 coarse_bits_p0 shape mismatch",
                    ));
                }
                (true, SendMutPtr(cb0.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let (p1_layout, p1_compact_global, p1_obs_cols, o1_ptr, tm1_ptr, has_cb1, cb1_ptr) =
            match (obs_p1.as_mut(), type_mask_p1.as_mut()) {
                (None, None) => {
                    if coarse_bits_p1.is_some() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "reset_spatial_into_bf16: coarse_bits_p1 provided without obs_p1/type_mask_p1",
                        ));
                    }
                    (
                        P1Layout::None,
                        false,
                        0usize,
                        SendMutPtr(std::ptr::null_mut()),
                        SendMutPtr(std::ptr::null_mut()),
                        false,
                        SendMutPtr(std::ptr::null_mut()),
                    )
                }
                (Some(o1), Some(tm1)) => {
                    let rows = o1.shape()[0];
                    let cols = o1.shape()[1];
                    let compact_g = if cols == GLOBAL_FEAT_DIM {
                        true
                    } else if cols == V4_OBS_DIM {
                        false
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "reset_spatial_into_bf16 obs_p1 cols must be 28 (compact) or 802 (full)",
                        ));
                    };
                    if tm1.shape() != [rows, SPATIAL_NUM_TYPES] {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "reset_spatial_into_bf16 type_mask_p1 shape mismatch",
                        ));
                    }
                    let layout = if rows == 0 {
                        if n_ext != 0 {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "reset_spatial_into_bf16 p1 rows==0 invalid when num_external_p1 > 0",
                            ));
                        }
                        P1Layout::None
                    } else if rows == n_ext {
                        P1Layout::Compact
                    } else if rows == n {
                        P1Layout::Full
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "reset_spatial_into_bf16 p1 row count mismatch",
                        ));
                    };
                    let (h_cb1, p_cb1) = match coarse_bits_p1.as_mut() {
                        Some(cb1) => {
                            if cb1.shape() != [rows, 3, SPATIAL_WORDS] {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "reset_spatial_into_bf16 coarse_bits_p1 shape mismatch",
                                ));
                            }
                            (true, SendMutPtr(cb1.as_slice_mut()?.as_mut_ptr()))
                        }
                        None => (false, SendMutPtr(std::ptr::null_mut())),
                    };
                    (
                        layout,
                        compact_g,
                        cols,
                        SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                        SendMutPtr(tm1.as_slice_mut()?.as_mut_ptr()),
                        h_cb1,
                        p_cb1,
                    )
                }
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "obs_p1 and type_mask_p1 must both be provided or both None",
                    ));
                }
            };
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err("map_ids length mismatch"));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        let slot_to_ext = &self.slot_to_ext_idx;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        py.allow_threads(|| {
            (0..n).into_par_iter().for_each(|idx| {
                let slot = unsafe { envs_ptr.get_mut(idx) };
                slot.reset_in_place(cfg, map_pool, modes[idx], start_rounds[idx], false);
                let cache = &map_pool[slot.map_idx].cache;
                let o0_row = unsafe { o0_ptr.slice_mut(idx * V4_OBS_DIM, V4_OBS_DIM) };
                let tm0_row = unsafe { tm0_ptr.slice_mut(idx * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                let cb0_opt = if has_cb0 {
                    Some(unsafe { cb0_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                } else {
                    None
                };
                write_spatial_player_masks(slot, 0, cache, tm0_row, cb0_opt);
                let ext_i = slot_to_ext[idx];
                match p1_layout {
                    P1Layout::None => extract_v4_pair_bf16(slot, cache, o0_row, None, false),
                    P1Layout::Compact => {
                        if ext_i != usize::MAX {
                            let o1_row = unsafe { o1_ptr.slice_mut(ext_i * p1_obs_cols, p1_obs_cols) };
                            let tm1_row = unsafe { tm1_ptr.slice_mut(ext_i * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                            let cb1_opt = if has_cb1 {
                                Some(unsafe { cb1_ptr.slice_mut(ext_i * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_spatial_player_masks(slot, 1, cache, tm1_row, cb1_opt);
                            extract_v4_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact_global);
                        } else {
                            extract_v4_pair_bf16(slot, cache, o0_row, None, false);
                        }
                    }
                    P1Layout::Full => {
                        let tm1_row = unsafe { tm1_ptr.slice_mut(idx * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                        if ext_i != usize::MAX {
                            let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_obs_cols, p1_obs_cols) };
                            let cb1_opt = if has_cb1 {
                                Some(unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_spatial_player_masks(slot, 1, cache, tm1_row, cb1_opt);
                            extract_v4_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact_global);
                        } else {
                            extract_v4_pair_bf16(slot, cache, o0_row, None, false);
                            tm1_row.fill(false);
                            tm1_row[0] = true;
                            if has_cb1 {
                                unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) }.fill(0);
                            }
                        }
                    }
                }
                if has_map_ids {
                    unsafe { map_id_ptr.write_at(idx, slot.map_idx as i64) };
                }
            });
        });
        for (i, &sr) in self.env_start_rounds.iter().enumerate() {
            self.last_work[i] = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
        }
        Ok(())
    }

    /// Ultra-fast on-demand lookup of exact 64-bit (`2x2px`) fine legality masks for ONLY the `K` envs
    /// that selected a placement action (`tower_slot in 0..3`, `coarse_cell in 0..1200`).
    pub fn get_spatial_fine_bits<'py>(
        &mut self,
        py: Python<'py>,
        player_idx: usize,
        env_indices: PyReadonlyArray1<'py, i64>,
        tower_slots: PyReadonlyArray1<'py, i64>,
        coarse_cells: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let pi = player_idx.min(1);
        let eidx = env_indices.as_slice()?;
        let tsl = tower_slots.as_slice()?;
        let ccs = coarse_cells.as_slice()?;
        let k = eidx.len();
        if tsl.len() != k || ccs.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "get_spatial_fine_bits input lengths must match",
            ));
        }
        let n_envs = self.envs.len();
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let ei_raw = eidx[i];
            let ts_raw = tsl[i];
            let cc_raw = ccs[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs
                || ts_raw < 0 || ts_raw >= 3
                || cc_raw < 0 || (cc_raw as usize) >= SPATIAL_CELLS
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "get_spatial_fine_bits index out of range",
                ));
            }
            let slot = &self.envs[ei_raw as usize];
            let fbits = slot.state.map.spatial_grid.fine_mask_for_cell(
                ts_raw as usize,
                cc_raw as usize,
                &slot.state.players[pi].towers,
                &slot.state.config.towers,
            );
            out.push(fbits);
        }
        Ok(PyArray1::from_vec(py, out))
    }

    /// Zero-allocation on-demand coarse bitmask fetch directly into a pre-allocated pinned `(>=K, 19)` int64 buffer.
    /// Eliminates copying 1.4 MB/step of unused coarse masks out of `step_spatial_into_bf16`!
    pub fn get_spatial_coarse_bits_into<'py>(
        &mut self,
        player_idx: usize,
        env_indices: PyReadonlyArray1<'py, i64>,
        tower_slots: PyReadonlyArray1<'py, i64>,
        mut out_i64: PyReadwriteArray2<'py, i64>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        let eidx = env_indices.as_slice()?;
        let tsl = tower_slots.as_slice()?;
        let k = eidx.len();
        if tsl.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_into input length mismatch"));
        }
        if out_i64.shape()[0] < k || out_i64.shape()[1] != SPATIAL_WORDS {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_into output buffer shape mismatch"));
        }
        let n_envs = self.envs.len();
        let out_s = out_i64.as_slice_mut()?;
        for i in 0..k {
            let ei_raw = eidx[i];
            let ts_raw = tsl[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_into index out of range"));
            }
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(pi);
            let words = &slot.live_coarse[pi].as_ref().unwrap().coarse[ts_raw as usize];
            let dst = &mut out_s[i * SPATIAL_WORDS..(i + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst[w] = words[w] as i64;
            }
        }
        Ok(())
    }

    /// Zero-allocation fused P0 + P1 coarse bitmask fetch into a single pinned `(>=K0+K1, 19)` int64 buffer.
    pub fn get_spatial_coarse_bits_both_into<'py>(
        &mut self,
        env_idx_p0: PyReadonlyArray1<'py, i64>,
        slots_p0: PyReadonlyArray1<'py, i64>,
        env_idx_p1: PyReadonlyArray1<'py, i64>,
        slots_p1: PyReadonlyArray1<'py, i64>,
        mut out_i64: PyReadwriteArray2<'py, i64>,
    ) -> PyResult<()> {
        let e0 = env_idx_p0.as_slice()?;
        let s0 = slots_p0.as_slice()?;
        let e1 = env_idx_p1.as_slice()?;
        let s1 = slots_p1.as_slice()?;
        let k0 = e0.len();
        let k1 = e1.len();
        if s0.len() != k0 || s1.len() != k1 {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_both_into len mismatch"));
        }
        let k_tot = k0.checked_add(k1).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("k overflow"))?;
        if out_i64.shape()[0] < k_tot || out_i64.shape()[1] != SPATIAL_WORDS {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_both_into out shape mismatch"));
        }
        let n_envs = self.envs.len();
        let out_s = out_i64.as_slice_mut()?;
        for i in 0..k0 {
            let ei_raw = e0[i];
            let ts_raw = s0[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_both_into p0 index out of range"));
            }
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(0);
            let words = &slot.live_coarse[0].as_ref().unwrap().coarse[ts_raw as usize];
            let dst = &mut out_s[i * SPATIAL_WORDS..(i + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst[w] = words[w] as i64;
            }
        }
        for i in 0..k1 {
            let ei_raw = e1[i];
            let ts_raw = s1[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_bits_both_into p1 index out of range"));
            }
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(1);
            let words = &slot.live_coarse[1].as_ref().unwrap().coarse[ts_raw as usize];
            let row = k0 + i;
            let dst = &mut out_s[row * SPATIAL_WORDS..(row + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst[w] = words[w] as i64;
            }
        }
        Ok(())
    }

    /// Zero-allocation on-demand coarse bitmasks + active tower `[tx, ty, min_d2]` packing for GPU fine-mask computation!
    /// Returns `true` if any queried env had `towers.len() > max_t` (caller falls back to exact Rust fine lookup).
    pub fn get_spatial_coarse_and_towers_into<'py>(
        &mut self,
        player_idx: usize,
        env_indices: PyReadonlyArray1<'py, i64>,
        tower_slots: PyReadonlyArray1<'py, i64>,
        mut out_cbits: PyReadwriteArray2<'py, i64>,
        mut out_towers: PyReadwriteArray3<'py, f32>,
    ) -> PyResult<bool> {
        let pi = player_idx.min(1);
        let eidx = env_indices.as_slice()?;
        let tsl = tower_slots.as_slice()?;
        let k = eidx.len();
        if tsl.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_into input length mismatch"));
        }
        if out_cbits.shape()[0] < k || out_cbits.shape()[1] != SPATIAL_WORDS {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_into cbits shape mismatch"));
        }
        let t_shape = out_towers.shape();
        let max_t = t_shape[1];
        if t_shape[0] < k || t_shape[2] != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_into towers shape mismatch"));
        }
        let n_envs = self.envs.len();
        let cb_s = out_cbits.as_slice_mut()?;
        let tw_s = out_towers.as_slice_mut()?;
        let place_radii = [
            self.config.towers.dart_monkey.footprint_radius,
            self.config.towers.banana_farm.footprint_radius,
            self.config.towers.monkey_ace.footprint_radius,
        ];
        let mut overflow = false;
        let row_stride = max_t * 3;
        for i in 0..k {
            let ei_raw = eidx[i];
            let ts_raw = tsl[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_into index out of range"));
            }
            let ts = ts_raw as usize;
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(pi);
            let words = &slot.live_coarse[pi].as_ref().unwrap().coarse[ts];
            let dst_cb = &mut cb_s[i * SPATIAL_WORDS..(i + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst_cb[w] = words[w] as i64;
            }
            let towers = &slot.state.players[pi].towers;
            let tcfg = &slot.state.config.towers;
            let pr = place_radii[ts];
            let dst_tw = &mut tw_s[i * row_stride..(i + 1) * row_stride];
            let n_t = towers.len();
            if n_t > max_t {
                overflow = true;
            }
            let take = n_t.min(max_t);
            for j in 0..take {
                let t = &towers[j];
                let md = pr + t.my_footprint(tcfg);
                let off = j * 3;
                dst_tw[off] = t.x;
                dst_tw[off + 1] = t.y;
                dst_tw[off + 2] = md * md;
            }
            for j in take..max_t {
                let off = j * 3;
                dst_tw[off] = 0.0;
                dst_tw[off + 1] = 0.0;
                dst_tw[off + 2] = -1.0;
            }
        }
        Ok(overflow)
    }

    /// Zero-allocation fused P0 + P1 coarse bitmasks + active tower `[tx, ty, min_d2]` packing for GPU fine-mask computation!
    /// Returns `true` if any queried env had `towers.len() > max_t` (caller falls back to exact Rust fine lookup).
    pub fn get_spatial_coarse_and_towers_both_into<'py>(
        &mut self,
        env_idx_p0: PyReadonlyArray1<'py, i64>,
        slots_p0: PyReadonlyArray1<'py, i64>,
        env_idx_p1: PyReadonlyArray1<'py, i64>,
        slots_p1: PyReadonlyArray1<'py, i64>,
        mut out_cbits: PyReadwriteArray2<'py, i64>,
        mut out_towers: PyReadwriteArray3<'py, f32>,
    ) -> PyResult<bool> {
        let e0 = env_idx_p0.as_slice()?;
        let s0 = slots_p0.as_slice()?;
        let e1 = env_idx_p1.as_slice()?;
        let s1 = slots_p1.as_slice()?;
        let k0 = e0.len();
        let k1 = e1.len();
        if s0.len() != k0 || s1.len() != k1 {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_both_into len mismatch"));
        }
        let k_tot = k0.checked_add(k1).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("k overflow"))?;
        if out_cbits.shape()[0] < k_tot || out_cbits.shape()[1] != SPATIAL_WORDS {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_both_into cbits shape mismatch"));
        }
        let t_shape = out_towers.shape();
        let max_t = t_shape[1];
        if t_shape[0] < k_tot || t_shape[2] != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_both_into towers shape mismatch"));
        }
        let n_envs = self.envs.len();
        let cb_s = out_cbits.as_slice_mut()?;
        let tw_s = out_towers.as_slice_mut()?;
        let place_radii = [
            self.config.towers.dart_monkey.footprint_radius,
            self.config.towers.banana_farm.footprint_radius,
            self.config.towers.monkey_ace.footprint_radius,
        ];
        let mut overflow = false;
        let row_stride = max_t * 3;
        for i in 0..k0 {
            let ei_raw = e0[i];
            let ts_raw = s0[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_both_into p0 index out of range"));
            }
            let ts = ts_raw as usize;
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(0);
            let words = &slot.live_coarse[0].as_ref().unwrap().coarse[ts];
            let dst_cb = &mut cb_s[i * SPATIAL_WORDS..(i + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst_cb[w] = words[w] as i64;
            }
            let towers = &slot.state.players[0].towers;
            let tcfg = &slot.state.config.towers;
            let pr = place_radii[ts];
            let dst_tw = &mut tw_s[i * row_stride..(i + 1) * row_stride];
            let n_t = towers.len();
            if n_t > max_t {
                overflow = true;
            }
            let take = n_t.min(max_t);
            for j in 0..take {
                let t = &towers[j];
                let md = pr + t.my_footprint(tcfg);
                let off = j * 3;
                dst_tw[off] = t.x;
                dst_tw[off + 1] = t.y;
                dst_tw[off + 2] = md * md;
            }
            for j in take..max_t {
                let off = j * 3;
                dst_tw[off] = 0.0;
                dst_tw[off + 1] = 0.0;
                dst_tw[off + 2] = -1.0;
            }
        }
        for i in 0..k1 {
            let ei_raw = e1[i];
            let ts_raw = s1[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs || ts_raw < 0 || ts_raw >= 3 {
                return Err(pyo3::exceptions::PyValueError::new_err("coarse_and_towers_both_into p1 index out of range"));
            }
            let ts = ts_raw as usize;
            let slot = &mut self.envs[ei_raw as usize];
            slot.ensure_spatial_fresh(1);
            let words = &slot.live_coarse[1].as_ref().unwrap().coarse[ts];
            let row = k0 + i;
            let dst_cb = &mut cb_s[row * SPATIAL_WORDS..(row + 1) * SPATIAL_WORDS];
            for w in 0..SPATIAL_WORDS {
                dst_cb[w] = words[w] as i64;
            }
            let towers = &slot.state.players[1].towers;
            let tcfg = &slot.state.config.towers;
            let pr = place_radii[ts];
            let dst_tw = &mut tw_s[row * row_stride..(row + 1) * row_stride];
            let n_t = towers.len();
            if n_t > max_t {
                overflow = true;
            }
            let take = n_t.min(max_t);
            for j in 0..take {
                let t = &towers[j];
                let md = pr + t.my_footprint(tcfg);
                let off = j * 3;
                dst_tw[off] = t.x;
                dst_tw[off + 1] = t.y;
                dst_tw[off + 2] = md * md;
            }
            for j in take..max_t {
                let off = j * 3;
                dst_tw[off] = 0.0;
                dst_tw[off + 1] = 0.0;
                dst_tw[off + 2] = -1.0;
            }
        }
        Ok(overflow)
    }

    /// Zero-allocation on-demand fine bitmask fetch directly into a pre-allocated pinned `(>=K,)` int64 buffer.
    pub fn get_spatial_fine_bits_into<'py>(
        &mut self,
        player_idx: usize,
        env_indices: PyReadonlyArray1<'py, i64>,
        tower_slots: PyReadonlyArray1<'py, i64>,
        coarse_cells: PyReadonlyArray1<'py, i64>,
        mut out_i64: PyReadwriteArray1<'py, i64>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        let eidx = env_indices.as_slice()?;
        let tsl = tower_slots.as_slice()?;
        let ccs = coarse_cells.as_slice()?;
        let k = eidx.len();
        if tsl.len() != k || ccs.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_into input length mismatch"));
        }
        let out_s = out_i64.as_slice_mut()?;
        if out_s.len() < k {
            return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_into output too small"));
        }
        let n_envs = self.envs.len();
        for i in 0..k {
            let ei_raw = eidx[i];
            let ts_raw = tsl[i];
            let cc_raw = ccs[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs
                || ts_raw < 0 || ts_raw >= 3
                || cc_raw < 0 || (cc_raw as usize) >= SPATIAL_CELLS
            {
                return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_into index out of range"));
            }
            let slot = &self.envs[ei_raw as usize];
            let fbits = slot.state.map.spatial_grid.fine_mask_for_cell(
                ts_raw as usize,
                cc_raw as usize,
                &slot.state.players[pi].towers,
                &slot.state.config.towers,
            );
            out_s[i] = fbits as i64;
        }
        Ok(())
    }

    /// Zero-allocation fused P0 + P1 fine bitmask fetch into a single pinned `(>=K0+K1,)` int64 buffer.
    pub fn get_spatial_fine_bits_both_into<'py>(
        &mut self,
        env_idx_p0: PyReadonlyArray1<'py, i64>,
        slots_p0: PyReadonlyArray1<'py, i64>,
        coarse_p0: PyReadonlyArray1<'py, i64>,
        env_idx_p1: PyReadonlyArray1<'py, i64>,
        slots_p1: PyReadonlyArray1<'py, i64>,
        coarse_p1: PyReadonlyArray1<'py, i64>,
        mut out_i64: PyReadwriteArray1<'py, i64>,
    ) -> PyResult<()> {
        let e0 = env_idx_p0.as_slice()?;
        let s0 = slots_p0.as_slice()?;
        let c0 = coarse_p0.as_slice()?;
        let e1 = env_idx_p1.as_slice()?;
        let s1 = slots_p1.as_slice()?;
        let c1 = coarse_p1.as_slice()?;
        let k0 = e0.len();
        let k1 = e1.len();
        if s0.len() != k0 || c0.len() != k0 || s1.len() != k1 || c1.len() != k1 {
            return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_both_into len mismatch"));
        }
        let k_tot = k0.checked_add(k1).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("k overflow"))?;
        let out_s = out_i64.as_slice_mut()?;
        if out_s.len() < k_tot {
            return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_both_into out too small"));
        }
        let n_envs = self.envs.len();
        for i in 0..k0 {
            let ei_raw = e0[i];
            let ts_raw = s0[i];
            let cc_raw = c0[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs
                || ts_raw < 0 || ts_raw >= 3
                || cc_raw < 0 || (cc_raw as usize) >= SPATIAL_CELLS
            {
                return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_both_into p0 index out of range"));
            }
            let slot = &self.envs[ei_raw as usize];
            out_s[i] = slot.state.map.spatial_grid.fine_mask_for_cell(
                ts_raw as usize,
                cc_raw as usize,
                &slot.state.players[0].towers,
                &slot.state.config.towers,
            ) as i64;
        }
        for i in 0..k1 {
            let ei_raw = e1[i];
            let ts_raw = s1[i];
            let cc_raw = c1[i];
            if ei_raw < 0 || (ei_raw as usize) >= n_envs
                || ts_raw < 0 || ts_raw >= 3
                || cc_raw < 0 || (cc_raw as usize) >= SPATIAL_CELLS
            {
                return Err(pyo3::exceptions::PyValueError::new_err("fine_bits_both_into p1 index out of range"));
            }
            let slot = &self.envs[ei_raw as usize];
            out_s[k0 + i] = slot.state.map.spatial_grid.fine_mask_for_cell(
                ts_raw as usize,
                cc_raw as usize,
                &slot.state.players[1].towers,
                &slot.state.config.towers,
            ) as i64;
        }
        Ok(())
    }

    /// Zero-allocation fused parallel step for v4 Unrestricted Spatial `(type, coarse, fine)` actions!
    /// Pass `coarse_bits_p0=None, coarse_bits_p1=None` + compact 28-dim `obs_p1` for peak SPS
    /// (fetching coarse & fine masks on-demand ONLY for the ~2-5% of envs that place!).
    #[pyo3(signature = (type_p0, coarse_p0, fine_p0, type_p1, coarse_p1, fine_p1, obs_p0, type_mask_p0, coarse_bits_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, type_mask_p1=None, coarse_bits_p1=None, map_ids=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn step_spatial_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        type_p0: PyReadonlyArray1<'py, i64>,
        coarse_p0: PyReadonlyArray1<'py, i64>,
        fine_p0: PyReadonlyArray1<'py, i64>,
        type_p1: Option<PyReadonlyArray1<'py, i64>>,
        coarse_p1: Option<PyReadonlyArray1<'py, i64>>,
        fine_p1: Option<PyReadonlyArray1<'py, i64>>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut type_mask_p0: PyReadwriteArray2<'py, bool>,
        mut coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut rew_p0: PyReadwriteArray1<'py, f32>,
        mut dones_f32: PyReadwriteArray1<'py, f32>,
        mut rounds: PyReadwriteArray1<'py, i32>,
        mut winners: PyReadwriteArray1<'py, i32>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<usize> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let t0_s = type_p0.as_slice()?;
        let c0_s = coarse_p0.as_slice()?;
        let f0_s = fine_p0.as_slice()?;
        if t0_s.len() != n || c0_s.len() != n || f0_s.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("p0 action length mismatch"));
        }
        let t0_ptr = SendConstPtr(t0_s.as_ptr());
        let c0_ptr = SendConstPtr(c0_s.as_ptr());
        let f0_ptr = SendConstPtr(f0_s.as_ptr());

        let (a1_layout, t1_ptr, c1_ptr, f1_ptr) = match (type_p1.as_ref(), coarse_p1.as_ref(), fine_p1.as_ref()) {
            (None, None, None) => {
                if n_ext > 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "p1 spatial actions required when num_external_p1 > 0",
                    ));
                }
                (P1Layout::None, SendConstPtr(std::ptr::null()), SendConstPtr(std::ptr::null()), SendConstPtr(std::ptr::null()))
            }
            (Some(t1), Some(c1), Some(f1)) => {
                let ts = t1.as_slice()?;
                let cs = c1.as_slice()?;
                let fs = f1.as_slice()?;
                if ts.len() != cs.len() || ts.len() != fs.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err("p1 spatial action lengths mismatch"));
                }
                let lay = if n_ext == 0 {
                    P1Layout::None
                } else if ts.len() == n_ext {
                    P1Layout::Compact
                } else if ts.len() == n {
                    P1Layout::Full
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err("p1 spatial action len invalid"));
                };
                (lay, SendConstPtr(ts.as_ptr()), SendConstPtr(cs.as_ptr()), SendConstPtr(fs.as_ptr()))
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "type_p1, coarse_p1, fine_p1 must all be Some or all None",
                ));
            }
        };

        if obs_p0.shape() != [n, V4_OBS_DIM]
            || type_mask_p0.shape() != [n, SPATIAL_NUM_TYPES]
            || rew_p0.shape() != [n]
            || dones_f32.shape() != [n]
            || rounds.shape() != [n]
            || winners.shape() != [n]
        {
            return Err(pyo3::exceptions::PyValueError::new_err("step_spatial_into_bf16 p0 buffer mismatch"));
        }
        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(cb0) => {
                if cb0.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err("step_spatial_into_bf16 cb0 mismatch"));
                }
                (true, SendMutPtr(cb0.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let r0_ptr = SendMutPtr(rew_p0.as_slice_mut()?.as_mut_ptr());
        let done_ptr = SendMutPtr(dones_f32.as_slice_mut()?.as_mut_ptr());
        let rnd_ptr = SendMutPtr(rounds.as_slice_mut()?.as_mut_ptr());
        let win_ptr = SendMutPtr(winners.as_slice_mut()?.as_mut_ptr());

        let (p1_out_layout, p1_compact_global, p1_obs_cols, o1_ptr, tm1_ptr, has_cb1, cb1_ptr) =
            match (obs_p1.as_mut(), type_mask_p1.as_mut()) {
                (None, None) => {
                    if coarse_bits_p1.is_some() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_spatial_into_bf16: coarse_bits_p1 provided without obs_p1/type_mask_p1",
                        ));
                    }
                    (
                        P1Layout::None,
                        false,
                        0usize,
                        SendMutPtr(std::ptr::null_mut()),
                        SendMutPtr(std::ptr::null_mut()),
                        false,
                        SendMutPtr(std::ptr::null_mut()),
                    )
                }
                (Some(o1), Some(tm1)) => {
                    let rows = o1.shape()[0];
                    let cols = o1.shape()[1];
                    let compact_g = if cols == GLOBAL_FEAT_DIM {
                        true
                    } else if cols == V4_OBS_DIM {
                        false
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_spatial_into_bf16 obs_p1 cols must be 28 (compact) or 802 (full)",
                        ));
                    };
                    if tm1.shape() != [rows, SPATIAL_NUM_TYPES] {
                        return Err(pyo3::exceptions::PyValueError::new_err("step_spatial_into_bf16 tm1 mismatch"));
                    }
                    let lay = if rows == 0 {
                        if n_ext != 0 {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "step_spatial_into_bf16 p1 rows==0 invalid when num_external_p1 > 0",
                            ));
                        }
                        P1Layout::None
                    } else if rows == n_ext {
                        P1Layout::Compact
                    } else if rows == n {
                        P1Layout::Full
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err("step_spatial_into_bf16 p1 rows invalid"));
                    };
                    let (h_cb1, p_cb1) = match coarse_bits_p1.as_mut() {
                        Some(cb1) => {
                            if cb1.shape() != [rows, 3, SPATIAL_WORDS] {
                                return Err(pyo3::exceptions::PyValueError::new_err("step_spatial_into_bf16 cb1 mismatch"));
                            }
                            (true, SendMutPtr(cb1.as_slice_mut()?.as_mut_ptr()))
                        }
                        None => (false, SendMutPtr(std::ptr::null_mut())),
                    };
                    (
                        lay,
                        compact_g,
                        cols,
                        SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                        SendMutPtr(tm1.as_slice_mut()?.as_mut_ptr()),
                        h_cb1,
                        p_cb1,
                    )
                }
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "obs_p1 and type_mask_p1 must both be Some or both None",
                    ));
                }
            };
        let (has_map_ids, map_id_ptr) = match map_ids.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err("map_ids length mismatch"));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let n_threads = rayon::current_num_threads().max(1);
        if self.scalar_bufs.len() < n_threads {
            let cap = (n / n_threads) + 64;
            self.scalar_bufs.resize_with(n_threads, || Vec::with_capacity(cap));
        }
        for b in &mut self.scalar_bufs {
            b.clear();
        }
        let bufs_ptr = SendMutPtr(self.scalar_bufs.as_mut_ptr());

        py.allow_threads(|| {
            let cursor = AtomicUsize::new(0);
            rayon::broadcast(|ctx| {
                let tid = ctx.index();
                let local_buf = unsafe { bufs_ptr.get_mut(tid) };
                WORKER_SCRATCH.with(|cell| {
                    let mut scratch_guard = cell.borrow_mut();
                    let scratch = &mut *scratch_guard;
                    loop {
                        let cur = cursor.load(Ordering::Relaxed);
                        if cur >= n {
                            break;
                        }
                        let rem = n - cur;
                        let chunk = if cur < n_heavy {
                            1
                        } else if rem > 256 {
                            16
                        } else if rem > 96 {
                            8
                        } else if rem > 32 {
                            4
                        } else {
                            1
                        };
                        let pos = cursor.fetch_add(chunk, Ordering::Relaxed);
                        if pos >= n {
                            break;
                        }
                        let end = (pos + chunk).min(n);
                        for &idx in &exec_order[pos..end] {
                            let slot = unsafe { envs_ptr.get_mut(idx) };
                            let t0 = unsafe { t0_ptr.read_at(idx) };
                            let c0 = unsafe { c0_ptr.read_at(idx) };
                            let f0 = unsafe { f0_ptr.read_at(idx) };
                            let ext_i = slot_to_ext[idx];
                            let (t1, c1, f1) = match a1_layout {
                                P1Layout::None => (0, 0, 0),
                                P1Layout::Compact => {
                                    if ext_i != usize::MAX {
                                        unsafe { (t1_ptr.read_at(ext_i), c1_ptr.read_at(ext_i), f1_ptr.read_at(ext_i)) }
                                    } else {
                                        (0, 0, 0)
                                    }
                                }
                                P1Layout::Full => unsafe { (t1_ptr.read_at(idx), c1_ptr.read_at(idx), f1_ptr.read_at(idx)) },
                            };

                            let (r0, done, cur_round, win_code, work) = slot.step_slot_spatial(
                                (t0, c0, f0),
                                (t1, c1, f1),
                                modes[idx],
                                frame_skip,
                                max_ticks,
                                shaping,
                                cfg,
                                map_pool,
                                scratch,
                            );

                            local_buf.push(ScalarOut {
                                idx,
                                map_idx: slot.map_idx as i64,
                                r0,
                                cur_round,
                                win_code,
                                work,
                                done,
                            });

                            let cache = &map_pool[slot.map_idx].cache;
                            let o0_row = unsafe { o0_ptr.slice_mut(idx * V4_OBS_DIM, V4_OBS_DIM) };
                            let tm0_row = unsafe { tm0_ptr.slice_mut(idx * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                            let cb0_opt = if has_cb0 {
                                Some(unsafe { cb0_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_spatial_player_masks(slot, 0, cache, tm0_row, cb0_opt);

                            match p1_out_layout {
                                P1Layout::None => extract_v4_pair_bf16(slot, cache, o0_row, None, false),
                                P1Layout::Compact => {
                                    if ext_i != usize::MAX {
                                        let o1_row = unsafe { o1_ptr.slice_mut(ext_i * p1_obs_cols, p1_obs_cols) };
                                        let tm1_row = unsafe { tm1_ptr.slice_mut(ext_i * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                                        let cb1_opt = if has_cb1 {
                                            Some(unsafe { cb1_ptr.slice_mut(ext_i * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                                        } else {
                                            None
                                        };
                                        write_spatial_player_masks(slot, 1, cache, tm1_row, cb1_opt);
                                        extract_v4_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact_global);
                                    } else {
                                        extract_v4_pair_bf16(slot, cache, o0_row, None, false);
                                    }
                                }
                                P1Layout::Full => {
                                    let tm1_row = unsafe { tm1_ptr.slice_mut(idx * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                                    if ext_i != usize::MAX {
                                        let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_obs_cols, p1_obs_cols) };
                                        let cb1_opt = if has_cb1 {
                                            Some(unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                                        } else {
                                            None
                                        };
                                        write_spatial_player_masks(slot, 1, cache, tm1_row, cb1_opt);
                                        extract_v4_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact_global);
                                    } else {
                                        extract_v4_pair_bf16(slot, cache, o0_row, None, false);
                                        tm1_row.fill(false);
                                        tm1_row[0] = true;
                                        if has_cb1 {
                                            unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) }.fill(0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });
        });

        let mut done_count = 0usize;
        for buf in &mut self.scalar_bufs {
            for s in buf.drain(..) {
                unsafe {
                    *self.last_work.get_unchecked_mut(s.idx) = s.work;
                    r0_ptr.write_at(s.idx, s.r0);
                    done_ptr.write_at(s.idx, if s.done { 1.0 } else { 0.0 });
                    rnd_ptr.write_at(s.idx, s.cur_round);
                    win_ptr.write_at(s.idx, s.win_code);
                    if has_map_ids {
                        map_id_ptr.write_at(s.idx, s.map_idx);
                    }
                }
                done_count += usize::from(s.done);
            }
        }
        Ok(done_count)
    }

    /// Queries `GreedyExploiterBot` (or `ProFarmBot` / `GrandmasterDfaBot` when requested) on P0 of every env
    /// and maps its chosen action into exact legal `(action_type, coarse_cell, fine_sub, fine_mask_u64)`
    /// tuples for 60-second v4 Spatial DAgger-KL warmup!
    #[pyo3(signature = (use_profarm=false, use_grandmaster=false))]
    pub fn expert_greedy_spatial_actions<'py>(
        &mut self,
        py: Python<'py>,
        use_profarm: bool,
        use_grandmaster: bool,
    ) -> (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<u64>>,
    ) {
        let map_pool = &self.map_pool;
        let out: Vec<(i64, i64, i64, u64)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(idx, slot)| {
                    let cache = &map_pool[slot.map_idx].cache;
                    let mut tmask = [false; SPATIAL_NUM_TYPES];
                    write_spatial_player_masks(slot, 0, cache, &mut tmask, None);
                    let mut raw_acts = Vec::with_capacity(4);
                    if use_grandmaster {
                        let mut bot = GrandmasterDfaBot::new_with_seed((idx as u64).wrapping_add(slot.rng_state));
                        bot.decide_into(&slot.state, 0, &mut raw_acts);
                    } else if use_profarm {
                        let mut bot = ProFarmBot::new();
                        bot.decide_into(&slot.state, 0, &mut raw_acts);
                    } else {
                        let mut bot = GreedyExploiterBot::new_with_seed((idx as u64).wrapping_add(slot.rng_state));
                        bot.decide_into(&slot.state, 0, &mut raw_acts);
                    }
                    let live = slot.live_coarse[0].as_ref().unwrap();
                    map_bot_actions_to_spatial(&slot.state, 0, &raw_acts, &tmask, &live.coarse)
                })
                .collect()
        });
        let mut at = Vec::with_capacity(out.len());
        let mut ac = Vec::with_capacity(out.len());
        let mut af = Vec::with_capacity(out.len());
        let mut fm = Vec::with_capacity(out.len());
        for (t, c, f, m) in out {
            at.push(t);
            ac.push(c);
            af.push(f);
            fm.push(m);
        }
        (
            PyArray1::from_vec(py, at),
            PyArray1::from_vec(py, ac),
            PyArray1::from_vec(py, af),
            PyArray1::from_vec(py, fm),
        )
    }

    /// Runs a single full match for a v4 Spatial policy against a scripted opponent and writes a JSON replay.
    /// `policy_fn(obs_f32_802, type_mask_45, coarse_bits_3x19, fine_lookup_fn) -> (type_id, coarse_id, fine_id)`.
    #[pyo3(signature = (policy_fn, opponent_mode, out_path, start_round=1, sample_hz=3.33, map_index=0))]
    pub fn export_spatial_eval_replay(
        &self,
        py: Python<'_>,
        policy_fn: PyObject,
        opponent_mode: u8,
        out_path: String,
        start_round: u32,
        sample_hz: f32,
        map_index: usize,
    ) -> PyResult<(u32, i32, i32, String)> {
        let entry = &self.map_pool[map_index % self.map_pool.len()];
        let mut st = MatchState::new_at_round(self.config.clone(), entry.map.clone(), start_round);
        let mut opp: OpponentKind = match opponent_mode {
            1 => OpponentKind::ScriptedMacro(DfaStandardBot::new(false)),
            2 => OpponentKind::ScriptedAgro(DfaStandardBot::new(true)),
            5 => OpponentKind::ScriptedProFarm(ProFarmBot::new()),
            6 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmIce, true)),
            7 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::TackFarmWiz, true)),
            8 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoatFarmWiz, true)),
            9 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaFarmMortar, true)),
            11 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::CobraBombMortar, true)),
            12 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliFarmIce, true)),
            13 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::BoomerFarmSub, true)),
            14 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::NinjaIceVillage, true)),
            15 => OpponentKind::ScriptedMeta(MetaLoadoutBot::new(MetaLoadout::HeliIceVillage, true)),
            17 => OpponentKind::ScriptedFarmAllOut(FarmAllOutBot::new()),
            19 => OpponentKind::ScriptedGreedy(GreedyExploiterBot::new()),
            21 => OpponentKind::ScriptedGrandmaster(GrandmasterDfaBot::new()),
            _ => OpponentKind::ScriptedProFarm(ProFarmBot::new()),
        };
        let opp_name = match &opp {
            OpponentKind::ScriptedMacro(_) => "MacroBot",
            OpponentKind::ScriptedAgro(_) => "AgroBot",
            OpponentKind::ScriptedProFarm(_) => "ProFarmBot",
            OpponentKind::ScriptedFarmAllOut(_) => "FarmAllOutBot",
            OpponentKind::ScriptedGreedy(_) => "GreedyExploiterBot",
            OpponentKind::ScriptedGrandmaster(_) => "GrandmasterDfaBot",
            OpponentKind::ScriptedMeta(b) => b.name(),
            OpponentKind::ExternalPolicy => "External",
        };
        let mut replay = ReplayFile::new(&st, sample_hz, "SpatialRL", opp_name);
        let sample_every = ((TICK_HZ / sample_hz.max(0.5)).round() as u64).max(1);
        let mut bot_buf = Vec::with_capacity(8);
        let mut ticks_since_act = self.frame_skip;
        let mut mc = PlayerMaskCache::empty();
        let mut live = entry.map.spatial_grid.compute_live_masks(&st.players[0].towers, &self.config.towers);
        let mut sp_ver = st.players[0].towers_version;

        replay.push_frame(&st);
        while !st.is_done() && st.tick < self.max_ticks {
            let mut p0_buf = [Action::Noop; 2];
            let mut p0_len = 0usize;
            if ticks_since_act >= self.frame_skip {
                ticks_since_act = 0;
                if st.players[0].towers_version != sp_ver {
                    entry.map.spatial_grid.update_live_masks_into(&st.players[0].towers, &self.config.towers, &mut live);
                    sp_ver = st.players[0].towers_version;
                }
                let mut obs = vec![0.0_f32; V4_OBS_DIM];
                extract_observation_into(&st, 0, &mut obs[..OBS_DIM]);
                obs[OBS_DIM..V4_OBS_DIM].copy_from_slice(&entry.cache.v3_tail_f32[..V3_MAP_SCALAR_DIM]);
                let mut tmask = vec![false; SPATIAL_NUM_TYPES];
                compute_spatial_type_mask_into(&st, 0, &entry.cache, &mut mc, &live.coarse, &mut tmask);
                let mut cflat = Vec::with_capacity(3 * SPATIAL_WORDS);
                for k in 0..3 {
                    cflat.extend_from_slice(&live.coarse[k]);
                }
                let mut fflat = Vec::with_capacity(3 * SPATIAL_CELLS);
                for k in 0..3 {
                    fflat.extend_from_slice(&live.fine[k]);
                }
                let (at, ac, af): (usize, usize, usize) = policy_fn
                    .call1(
                        py,
                        (
                            PyArray1::from_vec(py, obs),
                            PyArray1::from_vec(py, tmask),
                            PyArray1::from_vec(py, cflat).reshape([3, SPATIAL_WORDS]).unwrap(),
                            PyArray1::from_vec(py, fflat).reshape([3, SPATIAL_CELLS]).unwrap(),
                        ),
                    )?
                    .extract(py)?;
                let act = decode_spatial_action(&st, 0, at, ac, af, &entry.cache, Some(&mut mc));
                if !matches!(act, Action::Noop) {
                    p0_buf[0] = act;
                    p0_len = 1;
                    if let Action::Upgrade { tower_id, path: 0 } = act {
                        if let Some(t) = st.players[0].towers.iter().find(|t| t.id == tower_id) {
                            if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                                p0_buf[1] = Action::SetTarget { tower_id, mode: TargetMode::Last };
                                p0_len = 2;
                            }
                        }
                    }
                }
                match &mut opp {
                    OpponentKind::ScriptedMacro(b) | OpponentKind::ScriptedAgro(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ScriptedProFarm(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ScriptedFarmAllOut(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ScriptedGreedy(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ScriptedGrandmaster(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ScriptedMeta(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ExternalPolicy => bot_buf.clear(),
                }
                st.step(&p0_buf[..p0_len], &bot_buf);
            } else {
                st.step(&[], &[]);
            }
            ticks_since_act += 1;
            if st.tick % sample_every == 0 {
                replay.push_frame(&st);
            }
        }
        replay.winner = st.winner;
        replay.push_frame(&st);
        replay
            .save_json(&out_path)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
        Ok((st.round, st.players[0].lives, st.players[1].lives, format!("{:?}", st.winner)))
    }
}

#[inline]
fn any_u64_set(words: &[u64; SPATIAL_WORDS]) -> bool {
    let mut acc = 0u64;
    for &w in words {
        acc |= w;
    }
    acc != 0
}

impl EnvSlot {
    #[inline]
    fn ensure_spatial_fresh(&mut self, player_idx: usize) {
        let ver = self.state.players[player_idx].towers_version;
        if self.live_coarse[player_idx].is_some() && self.spatial_ver[player_idx] == ver {
            return;
        }
        self.spatial_ver[player_idx] = ver;
        let sg = &self.state.map.spatial_grid;
        let towers = &self.state.players[player_idx].towers;
        let tcfg = &self.state.config.towers;
        if let Some(live) = self.live_coarse[player_idx].as_mut() {
            sg.update_coarse_masks_into(towers, tcfg, live);
        } else {
            self.live_coarse[player_idx] = Some(sg.compute_coarse_masks(towers, tcfg));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_slot_spatial(
        &mut self,
        a0: (i64, i64, i64),
        a1: (i64, i64, i64),
        mode: u8,
        frame_skip: usize,
        max_ticks: u64,
        shaping: f32,
        cfg: &GameConfig,
        map_pool: &[MapEntry],
        scratch: &mut SpatialScratch,
    ) -> (f32, bool, i32, i32, u16) {
        let cache = &map_pool[self.map_idx].cache;
        let act0 = decode_spatial_action(
            &self.state,
            0,
            a0.0.max(0) as usize,
            a0.1.max(0) as usize,
            a0.2.max(0) as usize,
            cache,
            Some(&mut self.mask_cache[0]),
        );
        let mut p0_buf = [Action::Noop; 2];
        let mut p0_len = 0usize;
        if !matches!(act0, Action::Noop) {
            p0_buf[0] = act0;
            p0_len = 1;
        }
        if let Action::Upgrade { tower_id, path: 0 } = act0 {
            if let Some(t) = self.state.players[0].towers.iter().find(|t| t.id == tower_id) {
                if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                    p0_buf[p0_len] = Action::SetTarget { tower_id, mode: TargetMode::Last };
                    p0_len += 1;
                }
            }
        }

        let mut p1_ext_buf = [Action::Noop; 2];
        let mut p1_ext_len = 0usize;
        let is_external = matches!(self.opponent, OpponentKind::ExternalPolicy);
        if is_external {
            let act1 = decode_spatial_action(
                &self.state,
                1,
                a1.0.max(0) as usize,
                a1.1.max(0) as usize,
                a1.2.max(0) as usize,
                cache,
                Some(&mut self.mask_cache[1]),
            );
            if !matches!(act1, Action::Noop) {
                p1_ext_buf[0] = act1;
                p1_ext_len = 1;
            }
            if let Action::Upgrade { tower_id, path: 0 } = act1 {
                if let Some(t) = self.state.players[1].towers.iter().find(|t| t.id == tower_id) {
                    if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                        p1_ext_buf[p1_ext_len] = Action::SetTarget { tower_id, mode: TargetMode::Last };
                        p1_ext_len += 1;
                    }
                }
            }
        }

        for t in 0..frame_skip {
            if self.state.is_done() || self.state.tick >= max_ticks {
                break;
            }
            if t == 0 {
                if is_external {
                    self.state.step_with_scratch(&p0_buf[..p0_len], &p1_ext_buf[..p1_ext_len], scratch);
                } else {
                    match &mut self.opponent {
                        OpponentKind::ScriptedMacro(bot) | OpponentKind::ScriptedAgro(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedProFarm(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedFarmAllOut(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedGreedy(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedGrandmaster(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedMeta(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ExternalPolicy => {}
                    }
                    self.state.step_with_scratch(&p0_buf[..p0_len], &self.bot_act_buf, scratch);
                }
            } else {
                self.state.step_with_scratch(&[], &[], scratch);
            }
        }

        let timed_out = self.state.tick >= max_ticks && !self.state.is_done();
        let done = self.state.is_done() || timed_out;
        let cur_round = self.state.round;
        let mut r0 = 0.0_f32;
        if shaping > 0.0 {
            let dr = cur_round.saturating_sub(self.prev_round) as f32;
            r0 += shaping * (dr * 0.05);
        }
        self.prev_round = cur_round;

        let mut win_code = 0i32;
        let work: u16;
        if done {
            match self.state.winner.unwrap_or(Winner::Draw) {
                Winner::Player0 => { r0 += 10.0; win_code = 1; }
                Winner::Player1 => { r0 -= 10.0; win_code = -1; }
                Winner::Draw => {}
            }
            self.reset_in_place(cfg, map_pool, mode, self.start_round, true);
            work = if self.start_round >= 17 { 32 } else if self.start_round >= 11 { 16 } else { 0 };
        } else {
            let p0s = &self.state.players[0];
            let p1s = &self.state.players[1];
            let b0 = p0s.bloons.len();
            let p0 = p0s.projectiles.len();
            let b1 = p1s.bloons.len();
            let p1 = p1s.projectiles.len();
            let t_cnt = p0s.towers.len() + p1s.towers.len();
            let mut extra_t = 0usize;
            for t in &p0s.towers {
                if !matches!(
                    t.kind,
                    TowerKind::DartMonkey | TowerKind::BananaFarm | TowerKind::MonkeyAce
                ) {
                    extra_t += 1;
                }
            }
            for t in &p1s.towers {
                if !matches!(
                    t.kind,
                    TowerKind::DartMonkey | TowerKind::BananaFarm | TowerKind::MonkeyAce
                ) {
                    extra_t += 1;
                }
            }
            let bot_w = match self.opponent {
                OpponentKind::ScriptedMeta(_) => 24,
                OpponentKind::ScriptedProFarm(_)
                | OpponentKind::ScriptedFarmAllOut(_)
                | OpponentKind::ScriptedGreedy(_)
                | OpponentKind::ScriptedGrandmaster(_) => 12,
                OpponentKind::ScriptedMacro(_) | OpponentKind::ScriptedAgro(_) => 6,
                OpponentKind::ExternalPolicy => 0,
            };
            let w_val = (b0 + b1)
                + ((p0 + p1) << 1)
                + ((b0 * p0 + b1 * p1) >> 4)
                + (t_cnt << 1)
                + (extra_t << 2)
                + bot_w;
            work = w_val.min(u16::MAX as usize) as u16;
        }
        (r0, done, cur_round as i32, win_code, work)
    }
}

#[inline]
fn decode_spatial_action(
    state: &MatchState,
    player_idx: usize,
    action_type: usize,
    coarse: usize,
    fine: usize,
    cache: &StaticPlacementCache,
    mask_cache: Option<&mut PlayerMaskCache>,
) -> Action {
    match action_type {
        0 => Action::Noop,
        1..=3 => {
            let c = coarse.min(SPATIAL_CELLS - 1);
            let f = fine.min(SPATIAL_FINE_CELLS - 1);
            let [x, y] = state.map.spatial_grid.cell_sub_to_xy(c, f);
            let kind = match action_type {
                1 => TowerKind::DartMonkey,
                2 => TowerKind::BananaFarm,
                _ => TowerKind::MonkeyAce,
            };
            Action::Place { kind, x, y }
        }
        4..=44 => decode_action_cached(state, player_idx, action_type + 18, cache, mask_cache),
        _ => Action::Noop,
    }
}

#[inline]
fn compute_spatial_type_mask_into(
    state: &MatchState,
    player_idx: usize,
    static_cache: &StaticPlacementCache,
    mc: &mut PlayerMaskCache,
    coarse: &[[u64; SPATIAL_WORDS]; 3],
    mask: &mut [bool],
) {
    debug_assert!(mask.len() >= SPATIAL_NUM_TYPES);
    mask[..SPATIAL_NUM_TYPES].fill(false);
    mask[0] = true;

    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    let cash_eps = p.cash + 1e-4;
    if p.towers.len() < 24 {
        if cash_eps >= tcfg.dart_monkey.base_cost && any_u64_set(&coarse[0]) {
            mask[1] = true;
        }
        if cash_eps >= tcfg.banana_farm.base_cost && any_u64_set(&coarse[1]) {
            mask[2] = true;
        }
        if cash_eps >= tcfg.monkey_ace.base_cost && any_u64_set(&coarse[2]) {
            mask[3] = true;
        }
    }

    mc.ensure_upg_fresh(state, player_idx);
    let flags = mc.tower_flags;
    for i in 0..6 {
        mask[4 + i] = cash_eps >= mc.min_upg_cost[i];
    }
    mask[10] = (flags & TF_HAS_FARM) != 0;
    mask[11] = (flags & TF_HAS_DART) != 0;
    mask[43] = (flags & TF_HAS_ACE) != 0;
    mask[44] = (flags & TF_HAS_TARGET_DART) != 0 && p.target_toggle_cd_s <= 0.0;

    if (flags & (TF_HAS_BANK | TF_HAS_ACE | TF_HAS_SMFC | TF_HAS_GZ)) != 0 {
        for t in &p.towers {
            match t.kind {
                TowerKind::BananaFarm if t.is_bank() && t.bank_balance > 0.0 => mask[12] = true,
                TowerKind::MonkeyAce => {
                    if t.ace_path_cd_s <= 0.0 { mask[13] = true; }
                    if t.path2 == 4 && t.ability_cooldown <= 0.0 { mask[15] = true; }
                }
                TowerKind::DartMonkey if t.path2 == 4 && t.ability_cooldown <= 0.0 => mask[14] = true,
                _ => {}
            }
        }
    }

    let in_pregame = state.pregame_remaining_s > 0.0;
    mask[16] = !in_pregame && p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0;
    mask[17] = !in_pregame && state.round >= 2 && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0;

    let opp = &state.players[1 - player_idx];
    if !in_pregame && opp.incoming_sends.len() < btdb_sim::state::MAX_SEND_QUEUE {
        let mut avail = static_cache.sends_for_round(state.round);
        let costs = &static_cache.send_costs;
        if !p.has_active_send_cooldown() {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    unsafe { *mask.get_unchecked_mut(18 + i) = true; }
                }
            }
        } else {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if p.send_cooldowns[i] <= 0.0 && cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    unsafe { *mask.get_unchecked_mut(18 + i) = true; }
                }
            }
        }
    }

    let can_spikes = !in_pregame && p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0;
    mask[41] = can_spikes;
    mask[42] = can_spikes;
}

#[inline]
fn write_spatial_player_masks(
    slot: &mut EnvSlot,
    player_idx: usize,
    cache: &StaticPlacementCache,
    type_mask_out: &mut [bool],
    coarse_bits_out: Option<&mut [u64]>,
) {
    slot.ensure_spatial_fresh(player_idx);
    let live = slot.live_coarse[player_idx].as_ref().unwrap();
    compute_spatial_type_mask_into(
        &slot.state,
        player_idx,
        cache,
        &mut slot.mask_cache[player_idx],
        &live.coarse,
        type_mask_out,
    );
    if let Some(cb_out) = coarse_bits_out {
        for k in 0..3 {
            cb_out[k * SPATIAL_WORDS..(k + 1) * SPATIAL_WORDS]
                .copy_from_slice(&live.coarse[k]);
        }
    }
}

#[inline]
fn extract_v4_pair_bf16(
    slot: &mut EnvSlot,
    cache: &StaticPlacementCache,
    o0_row: &mut [u16],
    o1_row: Option<&mut [u16]>,
    p1_compact_global: bool,
) {
    extract_p0_obs_bf16_skip_towers(slot, &mut o0_row[..OBS_DIM]);
    o0_row[OBS_DIM..V4_OBS_DIM].copy_from_slice(&cache.v3_tail_bf16[..V3_MAP_SCALAR_DIM]);

    if let Some(o1) = o1_row {
        extract_global_scalars_p1_from_p0_bf16(
            &slot.state,
            &o0_row[..GLOBAL_FEAT_DIM],
            &mut o1[..GLOBAL_FEAT_DIM],
        );
        if !p1_compact_global {
            let b0 = GLOBAL_FEAT_DIM;
            let b1 = b0 + btdb_sim::obs::BLOON_HIST_DIM;
            let t0 = b1 + btdb_sim::obs::BLOON_HIST_DIM;
            let t1 = t0 + btdb_sim::obs::PLAYER_TOWERS_DIM;
            o1[b0..b1].copy_from_slice(&o0_row[b1..t0]);
            o1[b1..t0].copy_from_slice(&o0_row[b0..b1]);
            o1[t0..t1].copy_from_slice(&o0_row[t1..OBS_DIM]);
            o1[t1..OBS_DIM].copy_from_slice(&o0_row[t0..t1]);
            o1[OBS_DIM..V4_OBS_DIM].copy_from_slice(&cache.v3_tail_bf16[..V3_MAP_SCALAR_DIM]);
        }
    }
}

fn map_bot_actions_to_spatial(
    state: &MatchState,
    player_idx: usize,
    raw_acts: &[Action],
    tmask: &[bool; SPATIAL_NUM_TYPES],
    coarse: &[[u64; SPATIAL_WORDS]; 3],
) -> (i64, i64, i64, u64) {
    let p = &state.players[player_idx];
    let sg = &state.map.spatial_grid;
    for &act in raw_acts {
        match act {
            Action::Noop => {}
            Action::Place { kind, x, y } => {
                let (atype, slot) = match kind {
                    TowerKind::DartMonkey => (1usize, 0usize),
                    TowerKind::BananaFarm => (2usize, 1usize),
                    TowerKind::MonkeyAce => (3usize, 2usize),
                    _ => continue,
                };
                if tmask[atype] {
                    if let Some((c, f, fm)) = sg.nearest_legal_cell_sub_coarse(
                        slot,
                        x,
                        y,
                        &coarse[slot],
                        &p.towers,
                        &state.config.towers,
                    ) {
                        if (fm & (1u64 << f)) != 0 {
                            return (atype as i64, c as i64, f as i64, fm);
                        }
                    }
                }
            }
            Action::Upgrade { tower_id, path } => {
                if let Some(t) = p.towers.iter().find(|t| t.id == tower_id) {
                    let id = match (t.kind, path) {
                        (TowerKind::DartMonkey, 0) => 4,
                        (TowerKind::DartMonkey, _) => 5,
                        (TowerKind::BananaFarm, 0) => 6,
                        (TowerKind::BananaFarm, _) => 7,
                        (TowerKind::MonkeyAce, 0) => 8,
                        (TowerKind::MonkeyAce, _) => 9,
                        _ => continue,
                    };
                    if tmask[id] { return (id as i64, 0, 0, 0); }
                }
            }
            Action::Sell { tower_id } => {
                if let Some(t) = p.towers.iter().find(|t| t.id == tower_id) {
                    let id = match t.kind {
                        TowerKind::BananaFarm => 10,
                        TowerKind::DartMonkey => 11,
                        TowerKind::MonkeyAce => 43,
                        _ => continue,
                    };
                    if tmask[id] { return (id as i64, 0, 0, 0); }
                }
            }
            Action::CollectBank { .. } if tmask[12] => return (12, 0, 0, 0),
            Action::SetAcePath { .. } if tmask[13] => return (13, 0, 0, 0),
            Action::ActivateAbility { tower_id } => {
                if let Some(t) = p.towers.iter().find(|t| t.id == tower_id) {
                    let id = if t.kind == TowerKind::DartMonkey { 14 } else { 15 };
                    if tmask[id] { return (id as i64, 0, 0, 0); }
                }
            }
            Action::TowerBoost if tmask[16] => return (16, 0, 0, 0),
            Action::BloonBoost if tmask[17] => return (17, 0, 0, 0),
            Action::SendBloon { send_idx } => {
                let id = 18 + send_idx;
                if id <= 40 && tmask[id] { return (id as i64, 0, 0, 0); }
            }
            Action::PlaceSpikes { track_frac } => {
                let id = if track_frac >= 0.80 { 41 } else { 42 };
                if tmask[id] { return (id as i64, 0, 0, 0); }
            }
            Action::SetTarget { tower_id, mode } => {
                if tmask[44]
                    && p.towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 < 4 && (t.path1 >= 2 || t.path2 >= 2))
                        .max_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
                        .map(|t| t.id == tower_id && t.target_mode != mode)
                        .unwrap_or(false)
                {
                    return (44, 0, 0, 0);
                }
            }
            _ => {}
        }
    }
    (0, 0, 0, 0)
}

fn map_profarm_actions_to_discrete(
    state: &MatchState,
    player_idx: usize,
    raw_acts: &[Action],
    mask: &[bool; NUM_ACTIONS],
    zones: &TacticalZones,
) -> usize {
    let p = &state.players[player_idx];
    for &act in raw_acts {
        let mapped: Option<usize> = match act {
            Action::Noop => None,
            Action::Place { kind: TowerKind::DartMonkey, x, y } => (0..16)
                .filter(|&i| mask[1 + i])
                .min_by(|&a, &b| {
                    let da = (zones.dart_zones[a][0] - x).powi(2) + (zones.dart_zones[a][1] - y).powi(2);
                    let db = (zones.dart_zones[b][0] - x).powi(2) + (zones.dart_zones[b][1] - y).powi(2);
                    da.total_cmp(&db)
                })
                .map(|i| 1 + i),
            Action::Place { kind: TowerKind::BananaFarm, .. } => {
                if mask[17] { Some(17) } else { None }
            }
            Action::Place { kind: TowerKind::MonkeyAce, x, y } => (0..4)
                .filter(|&i| mask[18 + i])
                .min_by(|&a, &b| {
                    let da = (zones.ace_zones[a][0] - x).powi(2) + (zones.ace_zones[a][1] - y).powi(2);
                    let db = (zones.ace_zones[b][0] - x).powi(2) + (zones.ace_zones[b][1] - y).powi(2);
                    da.total_cmp(&db)
                })
                .map(|i| 18 + i),
            Action::Place { .. } => None,
            Action::Upgrade { tower_id, path } => p
                .towers
                .iter()
                .find(|t| t.id == tower_id)
                .and_then(|t| {
                    let id = match (t.kind, path) {
                        (TowerKind::DartMonkey, 0) => 22,
                        (TowerKind::DartMonkey, _) => 23,
                        (TowerKind::BananaFarm, 0) => 24,
                        (TowerKind::BananaFarm, _) => 25,
                        (TowerKind::MonkeyAce, 0) => 26,
                        (TowerKind::MonkeyAce, _) => 27,
                        _ => return None,
                    };
                    if mask[id] { Some(id) } else { None }
                }),
            Action::Sell { tower_id } => p
                .towers
                .iter()
                .find(|t| t.id == tower_id)
                .and_then(|t| {
                    let id = match t.kind {
                        TowerKind::BananaFarm => 28,
                        TowerKind::DartMonkey => 29,
                        TowerKind::MonkeyAce => 61,
                        _ => return None,
                    };
                    if mask[id] { Some(id) } else { None }
                }),
            Action::CollectBank { .. } => if mask[30] { Some(30) } else { None },
            Action::SetAcePath { .. } => if mask[31] { Some(31) } else { None },
            Action::ActivateAbility { tower_id } => p
                .towers
                .iter()
                .find(|t| t.id == tower_id)
                .and_then(|t| {
                    let id = if t.kind == TowerKind::DartMonkey { 32 } else { 33 };
                    if mask[id] { Some(id) } else { None }
                }),
            Action::TowerBoost => if mask[34] { Some(34) } else { None },
            Action::BloonBoost => if mask[35] { Some(35) } else { None },
            Action::SendBloon { send_idx } => {
                let id = 36 + send_idx;
                if id <= 58 && mask[id] { Some(id) } else { None }
            }
            Action::PlaceSpikes { track_frac } => {
                let id = if track_frac >= 0.80 { 59 } else { 60 };
                if mask[id] { Some(id) } else { None }
            }
            Action::SetTarget { tower_id, mode } => {
                // Only emit ToggleTarget (action 62) if the primary Juggernaut/Spike-o-pult needs a different target mode
                let primary_id = p
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::DartMonkey)
                    .max_by_key(|t| (t.path1 >= 3, t.path1, t.path2, t.id))
                    .map(|t| t.id);
                if mask[62]
                    && primary_id == Some(tower_id)
                    && p.towers.iter().any(|t| t.id == tower_id && t.target_mode != mode)
                {
                    Some(62)
                } else {
                    None
                }
            }
        };
        if let Some(id) = mapped {
            return id;
        }
    }
    0
}

/// Computes deterministic Rust tactical zones & v3 geometric descriptors for any map `.toml`.
/// Used by `btdb_live/` so live click coordinates & zone features are 100% identical to Rust training!
#[pyfunction]
#[pyo3(signature = (toml_path, data_dir="data", legacy_offside=false))]
fn get_map_zones<'py>(
    py: Python<'py>,
    toml_path: String,
    data_dir: &str,
    legacy_offside: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = GameConfig::load_from_dir(PathBuf::from(data_dir))
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
    let mcfg = MapConfig::load_from_file(&toml_path)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
    let dart_r = cfg.towers.dart_monkey.footprint_radius;
    let ace_r = cfg.towers.monkey_ace.footprint_radius;
    let farm_r = cfg.towers.banana_farm.footprint_radius;
    let map = BattleMap::from_config_with_radii(&mcfg, dart_r, ace_r, farm_r);
    let zones = if legacy_offside {
        map.compute_offside_legacy_zones(dart_r, ace_r, farm_r)
    } else {
        map.tactical_zones.clone()
    };

    let red_spd = cfg.bloons.red_speed_px_per_s.max(1.0);
    let ai_rbs = map.ai_rbs(red_spd);
    let sent_rbs = map.sent_rbs(red_spd);
    let map_scalars: Vec<f32> = vec![
        (ai_rbs / 25.0).clamp(0.0, 2.0),
        (sent_rbs / 25.0).clamp(0.0, 2.0),
        (map.num_ai_lanes() as f32 * 0.25).clamp(0.0, 2.0),
        map.water_frac.clamp(0.0, 1.0),
        (zones.max_farm_slots as f32 / 16.0).clamp(0.0, 1.0),
        if map.same_paths { 1.0 } else { 0.0 },
    ];

    let dart_flat: Vec<f32> = zones.dart_zones.iter().flat_map(|p| *p).collect();
    let ace_flat: Vec<f32> = zones.ace_zones.iter().flat_map(|p| *p).collect();
    let farm_flat: Vec<f32> = zones.farm_slots.iter().flat_map(|p| *p).collect();
    let zf_flat: Vec<f32> = zones.zone_feats.iter().flat_map(|r| *r).collect();

    let ai_paths_py: Vec<Bound<'py, PyArray2<f32>>> = map
        .ai_paths
        .iter()
        .map(|p| {
            let n = p.waypoints.len();
            let flat: Vec<f32> = p.waypoints.iter().flat_map(|w| *w).collect();
            PyArray1::from_vec(py, flat).reshape([n, 2]).unwrap()
        })
        .collect();
    let sent_paths_py: Vec<Bound<'py, PyArray2<f32>>> = map
        .sent_paths
        .iter()
        .map(|p| {
            let n = p.waypoints.len();
            let flat: Vec<f32> = p.waypoints.iter().flat_map(|w| *w).collect();
            PyArray1::from_vec(py, flat).reshape([n, 2]).unwrap()
        })
        .collect();

    let d = PyDict::new(py);
    d.set_item("name", &map.name)?;
    d.set_item("slug", &map.slug)?;
    d.set_item("width", map.width)?;
    d.set_item("height", map.height)?;
    d.set_item("water_frac", map.water_frac)?;
    d.set_item("same_paths", map.same_paths)?;
    d.set_item("has_empirical_terrain", map.has_empirical_terrain)?;
    d.set_item("ai_rbs", ai_rbs)?;
    d.set_item("sent_rbs", sent_rbs)?;
    d.set_item("max_farm_slots", zones.max_farm_slots)?;
    d.set_item("dart_zones", PyArray1::from_vec(py, dart_flat).reshape([NUM_DART_ZONES, 2]).unwrap())?;
    d.set_item("dart_valid", PyArray1::from_slice(py, &zones.dart_valid))?;
    d.set_item("ace_zones", PyArray1::from_vec(py, ace_flat).reshape([NUM_ACE_ZONES, 2]).unwrap())?;
    d.set_item("ace_valid", PyArray1::from_slice(py, &zones.ace_valid))?;
    d.set_item("farm_slots", PyArray1::from_vec(py, farm_flat).reshape([NUM_FARM_SLOTS, 2]).unwrap())?;
    d.set_item("farm_valid", PyArray1::from_slice(py, &zones.farm_valid))?;
    d.set_item("zone_feats", PyArray1::from_vec(py, zf_flat).reshape([NUM_PLACE_ZONES, ZONE_FEAT_DIM]).unwrap())?;
    d.set_item("map_scalars", PyArray1::from_vec(py, map_scalars))?;
    d.set_item("ai_paths", ai_paths_py)?;
    d.set_item("sent_paths", sent_paths_py)?;
    Ok(d)
}

/// Zero-allocation O(T*B) counting-sort PackedSequence GRU plan builder in Rust (~0.05 ms vs 19 ms in Python!).
/// Directly builds global flat indices into `(T_c * M, ...)` in cuDNN PackedSequence order so PPO can gather
/// `(obs, mask, act, logp, adv, ret, val, map_ids)` ONCE with zero intermediate un-pack copies!
/// Returns `(num_segs, n_init, max_len)`.
#[pyfunction]
fn build_packed_gru_plan_into<'py>(
    done_cpu: PyReadonlyArray2<'py, bool>,
    mb_idx: PyReadonlyArray1<'py, i64>,
    mut flat_src_out: PyReadwriteArray1<'py, i64>,
    mut batch_sizes_out: PyReadwriteArray1<'py, i64>,
    mut init_src_out: PyReadwriteArray1<'py, i64>,
    mut init_dst_out: PyReadwriteArray1<'py, i64>,
) -> PyResult<(usize, usize, usize)> {
    let d_shape = done_cpu.shape();
    let t_c = d_shape[0];
    let m_total = d_shape[1];
    let mb_slice = mb_idx.as_slice()?;
    let b_len = mb_slice.len();
    let n_tok = t_c * b_len;
    if t_c == 0 || b_len == 0 {
        return Ok((0, 0, 0));
    }
    let done_slice = done_cpu.as_slice()?;
    let flat_out = flat_src_out.as_slice_mut()?;
    let bs_out = batch_sizes_out.as_slice_mut()?;
    let isrc_out = init_src_out.as_slice_mut()?;
    let idst_out = init_dst_out.as_slice_mut()?;
    if flat_out.len() < n_tok || bs_out.len() < t_c || isrc_out.len() < b_len || idst_out.len() < b_len {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "build_packed_gru_plan_into output buffer too small",
        ));
    }

    thread_local! {
        static PLAN_SEGS: RefCell<Vec<(u16, u32, u16, bool)>> = RefCell::new(Vec::with_capacity(8192));
        static PLAN_PREV: RefCell<Vec<u16>> = RefCell::new(Vec::with_capacity(8192));
    }

    PLAN_SEGS.with(|segs_cell| {
        PLAN_PREV.with(|prev_cell| {
            let mut segs = segs_cell.borrow_mut();
            let mut prev_t = prev_cell.borrow_mut();
            segs.clear();
            prev_t.clear();
            prev_t.resize(b_len, 0u16);

            let mut len_counts = vec![0usize; t_c + 1];

            // Scan row-by-row across t = 1..t_c so done_cpu[t * m_total + m] stays cache-friendly
            for t in 1..t_c {
                let row_off = t * m_total;
                for b in 0..b_len {
                    let m = unsafe { *mb_slice.get_unchecked(b) } as usize;
                    if unsafe { *done_slice.get_unchecked(row_off + m) } {
                        let p = unsafe { *prev_t.get_unchecked(b) } as usize;
                        let len = t - p;
                        let needs_init = p == 0 && !unsafe { *done_slice.get_unchecked(m) };
                        segs.push((len as u16, m as u32, p as u16, needs_init));
                        unsafe {
                            *len_counts.get_unchecked_mut(len) += 1;
                            *prev_t.get_unchecked_mut(b) = t as u16;
                        }
                    }
                }
            }
            for b in 0..b_len {
                let m = unsafe { *mb_slice.get_unchecked(b) } as usize;
                let p = unsafe { *prev_t.get_unchecked(b) } as usize;
                let len = t_c - p;
                let needs_init = p == 0 && !unsafe { *done_slice.get_unchecked(m) };
                segs.push((len as u16, m as u32, p as u16, needs_init));
                unsafe {
                    *len_counts.get_unchecked_mut(len) += 1;
                }
            }

            // Descending length bucket offsets + batch_sizes + step_offsets
            let mut bucket_off = vec![0usize; t_c + 1];
            let mut max_len = 0usize;
            let mut running = 0usize;
            for len in (1..=t_c).rev() {
                let c = len_counts[len];
                if c > 0 && max_len == 0 {
                    max_len = len;
                }
                bucket_off[len] = running;
                running += c;
                if len <= max_len {
                    bs_out[len - 1] = running as i64;
                }
            }
            let num_segs = running;

            let mut step_off = vec![0usize; max_len];
            let mut acc = 0usize;
            for l in 0..max_len {
                step_off[l] = acc;
                acc += bs_out[l] as usize;
            }

            let mut n_init = 0usize;
            for &(len_u16, m_u32, start_u16, needs_init) in segs.iter() {
                let len = len_u16 as usize;
                let m = m_u32 as usize;
                let start = start_u16 as usize;
                let s = unsafe {
                    let bo = bucket_off.get_unchecked_mut(len);
                    let cur = *bo;
                    *bo = cur + 1;
                    cur
                };
                if needs_init {
                    unsafe {
                        *idst_out.get_unchecked_mut(n_init) = s as i64;
                        *isrc_out.get_unchecked_mut(n_init) = m as i64;
                    }
                    n_init += 1;
                }
                let mut src_idx = (start * m_total + m) as i64;
                let stride = m_total as i64;
                for l in 0..len {
                    let dst = unsafe { *step_off.get_unchecked(l) } + s;
                    unsafe {
                        *flat_out.get_unchecked_mut(dst) = src_idx;
                    }
                    src_idx += stride;
                }
            }

            Ok((num_segs, n_init, max_len))
        })
    })
}

#[pymodule]
fn btdb_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecOffsideEnv>()?;
    m.add_function(wrap_pyfunction!(get_map_zones, m)?)?;
    m.add_function(wrap_pyfunction!(build_packed_gru_plan_into, m)?)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("V3_OBS_DIM", V3_OBS_DIM)?;
    m.add("V4_OBS_DIM", V4_OBS_DIM)?;
    m.add("V3_MAP_SCALAR_DIM", V3_MAP_SCALAR_DIM)?;
    m.add("V3_ZONE_COUNT", V3_ZONE_COUNT)?;
    m.add("V3_ZONE_FEAT_DIM", V3_ZONE_FEAT_DIM)?;
    m.add("V3_ZONES_DIM", V3_ZONES_DIM)?;
    m.add("V3_P1_COMPACT_DIM", V3_P1_COMPACT_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("SPATIAL_NUM_TYPES", SPATIAL_NUM_TYPES)?;
    m.add("SPATIAL_W", SPATIAL_W)?;
    m.add("SPATIAL_H", SPATIAL_H)?;
    m.add("SPATIAL_CELLS", SPATIAL_CELLS)?;
    m.add("SPATIAL_WORDS", SPATIAL_WORDS)?;
    m.add("SPATIAL_FINE_W", SPATIAL_FINE_W)?;
    m.add("SPATIAL_FINE_H", SPATIAL_FINE_H)?;
    m.add("SPATIAL_FINE_CELLS", SPATIAL_FINE_CELLS)?;
    m.add("SPATIAL_FEAT_DIM", SPATIAL_FEAT_DIM)?;
    Ok(())
}
