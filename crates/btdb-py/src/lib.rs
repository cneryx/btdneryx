use btdb_sim::bots::{
    find_best_spot, Bot, DfaReferenceBot, DfaStandardBot, FarmAllOutBot, GrandmasterDfaBot,
    GreedyExploiterBot, MetaLoadout, MetaLoadoutBot, ProFarmBot, R13AllOutPunisherBot,
};
use btdb_sim::obs::f32_slice_to_bf16;
use btdb_sim::{
    apply_v5_rl_toggle_cooldowns, build_v5_oracle_candidates_cached, compute_placement_oracle,
    compute_sim_hash_for_dir, compute_v5_masks_into_ext, decode_v5_action,
    extract_global_scalars_into,
    extract_global_scalars_p1_from_p0_bf16, extract_observation_into,
    extract_observation_into_bf16_cached, extract_observation_v3_into,
    extract_observation_v4_into, extract_observation_v4_into_bf16_cached,
    extract_observations_both_into, extract_observations_both_into_bf16, extract_v5_pair_bf16,
    fine64_to_micro16, has_v5_wait_emergency, step_v5_one_macro_frame_rl,
    write_extra_econ_scalars_bf16, AceFlightPath,
    Action, BattleMap, GameConfig, LiveCoarseMasks, MapConfig, MatchState, MatchStateSnapshot,
    OffsideMap, PlacementOracleConfig, ReplayFile, RoleOracleResult, SpatialScratch, TacticalZones,
    TargetMode, TowerKind, V5Action, V5OracleCandidates, V5PlaceMode, V5PlayerMdpState, Winner,
    BLOON_HIST_DIM, GLOBAL_FEAT_DIM, NUM_ACE_ZONES, NUM_DART_ZONES, NUM_FARM_SLOTS,
    NUM_PLACE_ZONES, OBS_DIM, OBS_EXTRA_DIM, OBS_EXTRA_ECON_DIM, OBS_EXTRA_LEAD_FRAC_DIM,
    PLAYER_TOWERS_DIM, SIM_PHYSICS_VERSION, SPATIAL_CELLS, SPATIAL_FEAT_DIM, SPATIAL_FINE_CELLS,
    SPATIAL_FINE_H, SPATIAL_FINE_W, SPATIAL_H, SPATIAL_W, SPATIAL_WORDS, TICK_HZ,
    V3_MAP_SCALAR_DIM, V3_OBS_DIM, V3_ZONES_DIM, V3_ZONE_COUNT, V3_ZONE_FEAT_DIM, V4_BASE_OBS_DIM,
    V4_EXTRA_ECON_START, V4_EXTRA_LEAD_FRAC_START, V4_OBS_DIM, V4_P1_COMPACT_DIM,
    V4_SENT_HIST_OFFSET, V5_ACE_PATH_MASK_COOLDOWN_S, V5_ACTION_NAMES, V5_BASE_OBS_DIM,
    V5_COMBAT_PLAYER_DIM, V5_COMBAT_TAIL_OFFSET, V5_EXTRA_ECON_START, V5_EXTRA_LEAD_FRAC_START,
    V5_MASK_VERSION, V5_MICRO_CELLS, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM,
    V5_ORACLE_FEAT_DIM, V5_ORACLE_K_DEFAULT, V5_P1_COMPACT_DIM, V5_PLACE_TYPES,
    V5_PRIV_INTENT_DIM, V5_PRIV_INTENT_OFFSET, V5_PTR_TYPE_START,
    V5_SIM2REAL_PRIVILEGED_TAIL_INDICES, V5_TARGET_TOGGLE_MASK_COOLDOWN_S, ZONE_FEAT_DIM,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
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
///   36..=58  : Send Bloon (sends 0..=22 from data/sends.toml)
///   59       : Place Red Hot Spikes near goal exit (track_frac = 0.94)
///   60       : Place Red Hot Spikes mid-track (track_frac = 0.65)
///   61       : Sell Monkey Ace (prefers a Ground Zero on cooldown for real GZ buy-nuke-sell micro!)
///   62       : Toggle highest-tier Dart Monkey targeting (First <-> Strong, 1.5s RL mask cooldown; includes 4-x Juggernaut)
///   63       : Send GroupedRainbows (send 23 from data/sends.toml; appended at end to preserve 0..=62 indices!)
pub const NUM_ACTIONS: usize = 64;
pub const NUM_SENDS: usize = 24;
pub const SPATIAL_NUM_TYPES: usize = 46;
/// V4 RL action-mask cooldown on `CycleAcePath` (strictly > 0.30s macro step so it cannot act as a NoOp alias;
/// sim `monkey_ace.path_switch_cooldown_s = 0.20` remains authentic in `btdb-sim`).
pub const V4_ACE_PATH_MASK_COOLDOWN_S: f32 = 2.0;
/// V4 RL action-mask cooldown on `ToggleDartTarget` (sim `Action::SetTarget` has authentic 0.0s cooldown).
pub const V4_TARGET_TOGGLE_MASK_COOLDOWN_S: f32 = 1.5;
/// Explicit V4 RL action-mask version stamped into training & eval provenance.
pub const V4_MASK_VERSION: &str = "v4-mask-2026.5-ace2s-24sends";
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
        let red_spd = map.effective_red_speed(cfg.bloons.red_speed_px_per_s).max(1.0);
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
    // Prefer upgrading the highest-tier AFFORDABLE eligible tower on `path`, breaking ties by
    // the OTHER path tier (so e.g. 4-0 BRF -> 4-2 and 0-3 ODS -> 1-3 are never locked out by
    // newer 0-0 towers!), and finally oldest tower first (`Reverse(t.id)`).
    p.towers
        .iter()
        .filter(|t| t.kind == kind)
        .filter_map(|t| {
            let cost = t.upgrade_cost(path, cfg)?;
            if cost > cash_eps {
                return None;
            }
            let (cur_tier, other_tier) = if path == 0 {
                (t.path1, t.path2)
            } else {
                (t.path2, t.path1)
            };
            Some((t.id, cost, cur_tier, other_tier))
        })
        .max_by_key(|&(id, _, cur_tier, other_tier)| (cur_tier, other_tier, std::cmp::Reverse(id)))
        .map(|(id, cost, _, _)| (id, cost))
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
        31 => if p.ace_path_toggle_cd_s <= 0.0 {
            p.towers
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
                .unwrap_or(Action::Noop)
        } else {
            Action::Noop
        },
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
        60 => {
            if !state.map.same_paths {
                Action::PlaceSpikesAi { track_frac: 0.94 }
            } else {
                Action::PlaceSpikes { track_frac: 0.65 }
            }
        }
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
                    && (t.path1 >= 2 || t.path2 >= 2)
                    && p.target_toggle_cd_s <= 0.0
            })
            .max_by(|a, b| a.total_invested.total_cmp(&b.total_invested))
            .map(|t| {
                let next_mode = if t.path1 >= 3 {
                    match t.target_mode {
                        TargetMode::First => TargetMode::Strong,
                        TargetMode::Strong => TargetMode::Last,
                        _ => TargetMode::First,
                    }
                } else if t.target_mode == TargetMode::Strong {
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
        63 => Action::SendBloon { send_idx: 23 },
        _ => Action::Noop,
    }
}

/// Applies V4/discrete RL action-mask anti-spam cooldowns strictly in the RL wrapper
/// (keeping `btdb-sim` Ace `0.20s` and `SetTarget` `0.0s` cooldowns 100% authentic).
#[inline]
fn apply_rl_toggle_cooldowns(state: &mut MatchState, pi: usize, act: Action) {
    match act {
        Action::SetAcePath { .. } => {
            state.players[pi].ace_path_toggle_cd_s =
                (V4_ACE_PATH_MASK_COOLDOWN_S - btdb_sim::DT).max(0.0);
        }
        Action::SetTarget { .. } => {
            state.players[pi].target_toggle_cd_s =
                (V4_TARGET_TOGGLE_MASK_COOLDOWN_S - btdb_sim::DT).max(0.0);
        }
        _ => {}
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
                    if t.path1 >= 2 || t.path2 >= 2 {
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
                        if check_ace_path && t.ace_path_cd_s <= 0.0 && p.ace_path_toggle_cd_s <= 0.0 {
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

    // 36..=58 + 63: Bloon sends (blocked in Pregame & Round 1; single shared queue max 5 sends)
    let opp = &state.players[1 - player_idx];
    if !in_pregame && opp.incoming_sends.len() < btdb_sim::state::MAX_SEND_QUEUE {
        let mut avail = static_cache.sends_for_round(state.round);
        let costs = &static_cache.send_costs;
        if !p.has_active_send_cooldown() {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    let act_idx = if i < 23 { 36 + i } else { 63 };
                    unsafe { *mask.get_unchecked_mut(act_idx) = true; }
                }
            }
        } else {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if p.send_cooldowns[i] <= 0.0 && cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    let act_idx = if i < 23 { 36 + i } else { 63 };
                    unsafe { *mask.get_unchecked_mut(act_idx) = true; }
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
    ScriptedDfaRef(DfaReferenceBot),
    ScriptedR13Punisher(R13AllOutPunisherBot),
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
    episode_ticks: u64,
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
    /// V5 Semi-MDP per-player state (interruptible Wait, Purchase Intents, cached OraclePtr masks).
    v5_mdp: [V5PlayerMdpState; 2],
    /// Optional per-slot rush-lock filter for Rust scripted bots (0 = disabled).
    bot_rush_lock_until_round: u32,
    bot_rush_lock_send_mask: u64,
    /// Optional per-slot map lock (-1 = normal random rotation across `map_pool`).
    fixed_map_idx: i32,
    /// When true, episode-end resets always perform a clean R1 reset and never fork from `fork_archive`.
    forbid_fork: bool,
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
            22 => OpponentKind::ScriptedDfaRef(DfaReferenceBot::new()),
            23 => OpponentKind::ScriptedR13Punisher(R13AllOutPunisherBot::new_with_seed(slot_seed)),
            _ => OpponentKind::ExternalPolicy,
        };
        let mut z = slot_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self {
            start_round,
            prev_round: state.round,
            episode_ticks: 0,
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
            v5_mdp: [V5PlayerMdpState::new(); 2],
            bot_rush_lock_until_round: 0,
            bot_rush_lock_send_mask: 0,
            fixed_map_idx: -1,
            forbid_fork: false,
        }
    }

    #[inline]
    fn filter_bot_rush_lock_actions(&mut self) {
        if self.bot_rush_lock_until_round > 0
            && self.bot_rush_lock_send_mask != 0
            && self.state.round < self.bot_rush_lock_until_round
        {
            let mask = self.bot_rush_lock_send_mask;
            self.bot_act_buf.retain(|act| match *act {
                Action::SendBloon { send_idx } if send_idx < 64 => (mask & (1u64 << send_idx)) == 0,
                _ => true,
            });
        }
    }

    fn restore_from_snapshot(
        &mut self,
        snap: &EnvSnapshot,
        map_pool: &[MapEntry],
        mode: u8,
    ) -> Result<(), String> {
        let target_map_idx = if !snap.map_slug.is_empty() {
            map_pool
                .iter()
                .position(|e| e.map.slug == snap.map_slug)
                .ok_or_else(|| {
                    format!(
                        "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                        snap.map_slug,
                        snap.map_idx,
                        map_pool.len()
                    )
                })?
        } else if snap.map_idx < map_pool.len() {
            snap.map_idx
        } else {
            return Err(format!(
                "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                snap.map_slug,
                snap.map_idx,
                map_pool.len()
            ));
        };
        if self.map_idx != target_map_idx {
            self.map_idx = target_map_idx;
            self.state.map = map_pool[target_map_idx].map.clone();
        }
        self.state.restore(&snap.state);
        self.start_round = snap.start_round;
        self.prev_round = snap.prev_round;
        self.rng_state = snap.rng_state;
        self.episode_ticks = 0;
        self.invalidate_caches_and_v5();
        self.reset_opponent(mode);
        Ok(())
    }

    #[inline]
    fn invalidate_caches_and_v5(&mut self) {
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
        self.last_v3_bf16_ptr = 0;
        self.last_towers_obs_ver = [u32::MAX; 2];
        self.last_towers_dynamic = [true; 2];
        self.v5_mdp[0].reset();
        self.v5_mdp[1].reset();
    }

    #[inline]
    fn next_rand_u64(&mut self) -> u64 {
        let mut x = self.rng_state.max(1);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x.max(1);
        x
    }

    #[inline]
    fn next_rand_f32(&mut self) -> f32 {
        // Uniform in [0.0, 1.0) using top 24 bits of xorshift64
        ((self.next_rand_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }

    #[inline]
    fn reset_opponent(&mut self, mode: u8) {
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
            (22, OpponentKind::ScriptedDfaRef(bot)) => bot.reset(),
            (23, OpponentKind::ScriptedR13Punisher(bot)) => bot.reset(),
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
            (22, _) => self.opponent = OpponentKind::ScriptedDfaRef(DfaReferenceBot::new()),
            (23, _) => self.opponent = OpponentKind::ScriptedR13Punisher(R13AllOutPunisherBot::new_with_seed(self.rng_state)),
            (_, OpponentKind::ExternalPolicy) => {}
            _ => self.opponent = OpponentKind::ExternalPolicy,
        }
        self.bot_act_buf.clear();
    }

    #[inline]
    fn reseed_opponent(&mut self, mode: u8, seed: u64) {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        self.rng_state = z.max(1);
        match mode {
            17 => {
                self.opponent = OpponentKind::ScriptedFarmAllOut(FarmAllOutBot::new_with_seed(seed));
                self.bot_act_buf.clear();
            }
            19 => {
                self.opponent = OpponentKind::ScriptedGreedy(GreedyExploiterBot::new_with_seed(seed));
                self.bot_act_buf.clear();
            }
            21 => {
                self.opponent = OpponentKind::ScriptedGrandmaster(GrandmasterDfaBot::new_with_seed(seed));
                self.bot_act_buf.clear();
            }
            23 => {
                self.opponent = OpponentKind::ScriptedR13Punisher(R13AllOutPunisherBot::new_with_seed(seed));
                self.bot_act_buf.clear();
            }
            _ => self.reset_opponent(mode),
        }
    }

    #[inline]
    fn restore_from_fork_state(
        &mut self,
        snap_state: &MatchStateSnapshot,
        target_map_idx: usize,
        map_pool: &[MapEntry],
        mode: u8,
        include_bots: bool,
    ) {
        // Neural-only fork guard unless caller explicitly opted into bot forking via `include_bots=True`.
        // Never fork DFA-vs-DFA snapshots into non-DFA ScriptedMeta (NFM/HFI/etc.) slots!
        if (!include_bots && !matches!(self.opponent, OpponentKind::ExternalPolicy))
            || matches!(self.opponent, OpponentKind::ScriptedMeta(_))
        {
            return;
        }
        if self.map_idx != target_map_idx {
            self.map_idx = target_map_idx;
            self.state.map = map_pool[target_map_idx].map.clone();
        }
        self.state.restore(snap_state);
        self.episode_ticks = 0;
        self.invalidate_caches_and_v5();
        self.reset_opponent(mode);
        self.prev_round = self.state.round;
    }

    #[inline]
    fn next_rand_map(&mut self, pool_len: usize) -> usize {
        if pool_len <= 1 {
            return 0;
        }
        (self.next_rand_u64() as usize) % pool_len
    }

    /// Zero-allocation in-place reset preserving Vec capacities inside MatchState.
    /// When `self.fixed_map_idx >= 0`, always pins to that map without consuming RNG.
    /// Otherwise, when `rotate_map && map_pool.len() > 1`, rotates to a fresh map from `map_pool`!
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
        if self.fixed_map_idx >= 0 {
            let next_m = (self.fixed_map_idx as usize).min(map_pool.len().saturating_sub(1));
            if self.map_idx != next_m {
                self.map_idx = next_m;
                self.state
                    .reset_with_map(map_pool[next_m].map.clone(), start_round);
            } else {
                self.state.reset_at_round(start_round);
            }
        } else if rotate_map && map_pool.len() > 1 {
            let next_m = self.next_rand_map(map_pool.len());
            self.map_idx = next_m;
            self.state.reset_with_map(map_pool[next_m].map.clone(), start_round);
        } else {
            self.state.reset_at_round(start_round);
        }
        self.episode_ticks = 0;
        self.invalidate_caches_and_v5();
        self.reset_opponent(mode);
        self.prev_round = self.state.round;
    }

    /// Episode-end reset or fork handler shared by `step_slot_spatial` and `step_slot_v5`.
    /// When `fork_match_map` is true, picks `next_m` from `map_pool` FIRST (preserving 100% exact
    /// map-pool sampling weights) and only forks from `fork_archive_by_map[next_m]` if non-empty.
    /// Per-slot `fixed_map_idx >= 0` pins `next_m` without RNG consumption, and `forbid_fork`
    /// guarantees a clean R1 reset (never forking from `fork_archive`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_episode_reset_or_fork(
        &mut self,
        cfg: &GameConfig,
        map_pool: &[MapEntry],
        mode: u8,
        allow_fork_slot: bool,
        fork_archive: &[MatchStateSnapshot],
        fork_archive_maps: &[usize],
        fork_archive_by_map: &[Vec<usize>],
        fork_prob: f32,
        fork_include_bots: bool,
        fork_match_map: bool,
    ) -> (u8, u16) {
        let can_fork = allow_fork_slot && !self.forbid_fork;
        if fork_match_map || self.fixed_map_idx >= 0 {
            let next_m = if self.fixed_map_idx >= 0 {
                (self.fixed_map_idx as usize).min(map_pool.len().saturating_sub(1))
            } else {
                self.next_rand_map(map_pool.len())
            };
            let bucket = fork_archive_by_map
                .get(next_m)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            if can_fork
                && !bucket.is_empty()
                && fork_prob > 0.0
                && self.next_rand_f32() < fork_prob
            {
                let fi = bucket[(self.next_rand_u64() as usize) % bucket.len()];
                self.restore_from_fork_state(
                    &fork_archive[fi],
                    next_m,
                    map_pool,
                    mode,
                    fork_include_bots,
                );
                let work = (self.state.players[0].bloons.len() + self.state.players[1].bloons.len())
                    .min(u16::MAX as usize) as u16;
                (1, work)
            } else {
                let reset_round = if self.forbid_fork { 1 } else { self.start_round };
                if self.map_idx != next_m || (self.fixed_map_idx < 0 && map_pool.len() > 1) {
                    self.map_idx = next_m;
                    if map_pool.len() > 1 {
                        self.state
                            .reset_with_map(map_pool[next_m].map.clone(), reset_round);
                    } else {
                        self.state.reset_at_round(reset_round);
                    }
                } else {
                    self.state.reset_at_round(reset_round);
                }
                self.episode_ticks = 0;
                self.invalidate_caches_and_v5();
                self.reset_opponent(mode);
                self.prev_round = self.state.round;
                let work = if reset_round >= 17 {
                    32
                } else if reset_round >= 11 {
                    16
                } else {
                    0
                };
                (0, work)
            }
        } else if can_fork
            && !fork_archive.is_empty()
            && fork_prob > 0.0
            && self.next_rand_f32() < fork_prob
        {
            let fi = (self.next_rand_u64() as usize) % fork_archive.len();
            self.restore_from_fork_state(
                &fork_archive[fi],
                fork_archive_maps[fi],
                map_pool,
                mode,
                fork_include_bots,
            );
            let work = (self.state.players[0].bloons.len() + self.state.players[1].bloons.len())
                .min(u16::MAX as usize) as u16;
            (1, work)
        } else {
            let reset_round = if self.forbid_fork { 1 } else { self.start_round };
            self.reset_in_place(cfg, map_pool, mode, reset_round, true);
            let work = if reset_round >= 17 {
                32
            } else if reset_round >= 11 {
                16
            } else {
                0
            };
            (0, work)
        }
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
                    apply_rl_toggle_cooldowns(&mut self.state, 0, act0);
                    if p1_ext_len > 0 {
                        apply_rl_toggle_cooldowns(&mut self.state, 1, p1_ext_buf[0]);
                    }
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
                        OpponentKind::ScriptedDfaRef(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedR13Punisher(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ScriptedMeta(bot) => {
                            bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                        }
                        OpponentKind::ExternalPolicy => {}
                    }
                    self.filter_bot_rush_lock_actions();
                    self.state.step_with_scratch(&p0_buf[..p0_len], &self.bot_act_buf, scratch);
                    apply_rl_toggle_cooldowns(&mut self.state, 0, act0);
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
                | OpponentKind::ScriptedGrandmaster(_)
                | OpponentKind::ScriptedDfaRef(_)
                | OpponentKind::ScriptedR13Punisher(_) => 12,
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

#[inline(always)]
fn extract_p0_v4_obs_bf16_skip_towers(slot: &mut EnvSlot, out: &mut [u16]) {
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
    let (dyn0, dyn1) = extract_observation_v4_into_bf16_cached(&slot.state, out, mode0, mode1);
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
    is_forked: u8,
}

#[derive(Clone, Copy)]
struct V5ScalarOut {
    idx: usize,
    ext_i: usize,
    map_idx: i64,
    r0: f32,
    r1: f32,
    cur_round: i32,
    win_code: i32,
    awake0: u8,
    dt0: u8,
    awake1: u8,
    dt1: u8,
    work: u16,
    done: bool,
    is_forked: u8,
}

const ENV_SNAP_MAGIC: &[u8; 9] = b"BTDBSNAP\x01";

/// Fast in-memory & serializable snapshot of a single environment slot's exact `MatchState`
/// for deterministic fork/restore rollouts (e.g., 10k-fork Critic Audit).
#[pyclass]
#[derive(Clone)]
pub struct EnvSnapshot {
    state: MatchStateSnapshot,
    map_idx: usize,
    map_slug: String,
    start_round: u32,
    prev_round: u32,
    rng_state: u64,
}

impl EnvSnapshot {
    fn encode_bytes(&self) -> Result<Vec<u8>, String> {
        let state_bytes = self.state.to_bytes()?;
        let slug_bytes = self.map_slug.as_bytes();
        let mut out = Vec::with_capacity(
            ENV_SNAP_MAGIC.len() + 4 + 4 + 4 + 8 + 4 + slug_bytes.len() + state_bytes.len(),
        );
        out.extend_from_slice(ENV_SNAP_MAGIC);
        out.extend_from_slice(&(self.map_idx as u32).to_le_bytes());
        out.extend_from_slice(&self.start_round.to_le_bytes());
        out.extend_from_slice(&self.prev_round.to_le_bytes());
        out.extend_from_slice(&self.rng_state.to_le_bytes());
        out.extend_from_slice(&(slug_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(slug_bytes);
        out.extend_from_slice(&state_bytes);
        Ok(out)
    }

    fn decode_bytes(data: &[u8]) -> Result<Self, String> {
        let hdr_len = ENV_SNAP_MAGIC.len() + 24;
        if data.len() < hdr_len || &data[..ENV_SNAP_MAGIC.len()] != ENV_SNAP_MAGIC {
            return Err("Invalid EnvSnapshot header/magic".to_string());
        }
        let mut off = ENV_SNAP_MAGIC.len();
        let read_u32 = |d: &[u8], o: &mut usize| -> u32 {
            let v = u32::from_le_bytes(d[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let map_idx = read_u32(data, &mut off) as usize;
        let start_round = read_u32(data, &mut off);
        let prev_round = read_u32(data, &mut off);
        let rng_state = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        off += 8;
        let slug_len = read_u32(data, &mut off) as usize;
        if data.len() < off + slug_len {
            return Err("Truncated EnvSnapshot map slug".to_string());
        }
        let map_slug = std::str::from_utf8(&data[off..off + slug_len])
            .map_err(|e| format!("Invalid EnvSnapshot utf8 slug: {e}"))?
            .to_string();
        off += slug_len;
        let state = MatchStateSnapshot::from_bytes(&data[off..])?;
        Ok(Self {
            state,
            map_idx,
            map_slug,
            start_round,
            prev_round,
            rng_state,
        })
    }
}

#[pymethods]
impl EnvSnapshot {
    #[getter]
    pub fn round(&self) -> u32 {
        self.state.round
    }

    #[getter]
    pub fn tick(&self) -> u64 {
        self.state.tick
    }

    #[getter]
    pub fn map_slug(&self) -> &str {
        &self.map_slug
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .encode_bytes()
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    pub fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Self::decode_bytes(data).map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

/// Vectorized multi-threaded BTDB1 DFA RL environment (supports both v2 Offside and v3 Multi-Map!).
#[pyclass]
pub struct VecOffsideEnv {
    data_dir: PathBuf,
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
    v5_scalar_bufs: Vec<Vec<V5ScalarOut>>,
    /// Lazily computed V5 micro-aware Option A oracle candidate tables (one per map in `map_pool`).
    v5_oracles: Vec<Option<V5OracleCandidates>>,
    /// Lazily initialized per-env `(P0, P1)` native `DfaReferenceBot` teachers for lossless V5 DAgger/BC labeling.
    dfa_ref_teachers: Vec<[DfaReferenceBot; 2]>,
    /// Stratified replay-forked state archive for Step 2 mid/late-game RL training.
    fork_archive: Vec<MatchStateSnapshot>,
    fork_archive_maps: Vec<usize>,
    /// Per-map-pool-slot snapshot index buckets for strict `match_map=true` multi-map forking.
    fork_archive_by_map: Vec<Vec<usize>>,
    fork_prob: f32,
    fork_include_bots: bool,
    fork_match_map: bool,
    /// When true, V5 Purchase Intent Reserve actions (18..=23, ptr_masks[12..=13]) are masked out.
    disable_reserve: bool,
    /// When true for player `p`, V5 multi-step Wait4/Wait12 (types 1..=2) are masked out for player `p` (V5-min Wait1-only mode).
    wait1_only_p0: bool,
    wait1_only_p1: bool,
    /// When true for player `p`, V5 Path-2 upgrades (`UpgradeP2` / `ReserveUpgradeP2`) on Banana Farms
    /// with `path1 < 4` (`0-0..3-2` sub-BRF Farms) are masked out, while `4-0 -> 4-1 -> 4-2` BRFs stay legal.
    forbid_subbrf_farm_p2_p0: bool,
    forbid_subbrf_farm_p2_p1: bool,
    /// Optional rush-lock filter config for Rust scripted bots (0 = disabled).
    rush_lock_until_round: u32,
    rush_lock_send_mask: u64,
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
            26 => {
                // Standalone native Rust DfaReferenceBot (100% bot_id=22, map-agnostic Oracle-powered!)
                22
            }
            27 => {
                // Multi-basin R13-hardened PSRO league mix:
                //   - 20/32 (62.50%): External neural policies (0)
                //   -  6/32 (18.75%): Native DfaReferenceBot (22, R13+R18 hardened!)
                //   -  2/32 ( 6.25%): ProFarmBot (5, R13-fixed!)
                //   -  1/32 ( 3.125%): FarmAllOutBot (17)
                //   -  1/32 ( 3.125%): GrandmasterDfaBot (21, counter-rush fixed!)
                //   -  2/32 ( 6.25%): Hard Meta Bots alternating NFM(9) / HFI(12)
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    1 | 6 | 11 | 17 | 22 | 27 => 22,                              //  6/32 DfaReferenceBot
                    3 | 19 => 5,                                                  //  2/32 ProFarmBot
                    14 => 17,                                                     //  1/32 FarmAllOutBot
                    25 => 21,                                                     //  1/32 GrandmasterDfaBot
                    9 => if (blk & 1) == 0 { 9 } else { 12 },                     //  1/32 Hard Meta (NFM/HFI)
                    30 => if (blk & 1) == 0 { 12 } else { 9 },                    //  1/32 Hard Meta (HFI/NFM)
                    _ => 0,                                                       // 20/32 External Neural
                }
            }
            28 => {
                // R14 High-External Offside-Specialist Bot Anchor (81.25% External Neural + 18.75% Hard Bot Anchor):
                //   - 26/32 (81.250%): External neural policies (0) — 416/512 envs (+30% neural PFSP slots vs mode=27!)
                //   -  4/32 (12.500%): Native DfaReferenceBot (22) — slots 2, 11, 18, 27 (2 even, 2 odd)
                //   -  1/32 ( 3.125%): ProFarmBot (5) — slot 6 (even)
                //   -  1/32 ( 3.125%): Rotating Hard Meta Bot (NFM=9 / HFI=12 / TFW=7) — slot 23 (odd)
                // Exact 3-even / 3-odd bot-slot parity preserves uniform modulo distribution across M=30 map pools!
                const META_ROT: [u8; 3] = [9, 12, 7];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    2 | 11 | 18 | 27 => 22,                                       //  4/32 DfaReferenceBot
                    6 => 5,                                                       //  1/32 ProFarmBot
                    23 => META_ROT[blk % META_ROT.len()],                         //  1/32 NFM / HFI / TFW
                    _ => 0,                                                       // 26/32 External Neural
                }
            }
            29 => {
                // R16 Generalist Diverse Bot + Self-Play Mix (62.50% External Neural + 37.50% Diverse Bot Gauntlet):
                //   - 20/32 (62.500%): External neural policies (0) — 320/512 envs
                //   -  4/32 (12.500%): Native DfaReferenceBot (22) — slots 2, 11, 18, 27 (2 even, 2 odd)
                //   -  2/32 ( 6.250%): GrandmasterDfaBot (21) — slots 5, 24 (1 even, 1 odd)
                //   -  2/32 ( 6.250%): ProFarmBot (5) — slots 8, 21 (1 even, 1 odd)
                //   -  1/32 ( 3.125%): Alternating FarmAllOutBot (17) / GreedyExploiterBot (19) — slot 17 (odd)
                //   -  3/32 ( 9.375%): Rotating Hard Meta Bots [TFW(7), NFM(9), HFI(12), NIV(14)] — slots 14, 28, 31 (2 even, 1 odd)
                // Exact 6-even / 6-odd bot-slot parity per 32-env block preserves uniform modulo distribution across M=30 map pools!
                const META_ROT: [u8; 4] = [7, 9, 12, 14];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    2 | 11 | 18 | 27 => 22,                                       //  4/32 DfaReferenceBot
                    5 | 24 => 21,                                                 //  2/32 GrandmasterDfaBot
                    8 | 21 => 5,                                                  //  2/32 ProFarmBot
                    17 => if (blk & 1) == 0 { 17 } else { 19 },                   //  1/32 FAO / Greedy alternating by block
                    14 => META_ROT[(blk * 3 + 0) % META_ROT.len()],               //  1/32 Meta A (TFW/NFM/HFI/NIV)
                    28 => META_ROT[(blk * 3 + 1) % META_ROT.len()],               //  1/32 Meta B (TFW/NFM/HFI/NIV)
                    31 => META_ROT[(blk * 3 + 2) % META_ROT.len()],               //  1/32 Meta C (TFW/NFM/HFI/NIV)
                    _ => 0,                                                       // 20/32 External Neural
                }
            }
            30 => {
                // R17 Specialists/Counters High-External Anchor (81.25% External Neural + 18.75% Hard Bot Anchor):
                //   - 26/32 (81.250%): External neural policies (0) — identical external count to mode=28!
                //   -  2/32 ( 6.250%): Native DfaReferenceBot (22) — slots 2, 19 (1 even, 1 odd)
                //   -  2/32 ( 6.250%): R13AllOutPunisherBot (23) — slots 11, 26 (1 odd, 1 even)
                //   -  1/32 ( 3.125%): ProFarmBot (5) — slot 6 (even)
                //   -  1/32 ( 3.125%): Rotating Hard Meta Bots [TFW(7), NFM(9), HFI(12), NIV(14)] — slot 23 (odd)
                // Exact 3-even {2,6,26} / 3-odd {11,19,23} bot-slot parity!
                const META_ROT: [u8; 4] = [7, 9, 12, 14];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    2 | 19 => 22,                                                 //  2/32 DfaReferenceBot
                    11 | 26 => 23,                                                //  2/32 R13AllOutPunisherBot
                    6 => 5,                                                       //  1/32 ProFarmBot
                    23 => META_ROT[blk % META_ROT.len()],                         //  1/32 TFW/NFM/HFI/NIV
                    _ => 0,                                                       // 26/32 External Neural
                }
            }
            31 => {
                // R17 Generalist Diverse Bot + Self-Play Mix (62.50% External Neural + 37.50% Diverse Bot Gauntlet):
                //   - 20/32 (62.500%): External neural policies (0) — identical external count to mode=29!
                //   -  3/32 ( 9.375%): Native DfaReferenceBot (22) — slots 2, 11, 27 (1 even, 2 odd)
                //   -  2/32 ( 6.250%): R13AllOutPunisherBot (23) — slots 18, 21 (1 even, 1 odd)
                //   -  2/32 ( 6.250%): GrandmasterDfaBot (21) — slots 5, 24 (1 odd, 1 even)
                //   -  1/32 ( 3.125%): ProFarmBot (5) — slot 8 (even)
                //   -  1/32 ( 3.125%): Alternating FarmAllOutBot (17) / GreedyExploiterBot (19) — slot 17 (odd)
                //   -  3/32 ( 9.375%): Rotating Hard Meta Bots [TFW(7), NFM(9), HFI(12), NIV(14)] — slots 14, 28, 31 (2 even, 1 odd)
                // Exact 6-even {2,8,14,18,24,28} / 6-odd {5,11,17,21,27,31} bot-slot parity!
                const META_ROT: [u8; 4] = [7, 9, 12, 14];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    2 | 11 | 27 => 22,                                            //  3/32 DfaReferenceBot
                    18 | 21 => 23,                                                //  2/32 R13AllOutPunisherBot
                    5 | 24 => 21,                                                 //  2/32 GrandmasterDfaBot
                    8 => 5,                                                       //  1/32 ProFarmBot
                    17 => if (blk & 1) == 0 { 17 } else { 19 },                   //  1/32 FAO / Greedy alternating by block
                    14 => META_ROT[(blk * 3 + 0) % META_ROT.len()],               //  1/32 Meta A (TFW/NFM/HFI/NIV)
                    28 => META_ROT[(blk * 3 + 1) % META_ROT.len()],               //  1/32 Meta B (TFW/NFM/HFI/NIV)
                    31 => META_ROT[(blk * 3 + 2) % META_ROT.len()],               //  1/32 Meta C (TFW/NFM/HFI/NIV)
                    _ => 0,                                                       // 20/32 External Neural
                }
            }
            32 => {
                // Standalone native Rust R13AllOutPunisherBot (100% bot_id=23, map-agnostic Oracle-powered!)
                23
            }
            33 => {
                // Offside Farm-Outscale Opponent Mode (50.0% External Neural + 50.0% Hardened Farm/R13 Mix):
                //   - 16/32 (50.00%): External neural policies (0) — 8 even, 8 odd
                //   -  8/32 (25.00%): Hardened DfaReferenceBot (22) — slots 1, 4, 9, 12, 17, 20, 25, 28 (4 even, 4 odd)
                //   -  4/32 (12.50%): Hardened R13AllOutPunisherBot (23) — slots 3, 14, 19, 30 (2 even, 2 odd)
                //   -  2/32 ( 6.25%): ProFarmBot (5) — slots 6, 23 (1 even, 1 odd)
                //   -  2/32 ( 6.25%): Alternating GrandmasterDfaBot (21) / FarmAllOutBot (17) — slots 11, 26 (1 even, 1 odd)
                // Exact 8-even / 8-odd bot-slot parity per 32-env block!
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    1 | 4 | 9 | 12 | 17 | 20 | 25 | 28 => 22,                     //  8/32 DfaReferenceBot
                    3 | 14 | 19 | 30 => 23,                                       //  4/32 R13AllOutPunisherBot
                    6 | 23 => 5,                                                  //  2/32 ProFarmBot
                    11 => if (blk & 1) == 0 { 21 } else { 17 },                   //  1/32 GM / FAO alternating
                    26 => if (blk & 1) == 0 { 17 } else { 21 },                   //  1/32 FAO / GM alternating
                    _ => 0,                                                       // 16/32 External Neural
                }
            }
            34 => {
                // Offside Farm-Mastery 32-Slot Mix (62.50% External Neural + 37.50% Hardened Farm/R13/Meta Mix):
                //   - 20/32 (62.500%): External neural policies (0) — 10 even, 10 odd
                //   -  5/32 (15.625%): Hardened DfaReferenceBot (22) — slots 1, 6, 13, 20, 27 (2 even, 3 odd)
                //   -  2/32 ( 6.250%): Hardened R13AllOutPunisherBot (23) — slots 4, 19 (1 even, 1 odd)
                //   -  2/32 ( 6.250%): Diverse DFA: slot 10 (even) GM(21)/Greedy(19); slot 25 (odd) ProFarm(5)/FAO(17)
                //   -  3/32 ( 9.375%): Weighted Hard Meta [TFW(7), NFM(9), NIV(14), HFI(12), TFW(7), NFM(9), NFI(6), CBM(11)]
                //                      at slots 14, 22, 31 (2 even, 1 odd)
                // Exact 6-even {4,6,10,14,20,22} / 6-odd {1,13,19,25,27,31} bot-slot parity per 32-env block!
                const META_ROT: [u8; 8] = [7, 9, 14, 12, 7, 9, 6, 11];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    1 | 6 | 13 | 20 | 27 => 22,                                   //  5/32 DfaReferenceBot
                    4 | 19 => 23,                                                 //  2/32 R13AllOutPunisherBot
                    10 => if (blk & 1) == 0 { 21 } else { 19 },                   //  1/32 GM / Greedy alternating
                    25 => if (blk & 1) == 0 { 5 } else { 17 },                    //  1/32 ProFarm / FAO alternating
                    14 => META_ROT[(blk * 3 + 0) % META_ROT.len()],               //  1/32 Weighted Hard Meta A
                    22 => META_ROT[(blk * 3 + 1) % META_ROT.len()],               //  1/32 Weighted Hard Meta B
                    31 => META_ROT[(blk * 3 + 2) % META_ROT.len()],               //  1/32 Weighted Hard Meta C
                    _ => 0,                                                       // 20/32 External Neural
                }
            }
            35 => {
                // C12+ High-External Neural + Grandmaster OOD Anchor (81.25% External Neural + 18.75% Hard Bot Anchor):
                //   - 26/32 (81.250%): External neural policies (0) — 13 even, 13 odd (identical to mode=30!)
                //   -  2/32 ( 6.250%): GrandmasterDfaBot (21) — slots 5 (odd), 24 (even) [1 even, 1 odd]
                //   -  1/32 ( 3.125%): Native DfaReferenceBot (22) — slot 2 (even)
                //   -  1/32 ( 3.125%): R13AllOutPunisherBot (23) — slot 11 (odd)
                //   -  1/32 ( 3.125%): ProFarmBot (5) — slot 18 (even)
                //   -  1/32 ( 3.125%): Rotating Hard Meta [TFW(7), NFM(9), HFI(12), NIV(14)] — slot 27 (odd)
                // Exact 3-even {2, 18, 24} / 3-odd {5, 11, 27} bot-slot parity per 32-env block!
                const META_ROT: [u8; 4] = [7, 9, 12, 14];
                let slot = i % 32;
                let blk = i / 32;
                match slot {
                    5 | 24 => 21,                         //  2/32 GrandmasterDfaBot (1 odd, 1 even)
                    2 => 22,                              //  1/32 DfaReferenceBot (even)
                    11 => 23,                             //  1/32 R13AllOutPunisherBot (odd)
                    18 => 5,                              //  1/32 ProFarmBot (even)
                    27 => META_ROT[blk % META_ROT.len()], //  1/32 TFW/NFM/HFI/NIV (odd)
                    _ => 0,                               // 26/32 External Neural (13 even, 13 odd)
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
    #[pyo3(signature = (data_dir, num_envs=64, frame_skip=5, max_ticks=20000, mode=0, shaping_weight=0.0, drill_mix=true, map_paths=None, num_synthetic_maps=0, use_v3_obs=false, use_legacy_offside_zones=true, seed=0))]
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
        seed: u64,
    ) -> PyResult<Self> {
        let data_dir_pb = PathBuf::from(&data_dir);
        let cfg = Arc::new(
            GameConfig::load_from_dir(data_dir_pb.clone())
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
            let slot_seed = if seed == 0 {
                (i as u64).wrapping_add(1)
            } else {
                let mut z = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((i as u64).wrapping_add(1));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            envs.push(EnvSlot::new(
                cfg.clone(),
                &map_pool,
                i % pool_len,
                slot_seed,
                env_modes[i],
                sr,
            ));
        }

        Ok(Self {
            data_dir: data_dir_pb,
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
            v5_scalar_bufs: Vec::new(),
            v5_oracles: vec![None; pool_len],
            dfa_ref_teachers: Vec::new(),
            fork_archive: Vec::new(),
            fork_archive_maps: Vec::new(),
            fork_archive_by_map: vec![Vec::new(); pool_len],
            fork_prob: 0.0,
            fork_include_bots: false,
            fork_match_map: false,
            disable_reserve: false,
            wait1_only_p0: false,
            wait1_only_p1: false,
            forbid_subbrf_farm_p2_p0: false,
            forbid_subbrf_farm_p2_p1: false,
            rush_lock_until_round: 0,
            rush_lock_send_mask: 0,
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

    pub fn map_slugs(&self) -> Vec<String> {
        self.map_pool.iter().map(|e| e.map.slug.clone()).collect()
    }

    /// Deterministic 64-char SHA-256 hex digest over `SIM_PHYSICS_VERSION`, all canonical configs,
    /// and every active map in `self.map_pool`.
    pub fn sim_hash(&self) -> String {
        let refs: Vec<&BattleMap> = self.map_pool.iter().map(|e| e.map.as_ref()).collect();
        self.config.sim_hash(&refs)
    }

    /// Deterministically reseeds all environment slots and scripted opponent bots from `seed`.
    pub fn set_seed(&mut self, seed: u64) {
        for (i, slot) in self.envs.iter_mut().enumerate() {
            let slot_seed = if seed == 0 {
                (i as u64).wrapping_add(1)
            } else {
                let mut z = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((i as u64).wrapping_add(1));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            slot.reseed_opponent(self.env_modes[i], slot_seed);
        }
    }

    /// Reseeds each environment slot's RNG and scripted opponent bot individually (for paired critic audits).
    pub fn reseed_env_opponents(&mut self, seeds: Vec<u64>) -> PyResult<()> {
        if seeds.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "reseed_env_opponents: seeds len ({}) != num_envs ({})",
                seeds.len(),
                self.envs.len()
            )));
        }
        for (i, (&s, slot)) in seeds.iter().zip(self.envs.iter_mut()).enumerate() {
            slot.reseed_opponent(self.env_modes[i], s);
        }
        Ok(())
    }

    /// Enables or disables V5 Purchase Intent Reserve actions (types 18..=23, ptr_masks[12..=13]).
    pub fn set_disable_reserve(&mut self, disable: bool) {
        self.disable_reserve = disable;
        if disable {
            for slot in &mut self.envs {
                slot.v5_mdp[0].reserved_intent = None;
                slot.v5_mdp[1].reserved_intent = None;
            }
        }
    }

    #[getter]
    pub fn disable_reserve(&self) -> bool {
        self.disable_reserve
    }

    /// Enables or disables V5 Wait1-only mode (masks out Wait4/Wait12 types 1..=2) for BOTH players.
    pub fn set_wait1_only(&mut self, wait1_only: bool) {
        self.wait1_only_p0 = wait1_only;
        self.wait1_only_p1 = wait1_only;
        if wait1_only {
            for slot in &mut self.envs {
                slot.v5_mdp[0].wait_rem = 0;
                slot.v5_mdp[1].wait_rem = 0;
            }
        }
    }

    /// Enables or disables V5 Wait1-only mode independently for P0 and P1.
    pub fn set_wait1_only_split(&mut self, p0: bool, p1: bool) {
        self.wait1_only_p0 = p0;
        self.wait1_only_p1 = p1;
        if p0 || p1 {
            for slot in &mut self.envs {
                if p0 {
                    slot.v5_mdp[0].wait_rem = 0;
                }
                if p1 {
                    slot.v5_mdp[1].wait_rem = 0;
                }
            }
        }
    }

    #[getter]
    pub fn wait1_only(&self) -> bool {
        self.wait1_only_p0 && self.wait1_only_p1
    }

    #[getter]
    pub fn wait1_only_p0(&self) -> bool {
        self.wait1_only_p0
    }

    #[getter]
    pub fn wait1_only_p1(&self) -> bool {
        self.wait1_only_p1
    }

    /// Enables or disables V5 sub-BRF (`path1 < 4`) Banana Farm Path-2 masking for BOTH players.
    pub fn set_forbid_subbrf_farm_p2(&mut self, forbid: bool) {
        self.set_forbid_subbrf_farm_p2_split(forbid, forbid);
    }

    /// Enables or disables V5 sub-BRF (`path1 < 4`) Banana Farm Path-2 masking independently for P0 and P1.
    pub fn set_forbid_subbrf_farm_p2_split(&mut self, p0: bool, p1: bool) {
        self.forbid_subbrf_farm_p2_p0 = p0;
        self.forbid_subbrf_farm_p2_p1 = p1;
        if p0 || p1 {
            for slot in &mut self.envs {
                if p0 {
                    clear_forbidden_subbrf_farm_p2_intent(slot, 0);
                }
                if p1 {
                    clear_forbidden_subbrf_farm_p2_intent(slot, 1);
                }
            }
        }
    }

    #[getter]
    pub fn forbid_subbrf_farm_p2(&self) -> bool {
        self.forbid_subbrf_farm_p2_p0 && self.forbid_subbrf_farm_p2_p1
    }

    #[getter]
    pub fn forbid_subbrf_farm_p2_p0(&self) -> bool {
        self.forbid_subbrf_farm_p2_p0
    }

    #[getter]
    pub fn forbid_subbrf_farm_p2_p1(&self) -> bool {
        self.forbid_subbrf_farm_p2_p1
    }

    /// Configures per-env rush-lock filtering on Rust scripted bots so any locked
    /// `Action::SendBloon { send_idx }` emitted by a bot is stripped before execution
    /// whenever `ep_locked[i] && round < unlock_round[i]`. Set `until_round == 0`
    /// (with `unlock_rounds=None`) to disable.
    #[pyo3(signature = (until_round, locked_send_indices=None, ep_locked=None, unlock_rounds=None))]
    pub fn set_rush_lock_filter<'py>(
        &mut self,
        until_round: u32,
        locked_send_indices: Option<Vec<usize>>,
        ep_locked: Option<PyReadonlyArray1<'py, bool>>,
        unlock_rounds: Option<PyReadonlyArray1<'py, u32>>,
    ) -> PyResult<()> {
        let mut mask = 0u64;
        if let Some(indices) = locked_send_indices {
            let n_sends = self.config.sends.len();
            for sidx in indices {
                if sidx >= 64 || sidx >= n_sends {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "locked_send_index {sidx} out of range (num_sends={n_sends})"
                    )));
                }
                mask |= 1u64 << sidx;
            }
        }
        let has_per_env_rounds = unlock_rounds.is_some();
        self.rush_lock_until_round = until_round;
        self.rush_lock_send_mask = if until_round > 0 || has_per_env_rounds {
            mask
        } else {
            0
        };
        let flags_opt = match ep_locked.as_ref() {
            Some(arr) => {
                let s = arr.as_slice()?;
                if s.len() != self.envs.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "ep_locked length {} != num_envs {}",
                        s.len(),
                        self.envs.len()
                    )));
                }
                Some(s)
            }
            None => None,
        };
        let rounds_opt = match unlock_rounds.as_ref() {
            Some(arr) => {
                let s = arr.as_slice()?;
                if s.len() != self.envs.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unlock_rounds length {} != num_envs {}",
                        s.len(),
                        self.envs.len()
                    )));
                }
                Some(s)
            }
            None => None,
        };
        for (i, slot) in self.envs.iter_mut().enumerate() {
            let locked = flags_opt.map(|f| f[i]).unwrap_or(true);
            let r_i = rounds_opt.map(|r| r[i]).unwrap_or(until_round);
            slot.bot_rush_lock_until_round = if locked { r_i } else { 0 };
            slot.bot_rush_lock_send_mask = if locked && r_i > 0 {
                self.rush_lock_send_mask
            } else {
                0
            };
        }
        Ok(())
    }

    /// Fast per-reset update of per-env rush-lock active flags (`ep_locked`) for Rust scripted bots.
    pub fn set_rush_lock_ep_locked<'py>(
        &mut self,
        ep_locked: PyReadonlyArray1<'py, bool>,
    ) -> PyResult<()> {
        let flags = ep_locked.as_slice()?;
        if flags.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ep_locked length {} != num_envs {}",
                flags.len(),
                self.envs.len()
            )));
        }
        let until_r = self.rush_lock_until_round;
        let mask = self.rush_lock_send_mask;
        for (slot, &locked) in self.envs.iter_mut().zip(flags.iter()) {
            slot.bot_rush_lock_until_round = if locked { until_r } else { 0 };
            slot.bot_rush_lock_send_mask = if locked && until_r > 0 { mask } else { 0 };
        }
        Ok(())
    }

    /// Fast per-reset update of BOTH per-env `ep_locked` flags AND per-env `unlock_rounds`
    /// (e.g. `U[14..26]` from `RandLockController`) for Rust scripted bots.
    pub fn set_rush_lock_per_env<'py>(
        &mut self,
        ep_locked: PyReadonlyArray1<'py, bool>,
        unlock_rounds: PyReadonlyArray1<'py, u32>,
    ) -> PyResult<()> {
        let flags = ep_locked.as_slice()?;
        let rounds = unlock_rounds.as_slice()?;
        if flags.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ep_locked length {} != num_envs {}",
                flags.len(),
                self.envs.len()
            )));
        }
        if rounds.len() != self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unlock_rounds length {} != num_envs {}",
                rounds.len(),
                self.envs.len()
            )));
        }
        let mask = self.rush_lock_send_mask;
        for ((slot, &locked), &until_r) in self
            .envs
            .iter_mut()
            .zip(flags.iter())
            .zip(rounds.iter())
        {
            slot.bot_rush_lock_until_round = if locked { until_r } else { 0 };
            slot.bot_rush_lock_send_mask = if locked && until_r > 0 { mask } else { 0 };
        }
        Ok(())
    }

    /// Returns the active per-env bot rush-lock `until_round` vector (0 = unlocked).
    pub fn get_bot_rush_lock_until_rounds(&self) -> Vec<u32> {
        self.envs
            .iter()
            .map(|s| {
                if s.bot_rush_lock_send_mask != 0 {
                    s.bot_rush_lock_until_round
                } else {
                    0
                }
            })
            .collect()
    }

    /// Captures an exact in-memory `EnvSnapshot` of environment slot `env_idx`.
    pub fn snapshot_env(&self, env_idx: usize) -> PyResult<EnvSnapshot> {
        let slot = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "env_idx {env_idx} out of range (num_envs={})",
                self.envs.len()
            ))
        })?;
        Ok(EnvSnapshot {
            state: slot.state.snapshot(),
            map_idx: slot.map_idx,
            map_slug: self.map_pool[slot.map_idx].map.slug.clone(),
            start_round: slot.start_round,
            prev_round: slot.prev_round,
            rng_state: slot.rng_state,
        })
    }

    /// Zero-copy query of the current round number of environment slot `env_idx`.
    pub fn snapshot_env_round(&self, env_idx: usize) -> PyResult<u32> {
        let slot = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "env_idx {env_idx} out of range (num_envs={})",
                self.envs.len()
            ))
        })?;
        Ok(slot.state.round)
    }

    /// Configures an in-memory replay-forked snapshot archive on this vectorized env.
    /// Inside `step_v5_into_bf16` / `step_spatial_into_bf16`, when an episode terminates (`done == true`),
    /// with probability `fork_prob` the slot is restored to a uniformly random archive snapshot instead of R1.
    /// By default (`include_bots = false`), only ExternalPolicy (neural) slots fork; set `include_bots = true`
    /// to also fork scripted bot slots (cleanly resetting bot internal state after snapshot restore).
    /// When `match_map = true`, episode-end resets pick the next map from `map_pool` FIRST (preserving exact
    /// map-pool sampling weights) and only fork from snapshots whose `map_slug` strictly matches that map
    /// (dropping unmatched archive snapshots by default unless `drop_unmatched = False` is explicitly passed).
    #[pyo3(signature = (snaps, fork_prob, include_bots = false, match_map = false, drop_unmatched = None))]
    pub fn set_fork_archive(
        &mut self,
        snaps: Vec<PyRef<'_, EnvSnapshot>>,
        fork_prob: f32,
        include_bots: bool,
        match_map: bool,
        drop_unmatched: Option<bool>,
    ) -> PyResult<()> {
        let drop_unm = drop_unmatched.unwrap_or(match_map);
        let pool_len = self.map_pool.len();
        let mut states = Vec::with_capacity(snaps.len());
        let mut maps = Vec::with_capacity(snaps.len());
        let mut by_map: Vec<Vec<usize>> = vec![Vec::new(); pool_len];

        for snap in &snaps {
            if !snap.map_slug.is_empty() {
                let mut first_match: Option<usize> = None;
                let snap_idx_out = states.len();
                for (m_idx, entry) in self.map_pool.iter().enumerate() {
                    if entry.map.slug == snap.map_slug {
                        if first_match.is_none() {
                            first_match = Some(m_idx);
                        }
                        by_map[m_idx].push(snap_idx_out);
                    }
                }
                if let Some(target_map_idx) = first_match {
                    states.push(snap.state.clone());
                    maps.push(target_map_idx);
                } else if drop_unm {
                    continue;
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Fork archive snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                        snap.map_slug,
                        snap.map_idx,
                        pool_len
                    )));
                }
            } else if !match_map && snap.map_idx < pool_len {
                // Legacy pre-slug snapshot fallback (disabled when match_map=true)
                let target_map_idx = snap.map_idx;
                let snap_idx_out = states.len();
                states.push(snap.state.clone());
                maps.push(target_map_idx);
                by_map[target_map_idx].push(snap_idx_out);
            } else if drop_unm {
                continue;
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Fork archive snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                    snap.map_slug,
                    snap.map_idx,
                    pool_len
                )));
            }
        }
        self.fork_archive = states;
        self.fork_archive_maps = maps;
        self.fork_archive_by_map = by_map;
        self.fork_prob = if self.fork_archive.is_empty() {
            0.0
        } else {
            fork_prob.clamp(0.0, 1.0)
        };
        self.fork_include_bots = include_bots;
        self.fork_match_map = match_map;
        Ok(())
    }

    /// Updates `fork_prob` (and optionally `include_bots`) without reloading the snapshot archive.
    #[pyo3(signature = (fork_prob, include_bots = None))]
    pub fn set_fork_prob(&mut self, fork_prob: f32, include_bots: Option<bool>) {
        self.fork_prob = if self.fork_archive.is_empty() {
            0.0
        } else {
            fork_prob.clamp(0.0, 1.0)
        };
        if let Some(inc) = include_bots {
            self.fork_include_bots = inc;
        }
    }

    /// Clears the replay-forked state archive and disables episode-end forking.
    pub fn clear_fork_archive(&mut self) {
        self.fork_archive.clear();
        self.fork_archive_maps.clear();
        for b in &mut self.fork_archive_by_map {
            b.clear();
        }
        self.fork_prob = 0.0;
        self.fork_include_bots = false;
        self.fork_match_map = false;
    }

    /// Number of snapshots currently loaded in the fork archive.
    #[getter]
    pub fn fork_archive_len(&self) -> usize {
        self.fork_archive.len()
    }

    /// Whether scripted bot slots are also eligible for fork snapshot restores.
    #[getter]
    pub fn fork_include_bots(&self) -> bool {
        self.fork_include_bots
    }

    /// Whether episode-end forking strictly matches each slot's newly sampled map_slug.
    #[getter]
    pub fn fork_match_map(&self) -> bool {
        self.fork_match_map
    }

    /// Per-map-pool-slot snapshot counts indexed by `map_pool` position.
    pub fn fork_archive_map_counts(&self) -> Vec<usize> {
        self.fork_archive_by_map.iter().map(|v| v.len()).collect()
    }

    /// Pins specific env slots to a fixed `map_pool` index (or `-1` to unlock rotation) and
    /// optionally forbids fork-archive restores (`forbid_fork = true` => clean R1 resets only).
    /// Immediately resets any locked slot currently on a different map onto `map_idx` at R1.
    #[pyo3(signature = (env_indices, map_idx, forbid_fork = true))]
    pub fn set_env_map_locks(
        &mut self,
        env_indices: Vec<usize>,
        map_idx: i32,
        forbid_fork: bool,
    ) -> PyResult<()> {
        if map_idx >= 0 && (map_idx as usize) >= self.map_pool.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "map_idx {} out of range for map_pool len {}",
                map_idx,
                self.map_pool.len()
            )));
        }
        let n = self.envs.len();
        for &ei in &env_indices {
            if ei >= n {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "env_idx {} out of range for num_envs {}",
                    ei, n
                )));
            }
        }
        let norm_map = if map_idx < 0 { -1 } else { map_idx };
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        for &ei in &env_indices {
            let slot = &mut self.envs[ei];
            slot.fixed_map_idx = norm_map;
            slot.forbid_fork = forbid_fork;
            if norm_map >= 0 && slot.map_idx != (norm_map as usize) {
                let sr = if forbid_fork { 1 } else { self.env_start_rounds[ei] };
                slot.reset_in_place(cfg, map_pool, self.env_modes[ei], sr, false);
                self.last_work[ei] = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
            }
        }
        Ok(())
    }

    /// Clears all per-env map locks and fork-forbid flags, restoring normal map rotation & forking.
    pub fn clear_env_map_locks(&mut self) {
        for slot in &mut self.envs {
            slot.fixed_map_idx = -1;
            slot.forbid_fork = false;
        }
    }

    /// Returns `(fixed_map_idx, forbid_fork)` for every env slot.
    pub fn env_map_locks(&self) -> Vec<(i32, bool)> {
        self.envs
            .iter()
            .map(|slot| (slot.fixed_map_idx, slot.forbid_fork))
            .collect()
    }

    /// Rayon-parallel clone of `B = snaps.len()` root snapshots into `B * group_size` consecutive
    /// env slots (`slot = b * group_size + g`), clearing V5 MDP state (`reserved_intent`, `wait_rem`)
    /// and resetting scripted bot state cleanly in one pass with zero JSON/GIL overhead.
    pub fn restore_groups_from_snapshots(
        &mut self,
        py: Python<'_>,
        snaps: Vec<PyRef<'_, EnvSnapshot>>,
        group_size: usize,
    ) -> PyResult<()> {
        let b_cnt = snaps.len();
        if group_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("group_size must be >= 1"));
        }
        let total = b_cnt.checked_mul(group_size).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("B * group_size overflow")
        })?;
        if total > self.envs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "B * group_size ({b_cnt} * {group_size} = {total}) exceeds num_envs ({})",
                self.envs.len()
            )));
        }
        if total == 0 {
            return Ok(());
        }
        let map_pool = &self.map_pool;
        let mut resolved: Vec<(EnvSnapshot, usize)> = Vec::with_capacity(b_cnt);
        let mut group_works: Vec<u16> = Vec::with_capacity(b_cnt);
        for snap in &snaps {
            let target_map_idx = if !snap.map_slug.is_empty() {
                map_pool
                    .iter()
                    .position(|e| e.map.slug == snap.map_slug)
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                            snap.map_slug,
                            snap.map_idx,
                            map_pool.len()
                        ))
                    })?
            } else if snap.map_idx < map_pool.len() {
                snap.map_idx
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                    snap.map_slug,
                    snap.map_idx,
                    map_pool.len()
                )));
            };
            let mut sc = (**snap).clone();
            sc.map_idx = target_map_idx;
            let w = (sc.state.players[0].bloons.len() + sc.state.players[1].bloons.len())
                .min(u16::MAX as usize) as u16;
            group_works.push(w);
            resolved.push((sc, target_map_idx));
        }

        let modes = &self.env_modes;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        py.allow_threads(|| {
            (0..total).into_par_iter().for_each(|slot_idx| {
                let b = slot_idx / group_size;
                let (ref snap_b, _) = resolved[b];
                let slot = unsafe { envs_ptr.get_mut(slot_idx) };
                let _ = slot.restore_from_snapshot(snap_b, map_pool, modes[slot_idx]);
            });
        });
        for b in 0..b_cnt {
            let w = group_works[b];
            let base = b * group_size;
            self.last_work[base..base + group_size].fill(w);
        }
        Ok(())
    }

    /// Restores environment slot `env_idx` bit-for-bit from `snap`.
    pub fn restore_env(&mut self, env_idx: usize, snap: &EnvSnapshot) -> PyResult<()> {
        let n = self.envs.len();
        let mode = *self.env_modes.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "env_idx {env_idx} out of range (num_envs={n})"
            ))
        })?;
        let slot = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "env_idx {env_idx} out of range (num_envs={n})"
            ))
        })?;
        slot.restore_from_snapshot(snap, &self.map_pool, mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.last_work[env_idx] = (slot.state.players[0].bloons.len()
            + slot.state.players[1].bloons.len())
        .min(u16::MAX as usize) as u16;
        Ok(())
    }

    /// Broadcast-restores `snap` into ALL `num_envs` slots in parallel (ideal for 10k-fork Critic Audits!).
    pub fn restore_all_from_snapshot(&mut self, py: Python<'_>, snap: &EnvSnapshot) -> PyResult<()> {
        let n = self.envs.len();
        let map_pool = &self.map_pool;
        let modes = &self.env_modes;
        let target_map_idx = if !snap.map_slug.is_empty() {
            map_pool
                .iter()
                .position(|e| e.map.slug == snap.map_slug)
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                        snap.map_slug,
                        snap.map_idx,
                        map_pool.len()
                    ))
                })?
        } else if snap.map_idx < map_pool.len() {
            snap.map_idx
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Snapshot map '{}' (idx {}) not found in env map_pool (len {})",
                snap.map_slug,
                snap.map_idx,
                map_pool.len()
            )));
        };
        let mut snap_resolved = snap.clone();
        snap_resolved.map_idx = target_map_idx;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        py.allow_threads(|| {
            (0..n).into_par_iter().for_each(|idx| {
                let slot = unsafe { envs_ptr.get_mut(idx) };
                let _ = slot.restore_from_snapshot(&snap_resolved, map_pool, modes[idx]);
            });
        });
        let w = (snap.state.players[0].bloons.len() + snap.state.players[1].bloons.len())
            .min(u16::MAX as usize) as u16;
        self.last_work.fill(w);
        Ok(())
    }

    /// Captures a serialized bytes snapshot of environment slot `env_idx`.
    pub fn snapshot_env_bytes<'py>(&self, py: Python<'py>, env_idx: usize) -> PyResult<Bound<'py, PyBytes>> {
        let snap = self.snapshot_env(env_idx)?;
        snap.to_bytes(py)
    }

    /// Restores environment slot `env_idx` from serialized snapshot bytes.
    pub fn restore_env_bytes(&mut self, env_idx: usize, data: &[u8]) -> PyResult<()> {
        let snap = EnvSnapshot::decode_bytes(data).map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.restore_env(env_idx, &snap)
    }

    /// Broadcast-restores serialized snapshot bytes into ALL `num_envs` slots in parallel.
    pub fn restore_all_from_bytes(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        let snap = EnvSnapshot::decode_bytes(data).map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.restore_all_from_snapshot(py, &snap)
    }

    /// Lightweight diagnostic summary of environment slot `env_idx` (round, tick, lives, cash, eco, towers, bloons).
    pub fn get_env_summary<'py>(&self, py: Python<'py>, env_idx: usize) -> PyResult<Bound<'py, PyDict>> {
        let slot = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "env_idx {env_idx} out of range (num_envs={})",
                self.envs.len()
            ))
        })?;
        let st = &slot.state;
        let d = PyDict::new(py);
        d.set_item("round", st.round)?;
        d.set_item("tick", st.tick)?;
        d.set_item("time_s", st.time_s)?;
        d.set_item("map_slug", &self.map_pool[slot.map_idx].map.slug)?;
        d.set_item("lives", [st.players[0].lives, st.players[1].lives])?;
        d.set_item("cash", [st.players[0].cash, st.players[1].cash])?;
        d.set_item("eco", [st.players[0].eco, st.players[1].eco])?;
        d.set_item("num_towers", [st.players[0].towers.len(), st.players[1].towers.len()])?;
        d.set_item("num_bloons", [st.players[0].bloons.len(), st.players[1].bloons.len()])?;
        d.set_item("winner", st.winner.map(|w| match w {
            Winner::Player0 => 0i32,
            Winner::Player1 => 1i32,
            Winner::Draw => 2i32,
        }))?;
        Ok(d)
    }

    /// Extracts current v4 spatial bf16 observations & legality masks WITHOUT resetting or stepping
    /// (use immediately after `restore_env` / `restore_all_from_snapshot` before rolling out!).
    #[pyo3(signature = (obs_p0, type_mask_p0, coarse_bits_p0=None, obs_p1=None, type_mask_p1=None, coarse_bits_p1=None, map_ids=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn extract_obs_spatial_into_bf16<'py>(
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
        if obs_p0.shape() != [n, V4_OBS_DIM] || type_mask_p0.shape() != [n, SPATIAL_NUM_TYPES] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "extract_obs_spatial_into_bf16 p0 buffer shape mismatch",
            ));
        }
        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(cb0) => {
                if cb0.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "extract_obs_spatial_into_bf16 coarse_bits_p0 shape mismatch",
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
                            "extract_obs_spatial_into_bf16: coarse_bits_p1 provided without obs_p1/type_mask_p1",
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
                    let compact_g = if cols == V4_P1_COMPACT_DIM {
                        true
                    } else if cols == V4_OBS_DIM {
                        false
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "extract_obs_spatial_into_bf16 obs_p1 cols must be {V4_P1_COMPACT_DIM} (compact) or {V4_OBS_DIM} (full), got {cols}"
                        )));
                    };
                    if tm1.shape() != [rows, SPATIAL_NUM_TYPES] {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "extract_obs_spatial_into_bf16 type_mask_p1 shape mismatch",
                        ));
                    }
                    let layout = if rows == 0 {
                        if n_ext != 0 {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "extract_obs_spatial_into_bf16 p1 rows==0 invalid when num_external_p1 > 0",
                            ));
                        }
                        P1Layout::None
                    } else if rows == n_ext {
                        P1Layout::Compact
                    } else if rows == n {
                        P1Layout::Full
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "extract_obs_spatial_into_bf16 p1 row count mismatch",
                        ));
                    };
                    let (h_cb1, p_cb1) = match coarse_bits_p1.as_mut() {
                        Some(cb1) => {
                            if cb1.shape() != [rows, 3, SPATIAL_WORDS] {
                                return Err(pyo3::exceptions::PyValueError::new_err(
                                    "extract_obs_spatial_into_bf16 coarse_bits_p1 shape mismatch",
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

        let map_pool = &self.map_pool;
        let slot_to_ext = &self.slot_to_ext_idx;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        py.allow_threads(|| {
            (0..n).into_par_iter().for_each(|idx| {
                let slot = unsafe { envs_ptr.get_mut(idx) };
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
        Ok(())
    }

    /// Extracts current discrete v2/v3 bf16 observations & masks WITHOUT resetting or stepping.
    #[pyo3(signature = (obs_p0, mask_p0, obs_p1=None, mask_p1=None, map_ids=None))]
    pub fn extract_obs_into_bf16<'py>(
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
        if obs_p0.shape() != [n, obs_dim] || mask_p0.shape() != [n, NUM_ACTIONS] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "extract_obs_into_bf16 p0 buffer shape mismatch",
            ));
        }
        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let m0_ptr = SendMutPtr(mask_p0.as_slice_mut()?.as_mut_ptr());
        let (p1_layout, p1_width, p1_cols, o1_ptr, m1_ptr) =
            match (obs_p1.as_mut(), mask_p1.as_mut()) {
                (None, None) => (
                    P1Layout::None,
                    P1ObsWidth::GlobalOnly,
                    0usize,
                    SendMutPtr(std::ptr::null_mut()),
                    SendMutPtr(std::ptr::null_mut()),
                ),
                (Some(o1), Some(m1)) => {
                    let rows = o1.shape()[0];
                    let cols = o1.shape()[1];
                    let width = match cols {
                        GLOBAL_FEAT_DIM => P1ObsWidth::GlobalOnly,
                        V3_P1_COMPACT_DIM => P1ObsWidth::V3Compact,
                        OBS_DIM => P1ObsWidth::V2Full,
                        V3_OBS_DIM => P1ObsWidth::V3Full,
                        _ => {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "extract_obs_into_bf16 obs_p1 unsupported column width",
                            ))
                        }
                    };
                    if m1.shape() != [rows, NUM_ACTIONS] {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "extract_obs_into_bf16 mask_p1 shape mismatch",
                        ));
                    }
                    let layout = if rows == 0 {
                        if n_ext != 0 {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "extract_obs_into_bf16 p1 rows==0 invalid when num_external_p1 > 0",
                            ));
                        }
                        P1Layout::None
                    } else if rows == n_ext {
                        P1Layout::Compact
                    } else if rows == n {
                        P1Layout::Full
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "extract_obs_into_bf16 p1 row count mismatch",
                        ));
                    };
                    (
                        layout,
                        width,
                        cols,
                        SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                        SendMutPtr(m1.as_slice_mut()?.as_mut_ptr()),
                    )
                }
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "obs_p1 and mask_p1 must both be provided or both None",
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
        let use_v3 = self.use_v3_obs;
        let map_pool = &self.map_pool;
        let slot_to_ext = &self.slot_to_ext_idx;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        py.allow_threads(|| {
            (0..n).into_par_iter().for_each(|idx| {
                let slot = unsafe { envs_ptr.get_mut(idx) };
                let cache = &map_pool[slot.map_idx].cache;
                let o0_row = unsafe { o0_ptr.slice_mut(idx * obs_dim, obs_dim) };
                let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                compute_action_mask_cached_into(&slot.state, 0, cache, &mut slot.mask_cache[0], m0_row);
                if has_map_ids {
                    unsafe { map_id_ptr.write_at(idx, slot.map_idx as i64) };
                }
                match p1_layout {
                    P1Layout::None => extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None),
                    P1Layout::Compact => {
                        let ext_i = slot_to_ext[idx];
                        if ext_i != usize::MAX {
                            let m1_row = unsafe { m1_ptr.slice_mut(ext_i * NUM_ACTIONS, NUM_ACTIONS) };
                            compute_action_mask_cached_into(&slot.state, 1, cache, &mut slot.mask_cache[1], m1_row);
                            let o1_row = unsafe { o1_ptr.slice_mut(ext_i * p1_cols, p1_cols) };
                            extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, Some(o1_row));
                        } else {
                            extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, None);
                        }
                    }
                    P1Layout::Full => {
                        let m1_row = unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                        if slot_to_ext[idx] != usize::MAX {
                            compute_action_mask_cached_into(&slot.state, 1, cache, &mut slot.mask_cache[1], m1_row);
                            let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_cols, p1_cols) };
                            extract_pair_bf16(slot, cache, use_v3, o0_row, p1_width, Some(o1_row));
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
                            is_forked: 0,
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
                            is_forked: 0,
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
                    let compact_g = if cols == V4_P1_COMPACT_DIM {
                        true
                    } else if cols == V4_OBS_DIM {
                        false
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "reset_spatial_into_bf16 obs_p1 cols must be {V4_P1_COMPACT_DIM} (compact) or {V4_OBS_DIM} (full), got {cols}"
                        )));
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
    #[pyo3(signature = (type_p0, coarse_p0, fine_p0, type_p1, coarse_p1, fine_p1, obs_p0, type_mask_p0, coarse_bits_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, type_mask_p1=None, coarse_bits_p1=None, map_ids=None, is_forked_out=None))]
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
        mut is_forked_out: Option<PyReadwriteArray1<'py, u8>>,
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
                    let compact_g = if cols == V4_P1_COMPACT_DIM {
                        true
                    } else if cols == V4_OBS_DIM {
                        false
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "step_spatial_into_bf16 obs_p1 cols must be {V4_P1_COMPACT_DIM} (compact) or {V4_OBS_DIM} (full), got {cols}"
                        )));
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
        let (has_is_forked, is_forked_ptr) = match is_forked_out.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err("is_forked_out length mismatch"));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        if self.env_modes.contains(&22) {
            self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);
        }

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let v5_oracles = &self.v5_oracles;
        let fork_archive = &self.fork_archive;
        let fork_archive_maps = &self.fork_archive_maps;
        let fork_archive_by_map = &self.fork_archive_by_map;
        let fork_prob = self.fork_prob;
        let fork_include_bots = self.fork_include_bots;
        let fork_match_map = self.fork_match_map;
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

                            let (r0, done, cur_round, win_code, work, is_forked) = slot.step_slot_spatial(
                                (t0, c0, f0),
                                (t1, c1, f1),
                                modes[idx],
                                frame_skip,
                                max_ticks,
                                shaping,
                                cfg,
                                map_pool,
                                v5_oracles,
                                fork_archive,
                                fork_archive_maps,
                                fork_archive_by_map,
                                fork_prob,
                                fork_include_bots,
                                fork_match_map,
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
                                is_forked,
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
                    if has_is_forked {
                        is_forked_ptr.write_at(s.idx, s.is_forked);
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
            22 | 26 => OpponentKind::ScriptedDfaRef(DfaReferenceBot::new()),
            23 | 32 => OpponentKind::ScriptedR13Punisher(R13AllOutPunisherBot::new()),
            _ => OpponentKind::ScriptedProFarm(ProFarmBot::new()),
        };
        let opp_name = match &opp {
            OpponentKind::ScriptedMacro(_) => "MacroBot",
            OpponentKind::ScriptedAgro(_) => "AgroBot",
            OpponentKind::ScriptedProFarm(_) => "ProFarmBot",
            OpponentKind::ScriptedFarmAllOut(_) => "FarmAllOutBot",
            OpponentKind::ScriptedGreedy(_) => "GreedyExploiterBot",
            OpponentKind::ScriptedGrandmaster(_) => "GrandmasterDfaBot",
            OpponentKind::ScriptedDfaRef(_) => "DfaReferenceBot",
            OpponentKind::ScriptedR13Punisher(_) => "R13AllOutPunisherBot",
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
                extract_observation_v4_into(&st, 0, &entry.cache.zones, &mut obs);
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
                    OpponentKind::ScriptedDfaRef(b) => b.decide_into_with_oracle(
                        &st,
                        1,
                        self.v5_oracles.get(map_index % self.map_pool.len()).and_then(|o| o.as_ref()),
                        &mut bot_buf,
                    ),
                    OpponentKind::ScriptedR13Punisher(b) => b.decide_into_with_oracle(
                        &st,
                        1,
                        self.v5_oracles.get(map_index % self.map_pool.len()).and_then(|o| o.as_ref()),
                        &mut bot_buf,
                    ),
                    OpponentKind::ScriptedMeta(b) => b.decide_into(&st, 1, &mut bot_buf),
                    OpponentKind::ExternalPolicy => bot_buf.clear(),
                }
                st.step(&p0_buf[..p0_len], &bot_buf);
                apply_rl_toggle_cooldowns(&mut st, 0, act);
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

    /// Lazily builds & returns the V5 micro-aware Option A candidate tables across all active maps:
    ///   - `cand_feats`: `(M, 3, K, 15)` float32 (`valid, x_norm, y_norm, score_ai, score_sent,
    ///     score_total, pct, dist_track, cov55, cov132, straight, bend, ai_frac, sent_frac, clearance`)
    ///   - `cand_xy`: `(M, 3, K, 2)` float32 raw pixel coordinates
    #[pyo3(signature = (k_per_kind=128))]
    pub fn v5_oracle_table<'py>(
        &mut self,
        py: Python<'py>,
        k_per_kind: usize,
    ) -> PyResult<(Bound<'py, PyArray4<f32>>, Bound<'py, PyArray4<f32>>)> {
        let k = k_per_kind.max(1);
        if k > 128 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "v5_oracle_table supports k_per_kind <= 128 (2x u64 bitmask)",
            ));
        }
        let cfg = self.config.clone();
        let cache_dir = self.data_dir.join("oracle_cache");
        let maps: Vec<Arc<BattleMap>> = self.map_pool.iter().map(|e| e.map.clone()).collect();
        if self.v5_oracles.len() != maps.len() {
            self.v5_oracles.resize(maps.len(), None);
        }
        let missing: Vec<usize> = (0..maps.len())
            .filter(|&i| self.v5_oracles[i].as_ref().map(|c| c.k_per_kind != k).unwrap_or(true))
            .collect();
        if !missing.is_empty() {
            let built: Vec<(usize, V5OracleCandidates)> = py.allow_threads(|| {
                missing
                    .iter()
                    .map(|&i| (i, build_v5_oracle_candidates_cached(&maps[i], &cfg, k, &cache_dir)))
                    .collect()
            });
            for (i, cand) in built {
                self.v5_oracles[i] = Some(cand);
            }
        }
        let nm = maps.len();
        let mut feats_flat = Vec::with_capacity(nm * 3 * k * V5_ORACLE_FEAT_DIM);
        let mut xy_flat = Vec::with_capacity(nm * 3 * k * 2);
        for opt in &self.v5_oracles {
            let c = opt.as_ref().unwrap();
            for kind in 0..3 {
                for f in &c.cand_feats[kind] {
                    feats_flat.extend_from_slice(f);
                }
                for xy in &c.cand_xy[kind] {
                    xy_flat.extend_from_slice(xy);
                }
            }
        }
        Ok((
            PyArray1::from_vec(py, feats_flat)
                .reshape([nm, 3, k, V5_ORACLE_FEAT_DIM])
                .unwrap(),
            PyArray1::from_vec(py, xy_flat).reshape([nm, 3, k, 2]).unwrap(),
        ))
    }

    /// On-demand 16-bit (`4×4`) micro legality masks for V5 `"resunet_micro"` mode.
    pub fn get_v5_micro_bits_into<'py>(
        &mut self,
        player_idx: usize,
        env_indices: PyReadonlyArray1<'py, i64>,
        tower_slots: PyReadonlyArray1<'py, i64>,
        coarse_cells: PyReadonlyArray1<'py, i64>,
        mut out_u16: PyReadwriteArray1<'py, u16>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        let eidx = env_indices.as_slice()?;
        let tsl = tower_slots.as_slice()?;
        let ccs = coarse_cells.as_slice()?;
        let k = eidx.len();
        if tsl.len() != k || ccs.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "get_v5_micro_bits_into input length mismatch",
            ));
        }
        let out_s = out_u16.as_slice_mut()?;
        if out_s.len() < k {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "get_v5_micro_bits_into output buffer too small",
            ));
        }
        let n_envs = self.envs.len();
        for i in 0..k {
            let ei = eidx[i];
            let ts = tsl[i];
            let cc = ccs[i];
            if ei < 0 || (ei as usize) >= n_envs || ts < 0 || ts >= 3 || cc < 0 || (cc as usize) >= SPATIAL_CELLS {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "get_v5_micro_bits_into index out of range",
                ));
            }
            let slot = &self.envs[ei as usize];
            let fbits = slot.state.map.spatial_grid.fine_mask_for_cell(
                ts as usize,
                cc as usize,
                &slot.state.players[pi].towers,
                &slot.state.config.towers,
            );
            out_s[i] = fine64_to_micro16(fbits);
        }
        Ok(())
    }

    /// Fused P0 + P1 on-demand 16-bit (`4×4`) micro legality masks for V5 `"resunet_micro"` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn get_v5_micro_bits_both_into<'py>(
        &mut self,
        env_idx_p0: PyReadonlyArray1<'py, i64>,
        slots_p0: PyReadonlyArray1<'py, i64>,
        coarse_p0: PyReadonlyArray1<'py, i64>,
        env_idx_p1: PyReadonlyArray1<'py, i64>,
        slots_p1: PyReadonlyArray1<'py, i64>,
        coarse_p1: PyReadonlyArray1<'py, i64>,
        mut out_u16: PyReadwriteArray1<'py, u16>,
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
            return Err(pyo3::exceptions::PyValueError::new_err(
                "get_v5_micro_bits_both_into len mismatch",
            ));
        }
        let k_tot = k0.checked_add(k1).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("k overflow"))?;
        let out_s = out_u16.as_slice_mut()?;
        if out_s.len() < k_tot {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "get_v5_micro_bits_both_into out too small",
            ));
        }
        let n_envs = self.envs.len();
        for i in 0..k0 {
            let ei = e0[i];
            let ts = s0[i];
            let cc = c0[i];
            if ei < 0 || (ei as usize) >= n_envs || ts < 0 || ts >= 3 || cc < 0 || (cc as usize) >= SPATIAL_CELLS {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "get_v5_micro_bits_both_into p0 index out of range",
                ));
            }
            let slot = &self.envs[ei as usize];
            out_s[i] = fine64_to_micro16(slot.state.map.spatial_grid.fine_mask_for_cell(
                ts as usize,
                cc as usize,
                &slot.state.players[0].towers,
                &slot.state.config.towers,
            ));
        }
        for i in 0..k1 {
            let ei = e1[i];
            let ts = s1[i];
            let cc = c1[i];
            if ei < 0 || (ei as usize) >= n_envs || ts < 0 || ts >= 3 || cc < 0 || (cc as usize) >= SPATIAL_CELLS {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "get_v5_micro_bits_both_into p1 index out of range",
                ));
            }
            let slot = &self.envs[ei as usize];
            out_s[k0 + i] = fine64_to_micro16(slot.state.map.spatial_grid.fine_mask_for_cell(
                ts as usize,
                cc as usize,
                &slot.state.players[1].towers,
                &slot.state.config.towers,
            ));
        }
        Ok(())
    }

    /// Zero-allocation V5 reset into bf16 obs `(N, 1102)`, type masks `(N, 51)`, 24-bit pointer masks
    /// `(N, 14) u32`, and placement masks (`cand_bits_p0 (N, 3, 2) u64` for `"oracle_ptr"` OR
    /// `coarse_bits_p0 (N, 3, 19) u64` for `"resunet_micro"`).
    /// Supports both full `(rows, 1102)` and compact `(rows, 46)` `obs_p1`!
    #[pyo3(signature = (obs_p0, type_mask_p0, ptr_mask_p0, place_mode="oracle_ptr", cand_bits_p0=None, coarse_bits_p0=None, obs_p1=None, type_mask_p1=None, ptr_mask_p1=None, cand_bits_p1=None, coarse_bits_p1=None, map_ids=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn reset_v5_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        obs_p0: PyReadwriteArray2<'py, u16>,
        type_mask_p0: PyReadwriteArray2<'py, bool>,
        ptr_mask_p0: PyReadwriteArray2<'py, u32>,
        place_mode: &str,
        cand_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        ptr_mask_p1: Option<PyReadwriteArray2<'py, u32>>,
        cand_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        map_ids: Option<PyReadwriteArray1<'py, i64>>,
    ) -> PyResult<()> {
        self.v5_reset_or_extract_bf16(
            py,
            true,
            obs_p0,
            type_mask_p0,
            ptr_mask_p0,
            place_mode,
            cand_bits_p0,
            coarse_bits_p0,
            obs_p1,
            type_mask_p1,
            ptr_mask_p1,
            cand_bits_p1,
            coarse_bits_p1,
            map_ids,
            None,
        )
    }

    /// Extracts current V5 bf16 obs & masks WITHOUT resetting (e.g. immediately after `restore_env`).
    /// Pass `indices` (1-D int64 env indices) to extract ONLY a subset of envs (avoids full-batch overhead on sparse forks).
    #[pyo3(signature = (obs_p0, type_mask_p0, ptr_mask_p0, place_mode="oracle_ptr", cand_bits_p0=None, coarse_bits_p0=None, obs_p1=None, type_mask_p1=None, ptr_mask_p1=None, cand_bits_p1=None, coarse_bits_p1=None, map_ids=None, indices=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn extract_obs_v5_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        obs_p0: PyReadwriteArray2<'py, u16>,
        type_mask_p0: PyReadwriteArray2<'py, bool>,
        ptr_mask_p0: PyReadwriteArray2<'py, u32>,
        place_mode: &str,
        cand_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        ptr_mask_p1: Option<PyReadwriteArray2<'py, u32>>,
        cand_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        map_ids: Option<PyReadwriteArray1<'py, i64>>,
        indices: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<()> {
        self.v5_reset_or_extract_bf16(
            py,
            false,
            obs_p0,
            type_mask_p0,
            ptr_mask_p0,
            place_mode,
            cand_bits_p0,
            coarse_bits_p0,
            obs_p1,
            type_mask_p1,
            ptr_mask_p1,
            cand_bits_p1,
            coarse_bits_p1,
            map_ids,
            indices,
        )
    }

    /// Zero-allocation fused parallel V5 Semi-MDP step (`Wait(1,4,12)` + Purchase Intents + 14 Pointer
    /// Verbs + Dual `oracle_ptr` / `resunet_micro` placement). Returns `done_count`.
    #[pyo3(signature = (
        type_p0,
        arg1_p0,
        arg2_p0,
        type_p1,
        arg1_p1,
        arg2_p1,
        obs_p0,
        type_mask_p0,
        ptr_mask_p0,
        rew_p0,
        dones_f32,
        rounds,
        winners,
        awake_p0,
        dt_p0,
        place_mode="oracle_ptr",
        cand_bits_p0=None,
        coarse_bits_p0=None,
        obs_p1=None,
        type_mask_p1=None,
        ptr_mask_p1=None,
        cand_bits_p1=None,
        coarse_bits_p1=None,
        awake_p1=None,
        dt_p1=None,
        map_ids=None,
        is_forked_out=None,
        rew_p1=None,
        force_wake=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn step_v5_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        type_p0: PyReadonlyArray1<'py, i64>,
        arg1_p0: PyReadonlyArray1<'py, i64>,
        arg2_p0: PyReadonlyArray1<'py, i64>,
        type_p1: Option<PyReadonlyArray1<'py, i64>>,
        arg1_p1: Option<PyReadonlyArray1<'py, i64>>,
        arg2_p1: Option<PyReadonlyArray1<'py, i64>>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut type_mask_p0: PyReadwriteArray2<'py, bool>,
        mut ptr_mask_p0: PyReadwriteArray2<'py, u32>,
        mut rew_p0: PyReadwriteArray1<'py, f32>,
        mut dones_f32: PyReadwriteArray1<'py, f32>,
        mut rounds: PyReadwriteArray1<'py, i32>,
        mut winners: PyReadwriteArray1<'py, i32>,
        mut awake_p0: PyReadwriteArray1<'py, u8>,
        mut dt_p0: PyReadwriteArray1<'py, u8>,
        place_mode: &str,
        mut cand_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut ptr_mask_p1: Option<PyReadwriteArray2<'py, u32>>,
        mut cand_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut awake_p1: Option<PyReadwriteArray1<'py, u8>>,
        mut dt_p1: Option<PyReadwriteArray1<'py, u8>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
        mut is_forked_out: Option<PyReadwriteArray1<'py, u8>>,
        mut rew_p1: Option<PyReadwriteArray1<'py, f32>>,
        force_wake: bool,
    ) -> PyResult<usize> {
        let pmode = V5PlaceMode::from_str_mode(place_mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if pmode == V5PlaceMode::OraclePtr || self.env_modes.contains(&22) {
            self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);
        }

        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let t0_s = type_p0.as_slice()?;
        let a10_s = arg1_p0.as_slice()?;
        let a20_s = arg2_p0.as_slice()?;
        if t0_s.len() != n || a10_s.len() != n || a20_s.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "step_v5_into_bf16 p0 action length mismatch",
            ));
        }
        let t0_ptr = SendConstPtr(t0_s.as_ptr());
        let a10_ptr = SendConstPtr(a10_s.as_ptr());
        let a20_ptr = SendConstPtr(a20_s.as_ptr());

        let (a1_layout, t1_ptr, a11_ptr, a21_ptr) =
            match (type_p1.as_ref(), arg1_p1.as_ref(), arg2_p1.as_ref()) {
                (None, None, None) => {
                    if n_ext > 0 {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_v5_into_bf16 p1 actions required when num_external_p1 > 0",
                        ));
                    }
                    (
                        P1Layout::None,
                        SendConstPtr(std::ptr::null()),
                        SendConstPtr(std::ptr::null()),
                        SendConstPtr(std::ptr::null()),
                    )
                }
                (Some(t1), Some(a1), Some(a2)) => {
                    let ts = t1.as_slice()?;
                    let a1s = a1.as_slice()?;
                    let a2s = a2.as_slice()?;
                    if ts.len() != a1s.len() || ts.len() != a2s.len() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_v5_into_bf16 p1 action lengths mismatch",
                        ));
                    }
                    let lay = if n_ext == 0 {
                        P1Layout::None
                    } else if ts.len() == n_ext {
                        P1Layout::Compact
                    } else if ts.len() == n {
                        P1Layout::Full
                    } else {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_v5_into_bf16 p1 action len invalid",
                        ));
                    };
                    (
                        lay,
                        SendConstPtr(ts.as_ptr()),
                        SendConstPtr(a1s.as_ptr()),
                        SendConstPtr(a2s.as_ptr()),
                    )
                }
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "type_p1, arg1_p1, arg2_p1 must all be Some or all None",
                    ));
                }
            };

        if obs_p0.shape() != [n, V5_OBS_DIM]
            || type_mask_p0.shape() != [n, V5_NUM_TYPES]
            || ptr_mask_p0.shape() != [n, V5_NUM_PTR_TYPES]
            || rew_p0.shape() != [n]
            || dones_f32.shape() != [n]
            || rounds.shape() != [n]
            || winners.shape() != [n]
            || awake_p0.shape() != [n]
            || dt_p0.shape() != [n]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "step_v5_into_bf16 p0 buffer shape mismatch",
            ));
        }

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let pm0_ptr = SendMutPtr(ptr_mask_p0.as_slice_mut()?.as_mut_ptr());
        let r0_ptr = SendMutPtr(rew_p0.as_slice_mut()?.as_mut_ptr());
        let done_ptr = SendMutPtr(dones_f32.as_slice_mut()?.as_mut_ptr());
        let rnd_ptr = SendMutPtr(rounds.as_slice_mut()?.as_mut_ptr());
        let win_ptr = SendMutPtr(winners.as_slice_mut()?.as_mut_ptr());
        let aw0_ptr = SendMutPtr(awake_p0.as_slice_mut()?.as_mut_ptr());
        let dt0_ptr = SendMutPtr(dt_p0.as_slice_mut()?.as_mut_ptr());

        let (has_cand0, cand0_ptr) = match cand_bits_p0.as_mut() {
            Some(arr) => {
                if arr.shape() != [n, 3, 2] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16 cand_bits_p0 shape must be (N, 3, 2)",
                    ));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(arr) => {
                if arr.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16 coarse_bits_p0 shape mismatch",
                    ));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let (
            p1_out_layout,
            p1_compact,
            p1_obs_cols,
            o1_ptr,
            tm1_ptr,
            pm1_ptr,
            has_cand1,
            cand1_ptr,
            has_cb1,
            cb1_ptr,
            has_aw1,
            aw1_ptr,
            has_dt1,
            dt1_ptr,
        ) = match (obs_p1.as_mut(), type_mask_p1.as_mut(), ptr_mask_p1.as_mut()) {
            (None, None, None) => {
                if cand_bits_p1.is_some() || coarse_bits_p1.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16: p1 placement bits provided without obs_p1/type_mask_p1/ptr_mask_p1",
                    ));
                }
                (
                    P1Layout::None,
                    false,
                    0usize,
                    SendMutPtr(std::ptr::null_mut()),
                    SendMutPtr(std::ptr::null_mut()),
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                )
            }
            (Some(o1), Some(tm1), Some(pm1)) => {
                let rows = o1.shape()[0];
                let cols = o1.shape()[1];
                let compact = if cols == V5_P1_COMPACT_DIM {
                    true
                } else if cols == V5_OBS_DIM {
                    false
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "step_v5_into_bf16 obs_p1 cols must be {V5_P1_COMPACT_DIM} or {V5_OBS_DIM}, got {cols}"
                    )));
                };
                if tm1.shape() != [rows, V5_NUM_TYPES] || pm1.shape() != [rows, V5_NUM_PTR_TYPES] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16 p1 mask shape mismatch",
                    ));
                }
                let lay = if rows == 0 {
                    if n_ext != 0 {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "step_v5_into_bf16 p1 rows==0 invalid when num_external_p1 > 0",
                        ));
                    }
                    P1Layout::None
                } else if rows == n_ext {
                    P1Layout::Compact
                } else if rows == n {
                    P1Layout::Full
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16 p1 row count mismatch",
                    ));
                };
                let (hc1, pc1) = match cand_bits_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows, 3, 2] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "step_v5_into_bf16 cand_bits_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                let (hcb1, pcb1) = match coarse_bits_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows, 3, SPATIAL_WORDS] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "step_v5_into_bf16 coarse_bits_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                let (haw1, paw1) = match awake_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "step_v5_into_bf16 awake_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                let (hdt1, pdt1) = match dt_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "step_v5_into_bf16 dt_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                (
                    lay,
                    compact,
                    cols,
                    SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                    SendMutPtr(tm1.as_slice_mut()?.as_mut_ptr()),
                    SendMutPtr(pm1.as_slice_mut()?.as_mut_ptr()),
                    hc1,
                    pc1,
                    hcb1,
                    pcb1,
                    haw1,
                    paw1,
                    hdt1,
                    pdt1,
                )
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "obs_p1, type_mask_p1, ptr_mask_p1 must all be Some or all None",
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

        let (has_is_forked, is_forked_ptr) = match is_forked_out.as_mut() {
            Some(arr) => {
                if arr.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "is_forked_out length mismatch",
                    ));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let (has_r1, r1_ptr) = match rew_p1.as_mut() {
            Some(arr) => {
                let expected = match p1_out_layout {
                    P1Layout::Compact => n_ext,
                    P1Layout::Full => n,
                    P1Layout::None => arr.shape()[0],
                };
                if arr.shape() != [expected] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_v5_into_bf16 rew_p1 length mismatch",
                    ));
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
        let v5_oracles = &self.v5_oracles;
        let fork_archive = &self.fork_archive;
        let fork_archive_maps = &self.fork_archive_maps;
        let fork_archive_by_map = &self.fork_archive_by_map;
        let fork_prob = self.fork_prob;
        let fork_include_bots = self.fork_include_bots;
        let fork_match_map = self.fork_match_map;
        let disable_reserve = self.disable_reserve;
        let wait1_only_p0 = self.wait1_only_p0;
        let wait1_only_p1 = self.wait1_only_p1;
        let forbid_subbrf_farm_p2_p0 = self.forbid_subbrf_farm_p2_p0;
        let forbid_subbrf_farm_p2_p1 = self.forbid_subbrf_farm_p2_p1;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let n_threads = rayon::current_num_threads().max(1);
        if self.v5_scalar_bufs.len() < n_threads {
            let cap = (n / n_threads) + 64;
            self.v5_scalar_bufs
                .resize_with(n_threads, || Vec::with_capacity(cap));
        }
        for b in &mut self.v5_scalar_bufs {
            b.clear();
        }
        let bufs_ptr = SendMutPtr(self.v5_scalar_bufs.as_mut_ptr());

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
                            let a0 = V5Action {
                                action_type: unsafe { t0_ptr.read_at(idx) }.max(0) as usize,
                                arg1: unsafe { a10_ptr.read_at(idx) }.max(0) as usize,
                                arg2: unsafe { a20_ptr.read_at(idx) }.max(0) as usize,
                            };
                            let ext_i = slot_to_ext[idx];
                            let a1 = match a1_layout {
                                P1Layout::None => V5Action::default(),
                                P1Layout::Compact => {
                                    if ext_i != usize::MAX {
                                        V5Action {
                                            action_type: unsafe { t1_ptr.read_at(ext_i) }.max(0) as usize,
                                            arg1: unsafe { a11_ptr.read_at(ext_i) }.max(0) as usize,
                                            arg2: unsafe { a21_ptr.read_at(ext_i) }.max(0) as usize,
                                        }
                                    } else {
                                        V5Action::default()
                                    }
                                }
                                P1Layout::Full => V5Action {
                                    action_type: unsafe { t1_ptr.read_at(idx) }.max(0) as usize,
                                    arg1: unsafe { a11_ptr.read_at(idx) }.max(0) as usize,
                                    arg2: unsafe { a21_ptr.read_at(idx) }.max(0) as usize,
                                },
                            };

                            let (r0, r1, done, cur_round, win_code, awake0, dt0, awake1, dt1, work, is_forked) =
                                slot.step_slot_v5(
                                    a0,
                                    a1,
                                    pmode,
                                    modes[idx],
                                    frame_skip,
                                    max_ticks,
                                    shaping,
                                    cfg,
                                    map_pool,
                                    v5_oracles,
                                    fork_archive,
                                    fork_archive_maps,
                                    fork_archive_by_map,
                                    fork_prob,
                                    fork_include_bots,
                                    fork_match_map,
                                    force_wake,
                                    scratch,
                                );

                            local_buf.push(V5ScalarOut {
                                idx,
                                ext_i,
                                map_idx: slot.map_idx as i64,
                                r0,
                                r1,
                                cur_round,
                                win_code,
                                awake0,
                                dt0,
                                awake1,
                                dt1,
                                work,
                                done,
                                is_forked,
                            });

                            let cache = &map_pool[slot.map_idx].cache;
                            let oracle_opt = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());
                            let o0_row = unsafe { o0_ptr.slice_mut(idx * V5_OBS_DIM, V5_OBS_DIM) };
                            let tm0_row = unsafe { tm0_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                            let pm0_row = unsafe { pm0_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                            let cand0_opt = if has_cand0 {
                                Some(unsafe { cand0_ptr.slice_mut(idx * 6, 6) })
                            } else {
                                None
                            };
                            let cb0_opt = if has_cb0 {
                                Some(unsafe { cb0_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_v5_player_masks(
                                slot, 0, pmode, cache, oracle_opt, disable_reserve, wait1_only_p0, forbid_subbrf_farm_p2_p0, tm0_row, pm0_row, cand0_opt, cb0_opt,
                            );

                            match p1_out_layout {
                                P1Layout::None => {
                                    extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false);
                                }
                                P1Layout::Compact => {
                                    if ext_i != usize::MAX {
                                        let o1_row = unsafe { o1_ptr.slice_mut(ext_i * p1_obs_cols, p1_obs_cols) };
                                        let tm1_row = unsafe { tm1_ptr.slice_mut(ext_i * V5_NUM_TYPES, V5_NUM_TYPES) };
                                        let pm1_row = unsafe { pm1_ptr.slice_mut(ext_i * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                                        let cand1_opt = if has_cand1 {
                                            Some(unsafe { cand1_ptr.slice_mut(ext_i * 6, 6) })
                                        } else {
                                            None
                                        };
                                        let cb1_opt = if has_cb1 {
                                            Some(unsafe { cb1_ptr.slice_mut(ext_i * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                                        } else {
                                            None
                                        };
                                        write_v5_player_masks(
                                            slot, 1, pmode, cache, oracle_opt, disable_reserve, wait1_only_p1, forbid_subbrf_farm_p2_p1, tm1_row, pm1_row, cand1_opt, cb1_opt,
                                        );
                                        extract_v5_slot_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact);
                                    } else {
                                        extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false);
                                    }
                                }
                                P1Layout::Full => {
                                    let tm1_row = unsafe { tm1_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                                    let pm1_row = unsafe { pm1_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                                    if ext_i != usize::MAX {
                                        let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_obs_cols, p1_obs_cols) };
                                        let cand1_opt = if has_cand1 {
                                            Some(unsafe { cand1_ptr.slice_mut(idx * 6, 6) })
                                        } else {
                                            None
                                        };
                                        let cb1_opt = if has_cb1 {
                                            Some(unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                                        } else {
                                            None
                                        };
                                        write_v5_player_masks(
                                            slot, 1, pmode, cache, oracle_opt, disable_reserve, wait1_only_p1, forbid_subbrf_farm_p2_p1, tm1_row, pm1_row, cand1_opt, cb1_opt,
                                        );
                                        extract_v5_slot_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact);
                                    } else {
                                        extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false);
                                        tm1_row.fill(false);
                                        tm1_row[0] = true;
                                        pm1_row.fill(0);
                                        if has_cand1 {
                                            unsafe { cand1_ptr.slice_mut(idx * 6, 6) }.fill(0);
                                        }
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
        for buf in &mut self.v5_scalar_bufs {
            for s in buf.drain(..) {
                unsafe {
                    *self.last_work.get_unchecked_mut(s.idx) = s.work;
                    r0_ptr.write_at(s.idx, s.r0);
                    done_ptr.write_at(s.idx, if s.done { 1.0 } else { 0.0 });
                    rnd_ptr.write_at(s.idx, s.cur_round);
                    win_ptr.write_at(s.idx, s.win_code);
                    aw0_ptr.write_at(s.idx, s.awake0);
                    dt0_ptr.write_at(s.idx, s.dt0);
                    if has_map_ids {
                        map_id_ptr.write_at(s.idx, s.map_idx);
                    }
                    if has_is_forked {
                        is_forked_ptr.write_at(s.idx, s.is_forked);
                    }
                    match p1_out_layout {
                        P1Layout::None => {}
                        P1Layout::Compact => {
                            if s.ext_i != usize::MAX {
                                if has_aw1 {
                                    aw1_ptr.write_at(s.ext_i, s.awake1);
                                }
                                if has_dt1 {
                                    dt1_ptr.write_at(s.ext_i, s.dt1);
                                }
                                if has_r1 {
                                    r1_ptr.write_at(s.ext_i, s.r1);
                                }
                            }
                        }
                        P1Layout::Full => {
                            if has_aw1 {
                                aw1_ptr.write_at(s.idx, s.awake1);
                            }
                            if has_dt1 {
                                dt1_ptr.write_at(s.idx, s.dt1);
                            }
                            if has_r1 {
                                r1_ptr.write_at(s.idx, s.r1);
                            }
                        }
                    }
                }
                done_count += usize::from(s.done);
            }
        }
        Ok(done_count)
    }

    /// Writes exact 45-dim v4 Spatial action type masks for `player_idx` (`0` or `1`) on the live
    /// pre-step `MatchState` into `out_bool_2d` (shape `(N, 45)` or `(n_ext, 45)` for `player_idx==1`).
    pub fn get_spatial_type_masks_into<'py>(
        &mut self,
        py: Python<'py>,
        player_idx: usize,
        mut out_bool_2d: PyReadwriteArray2<'py, bool>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let shape = out_bool_2d.shape();
        if shape.len() != 2 || shape[1] != SPATIAL_NUM_TYPES {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "get_spatial_type_masks_into expects shape (rows, {SPATIAL_NUM_TYPES}), got {:?}",
                shape
            )));
        }
        let rows = shape[0];
        let compact_p1 = if pi == 1 && rows == n_ext && rows != n {
            true
        } else if rows == n {
            false
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "get_spatial_type_masks_into rows ({rows}) must match num_envs ({n}) or num_external_p1 ({n_ext})"
            )));
        };

        let out_ptr = SendMutPtr(out_bool_2d.as_slice_mut()?.as_mut_ptr());
        let map_pool = &self.map_pool;
        let ext_indices = &self.external_p1_indices;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        py.allow_threads(|| {
            (0..rows).into_par_iter().for_each(|r| {
                let idx = if compact_p1 { ext_indices[r] as usize } else { r };
                let slot = unsafe { envs_ptr.get_mut(idx) };
                let cache = &map_pool[slot.map_idx].cache;
                let row = unsafe { out_ptr.slice_mut(r * SPATIAL_NUM_TYPES, SPATIAL_NUM_TYPES) };
                write_spatial_player_masks(slot, pi, cache, row, None);
            });
        });
        Ok(())
    }

    /// Bit-exact pre-step mapper from v4 Spatial teacher actions `(at_v4, ac_v4, af_v4)` to strictly
    /// legal V5 `oracle_ptr` labels `(out_at_v5, out_arg1_v5)` on the live `MatchState`.
    /// Every emitted `(at, arg1)` is strictly validated against V5 `(tmask_v5, pmask_v5, cand_masks)`
    /// with safe fallback `(0, 0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn v4_actions_to_v5_labels_into<'py>(
        &mut self,
        py: Python<'py>,
        player_idx: usize,
        at_v4: PyReadonlyArray1<'py, i64>,
        ac_v4: PyReadonlyArray1<'py, i64>,
        af_v4: PyReadonlyArray1<'py, i64>,
        mut out_at_v5: PyReadwriteArray1<'py, i64>,
        mut out_arg1_v5: PyReadwriteArray1<'py, i64>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);

        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let at_s = at_v4.as_slice()?;
        let ac_s = ac_v4.as_slice()?;
        let af_s = af_v4.as_slice()?;
        let rows = at_s.len();
        if ac_s.len() != rows || af_s.len() != rows {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "v4_actions_to_v5_labels_into input length mismatch",
            ));
        }
        let compact_p1 = if pi == 1 && rows == n_ext && rows != n {
            true
        } else if rows == n {
            false
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "v4_actions_to_v5_labels_into rows ({rows}) must match num_envs ({n}) or num_external_p1 ({n_ext})"
            )));
        };
        let out_at = out_at_v5.as_slice_mut()?;
        let out_a1 = out_arg1_v5.as_slice_mut()?;
        if out_at.len() < rows || out_a1.len() < rows {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "v4_actions_to_v5_labels_into output buffer too small",
            ));
        }

        let at_ptr = SendConstPtr(at_s.as_ptr());
        let ac_ptr = SendConstPtr(ac_s.as_ptr());
        let af_ptr = SendConstPtr(af_s.as_ptr());
        let o_at_ptr = SendMutPtr(out_at.as_mut_ptr());
        let o_a1_ptr = SendMutPtr(out_a1.as_mut_ptr());

        let map_pool = &self.map_pool;
        let v5_oracles = &self.v5_oracles;
        let ext_indices = &self.external_p1_indices;
        let disable_reserve = self.disable_reserve;
        let wait1_only = if pi == 0 { self.wait1_only_p0 } else { self.wait1_only_p1 };
        let forbid_subbrf_farm_p2 = if pi == 0 {
            self.forbid_subbrf_farm_p2_p0
        } else {
            self.forbid_subbrf_farm_p2_p1
        };
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        py.allow_threads(|| {
            (0..rows).into_par_iter().for_each(|r| {
                let idx = if compact_p1 { ext_indices[r] as usize } else { r };
                let slot = unsafe { envs_ptr.get_mut(idx) };
                let cache = &map_pool[slot.map_idx].cache;
                let oracle_opt = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());
                let sends_avail = cache.sends_for_round(slot.state.round);

                let mut tmask_v5 = [false; V5_NUM_TYPES];
                let mut pmask_v5 = [0u32; V5_NUM_PTR_TYPES];
                compute_v5_masks_into_ext(
                    &slot.state,
                    pi,
                    &mut slot.v5_mdp[pi],
                    V5PlaceMode::OraclePtr,
                    slot.map_idx,
                    oracle_opt,
                    None,
                    sends_avail,
                    &cache.send_costs,
                    disable_reserve,
                    wait1_only,
                    &mut tmask_v5,
                    &mut pmask_v5,
                );
                if forbid_subbrf_farm_p2 {
                    apply_forbid_subbrf_farm_p2_mask(&slot.state, pi, &mut tmask_v5, &mut pmask_v5);
                }

                let at4 = unsafe { at_ptr.read_at(r) }.max(0) as usize;
                let ac4 = unsafe { ac_ptr.read_at(r) }.max(0) as usize;
                let af4 = unsafe { af_ptr.read_at(r) }.max(0) as usize;

                let (mut v5_t, mut v5_a1): (usize, usize) = match at4 {
                    0 => (0, 0),
                    1..=3 => {
                        let k_slot = at4 - 1;
                        let v5_type = 3 + k_slot;
                        if tmask_v5[v5_type] {
                            if let Some(oc) = oracle_opt {
                                let c = ac4.min(SPATIAL_CELLS - 1);
                                let f = af4.min(SPATIAL_FINE_CELLS - 1);
                                let [tx, ty] = slot.state.map.spatial_grid.cell_sub_to_xy(c, f);
                                let bits = slot.v5_mdp[pi].cand_masks[k_slot];
                                let mut best_idx = usize::MAX;
                                let mut best_d2 = f32::INFINITY;
                                for w in 0..2 {
                                    let mut rem = bits[w];
                                    while rem != 0 {
                                        let b = rem.trailing_zeros() as usize;
                                        rem &= rem - 1;
                                        let ci = (w << 6) | b;
                                        if ci < oc.cand_xy[k_slot].len() {
                                            let [cx, cy] = oc.cand_xy[k_slot][ci];
                                            let dx = cx - tx;
                                            let dy = cy - ty;
                                            let d2 = dx * dx + dy * dy;
                                            if d2 < best_d2 {
                                                best_d2 = d2;
                                                best_idx = ci;
                                            }
                                        }
                                    }
                                }
                                if best_idx != usize::MAX {
                                    (v5_type, best_idx)
                                } else {
                                    (0, 0)
                                }
                            } else {
                                (0, 0)
                            }
                        } else {
                            (0, 0)
                        }
                    }
                    4..=45 => {
                        let raw_act = decode_spatial_action(
                            &slot.state,
                            pi,
                            at4,
                            ac4,
                            af4,
                            cache,
                            Some(&mut slot.mask_cache[pi]),
                        );
                        let p = &slot.state.players[pi];
                        let slot_of = |tid: u32| -> Option<usize> {
                            p.towers
                                .iter()
                                .find(|t| t.id == tid)
                                .map(|t| t.obs_slot as usize)
                                .filter(|&s| s < 24)
                        };
                        match raw_act {
                            Action::Noop => (0, 0),
                            Action::Upgrade { tower_id, path } => slot_of(tower_id)
                                .map(|s| (if path == 0 { 6 } else { 7 }, s))
                                .unwrap_or((0, 0)),
                            Action::Sell { tower_id } => {
                                slot_of(tower_id).map(|s| (8, s)).unwrap_or((0, 0))
                            }
                            Action::SetTarget { tower_id, mode } => slot_of(tower_id)
                                .map(|s| {
                                    let t = match mode {
                                        TargetMode::First => 9,
                                        TargetMode::Last => 10,
                                        TargetMode::Strong => 11,
                                        TargetMode::Close => 12,
                                    };
                                    (t, s)
                                })
                                .unwrap_or((0, 0)),
                            Action::SetAcePath { tower_id, path } => slot_of(tower_id)
                                .map(|s| {
                                    let t = match path {
                                        AceFlightPath::Circle | AceFlightPath::CenteredPath => 13,
                                        AceFlightPath::FigureInfinite => 14,
                                        AceFlightPath::FigureEight => 15,
                                    };
                                    (t, s)
                                })
                                .unwrap_or((0, 0)),
                            Action::ActivateAbility { tower_id } => {
                                slot_of(tower_id).map(|s| (16, s)).unwrap_or((0, 0))
                            }
                            Action::CollectBank { tower_id } => {
                                slot_of(tower_id).map(|s| (17, s)).unwrap_or((0, 0))
                            }
                            Action::TowerBoost => (24, 0),
                            Action::BloonBoost => (25, 0),
                            Action::PlaceSpikes { track_frac } => {
                                if track_frac >= 0.80 { (26, 0) } else { (27, 0) }
                            }
                            Action::PlaceSpikesAi { .. } => (27, 0),
                            Action::SendBloon { send_idx } => {
                                if send_idx < btdb_sim::V5_NUM_SENDS {
                                    (btdb_sim::V5_SEND_TYPE_START + send_idx, 0)
                                } else {
                                    (0, 0)
                                }
                            }
                            Action::Place { .. } => (0, 0),
                        }
                    }
                    _ => (0, 0),
                };

                // Strict V5 legality verification against (tmask_v5, pmask_v5, cand_masks)
                let legal = if v5_t >= V5_NUM_TYPES || !tmask_v5[v5_t] {
                    false
                } else if (3..=5).contains(&v5_t) {
                    let k_slot = v5_t - 3;
                    v5_a1 < 128
                        && (slot.v5_mdp[pi].cand_masks[k_slot][v5_a1 >> 6] & (1u64 << (v5_a1 & 63))) != 0
                } else if (V5_PTR_TYPE_START..V5_PTR_TYPE_START + V5_NUM_PTR_TYPES).contains(&v5_t) {
                    v5_a1 < 24 && (pmask_v5[v5_t - V5_PTR_TYPE_START] & (1u32 << v5_a1)) != 0
                } else {
                    v5_a1 = 0;
                    true
                };

                if !legal {
                    v5_t = 0;
                    v5_a1 = 0;
                }
                unsafe {
                    o_at_ptr.write_at(r, v5_t as i64);
                    o_a1_ptr.write_at(r, v5_a1 as i64);
                }
            });
        });

        Ok(())
    }

    /// Queries native Rust `DfaReferenceBot` with the V5 Oracle candidate table on `player_idx`
    /// of every environment and losslessly maps its chosen `Action` into strictly legal V5
    /// `oracle_ptr` labels `(out_at_v5, out_arg1_v5)`.
    /// Every emitted `(at5, arg1_5)` is strictly validated against V5 `(tmask_v5, pmask_v5, cand_masks)`
    /// with safe fallback `(0, 0)` (Wait1).
    #[pyo3(signature = (player_idx, out_at_v5, out_arg1_v5))]
    pub fn expert_dfa_ref_v5_labels_into<'py>(
        &mut self,
        py: Python<'py>,
        player_idx: usize,
        mut out_at_v5: PyReadwriteArray1<'py, i64>,
        mut out_arg1_v5: PyReadwriteArray1<'py, i64>,
    ) -> PyResult<()> {
        let pi = player_idx.min(1);
        self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);

        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        let out_at = out_at_v5.as_slice_mut()?;
        let out_a1 = out_arg1_v5.as_slice_mut()?;
        let rows = out_at.len();
        if out_a1.len() != rows {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "expert_dfa_ref_v5_labels_into output length mismatch",
            ));
        }
        let compact_p1 = if pi == 1 && rows == n_ext && rows != n {
            true
        } else if rows == n {
            false
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expert_dfa_ref_v5_labels_into rows ({rows}) must match num_envs ({n}) or num_external_p1 ({n_ext})"
            )));
        };

        py.allow_threads(|| {
            self.compute_expert_dfa_ref_v5_labels_inner(pi, compact_p1, out_at, out_a1);
        });

        Ok(())
    }

    /// Exact mixed-architecture single-macro-frame step pitting a native v4 Spatial policy against a
    /// native V5 policy (`p0_is_v5`, `p1_is_v5`) with ZERO placement snap loss on either side!
    /// Outputs V5 bf16 obs `(N, 1102)` (`[:994]` base + `[1030..1102]` extra tail = exact 1066-dim v4 obs) and V5 masks for both.
    #[pyo3(signature = (
        p0_is_v5, p1_is_v5,
        act_type_p0, arg1_p0, arg2_p0,
        act_type_p1, arg1_p1, arg2_p1,
        obs_p0, type_mask_p0, ptr_mask_p0,
        obs_p1, type_mask_p1, ptr_mask_p1,
        rew_p0, done_out, round_out, winner_out,
        awake_p0, awake_p1,
        place_mode="oracle_ptr",
        cand_bits_p0=None, cand_bits_p1=None,
        coarse_bits_p0=None, coarse_bits_p1=None,
        map_ids=None,
        force_wake=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn step_mixed_v4_v5_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        p0_is_v5: bool,
        p1_is_v5: bool,
        act_type_p0: PyReadonlyArray1<'py, i64>,
        arg1_p0: PyReadonlyArray1<'py, i64>,
        arg2_p0: PyReadonlyArray1<'py, i64>,
        act_type_p1: PyReadonlyArray1<'py, i64>,
        arg1_p1: PyReadonlyArray1<'py, i64>,
        arg2_p1: PyReadonlyArray1<'py, i64>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut type_mask_p0: PyReadwriteArray2<'py, bool>,
        mut ptr_mask_p0: PyReadwriteArray2<'py, u32>,
        mut obs_p1: PyReadwriteArray2<'py, u16>,
        mut type_mask_p1: PyReadwriteArray2<'py, bool>,
        mut ptr_mask_p1: PyReadwriteArray2<'py, u32>,
        mut rew_p0: PyReadwriteArray1<'py, f32>,
        mut done_out: PyReadwriteArray1<'py, f32>,
        mut round_out: PyReadwriteArray1<'py, i32>,
        mut winner_out: PyReadwriteArray1<'py, i32>,
        mut awake_p0: PyReadwriteArray1<'py, u8>,
        mut awake_p1: PyReadwriteArray1<'py, u8>,
        place_mode: &str,
        mut cand_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut cand_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
        force_wake: bool,
    ) -> PyResult<usize> {
        let pmode = V5PlaceMode::from_str_mode(place_mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if pmode == V5PlaceMode::OraclePtr || self.env_modes.contains(&22) {
            self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);
        }
        let n = self.envs.len();
        let t0 = act_type_p0.as_slice()?;
        let a10 = arg1_p0.as_slice()?;
        let a20 = arg2_p0.as_slice()?;
        let t1 = act_type_p1.as_slice()?;
        let a11 = arg1_p1.as_slice()?;
        let a21 = arg2_p1.as_slice()?;
        if t0.len() != n || a10.len() != n || a20.len() != n || t1.len() != n || a11.len() != n || a21.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "step_mixed_v4_v5_into_bf16 action length mismatch",
            ));
        }
        if obs_p0.shape() != [n, V5_OBS_DIM]
            || obs_p1.shape() != [n, V5_OBS_DIM]
            || type_mask_p0.shape() != [n, V5_NUM_TYPES]
            || type_mask_p1.shape() != [n, V5_NUM_TYPES]
            || ptr_mask_p0.shape() != [n, V5_NUM_PTR_TYPES]
            || ptr_mask_p1.shape() != [n, V5_NUM_PTR_TYPES]
            || rew_p0.shape() != [n]
            || done_out.shape() != [n]
            || round_out.shape() != [n]
            || winner_out.shape() != [n]
            || awake_p0.shape() != [n]
            || awake_p1.shape() != [n]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "step_mixed_v4_v5_into_bf16 buffer shape mismatch",
            ));
        }

        let t0_ptr = SendConstPtr(t0.as_ptr());
        let a10_ptr = SendConstPtr(a10.as_ptr());
        let a20_ptr = SendConstPtr(a20.as_ptr());
        let t1_ptr = SendConstPtr(t1.as_ptr());
        let a11_ptr = SendConstPtr(a11.as_ptr());
        let a21_ptr = SendConstPtr(a21.as_ptr());

        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let pm0_ptr = SendMutPtr(ptr_mask_p0.as_slice_mut()?.as_mut_ptr());
        let o1_ptr = SendMutPtr(obs_p1.as_slice_mut()?.as_mut_ptr());
        let tm1_ptr = SendMutPtr(type_mask_p1.as_slice_mut()?.as_mut_ptr());
        let pm1_ptr = SendMutPtr(ptr_mask_p1.as_slice_mut()?.as_mut_ptr());
        let r0_ptr = SendMutPtr(rew_p0.as_slice_mut()?.as_mut_ptr());
        let d_ptr = SendMutPtr(done_out.as_slice_mut()?.as_mut_ptr());
        let rnd_ptr = SendMutPtr(round_out.as_slice_mut()?.as_mut_ptr());
        let win_ptr = SendMutPtr(winner_out.as_slice_mut()?.as_mut_ptr());
        let aw0_ptr = SendMutPtr(awake_p0.as_slice_mut()?.as_mut_ptr());
        let aw1_ptr = SendMutPtr(awake_p1.as_slice_mut()?.as_mut_ptr());

        let (has_cand0, cand0_ptr) = match cand_bits_p0.as_mut() {
            Some(a) => {
                if a.shape() != [n, 3, 2] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_mixed_v4_v5_into_bf16 cand_bits_p0 shape must be (N, 3, 2)",
                    ));
                }
                (true, SendMutPtr(a.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_cand1, cand1_ptr) = match cand_bits_p1.as_mut() {
            Some(a) => {
                if a.shape() != [n, 3, 2] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_mixed_v4_v5_into_bf16 cand_bits_p1 shape must be (N, 3, 2)",
                    ));
                }
                (true, SendMutPtr(a.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(a) => {
                if a.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_mixed_v4_v5_into_bf16 coarse_bits_p0 shape must be (N, 3, SPATIAL_WORDS)",
                    ));
                }
                (true, SendMutPtr(a.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_cb1, cb1_ptr) = match coarse_bits_p1.as_mut() {
            Some(a) => {
                if a.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_mixed_v4_v5_into_bf16 coarse_bits_p1 shape must be (N, 3, SPATIAL_WORDS)",
                    ));
                }
                (true, SendMutPtr(a.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_mids, mids_ptr) = match map_ids.as_mut() {
            Some(a) => {
                if a.shape() != [n] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "step_mixed_v4_v5_into_bf16 map_ids shape must be (N,)",
                    ));
                }
                (true, SendMutPtr(a.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let v5_oracles = &self.v5_oracles;
        let modes = &self.env_modes;
        let disable_reserve = self.disable_reserve;
        let wait1_only_p0 = self.wait1_only_p0;
        let wait1_only_p1 = self.wait1_only_p1;
        let forbid_subbrf_farm_p2_p0 = self.forbid_subbrf_farm_p2_p0;
        let forbid_subbrf_farm_p2_p1 = self.forbid_subbrf_farm_p2_p1;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let done_counter = AtomicUsize::new(0);

        py.allow_threads(|| {
            (0..n).into_par_iter().for_each(|idx| {
                WORKER_SCRATCH.with(|cell| {
                    let mut scratch_guard = cell.borrow_mut();
                    let scratch = &mut *scratch_guard;
                    let slot = unsafe { envs_ptr.get_mut(idx) };
                    let cache = &map_pool[slot.map_idx].cache;
                    let oracle_opt = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());

                    let decode_side = |slot: &mut EnvSlot,
                                       pi: usize,
                                       is_v5: bool,
                                       at_i: i64,
                                       a1_i: i64,
                                       a2_i: i64|
                     -> ([Action; 2], usize) {
                        let mut buf = [Action::Noop; 2];
                        let mut len = 0usize;
                        if is_v5 {
                            if slot.v5_mdp[pi].wait_rem == 0 {
                                let act = decode_v5_action(
                                    &slot.state,
                                    pi,
                                    V5Action {
                                        action_type: at_i.max(0) as usize,
                                        arg1: a1_i.max(0) as usize,
                                        arg2: a2_i.max(0) as usize,
                                    },
                                    &mut slot.v5_mdp[pi],
                                    pmode,
                                    oracle_opt,
                                );
                                if !matches!(act, Action::Noop) {
                                    buf[0] = act;
                                    len = 1;
                                }
                            }
                        } else {
                            slot.v5_mdp[pi].wait_rem = 1;
                            let act = decode_spatial_action(
                                &slot.state,
                                pi,
                                at_i.max(0) as usize,
                                a1_i.max(0) as usize,
                                a2_i.max(0) as usize,
                                cache,
                                Some(&mut slot.mask_cache[pi]),
                            );
                            if !matches!(act, Action::Noop) {
                                buf[0] = act;
                                len = 1;
                            }
                            // Preserve exact v4 auto-Juggernaut-Last targeting behavior!
                            if let Action::Upgrade { tower_id, path: 0 } = act {
                                if let Some(t) =
                                    slot.state.players[pi].towers.iter().find(|t| t.id == tower_id)
                                {
                                    if t.kind == TowerKind::DartMonkey && t.path1 == 3 {
                                        buf[len] = Action::SetTarget {
                                            tower_id,
                                            mode: TargetMode::Last,
                                        };
                                        len += 1;
                                    }
                                }
                            }
                        }
                        (buf, len)
                    };

                    let (p0_buf, p0_len) = decode_side(
                        slot,
                        0,
                        p0_is_v5,
                        unsafe { t0_ptr.read_at(idx) },
                        unsafe { a10_ptr.read_at(idx) },
                        unsafe { a20_ptr.read_at(idx) },
                    );
                    let (p1_buf, p1_len) = decode_side(
                        slot,
                        1,
                        p1_is_v5,
                        unsafe { t1_ptr.read_at(idx) },
                        unsafe { a11_ptr.read_at(idx) },
                        unsafe { a21_ptr.read_at(idx) },
                    );

                    // Step 1 macro frame cleanly (applying p0_buf and p1_buf on tick 0 + V5 intent ticks!)
                    let round_before = slot.state.round;
                    let lives_before = [slot.state.players[0].lives, slot.state.players[1].lives];
                    let opp_bb_before = [
                        slot.state.players[1].bloon_boost_active_s > 0.0,
                        slot.state.players[0].bloon_boost_active_s > 0.0,
                    ];
                    let sent_before = [
                        slot.state.players[0].sent_groups_spawned,
                        slot.state.players[1].sent_groups_spawned,
                    ];
                    let mut place_ready = [
                        p0_is_v5
                            && matches!(
                                slot.v5_mdp[0].reserved_intent,
                                Some(btdb_sim::ReserveTarget::Place { kind })
                                    if slot.state.players[0].cash + 1e-4
                                        >= btdb_sim::tower::Tower::base_cost(kind, &slot.state.config.towers)
                            ),
                        p1_is_v5
                            && matches!(
                                slot.v5_mdp[1].reserved_intent,
                                Some(btdb_sim::ReserveTarget::Place { kind })
                                    if slot.state.players[1].cash + 1e-4
                                        >= btdb_sim::tower::Tower::base_cost(kind, &slot.state.config.towers)
                            ),
                    ];
                    let mut intent_wake = [false; 2];
                    let mut p0_applied = [false; 2];
                    let mut p1_applied = [false; 2];

                    for t_sub in 0..frame_skip {
                        if slot.state.is_done() || slot.episode_ticks >= max_ticks {
                            break;
                        }
                        if t_sub == 0 {
                            for (k, &act) in p0_buf[..p0_len].iter().enumerate() {
                                if !matches!(act, Action::Noop) {
                                    let res = slot.state.apply_action(0, act);
                                    if res == btdb_sim::ActionResult::Applied {
                                        p0_applied[k] = true;
                                        if p0_is_v5 {
                                            if let Action::Place { kind, .. } = act {
                                                if matches!(
                                                    slot.v5_mdp[0].reserved_intent,
                                                    Some(btdb_sim::ReserveTarget::Place { kind: rk }) if rk == kind
                                                ) {
                                                    slot.v5_mdp[0].reserved_intent = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (k, &act) in p1_buf[..p1_len].iter().enumerate() {
                                if !matches!(act, Action::Noop) {
                                    let res = slot.state.apply_action(1, act);
                                    if res == btdb_sim::ActionResult::Applied {
                                        p1_applied[k] = true;
                                        if p1_is_v5 {
                                            if let Action::Place { kind, .. } = act {
                                                if matches!(
                                                    slot.v5_mdp[1].reserved_intent,
                                                    Some(btdb_sim::ReserveTarget::Place { kind: rk }) if rk == kind
                                                ) {
                                                    slot.v5_mdp[1].reserved_intent = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        slot.state.step_with_scratch(&[], &[], scratch);
                        if t_sub == 0 {
                            if p0_len > 0 && p0_applied[0] {
                                if p0_is_v5 {
                                    apply_v5_rl_toggle_cooldowns(&mut slot.state, 0, p0_buf[0]);
                                } else {
                                    apply_rl_toggle_cooldowns(&mut slot.state, 0, p0_buf[0]);
                                }
                            }
                            if p1_len > 0 && p1_applied[0] {
                                if p1_is_v5 {
                                    apply_v5_rl_toggle_cooldowns(&mut slot.state, 1, p1_buf[0]);
                                } else {
                                    apply_rl_toggle_cooldowns(&mut slot.state, 1, p1_buf[0]);
                                }
                            }
                        }
                        slot.episode_ticks += 1;

                        if p0_is_v5
                            && process_v5_intent_tick_mixed(
                                &mut slot.state,
                                0,
                                &mut slot.v5_mdp[0],
                                &mut place_ready[0],
                            )
                        {
                            intent_wake[0] = true;
                        }
                        if p1_is_v5
                            && process_v5_intent_tick_mixed(
                                &mut slot.state,
                                1,
                                &mut slot.v5_mdp[1],
                                &mut place_ready[1],
                            )
                        {
                            intent_wake[1] = true;
                        }
                    }

                    let timed_out = slot.episode_ticks >= max_ticks && !slot.state.is_done();
                    let done = slot.state.is_done() || timed_out;
                    let cur_round = slot.state.round;
                    let round_changed = cur_round != round_before;
                    let mut aw = [1u8; 2];
                    for pi in 0..2 {
                        let is_v5 = if pi == 0 { p0_is_v5 } else { p1_is_v5 };
                        if is_v5 {
                            slot.v5_mdp[pi].wait_rem = slot.v5_mdp[pi].wait_rem.saturating_sub(1);
                            let woke = done
                                || force_wake
                                || round_changed
                                || slot.state.players[pi].lives < lives_before[pi]
                                || (!opp_bb_before[pi] && slot.state.players[1 - pi].bloon_boost_active_s > 0.0)
                                || slot.state.players[pi].sent_groups_spawned != sent_before[pi]
                                || intent_wake[pi]
                                || has_v5_wait_emergency(&slot.state, pi);
                            if woke {
                                slot.v5_mdp[pi].wait_rem = 0;
                            }
                            aw[pi] = if slot.v5_mdp[pi].wait_rem == 0 { 1 } else { 0 };
                        } else {
                            slot.v5_mdp[pi].wait_rem = 0;
                            aw[pi] = 1;
                        }
                    }

                    let mut r0 = 0.0_f32;
                    let mut win_code = 0i32;
                    if done {
                        match slot.state.winner.unwrap_or(Winner::Draw) {
                            Winner::Player0 => {
                                r0 = 10.0;
                                win_code = 1;
                            }
                            Winner::Player1 => {
                                r0 = -10.0;
                                win_code = -1;
                            }
                            Winner::Draw => {}
                        }
                        aw = [1, 1];
                        slot.reset_in_place(cfg, map_pool, modes[idx], slot.start_round, true);
                        done_counter.fetch_add(1, Ordering::Relaxed);
                    }

                    let cache_post = &map_pool[slot.map_idx].cache;
                    let oracle_post = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * V5_OBS_DIM, V5_OBS_DIM) };
                    let o1_row = unsafe { o1_ptr.slice_mut(idx * V5_OBS_DIM, V5_OBS_DIM) };
                    let tm0_row = unsafe { tm0_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                    let pm0_row = unsafe { pm0_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                    let tm1_row = unsafe { tm1_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                    let pm1_row = unsafe { pm1_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                    let c0 = if has_cand0 { Some(unsafe { cand0_ptr.slice_mut(idx * 6, 6) }) } else { None };
                    let c1 = if has_cand1 { Some(unsafe { cand1_ptr.slice_mut(idx * 6, 6) }) } else { None };
                    let cb0 = if has_cb0 { Some(unsafe { cb0_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) }) } else { None };
                    let cb1 = if has_cb1 { Some(unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) }) } else { None };

                    write_v5_player_masks(slot, 0, pmode, cache_post, oracle_post, disable_reserve, wait1_only_p0, forbid_subbrf_farm_p2_p0, tm0_row, pm0_row, c0, cb0);
                    write_v5_player_masks(slot, 1, pmode, cache_post, oracle_post, disable_reserve, wait1_only_p1, forbid_subbrf_farm_p2_p1, tm1_row, pm1_row, c1, cb1);
                    extract_v5_slot_pair_bf16(slot, cache_post, o0_row, Some(o1_row), false);

                    unsafe {
                        r0_ptr.write_at(idx, r0);
                        d_ptr.write_at(idx, if done { 1.0 } else { 0.0 });
                        rnd_ptr.write_at(idx, cur_round as i32);
                        win_ptr.write_at(idx, win_code);
                        aw0_ptr.write_at(idx, aw[0]);
                        aw1_ptr.write_at(idx, aw[1]);
                        if has_mids {
                            mids_ptr.write_at(idx, slot.map_idx as i64);
                        }
                    }
                });
            });
        });

        Ok(done_counter.load(Ordering::Relaxed))
    }
}

impl VecOffsideEnv {
    #[cfg(test)]
    fn ensure_v5_oracles_ready_inner(&mut self, k_per_kind: usize) {
        let k = k_per_kind.max(1);
        let nm = self.map_pool.len();
        if self.v5_oracles.len() != nm {
            self.v5_oracles.resize(nm, None);
        }
        let missing: Vec<usize> = (0..nm)
            .filter(|&i| self.v5_oracles[i].as_ref().map(|c| c.k_per_kind != k).unwrap_or(true))
            .collect();
        if missing.is_empty() {
            return;
        }
        let cfg = self.config.clone();
        let cache_dir = self.data_dir.join("oracle_cache");
        let maps: Vec<Arc<BattleMap>> = self.map_pool.iter().map(|e| e.map.clone()).collect();
        let built: Vec<(usize, V5OracleCandidates)> = missing
            .iter()
            .map(|&i| (i, build_v5_oracle_candidates_cached(&maps[i], &cfg, k, &cache_dir)))
            .collect();
        for (i, cand) in built {
            self.v5_oracles[i] = Some(cand);
        }
    }

    fn ensure_v5_oracles_ready_py(&mut self, py: Python<'_>, k_per_kind: usize) {
        let k = k_per_kind.max(1);
        let nm = self.map_pool.len();
        if self.v5_oracles.len() != nm {
            self.v5_oracles.resize(nm, None);
        }
        let missing: Vec<usize> = (0..nm)
            .filter(|&i| self.v5_oracles[i].as_ref().map(|c| c.k_per_kind != k).unwrap_or(true))
            .collect();
        if missing.is_empty() {
            return;
        }
        let cfg = self.config.clone();
        let cache_dir = self.data_dir.join("oracle_cache");
        let maps: Vec<Arc<BattleMap>> = self.map_pool.iter().map(|e| e.map.clone()).collect();
        let built: Vec<(usize, V5OracleCandidates)> = py.allow_threads(|| {
            missing
                .iter()
                .map(|&i| (i, build_v5_oracle_candidates_cached(&maps[i], &cfg, k, &cache_dir)))
                .collect()
        });
        for (i, cand) in built {
            self.v5_oracles[i] = Some(cand);
        }
    }

    /// Maps a single raw `Action` into a strictly legal V5 `(at5, arg1_5)` tuple under
    /// `(tmask_v5, pmask_v5, cand_masks)`, returning `None` if unmappable or illegal.
    #[inline]
    fn map_action_to_legal_v5(
        state: &MatchState,
        pi: usize,
        raw_act: Action,
        oracle_opt: Option<&V5OracleCandidates>,
        cand_masks: &[[u64; 2]; 3],
        tmask_v5: &[bool; V5_NUM_TYPES],
        pmask_v5: &[u32; V5_NUM_PTR_TYPES],
    ) -> Option<(usize, usize)> {
        let p = &state.players[pi];
        let slot_of = |tid: u32| -> Option<usize> {
            p.towers
                .iter()
                .find(|t| t.id == tid)
                .map(|t| t.obs_slot as usize)
                .filter(|&s| s < 24)
        };
        let (v5_t, mut v5_a1): (usize, usize) = match raw_act {
            Action::Noop => return None,
            Action::Place { kind, x, y } => {
                let k_slot = match kind {
                    TowerKind::DartMonkey => 0usize,
                    TowerKind::BananaFarm => 1usize,
                    TowerKind::MonkeyAce => 2usize,
                    _ => return None,
                };
                let v5_type = 3 + k_slot;
                if !tmask_v5[v5_type] {
                    return None;
                }
                let oc = oracle_opt?;
                let bits = cand_masks[k_slot];
                let mut best_idx = usize::MAX;
                let mut best_d2 = f32::INFINITY;
                for w in 0..2 {
                    let mut rem = bits[w];
                    while rem != 0 {
                        let b = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let ci = (w << 6) | b;
                        if ci < oc.cand_xy[k_slot].len() {
                            let [cx, cy] = oc.cand_xy[k_slot][ci];
                            let dx = cx - x;
                            let dy = cy - y;
                            let d2 = dx * dx + dy * dy;
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_idx = ci;
                            }
                        }
                    }
                }
                if best_idx == usize::MAX {
                    return None;
                }
                (v5_type, best_idx)
            }
            Action::Upgrade { tower_id, path } => {
                let s = slot_of(tower_id)?;
                (if path == 0 { 6 } else { 7 }, s)
            }
            Action::Sell { tower_id } => (8, slot_of(tower_id)?),
            Action::SetTarget { tower_id, mode } => {
                let s = slot_of(tower_id)?;
                let t = match mode {
                    TargetMode::First => 9,
                    TargetMode::Last => 10,
                    TargetMode::Strong => 11,
                    TargetMode::Close => 12,
                };
                (t, s)
            }
            Action::SetAcePath { tower_id, path } => {
                let s = slot_of(tower_id)?;
                let t = match path {
                    AceFlightPath::Circle | AceFlightPath::CenteredPath => 13,
                    AceFlightPath::FigureInfinite => 14,
                    AceFlightPath::FigureEight => 15,
                };
                (t, s)
            }
            Action::ActivateAbility { tower_id } => (16, slot_of(tower_id)?),
            Action::CollectBank { tower_id } => (17, slot_of(tower_id)?),
            Action::TowerBoost => (24, 0),
            Action::BloonBoost => (25, 0),
            Action::PlaceSpikes { track_frac } => {
                if track_frac >= 0.80 {
                    (26, 0)
                } else {
                    (27, 0)
                }
            }
            Action::PlaceSpikesAi { .. } => (27, 0),
            Action::SendBloon { send_idx } => {
                if send_idx < btdb_sim::V5_NUM_SENDS {
                    (btdb_sim::V5_SEND_TYPE_START + send_idx, 0)
                } else {
                    return None;
                }
            }
        };

        if v5_t >= V5_NUM_TYPES || !tmask_v5[v5_t] {
            return None;
        }
        if (3..=5).contains(&v5_t) {
            let k_slot = v5_t - 3;
            if v5_a1 >= 128 || (cand_masks[k_slot][v5_a1 >> 6] & (1u64 << (v5_a1 & 63))) == 0 {
                return None;
            }
        } else if (V5_PTR_TYPE_START..V5_PTR_TYPE_START + V5_NUM_PTR_TYPES).contains(&v5_t) {
            if v5_a1 >= 24 || (pmask_v5[v5_t - V5_PTR_TYPE_START] & (1u32 << v5_a1)) == 0 {
                return None;
            }
        } else {
            v5_a1 = 0;
        }
        Some((v5_t, v5_a1))
    }

    /// Parallel Rust core for `expert_dfa_ref_v5_labels_into`; returns `(non_wait_raw, mapped_legal)` counts.
    fn compute_expert_dfa_ref_v5_labels_inner(
        &mut self,
        pi: usize,
        compact_p1: bool,
        out_at: &mut [i64],
        out_a1: &mut [i64],
    ) -> (usize, usize) {
        let n = self.envs.len();
        if self.dfa_ref_teachers.len() != n {
            self.dfa_ref_teachers = (0..n)
                .map(|_| [DfaReferenceBot::new(), DfaReferenceBot::new()])
                .collect();
        }
        let rows = out_at.len();
        let o_at_ptr = SendMutPtr(out_at.as_mut_ptr());
        let o_a1_ptr = SendMutPtr(out_a1.as_mut_ptr());
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());
        let teachers_ptr = SendMutPtr(self.dfa_ref_teachers.as_mut_ptr());
        let map_pool = &self.map_pool;
        let v5_oracles = &self.v5_oracles;
        let ext_indices = &self.external_p1_indices;
        let disable_reserve = self.disable_reserve;
        let wait1_only = if pi == 0 { self.wait1_only_p0 } else { self.wait1_only_p1 };
        let forbid_subbrf_farm_p2 = if pi == 0 {
            self.forbid_subbrf_farm_p2_p0
        } else {
            self.forbid_subbrf_farm_p2_p1
        };

        let raw_cnt = AtomicUsize::new(0);
        let mapped_cnt = AtomicUsize::new(0);

        (0..rows).into_par_iter().for_each(|r| {
            let idx = if compact_p1 { ext_indices[r] as usize } else { r };
            let slot = unsafe { envs_ptr.get_mut(idx) };
            let teacher = unsafe { &mut teachers_ptr.get_mut(idx)[pi] };
            if slot.state.tick == 0 {
                teacher.reset();
            }
            let cache = &map_pool[slot.map_idx].cache;
            let oracle_opt = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());
            let sends_avail = cache.sends_for_round(slot.state.round);

            let mut tmask_v5 = [false; V5_NUM_TYPES];
            let mut pmask_v5 = [0u32; V5_NUM_PTR_TYPES];
            compute_v5_masks_into_ext(
                &slot.state,
                pi,
                &mut slot.v5_mdp[pi],
                V5PlaceMode::OraclePtr,
                slot.map_idx,
                oracle_opt,
                None,
                sends_avail,
                &cache.send_costs,
                disable_reserve,
                wait1_only,
                &mut tmask_v5,
                &mut pmask_v5,
            );
            if forbid_subbrf_farm_p2 {
                apply_forbid_subbrf_farm_p2_mask(&slot.state, pi, &mut tmask_v5, &mut pmask_v5);
            }

            let mut raw_acts = Vec::with_capacity(4);
            teacher.decide_into_with_oracle(&slot.state, pi, oracle_opt, &mut raw_acts);
            let has_non_noop = raw_acts.iter().any(|a| !matches!(a, Action::Noop));
            let mut chosen: Option<(usize, usize)> = None;
            for &raw_act in &raw_acts {
                if let Some(pair) = Self::map_action_to_legal_v5(
                    &slot.state,
                    pi,
                    raw_act,
                    oracle_opt,
                    &slot.v5_mdp[pi].cand_masks,
                    &tmask_v5,
                    &pmask_v5,
                ) {
                    chosen = Some(pair);
                    break;
                }
            }
            if has_non_noop {
                raw_cnt.fetch_add(1, Ordering::Relaxed);
                if chosen.is_some() {
                    mapped_cnt.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (v5_t, v5_a1) = chosen.unwrap_or((0, 0));
            unsafe {
                o_at_ptr.write_at(r, v5_t as i64);
                o_a1_ptr.write_at(r, v5_a1 as i64);
            }
        });

        (raw_cnt.load(Ordering::Relaxed), mapped_cnt.load(Ordering::Relaxed))
    }

    #[allow(clippy::too_many_arguments)]
    fn v5_reset_or_extract_bf16<'py>(
        &mut self,
        py: Python<'py>,
        do_reset: bool,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut type_mask_p0: PyReadwriteArray2<'py, bool>,
        mut ptr_mask_p0: PyReadwriteArray2<'py, u32>,
        place_mode: &str,
        mut cand_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p0: Option<PyReadwriteArray3<'py, u64>>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut type_mask_p1: Option<PyReadwriteArray2<'py, bool>>,
        mut ptr_mask_p1: Option<PyReadwriteArray2<'py, u32>>,
        mut cand_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut coarse_bits_p1: Option<PyReadwriteArray3<'py, u64>>,
        mut map_ids: Option<PyReadwriteArray1<'py, i64>>,
        indices: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<()> {
        let pmode = V5PlaceMode::from_str_mode(place_mode)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if pmode == V5PlaceMode::OraclePtr || self.env_modes.contains(&22) {
            self.ensure_v5_oracles_ready_py(py, V5_ORACLE_K_DEFAULT);
        }

        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();
        if obs_p0.shape() != [n, V5_OBS_DIM]
            || type_mask_p0.shape() != [n, V5_NUM_TYPES]
            || ptr_mask_p0.shape() != [n, V5_NUM_PTR_TYPES]
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "v5 reset/extract p0 buffer shape mismatch",
            ));
        }
        let o0_ptr = SendMutPtr(obs_p0.as_slice_mut()?.as_mut_ptr());
        let tm0_ptr = SendMutPtr(type_mask_p0.as_slice_mut()?.as_mut_ptr());
        let pm0_ptr = SendMutPtr(ptr_mask_p0.as_slice_mut()?.as_mut_ptr());
        let (has_cand0, cand0_ptr) = match cand_bits_p0.as_mut() {
            Some(arr) => {
                if arr.shape() != [n, 3, 2] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "v5 cand_bits_p0 shape must be (N, 3, 2)",
                    ));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };
        let (has_cb0, cb0_ptr) = match coarse_bits_p0.as_mut() {
            Some(arr) => {
                if arr.shape() != [n, 3, SPATIAL_WORDS] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "v5 coarse_bits_p0 shape mismatch",
                    ));
                }
                (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
            }
            None => (false, SendMutPtr(std::ptr::null_mut())),
        };

        let (
            p1_layout,
            p1_compact,
            p1_obs_cols,
            o1_ptr,
            tm1_ptr,
            pm1_ptr,
            has_cand1,
            cand1_ptr,
            has_cb1,
            cb1_ptr,
        ) = match (obs_p1.as_mut(), type_mask_p1.as_mut(), ptr_mask_p1.as_mut()) {
            (None, None, None) => {
                if cand_bits_p1.is_some() || coarse_bits_p1.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "v5: p1 placement bits provided without obs_p1/type_mask_p1/ptr_mask_p1",
                    ));
                }
                (
                    P1Layout::None,
                    false,
                    0usize,
                    SendMutPtr(std::ptr::null_mut()),
                    SendMutPtr(std::ptr::null_mut()),
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                    false,
                    SendMutPtr(std::ptr::null_mut()),
                )
            }
            (Some(o1), Some(tm1), Some(pm1)) => {
                let rows = o1.shape()[0];
                let cols = o1.shape()[1];
                let compact = if cols == V5_P1_COMPACT_DIM {
                    true
                } else if cols == V5_OBS_DIM {
                    false
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "v5 obs_p1 cols must be {V5_P1_COMPACT_DIM} or {V5_OBS_DIM}, got {cols}"
                    )));
                };
                if tm1.shape() != [rows, V5_NUM_TYPES] || pm1.shape() != [rows, V5_NUM_PTR_TYPES] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "v5 p1 mask shape mismatch",
                    ));
                }
                let lay = if rows == 0 {
                    if n_ext != 0 {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "v5 p1 rows==0 invalid when num_external_p1 > 0",
                        ));
                    }
                    P1Layout::None
                } else if rows == n_ext {
                    P1Layout::Compact
                } else if rows == n {
                    P1Layout::Full
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "v5 p1 row count mismatch",
                    ));
                };
                let (hc1, pc1) = match cand_bits_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows, 3, 2] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "v5 cand_bits_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                let (hcb1, pcb1) = match coarse_bits_p1.as_mut() {
                    Some(arr) => {
                        if arr.shape() != [rows, 3, SPATIAL_WORDS] {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "v5 coarse_bits_p1 shape mismatch",
                            ));
                        }
                        (true, SendMutPtr(arr.as_slice_mut()?.as_mut_ptr()))
                    }
                    None => (false, SendMutPtr(std::ptr::null_mut())),
                };
                (
                    lay,
                    compact,
                    cols,
                    SendMutPtr(o1.as_slice_mut()?.as_mut_ptr()),
                    SendMutPtr(tm1.as_slice_mut()?.as_mut_ptr()),
                    SendMutPtr(pm1.as_slice_mut()?.as_mut_ptr()),
                    hc1,
                    pc1,
                    hcb1,
                    pcb1,
                )
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "obs_p1, type_mask_p1, ptr_mask_p1 must all be Some or all None",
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

        let selected_indices: Option<Vec<usize>> = match indices {
            Some(arr) => {
                let sl = arr.as_slice()?;
                let mut v = Vec::with_capacity(sl.len());
                for &raw in sl {
                    if raw < 0 || (raw as usize) >= n {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "extract_obs_v5_into_bf16 index {raw} out of bounds for N={n}"
                        )));
                    }
                    v.push(raw as usize);
                }
                v.sort_unstable();
                v.dedup();
                Some(v)
            }
            None => None,
        };

        let cfg = &self.config;
        let map_pool = &self.map_pool;
        let v5_oracles = &self.v5_oracles;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        let slot_to_ext = &self.slot_to_ext_idx;
        let disable_reserve = self.disable_reserve;
        let wait1_only_p0 = self.wait1_only_p0;
        let wait1_only_p1 = self.wait1_only_p1;
        let forbid_subbrf_farm_p2_p0 = self.forbid_subbrf_farm_p2_p0;
        let forbid_subbrf_farm_p2_p1 = self.forbid_subbrf_farm_p2_p1;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        py.allow_threads(|| {
            let extract_one = |idx: usize| {
                let slot = unsafe { envs_ptr.get_mut(idx) };
                if do_reset {
                    slot.reset_in_place(cfg, map_pool, modes[idx], start_rounds[idx], false);
                }
                let cache = &map_pool[slot.map_idx].cache;
                let oracle_opt = v5_oracles.get(slot.map_idx).and_then(|o| o.as_ref());
                let o0_row = unsafe { o0_ptr.slice_mut(idx * V5_OBS_DIM, V5_OBS_DIM) };
                let tm0_row = unsafe { tm0_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                let pm0_row = unsafe { pm0_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                let cand0_opt = if has_cand0 {
                    Some(unsafe { cand0_ptr.slice_mut(idx * 6, 6) })
                } else {
                    None
                };
                let cb0_opt = if has_cb0 {
                    Some(unsafe { cb0_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                } else {
                    None
                };
                write_v5_player_masks(
                    slot, 0, pmode, cache, oracle_opt, disable_reserve, wait1_only_p0, forbid_subbrf_farm_p2_p0, tm0_row, pm0_row, cand0_opt, cb0_opt,
                );

                let ext_i = slot_to_ext[idx];
                match p1_layout {
                    P1Layout::None => extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false),
                    P1Layout::Compact => {
                        if ext_i != usize::MAX {
                            let o1_row = unsafe { o1_ptr.slice_mut(ext_i * p1_obs_cols, p1_obs_cols) };
                            let tm1_row = unsafe { tm1_ptr.slice_mut(ext_i * V5_NUM_TYPES, V5_NUM_TYPES) };
                            let pm1_row = unsafe { pm1_ptr.slice_mut(ext_i * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                            let cand1_opt = if has_cand1 {
                                Some(unsafe { cand1_ptr.slice_mut(ext_i * 6, 6) })
                            } else {
                                None
                            };
                            let cb1_opt = if has_cb1 {
                                Some(unsafe { cb1_ptr.slice_mut(ext_i * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_v5_player_masks(
                                slot, 1, pmode, cache, oracle_opt, disable_reserve, wait1_only_p1, forbid_subbrf_farm_p2_p1, tm1_row, pm1_row, cand1_opt, cb1_opt,
                            );
                            extract_v5_slot_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact);
                        } else {
                            extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false);
                        }
                    }
                    P1Layout::Full => {
                        let tm1_row = unsafe { tm1_ptr.slice_mut(idx * V5_NUM_TYPES, V5_NUM_TYPES) };
                        let pm1_row = unsafe { pm1_ptr.slice_mut(idx * V5_NUM_PTR_TYPES, V5_NUM_PTR_TYPES) };
                        if ext_i != usize::MAX {
                            let o1_row = unsafe { o1_ptr.slice_mut(idx * p1_obs_cols, p1_obs_cols) };
                            let cand1_opt = if has_cand1 {
                                Some(unsafe { cand1_ptr.slice_mut(idx * 6, 6) })
                            } else {
                                None
                            };
                            let cb1_opt = if has_cb1 {
                                Some(unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) })
                            } else {
                                None
                            };
                            write_v5_player_masks(
                                slot, 1, pmode, cache, oracle_opt, disable_reserve, wait1_only_p1, forbid_subbrf_farm_p2_p1, tm1_row, pm1_row, cand1_opt, cb1_opt,
                            );
                            extract_v5_slot_pair_bf16(slot, cache, o0_row, Some(o1_row), p1_compact);
                        } else {
                            extract_v5_slot_pair_bf16(slot, cache, o0_row, None, false);
                            tm1_row.fill(false);
                            tm1_row[0] = true;
                            pm1_row.fill(0);
                            if has_cand1 {
                                unsafe { cand1_ptr.slice_mut(idx * 6, 6) }.fill(0);
                            }
                            if has_cb1 {
                                unsafe { cb1_ptr.slice_mut(idx * 3 * SPATIAL_WORDS, 3 * SPATIAL_WORDS) }.fill(0);
                            }
                        }
                    }
                }
                if has_map_ids {
                    unsafe { map_id_ptr.write_at(idx, slot.map_idx as i64) };
                }
            };
            if let Some(ref sel) = selected_indices {
                if sel.len() <= 16 {
                    for &idx in sel {
                        extract_one(idx);
                    }
                } else {
                    sel.par_iter().for_each(|&idx| extract_one(idx));
                }
            } else {
                (0..n).into_par_iter().for_each(extract_one);
            }
        });

        if do_reset {
            for (i, &sr) in self.env_start_rounds.iter().enumerate() {
                self.last_work[i] = if sr >= 17 { 32 } else if sr >= 11 { 16 } else { 0 };
            }
        }
        Ok(())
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
        v5_oracles: &[Option<V5OracleCandidates>],
        fork_archive: &[MatchStateSnapshot],
        fork_archive_maps: &[usize],
        fork_archive_by_map: &[Vec<usize>],
        fork_prob: f32,
        fork_include_bots: bool,
        fork_match_map: bool,
        scratch: &mut SpatialScratch,
    ) -> (f32, bool, i32, i32, u16, u8) {
        let cache = &map_pool[self.map_idx].cache;
        let oracle_opt = v5_oracles.get(self.map_idx).and_then(|o| o.as_ref());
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
            if self.state.is_done() || self.episode_ticks >= max_ticks {
                break;
            }
            if t == 0 {
                if is_external {
                    self.state.step_with_scratch(&p0_buf[..p0_len], &p1_ext_buf[..p1_ext_len], scratch);
                    apply_rl_toggle_cooldowns(&mut self.state, 0, act0);
                    if p1_ext_len > 0 {
                        apply_rl_toggle_cooldowns(&mut self.state, 1, p1_ext_buf[0]);
                    }
                } else {
                    match &mut self.opponent {
                        OpponentKind::ScriptedMacro(bot) | OpponentKind::ScriptedAgro(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedProFarm(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedFarmAllOut(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedGreedy(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedGrandmaster(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ScriptedDfaRef(bot) => bot.decide_into_with_oracle(&self.state, 1, oracle_opt, &mut self.bot_act_buf),
                        OpponentKind::ScriptedR13Punisher(bot) => bot.decide_into_with_oracle(&self.state, 1, oracle_opt, &mut self.bot_act_buf),
                        OpponentKind::ScriptedMeta(bot) => bot.decide_into(&self.state, 1, &mut self.bot_act_buf),
                        OpponentKind::ExternalPolicy => {}
                    }
                    self.filter_bot_rush_lock_actions();
                    self.state.step_with_scratch(&p0_buf[..p0_len], &self.bot_act_buf, scratch);
                    apply_rl_toggle_cooldowns(&mut self.state, 0, act0);
                }
            } else {
                self.state.step_with_scratch(&[], &[], scratch);
            }
            self.episode_ticks += 1;
        }

        let timed_out = self.episode_ticks >= max_ticks && !self.state.is_done();
        let done = self.state.is_done() || timed_out;
        let cur_round = self.state.round;
        let mut r0 = 0.0_f32;
        if shaping > 0.0 {
            let dr = cur_round.saturating_sub(self.prev_round) as f32;
            r0 += shaping * (dr * 0.05);
        }
        self.prev_round = cur_round;

        let mut win_code = 0i32;
        let mut is_forked: u8 = 0;
        let work: u16;
        if done {
            match self.state.winner.unwrap_or(Winner::Draw) {
                Winner::Player0 => { r0 += 10.0; win_code = 1; }
                Winner::Player1 => { r0 -= 10.0; win_code = -1; }
                Winner::Draw => {}
            }
            let allow_fork_slot = is_external
                || (fork_include_bots && !matches!(self.opponent, OpponentKind::ScriptedMeta(_)));
            let (fk, wk) = self.finish_episode_reset_or_fork(
                cfg,
                map_pool,
                mode,
                allow_fork_slot,
                fork_archive,
                fork_archive_maps,
                fork_archive_by_map,
                fork_prob,
                fork_include_bots,
                fork_match_map,
            );
            is_forked = fk;
            work = wk;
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
                | OpponentKind::ScriptedGrandmaster(_)
                | OpponentKind::ScriptedDfaRef(_)
                | OpponentKind::ScriptedR13Punisher(_) => 12,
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
        (r0, done, cur_round as i32, win_code, work, is_forked)
    }

    /// Advances a V5 Semi-MDP slot with interruptible `Wait(1, 4, 12)` and tick-exact Purchase Intents.
    /// Returns `(r0, r1, done, cur_round, win_code, awake0, dt0, awake1, dt1, work, is_forked)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_slot_v5(
        &mut self,
        a0: V5Action,
        a1: V5Action,
        place_mode: V5PlaceMode,
        mode: u8,
        frame_skip: usize,
        max_ticks: u64,
        shaping: f32,
        cfg: &GameConfig,
        map_pool: &[MapEntry],
        v5_oracles: &[Option<V5OracleCandidates>],
        fork_archive: &[MatchStateSnapshot],
        fork_archive_maps: &[usize],
        fork_archive_by_map: &[Vec<usize>],
        fork_prob: f32,
        fork_include_bots: bool,
        fork_match_map: bool,
        force_wake: bool,
        scratch: &mut SpatialScratch,
    ) -> (f32, f32, bool, i32, i32, u8, u8, u8, u8, u16, u8) {
        let oracle_opt = v5_oracles.get(self.map_idx).and_then(|o| o.as_ref());
        let is_external = matches!(self.opponent, OpponentKind::ExternalPolicy);

        let mut r0_out = 0.0_f32;
        let mut r1_out = 0.0_f32;
        let mut awake0: u8;
        let mut dt0: u8;
        let mut awake1: u8;
        let mut dt1: u8;

        if !is_external {
            let p0_act = decode_v5_action(&self.state, 0, a0, &mut self.v5_mdp[0], place_mode, oracle_opt);
            let k_max = self.v5_mdp[0].wait_rem.max(1);
            let mut dt_acc = 0u8;
            for m in 0..k_max {
                if self.state.is_done() || self.episode_ticks >= max_ticks {
                    break;
                }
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
                    OpponentKind::ScriptedDfaRef(bot) => {
                        bot.decide_into_with_oracle(&self.state, 1, oracle_opt, &mut self.bot_act_buf);
                    }
                    OpponentKind::ScriptedR13Punisher(bot) => {
                        bot.decide_into_with_oracle(&self.state, 1, oracle_opt, &mut self.bot_act_buf);
                    }
                    OpponentKind::ScriptedMeta(bot) => {
                        bot.decide_into(&self.state, 1, &mut self.bot_act_buf);
                    }
                    OpponentKind::ExternalPolicy => {}
                }
                self.filter_bot_rush_lock_actions();
                let act0 = if m == 0 { p0_act } else { Action::Noop };
                let tick_before = self.state.tick;
                let sim_tick_limit = tick_before.saturating_add(max_ticks.saturating_sub(self.episode_ticks));
                let woke = step_v5_one_macro_frame_rl(
                    &mut self.state,
                    &mut self.v5_mdp,
                    act0,
                    &self.bot_act_buf,
                    frame_skip,
                    sim_tick_limit,
                    false,
                    scratch,
                );
                self.episode_ticks = self
                    .episode_ticks
                    .saturating_add(self.state.tick.saturating_sub(tick_before));
                dt_acc = dt_acc.saturating_add(1);
                self.v5_mdp[0].wait_rem = self.v5_mdp[0].wait_rem.saturating_sub(1);
                let cur_r = self.state.round;
                if shaping > 0.0 {
                    let dr = cur_r.saturating_sub(self.prev_round) as f32;
                    r0_out += shaping * (dr * 0.05);
                }
                self.prev_round = cur_r;
                if woke[0] || self.state.is_done() || self.episode_ticks >= max_ticks {
                    self.v5_mdp[0].wait_rem = 0;
                    break;
                }
            }
            awake0 = 1;
            dt0 = dt_acc.max(1);
            awake1 = 0;
            dt1 = 0;
        } else {
            let p0_act = if self.v5_mdp[0].wait_rem == 0 {
                decode_v5_action(&self.state, 0, a0, &mut self.v5_mdp[0], place_mode, oracle_opt)
            } else {
                Action::Noop
            };
            let p1_act = if self.v5_mdp[1].wait_rem == 0 {
                decode_v5_action(&self.state, 1, a1, &mut self.v5_mdp[1], place_mode, oracle_opt)
            } else {
                Action::Noop
            };
            let k_steps = self.v5_mdp[0].wait_rem.min(self.v5_mdp[1].wait_rem).max(1);
            for m in 0..k_steps {
                if self.state.is_done() || self.episode_ticks >= max_ticks {
                    break;
                }
                let act0 = if m == 0 { p0_act } else { Action::Noop };
                let act1 = if m == 0 { p1_act } else { Action::Noop };
                let p1_slice = if matches!(act1, Action::Noop) {
                    &[][..]
                } else {
                    std::slice::from_ref(&act1)
                };
                let tick_before = self.state.tick;
                let sim_tick_limit = tick_before.saturating_add(max_ticks.saturating_sub(self.episode_ticks));
                let woke = step_v5_one_macro_frame_rl(
                    &mut self.state,
                    &mut self.v5_mdp,
                    act0,
                    p1_slice,
                    frame_skip,
                    sim_tick_limit,
                    true,
                    scratch,
                );
                self.episode_ticks = self
                    .episode_ticks
                    .saturating_add(self.state.tick.saturating_sub(tick_before));
                self.v5_mdp[0].wait_rem = self.v5_mdp[0].wait_rem.saturating_sub(1);
                self.v5_mdp[1].wait_rem = self.v5_mdp[1].wait_rem.saturating_sub(1);
                self.v5_mdp[0].pending_dt = self.v5_mdp[0].pending_dt.saturating_add(1);
                self.v5_mdp[1].pending_dt = self.v5_mdp[1].pending_dt.saturating_add(1);
                let cur_r = self.state.round;
                if shaping > 0.0 {
                    let dr = cur_r.saturating_sub(self.prev_round) as f32;
                    let sh = shaping * (dr * 0.05);
                    self.v5_mdp[0].pending_rew += sh;
                    self.v5_mdp[1].pending_rew += sh;
                }
                self.prev_round = cur_r;
                if woke[0] {
                    self.v5_mdp[0].wait_rem = 0;
                }
                if woke[1] {
                    self.v5_mdp[1].wait_rem = 0;
                }
                if woke[0] || woke[1] || self.state.is_done() || self.episode_ticks >= max_ticks {
                    break;
                }
            }
            awake0 = if self.v5_mdp[0].wait_rem == 0 { 1 } else { 0 };
            awake1 = if self.v5_mdp[1].wait_rem == 0 { 1 } else { 0 };
            dt0 = 0;
            dt1 = 0;
        }

        let timed_out = self.episode_ticks >= max_ticks && !self.state.is_done();
        let done = self.state.is_done() || timed_out;
        let cur_round = self.state.round;
        let mut win_code = 0i32;
        let work: u16;

        let mut is_forked: u8 = 0;

        if done {
            let term0 = match self.state.winner.unwrap_or(Winner::Draw) {
                Winner::Player0 => {
                    win_code = 1;
                    10.0_f32
                }
                Winner::Player1 => {
                    win_code = -1;
                    -10.0_f32
                }
                Winner::Draw => 0.0_f32,
            };
            let term1 = -term0;
            if is_external {
                r0_out = self.v5_mdp[0].pending_rew + term0;
                r1_out = self.v5_mdp[1].pending_rew + term1;
                dt0 = self.v5_mdp[0].pending_dt.max(1);
                dt1 = self.v5_mdp[1].pending_dt.max(1);
                awake0 = 1;
                awake1 = 1;
            } else {
                r0_out += term0;
                r1_out = term1;
                awake0 = 1;
            }
            let allow_fork_slot = is_external
                || (fork_include_bots && !matches!(self.opponent, OpponentKind::ScriptedMeta(_)));
            let (fk, wk) = self.finish_episode_reset_or_fork(
                cfg,
                map_pool,
                mode,
                allow_fork_slot,
                fork_archive,
                fork_archive_maps,
                fork_archive_by_map,
                fork_prob,
                fork_include_bots,
                fork_match_map,
            );
            is_forked = fk;
            work = wk;
        } else {
            if is_external {
                if force_wake {
                    self.v5_mdp[0].wait_rem = 0;
                    self.v5_mdp[1].wait_rem = 0;
                    awake0 = 1;
                    awake1 = 1;
                }
                if awake0 == 1 {
                    r0_out = self.v5_mdp[0].pending_rew;
                    dt0 = self.v5_mdp[0].pending_dt.max(1);
                    self.v5_mdp[0].pending_rew = 0.0;
                    self.v5_mdp[0].pending_dt = 0;
                }
                if awake1 == 1 {
                    r1_out = self.v5_mdp[1].pending_rew;
                    dt1 = self.v5_mdp[1].pending_dt.max(1);
                    self.v5_mdp[1].pending_rew = 0.0;
                    self.v5_mdp[1].pending_dt = 0;
                }
            }
            let p0s = &self.state.players[0];
            let p1s = &self.state.players[1];
            let b0 = p0s.bloons.len();
            let p0 = p0s.projectiles.len();
            let b1 = p1s.bloons.len();
            let p1 = p1s.projectiles.len();
            let t_cnt = p0s.towers.len() + p1s.towers.len();
            let bot_w = match self.opponent {
                OpponentKind::ScriptedMeta(_) => 24,
                OpponentKind::ScriptedProFarm(_)
                | OpponentKind::ScriptedFarmAllOut(_)
                | OpponentKind::ScriptedGreedy(_)
                | OpponentKind::ScriptedGrandmaster(_)
                | OpponentKind::ScriptedDfaRef(_)
                | OpponentKind::ScriptedR13Punisher(_) => 12,
                OpponentKind::ScriptedMacro(_) | OpponentKind::ScriptedAgro(_) => 6,
                OpponentKind::ExternalPolicy => 0,
            };
            let w_val = (b0 + b1)
                + ((p0 + p1) << 1)
                + ((b0 * p0 + b1 * p1) >> 4)
                + (t_cnt << 1)
                + bot_w;
            work = w_val.min(u16::MAX as usize) as u16;
        }
        (r0_out, r1_out, done, cur_round as i32, win_code, awake0, dt0, awake1, dt1, work, is_forked)
    }
}

#[inline]
fn process_v5_intent_tick_mixed(
    state: &mut MatchState,
    pi: usize,
    mdp: &mut btdb_sim::V5PlayerMdpState,
    place_ready_before: &mut bool,
) -> bool {
    let Some(target) = mdp.reserved_intent else {
        return false;
    };
    let Some((_cost, affordable)) =
        btdb_sim::validate_intent_and_cost(state, pi, &mut mdp.reserved_intent)
    else {
        return false;
    };
    if !affordable {
        return false;
    }
    match target {
        btdb_sim::ReserveTarget::Upgrade { tower_id, path, .. } => {
            let res = state.apply_action(pi, Action::Upgrade { tower_id, path });
            mdp.reserved_intent = None;
            res == btdb_sim::ActionResult::Applied
        }
        btdb_sim::ReserveTarget::Place { .. } => {
            if !*place_ready_before {
                *place_ready_before = true;
                true
            } else {
                false
            }
        }
    }
}

/// Clears any active `ReserveTarget::Upgrade { path: 1 }` targeting a sub-BRF (`path1 < 4`) Banana Farm.
#[inline]
fn clear_forbidden_subbrf_farm_p2_intent(slot: &mut EnvSlot, pi: usize) {
    if let Some(btdb_sim::ReserveTarget::Upgrade {
        tower_slot,
        path: 1,
        ..
    }) = slot.v5_mdp[pi].reserved_intent
    {
        if let Some(t) = slot.state.players[pi].tower_by_slot(tower_slot as usize) {
            if t.kind == TowerKind::BananaFarm && t.path1 < 4 {
                slot.v5_mdp[pi].reserved_intent = None;
            }
        }
    }
}

/// Masks out V5 Path-2 upgrades (`UpgradeP2` = type 7 / `ptr_masks[1]`, and `ReserveUpgradeP2` = type 19 / `ptr_masks[13]`)
/// on any `TowerKind::BananaFarm` with `path1 < 4` (`0-0..3-2` sub-BRF Farms), while keeping `4-0 -> 4-1 -> 4-2` BRFs
/// (`path1 == 4`) and all Dart/Ace Path-2 upgrades 100% untouched.
#[inline]
fn apply_forbid_subbrf_farm_p2_mask(
    state: &MatchState,
    player_idx: usize,
    type_mask: &mut [bool],
    ptr_masks: &mut [u32],
) {
    debug_assert!(type_mask.len() >= V5_NUM_TYPES);
    debug_assert!(ptr_masks.len() >= V5_NUM_PTR_TYPES);
    if (ptr_masks[1] | ptr_masks[13]) != 0 {
        let p = &state.players[player_idx];
        let mut forbid_bits = 0u32;
        for slot in 0..24 {
            if let Some(t) = p.tower_by_slot(slot) {
                if t.kind == TowerKind::BananaFarm && t.path1 < 4 {
                    forbid_bits |= 1u32 << slot;
                }
            }
        }
        if forbid_bits != 0 {
            ptr_masks[1] &= !forbid_bits;
            ptr_masks[13] &= !forbid_bits;
        }
    }
    type_mask[7] = type_mask[7] && (ptr_masks[1] != 0);
    type_mask[19] = type_mask[19] && (ptr_masks[13] != 0);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_v5_player_masks(
    slot: &mut EnvSlot,
    player_idx: usize,
    place_mode: V5PlaceMode,
    cache: &StaticPlacementCache,
    oracle_opt: Option<&V5OracleCandidates>,
    disable_reserve: bool,
    wait1_only: bool,
    forbid_subbrf_farm_p2: bool,
    type_mask_out: &mut [bool],
    ptr_mask_out: &mut [u32],
    cand_bits_out: Option<&mut [u64]>,
    coarse_bits_out: Option<&mut [u64]>,
) {
    if place_mode == V5PlaceMode::ResUNetMicro || coarse_bits_out.is_some() {
        slot.ensure_spatial_fresh(player_idx);
    }
    let live_opt = slot.live_coarse[player_idx].as_ref();
    let sends_avail = cache.sends_for_round(slot.state.round);
    compute_v5_masks_into_ext(
        &slot.state,
        player_idx,
        &mut slot.v5_mdp[player_idx],
        place_mode,
        slot.map_idx,
        oracle_opt,
        live_opt,
        sends_avail,
        &cache.send_costs,
        disable_reserve,
        wait1_only,
        type_mask_out,
        ptr_mask_out,
    );
    if forbid_subbrf_farm_p2 {
        apply_forbid_subbrf_farm_p2_mask(&slot.state, player_idx, type_mask_out, ptr_mask_out);
    }
    if let Some(cb) = cand_bits_out {
        if place_mode == V5PlaceMode::OraclePtr {
            let cm = &slot.v5_mdp[player_idx].cand_masks;
            cb[0] = cm[0][0];
            cb[1] = cm[0][1];
            cb[2] = cm[1][0];
            cb[3] = cm[1][1];
            cb[4] = cm[2][0];
            cb[5] = cm[2][1];
        } else {
            cb[..6].fill(0);
        }
    }
    if let Some(co) = coarse_bits_out {
        if let Some(live) = slot.live_coarse[player_idx].as_ref() {
            for k in 0..3 {
                co[k * SPATIAL_WORDS..(k + 1) * SPATIAL_WORDS]
                    .copy_from_slice(&live.coarse[k]);
            }
        } else {
            co[..3 * SPATIAL_WORDS].fill(0);
        }
    }
}

#[inline]
fn extract_v5_slot_pair_bf16(
    slot: &mut EnvSlot,
    cache: &StaticPlacementCache,
    o0_row: &mut [u16],
    o1_row: Option<&mut [u16]>,
    p1_compact: bool,
) {
    let ptr = o0_row.as_ptr() as usize;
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
    let (dyn0, dyn1) = extract_v5_pair_bf16(
        &slot.state,
        &cache.v3_tail_bf16[..V3_MAP_SCALAR_DIM],
        slot.v5_mdp[0].reserved_intent,
        slot.v5_mdp[1].reserved_intent,
        mode0,
        mode1,
        o0_row,
        o1_row,
        p1_compact,
    );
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
        4..=45 => decode_action_cached(state, player_idx, action_type + 18, cache, mask_cache),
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
                    if t.ace_path_cd_s <= 0.0 && p.ace_path_toggle_cd_s <= 0.0 { mask[13] = true; }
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
                    let act_idx = if i < 23 { 18 + i } else { 45 };
                    unsafe { *mask.get_unchecked_mut(act_idx) = true; }
                }
            }
        } else {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if p.send_cooldowns[i] <= 0.0 && cash_eps >= unsafe { *costs.get_unchecked(i) } {
                    let act_idx = if i < 23 { 18 + i } else { 45 };
                    unsafe { *mask.get_unchecked_mut(act_idx) = true; }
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
    p1_compact: bool,
) {
    extract_p0_v4_obs_bf16_skip_towers(slot, o0_row);
    o0_row[OBS_DIM..V4_SENT_HIST_OFFSET].copy_from_slice(&cache.v3_tail_bf16[..V3_MAP_SCALAR_DIM]);

    if let Some(o1) = o1_row {
        extract_global_scalars_p1_from_p0_bf16(
            &slot.state,
            &o0_row[..GLOBAL_FEAT_DIM],
            &mut o1[..GLOBAL_FEAT_DIM],
        );
        if p1_compact {
            debug_assert!(o1.len() >= V4_P1_COMPACT_DIM);
            write_extra_econ_scalars_bf16(
                &slot.state,
                1,
                &mut o1[GLOBAL_FEAT_DIM..V4_P1_COMPACT_DIM],
            );
        } else {
            debug_assert!(o1.len() >= V4_OBS_DIM);
            let b0 = GLOBAL_FEAT_DIM;
            let b1 = b0 + BLOON_HIST_DIM;
            let t0 = b1 + BLOON_HIST_DIM;
            let t1 = t0 + PLAYER_TOWERS_DIM;
            let s0 = V4_SENT_HIST_OFFSET;
            let s1 = s0 + BLOON_HIST_DIM;
            o1[b0..b1].copy_from_slice(&o0_row[b1..t0]);
            o1[b1..t0].copy_from_slice(&o0_row[b0..b1]);
            o1[t0..t1].copy_from_slice(&o0_row[t1..OBS_DIM]);
            o1[t1..OBS_DIM].copy_from_slice(&o0_row[t0..t1]);
            o1[OBS_DIM..V4_SENT_HIST_OFFSET]
                .copy_from_slice(&cache.v3_tail_bf16[..V3_MAP_SCALAR_DIM]);
            o1[s0..s1].copy_from_slice(&o0_row[s1..V4_BASE_OBS_DIM]);
            o1[s1..V4_BASE_OBS_DIM].copy_from_slice(&o0_row[s0..s1]);
            let lf_half = OBS_EXTRA_LEAD_FRAC_DIM / 2;
            let lf_mid = V4_EXTRA_LEAD_FRAC_START + lf_half;
            o1[V4_EXTRA_LEAD_FRAC_START..lf_mid]
                .copy_from_slice(&o0_row[lf_mid..V4_EXTRA_ECON_START]);
            o1[lf_mid..V4_EXTRA_ECON_START]
                .copy_from_slice(&o0_row[V4_EXTRA_LEAD_FRAC_START..lf_mid]);
            write_extra_econ_scalars_bf16(
                &slot.state,
                1,
                &mut o1[V4_EXTRA_ECON_START..V4_OBS_DIM],
            );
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
                let id = if send_idx < 23 { 18 + send_idx } else if send_idx == 23 { 45 } else { usize::MAX };
                if id < SPATIAL_NUM_TYPES && tmask[id] { return (id as i64, 0, 0, 0); }
            }
            Action::PlaceSpikes { track_frac } => {
                let id = if track_frac >= 0.80 { 41 } else { 42 };
                if tmask[id] { return (id as i64, 0, 0, 0); }
            }
            Action::PlaceSpikesAi { .. } => {
                if tmask[42] { return (42, 0, 0, 0); }
            }
            Action::SetTarget { tower_id, mode } => {
                if tmask[44]
                    && p.towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && (t.path1 >= 2 || t.path2 >= 2))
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
                let id = if send_idx < 23 { 36 + send_idx } else if send_idx == 23 { 63 } else { usize::MAX };
                if id < NUM_ACTIONS && mask[id] { Some(id) } else { None }
            }
            Action::PlaceSpikes { track_frac } => {
                let id = if track_frac >= 0.80 { 59 } else { 60 };
                if mask[id] { Some(id) } else { None }
            }
            Action::PlaceSpikesAi { .. } => {
                if mask[60] { Some(60) } else { None }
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

    let red_spd = map.effective_red_speed(cfg.bloons.red_speed_px_per_s).max(1.0);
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
    if t_c > u16::MAX as usize {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "build_packed_gru_plan_into: T ({t_c}) exceeds u16::MAX"
        )));
    }
    for &m_i64 in mb_slice {
        if m_i64 < 0 || (m_i64 as usize) >= m_total {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "build_packed_gru_plan_into: mb_idx entry {m_i64} out of range [0, {m_total})"
            )));
        }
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

/// Zero-allocation O(T*B) Semi-MDP counting-sort PackedSequence GRU plan builder in Rust.
/// Builds exact PackedSequence plan over ONLY `awake_in_cpu == true` tokens in `mb_idx`, breaking
/// segments whenever an episode ended (`done_cpu[t] == true` means episode ended AFTER step `t`).
/// Returns `(num_segs, n_init, max_len, total_tok)`.
#[pyfunction]
fn build_awake_packed_gru_plan_into<'py>(
    done_cpu: PyReadonlyArray2<'py, bool>,
    awake_in_cpu: PyReadonlyArray2<'py, bool>,
    mb_idx: PyReadonlyArray1<'py, i64>,
    mut flat_src_out: PyReadwriteArray1<'py, i64>,
    mut batch_sizes_out: PyReadwriteArray1<'py, i64>,
    mut init_src_out: PyReadwriteArray1<'py, i64>,
    mut init_dst_out: PyReadwriteArray1<'py, i64>,
) -> PyResult<(usize, usize, usize, usize)> {
    let d_shape = done_cpu.shape();
    let a_shape = awake_in_cpu.shape();
    if d_shape != a_shape {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "build_awake_packed_gru_plan_into: done_cpu and awake_in_cpu shape mismatch",
        ));
    }
    let t_c = d_shape[0];
    let m_total = d_shape[1];
    let mb_slice = mb_idx.as_slice()?;
    let b_len = mb_slice.len();
    if t_c == 0 || b_len == 0 {
        return Ok((0, 0, 0, 0));
    }
    if t_c > u16::MAX as usize {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "build_awake_packed_gru_plan_into: T ({t_c}) exceeds u16::MAX"
        )));
    }
    for &m_i64 in mb_slice {
        if m_i64 < 0 || (m_i64 as usize) >= m_total {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "build_awake_packed_gru_plan_into: mb_idx entry {m_i64} out of range [0, {m_total})"
            )));
        }
    }
    let done_slice = done_cpu.as_slice()?;
    let aw_slice = awake_in_cpu.as_slice()?;
    let flat_out = flat_src_out.as_slice_mut()?;
    let bs_out = batch_sizes_out.as_slice_mut()?;
    let isrc_out = init_src_out.as_slice_mut()?;
    let idst_out = init_dst_out.as_slice_mut()?;
    if flat_out.len() < t_c * b_len
        || bs_out.len() < t_c
        || isrc_out.len() < b_len
        || idst_out.len() < b_len
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "build_awake_packed_gru_plan_into output buffer too small",
        ));
    }

    thread_local! {
        static AW_SEGS: RefCell<Vec<(u16, u32, u32, bool)>> = RefCell::new(Vec::with_capacity(8192));
        static AW_TOKS: RefCell<Vec<u16>> = RefCell::new(Vec::with_capacity(65536));
    }

    AW_SEGS.with(|segs_cell| {
        AW_TOKS.with(|toks_cell| {
            let mut segs = segs_cell.borrow_mut();
            let mut toks = toks_cell.borrow_mut();
            segs.clear();
            toks.clear();

            let mut len_counts = vec![0usize; t_c + 1];
            let mut total_tok = 0usize;

            for &m_i64 in mb_slice {
                let m = m_i64 as usize;
                let mut ep_id = 0u32;
                let mut seg_ep = 0u32;
                let mut seg_off = 0u32;
                let mut seg_len = 0u16;
                for t in 0..t_c {
                    let pos = t * m_total + m;
                    if unsafe { *aw_slice.get_unchecked(pos) } {
                        if seg_len == 0 {
                            seg_off = toks.len() as u32;
                            seg_ep = ep_id;
                        } else if ep_id != seg_ep {
                            segs.push((seg_len, m as u32, seg_off, seg_ep == 0));
                            len_counts[seg_len as usize] += 1;
                            seg_off = toks.len() as u32;
                            seg_ep = ep_id;
                            seg_len = 0;
                        }
                        toks.push(t as u16);
                        seg_len += 1;
                        total_tok += 1;
                    }
                    if unsafe { *done_slice.get_unchecked(pos) } {
                        ep_id = ep_id.wrapping_add(1);
                    }
                }
                if seg_len > 0 {
                    segs.push((seg_len, m as u32, seg_off, seg_ep == 0));
                    len_counts[seg_len as usize] += 1;
                }
            }

            if segs.is_empty() {
                return Ok((0, 0, 0, 0));
            }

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
            for &(len_u16, m_u32, off_u32, use_init) in segs.iter() {
                let len = len_u16 as usize;
                let m = m_u32 as usize;
                let off = off_u32 as usize;
                let s = unsafe {
                    let bo = bucket_off.get_unchecked_mut(len);
                    let cur = *bo;
                    *bo = cur + 1;
                    cur
                };
                if use_init {
                    unsafe {
                        *idst_out.get_unchecked_mut(n_init) = s as i64;
                        *isrc_out.get_unchecked_mut(n_init) = m as i64;
                    }
                    n_init += 1;
                }
                for l in 0..len {
                    let t_val = unsafe { *toks.get_unchecked(off + l) } as usize;
                    let dst = unsafe { *step_off.get_unchecked(l) } + s;
                    unsafe {
                        *flat_out.get_unchecked_mut(dst) = (t_val * m_total + m) as i64;
                    }
                }
            }

            Ok((num_segs, n_init, max_len, total_tok))
        })
    })
}

/// Computes deterministic SHA-256 hex digest over `SIM_PHYSICS_VERSION`, canonical `data_dir`
/// configs (bloons, towers, sends, rounds), and active maps (defaulting to canonical `data/maps/offside.toml`).
#[pyfunction]
#[pyo3(signature = (data_dir="data", map_paths=None))]
fn sim_hash(data_dir: &str, map_paths: Option<Vec<String>>) -> PyResult<String> {
    compute_sim_hash_for_dir(data_dir, map_paths.as_deref())
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)
}

fn role_oracle_to_pydict<'py>(py: Python<'py>, res: &RoleOracleResult) -> PyResult<Bound<'py, PyDict>> {
    let spots_to_arr = |spots: &[btdb_sim::PlacementSpot]| -> Bound<'py, PyArray2<f32>> {
        let n = spots.len();
        let mut flat = Vec::with_capacity(n * 6);
        for s in spots {
            flat.push(s.x);
            flat.push(s.y);
            flat.push(s.score_ai);
            flat.push(s.score_sent);
            flat.push(s.score_total);
            flat.push(s.percentile);
        }
        PyArray1::from_vec(py, flat).reshape([n, 6]).unwrap()
    };
    let d = PyDict::new(py);
    d.set_item("all_spots", spots_to_arr(&res.all_spots))?;
    d.set_item("top_k", spots_to_arr(&res.top_k))?;
    d.set_item("elapsed_s", res.elapsed_s)?;
    Ok(d)
}

/// Runs the map-agnostic Rayon-parallelized Offline Placement Oracle on any BTDB1 map `.toml`
/// using authentic `btdb-sim` physics for all 5 DFA roles (`dart_trip`, `dart_jugg`, `dart_smfc`,
/// `ace_ods`, `farm_pack`).
#[pyfunction]
#[pyo3(name = "compute_placement_oracle", signature = (map_path="data/maps/offside.toml", data_dir="data", grid_step=8.0, top_k=64, min_dist_px=24.0, ace_num_phases=12))]
fn compute_placement_oracle_py<'py>(
    py: Python<'py>,
    map_path: &str,
    data_dir: &str,
    grid_step: f32,
    top_k: usize,
    min_dist_px: f32,
    ace_num_phases: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let map_path_owned = map_path.to_string();
    let data_dir_owned = data_dir.to_string();
    let report = py.allow_threads(move || -> Result<btdb_sim::PlacementOracleReport, String> {
        let cfg = Arc::new(GameConfig::load_from_dir(PathBuf::from(&data_dir_owned))?);
        let mcfg = MapConfig::load_from_file(&map_path_owned)?;
        let map = Arc::new(BattleMap::from_config_with_radii(
            &mcfg,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let ocfg = PlacementOracleConfig {
            grid_step: grid_step.max(2.0),
            top_k,
            min_dist_px: min_dist_px.max(0.0),
            ace_num_phases: ace_num_phases.max(1),
        };
        Ok(compute_placement_oracle(&cfg, &map, &ocfg))
    }).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("map_name", &report.map_name)?;
    out.set_item("map_slug", &report.map_slug)?;
    out.set_item("grid_step", report.grid_step)?;
    out.set_item("min_dist_px", report.min_dist_px)?;
    out.set_item("elapsed_s", report.elapsed_s)?;
    out.set_item("columns", vec!["x", "y", "score_ai", "score_sent", "score_total", "percentile"])?;
    out.set_item("dart_trip", role_oracle_to_pydict(py, &report.dart_trip)?)?;
    out.set_item("dart_jugg", role_oracle_to_pydict(py, &report.dart_jugg)?)?;
    out.set_item("dart_smfc", role_oracle_to_pydict(py, &report.dart_smfc)?)?;
    out.set_item("ace_ods", role_oracle_to_pydict(py, &report.ace_ods)?)?;
    out.set_item("farm_pack", role_oracle_to_pydict(py, &report.farm_pack)?)?;
    Ok(out)
}

#[pymodule]
fn btdb_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecOffsideEnv>()?;
    m.add_class::<EnvSnapshot>()?;
    m.add_function(wrap_pyfunction!(sim_hash, m)?)?;
    m.add_function(wrap_pyfunction!(get_map_zones, m)?)?;
    m.add_function(wrap_pyfunction!(build_packed_gru_plan_into, m)?)?;
    m.add_function(wrap_pyfunction!(build_awake_packed_gru_plan_into, m)?)?;
    m.add_function(wrap_pyfunction!(compute_placement_oracle_py, m)?)?;
    m.add("SIM_PHYSICS_VERSION", SIM_PHYSICS_VERSION)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("OBS_EXTRA_LEAD_FRAC_DIM", OBS_EXTRA_LEAD_FRAC_DIM)?;
    m.add("OBS_EXTRA_ECON_DIM", OBS_EXTRA_ECON_DIM)?;
    m.add("OBS_EXTRA_DIM", OBS_EXTRA_DIM)?;
    m.add("V3_OBS_DIM", V3_OBS_DIM)?;
    m.add("V4_BASE_OBS_DIM", V4_BASE_OBS_DIM)?;
    m.add("V4_OBS_DIM", V4_OBS_DIM)?;
    m.add("V4_EXTRA_LEAD_FRAC_START", V4_EXTRA_LEAD_FRAC_START)?;
    m.add("V4_EXTRA_ECON_START", V4_EXTRA_ECON_START)?;
    m.add("V4_P1_COMPACT_DIM", V4_P1_COMPACT_DIM)?;
    m.add("V4_SENT_HIST_OFFSET", V4_SENT_HIST_OFFSET)?;
    m.add("BLOON_HIST_DIM", BLOON_HIST_DIM)?;
    m.add("PLAYER_TOWERS_DIM", PLAYER_TOWERS_DIM)?;
    m.add("V3_MAP_SCALAR_DIM", V3_MAP_SCALAR_DIM)?;
    m.add("V3_ZONE_COUNT", V3_ZONE_COUNT)?;
    m.add("V3_ZONE_FEAT_DIM", V3_ZONE_FEAT_DIM)?;
    m.add("V3_ZONES_DIM", V3_ZONES_DIM)?;
    m.add("V3_P1_COMPACT_DIM", V3_P1_COMPACT_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("SPATIAL_NUM_TYPES", SPATIAL_NUM_TYPES)?;
    m.add("V4_MASK_VERSION", V4_MASK_VERSION)?;
    m.add("V4_ACE_PATH_MASK_COOLDOWN_S", V4_ACE_PATH_MASK_COOLDOWN_S)?;
    m.add("V4_TARGET_TOGGLE_MASK_COOLDOWN_S", V4_TARGET_TOGGLE_MASK_COOLDOWN_S)?;
    m.add("SPATIAL_W", SPATIAL_W)?;
    m.add("SPATIAL_H", SPATIAL_H)?;
    m.add("SPATIAL_CELLS", SPATIAL_CELLS)?;
    m.add("SPATIAL_WORDS", SPATIAL_WORDS)?;
    m.add("SPATIAL_FINE_W", SPATIAL_FINE_W)?;
    m.add("SPATIAL_FINE_H", SPATIAL_FINE_H)?;
    m.add("SPATIAL_FINE_CELLS", SPATIAL_FINE_CELLS)?;
    m.add("SPATIAL_FEAT_DIM", SPATIAL_FEAT_DIM)?;
    // V5 Pure-RL Semi-MDP exports
    m.add("V5_BASE_OBS_DIM", V5_BASE_OBS_DIM)?;
    m.add("V5_OBS_DIM", V5_OBS_DIM)?;
    m.add("V5_EXTRA_LEAD_FRAC_START", V5_EXTRA_LEAD_FRAC_START)?;
    m.add("V5_EXTRA_ECON_START", V5_EXTRA_ECON_START)?;
    m.add("V5_PRIV_INTENT_OFFSET", V5_PRIV_INTENT_OFFSET)?;
    m.add("V5_PRIV_INTENT_DIM", V5_PRIV_INTENT_DIM)?;
    m.add("V5_COMBAT_TAIL_OFFSET", V5_COMBAT_TAIL_OFFSET)?;
    m.add("V5_COMBAT_PLAYER_DIM", V5_COMBAT_PLAYER_DIM)?;
    m.add("V5_P1_COMPACT_DIM", V5_P1_COMPACT_DIM)?;
    m.add("V5_NUM_TYPES", V5_NUM_TYPES)?;
    m.add("V5_MASK_VERSION", V5_MASK_VERSION)?;
    m.add("V5_ACE_PATH_MASK_COOLDOWN_S", V5_ACE_PATH_MASK_COOLDOWN_S)?;
    m.add("V5_TARGET_TOGGLE_MASK_COOLDOWN_S", V5_TARGET_TOGGLE_MASK_COOLDOWN_S)?;
    m.add("V5_PTR_TYPE_START", V5_PTR_TYPE_START)?;
    m.add("V5_NUM_PTR_TYPES", V5_NUM_PTR_TYPES)?;
    m.add("V5_PLACE_TYPES", (V5_PLACE_TYPES[0], V5_PLACE_TYPES[1], V5_PLACE_TYPES[2]))?;
    m.add("V5_ACTION_NAMES", V5_ACTION_NAMES.to_vec())?;
    m.add("V5_ORACLE_K_DEFAULT", V5_ORACLE_K_DEFAULT)?;
    m.add("V5_ORACLE_FEAT_DIM", V5_ORACLE_FEAT_DIM)?;
    m.add("V5_MICRO_CELLS", V5_MICRO_CELLS)?;
    m.add("V5_SIM2REAL_PRIVILEGED_TAIL_INDICES", V5_SIM2REAL_PRIVILEGED_TAIL_INDICES.to_vec())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_py_test_fixtures() -> (Arc<GameConfig>, Vec<MapEntry>) {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(data_dir).expect("load data"));
        let map = Arc::new(BattleMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache = StaticPlacementCache::new(&map, &cfg);
        (cfg, vec![MapEntry { map, cache }])
    }

    #[test]
    fn v4_cycle_ace_path_mask_enforces_2s_cooldown_while_sim_stays_0_20s() {
        let (cfg, map_pool) = load_py_test_fixtures();
        assert!((cfg.towers.monkey_ace.path_switch_cooldown_s - 0.20).abs() < 1e-4);

        let mut slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 12345, 0, 10);
        slot.state.pregame_remaining_s = 0.0;
        slot.state.players[0].cash = 50_000.0;
        let spot = find_best_spot(&slot.state, 0, TowerKind::MonkeyAce, 200.0, 240.0).expect("ace spot");
        assert_eq!(
            slot.state.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: spot.0, y: spot.1 }),
            btdb_sim::ActionResult::Applied
        );

        let mut tmask = [false; SPATIAL_NUM_TYPES];
        write_spatial_player_masks(&mut slot, 0, &map_pool[0].cache, &mut tmask, None);
        assert!(tmask[13], "CycleAcePath must be legal initially when Ace exists");

        // Execute CycleAcePath (action_type = 13) for 1 macro step (frame_skip = 6 -> 0.30s)
        let mut scratch = SpatialScratch::new();
        slot.step_slot_spatial(
            (13, 0, 0), (0, 0, 0), 0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, &mut scratch,
        );
        // After 0.30s: sim t.ace_path_cd_s (0.20s) has already expired, BUT V4 RL mask cooldown (2.0s) keeps mask[13] == false!
        assert_eq!(slot.state.players[0].towers[0].ace_path_cd_s, 0.0);
        assert!(slot.state.players[0].ace_path_toggle_cd_s > 1.5);
        write_spatial_player_masks(&mut slot, 0, &map_pool[0].cache, &mut tmask, None);
        assert!(!tmask[13], "CycleAcePath must stay masked out at 0.30s (< 2.0s)");

        // Advance 5 more macro steps (total 1.80s < 2.0s): still masked!
        for _ in 0..5 {
            slot.step_slot_spatial(
                (0, 0, 0), (0, 0, 0), 0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, &mut scratch,
            );
        }
        write_spatial_player_masks(&mut slot, 0, &map_pool[0].cache, &mut tmask, None);
        assert!(!tmask[13], "CycleAcePath must still be masked out at 1.80s (< 2.0s)");

        // Advance 1 more macro step (total 2.10s >= 2.0s): legal again!
        slot.step_slot_spatial(
            (0, 0, 0), (0, 0, 0), 0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, &mut scratch,
        );
        write_spatial_player_masks(&mut slot, 0, &map_pool[0].cache, &mut tmask, None);
        assert!(tmask[13], "CycleAcePath must unlock after >= 2.0s");
    }

    #[test]
    fn v4_grouped_rainbows_is_action_type_45_and_preserves_legacy_indices() {
        let (cfg, map_pool) = load_py_test_fixtures();
        assert_eq!(SPATIAL_NUM_TYPES, 46);
        assert_eq!(NUM_ACTIONS, 64);
        assert_eq!(NUM_SENDS, 24);

        let mut slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 777, 0, 13);
        slot.state.pregame_remaining_s = 0.0;
        slot.state.players[0].cash = 600.0; // Enough for $550 GroupedRainbows, NOT $990 RegrowRainbows
        let mut tmask = [false; SPATIAL_NUM_TYPES];
        write_spatial_player_masks(&mut slot, 0, &map_pool[0].cache, &mut tmask, None);
        assert!(tmask[45], "Plain $550 GroupedRainbows (action 45) must be legal at R13 with $600");
        assert!(!tmask[32], "RegrowRainbows ($990, action 32) must remain unaffordable with $600");
        assert!(tmask[31], "GroupedZebras ($220, action 31) must be legal");

        let act = decode_spatial_action(&slot.state, 0, 45, 0, 0, &map_pool[0].cache, None);
        assert_eq!(act, Action::SendBloon { send_idx: 23 });
    }

    #[test]
    fn neural_only_fork_guard_blocks_scripted_bot_slots_and_allows_external() {
        let (cfg, map_pool) = load_py_test_fixtures();
        let snap_st = MatchState::new_at_round(cfg.clone(), map_pool[0].map.clone(), 17).snapshot();
        let archive = vec![snap_st];
        let archive_maps = vec![0usize];
        let mut scratch = SpatialScratch::new();

        // 1. Scripted bot slot (mode=5 ProFarm): MUST NEVER fork when fork_include_bots=false!
        let mut bot_slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 999, 5, 1);
        bot_slot.state.players[0].lives = 0; // force immediate termination
        let (_, done, _, _, _, is_forked) = bot_slot.step_slot_spatial(
            (0, 0, 0), (0, 0, 0), 5, 1, 20000, 0.0, &cfg, &map_pool, &[None], &archive, &archive_maps, &[], 1.0, false, false, &mut scratch,
        );
        assert!(done);
        assert_eq!(is_forked, 0, "Scripted bot slot must NEVER fork when include_bots=false");
        assert_eq!(bot_slot.state.round, 1, "Scripted bot slot must reset to R1, not R17");

        // Direct restore_from_fork_state call on scripted slot is also a no-op when include_bots=false
        bot_slot.restore_from_fork_state(&archive[0], 0, &map_pool, 5, false);
        assert_eq!(bot_slot.state.round, 1, "restore_from_fork_state must guard scripted bot slots when include_bots=false");

        // Also check step_slot_v5 on scripted bot slot (include_bots=false vs include_bots=true)
        let mut bot_v5 = EnvSlot::new(cfg.clone(), &map_pool, 0, 999, 22, 1);
        bot_v5.state.players[0].lives = 0;
        let (_, _, done_v5, _, _, _, _, _, _, _, is_forked_v5) = bot_v5.step_slot_v5(
            V5Action::default(), V5Action::default(), V5PlaceMode::OraclePtr, 22, 1, 20000, 0.0,
            &cfg, &map_pool, &[None], &archive, &archive_maps, &[], 1.0, false, false, false, &mut scratch,
        );
        assert!(done_v5);
        assert_eq!(is_forked_v5, 0, "ScriptedDfaRef slot must not fork when include_bots=false");
        assert_eq!(bot_v5.state.round, 1);

        bot_v5.state.players[0].lives = 0;
        let (_, _, done_v5_inc, _, _, _, _, _, _, _, is_forked_v5_inc) = bot_v5.step_slot_v5(
            V5Action::default(), V5Action::default(), V5PlaceMode::OraclePtr, 22, 1, 20000, 0.0,
            &cfg, &map_pool, &[None], &archive, &archive_maps, &[], 1.0, true, false, false, &mut scratch,
        );
        assert!(done_v5_inc);
        assert_eq!(is_forked_v5_inc, 1, "ScriptedDfaRef slot MUST fork when include_bots=true");
        assert_eq!(bot_v5.state.round, 17);

        // 2. Neural external slot (mode=0): MUST fork cleanly with fork_prob=1.0!
        let mut neural_slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 999, 0, 1);
        neural_slot.state.players[0].lives = 0;
        let (_, done_n, _, _, _, is_forked_n) = neural_slot.step_slot_spatial(
            (0, 0, 0), (0, 0, 0), 0, 1, 20000, 0.0, &cfg, &map_pool, &[None], &archive, &archive_maps, &[], 1.0, false, false, &mut scratch,
        );
        assert!(done_n);
        assert_eq!(is_forked_n, 1, "Neural external slot must fork when fork_prob=1.0");
        assert_eq!(neural_slot.state.round, 17);
    }

    #[test]
    fn v5_step_slot_enforces_toggle_cooldowns_and_post_step_parity() {
        let (cfg, map_pool) = load_py_test_fixtures();
        let mut slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 4242, 0, 12);
        slot.state.pregame_remaining_s = 0.0;
        slot.state.players[0].cash = 50_000.0;
        let dspot = find_best_spot(&slot.state, 0, TowerKind::DartMonkey, 294.0, 256.0).expect("dart");
        let aspot = find_best_spot(&slot.state, 0, TowerKind::MonkeyAce, 200.0, 240.0).expect("ace");
        assert_eq!(slot.state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: dspot.0, y: dspot.1 }), btdb_sim::ActionResult::Applied);
        let dart_slot = slot.state.players[0].towers.last().unwrap().obs_slot as usize;
        assert_eq!(slot.state.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: aspot.0, y: aspot.1 }), btdb_sim::ActionResult::Applied);
        let ace_slot = slot.state.players[0].towers.last().unwrap().obs_slot as usize;

        let mut scratch = SpatialScratch::new();
        // Execute SetTargetStrong (type=11, slot=dart_slot) via step_slot_v5
        slot.step_slot_v5(
            V5Action { action_type: 11, arg1: dart_slot, arg2: 0 },
            V5Action::default(),
            V5PlaceMode::ResUNetMicro,
            0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, false, &mut scratch,
        );
        // Post-step apply_rl_toggle_cooldowns: after 1 macro step (6 ticks = 0.30s), 1.5 - 0.30 = 1.20s
        let cd_after_1 = slot.state.players[0].target_toggle_cd_s;
        assert!((cd_after_1 - 1.20).abs() < 1e-4, "Expected ~1.20s after 1 macro step, got {cd_after_1}");

        // Compare with V4 step_slot_spatial ToggleDartTarget (type=44) for exact post-step f32 parity!
        let mut slot_v4 = EnvSlot::new(cfg.clone(), &map_pool, 0, 4242, 0, 12);
        slot_v4.state.pregame_remaining_s = 0.0;
        slot_v4.state.players[0].cash = 50_000.0;
        assert_eq!(slot_v4.state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: dspot.0, y: dspot.1 }), btdb_sim::ActionResult::Applied);
        slot_v4.step_slot_spatial(
            (44, 0, 0), (0, 0, 0), 0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, &mut scratch,
        );
        assert_eq!(
            slot.state.players[0].target_toggle_cd_s.to_bits(),
            slot_v4.state.players[0].target_toggle_cd_s.to_bits(),
            "V5 and V4 target_toggle_cd_s must be bit-identical after 1 macro frame"
        );

        // Execute SetAceFigInf (type=14, slot=ace_slot) via step_slot_v5
        slot.step_slot_v5(
            V5Action { action_type: 14, arg1: ace_slot, arg2: 0 },
            V5Action::default(),
            V5PlaceMode::ResUNetMicro,
            0, 6, 20000, 0.0, &cfg, &map_pool, &[None], &[], &[], &[], 0.0, false, false, false, &mut scratch,
        );
        assert!((slot.state.players[0].ace_path_toggle_cd_s - 1.70).abs() < 1e-4);
        let mut tmask = [false; V5_NUM_TYPES];
        let mut pmask = [0u32; V5_NUM_PTR_TYPES];
        write_v5_player_masks(&mut slot, 0, V5PlaceMode::ResUNetMicro, &map_pool[0].cache, None, false, false, false, &mut tmask, &mut pmask, None, None);
        assert!(!tmask[13] && !tmask[14] && !tmask[15], "SetAce* must be masked during 2.0s RL cooldown");
    }

    #[test]
    fn bot_rush_lock_filter_strips_locked_sends_before_until_round() {
        let (cfg, map_pool) = load_py_test_fixtures();
        let zebra_idx = cfg.send_index_by_name("GroupedZebras").expect("GroupedZebras");
        let rbw_idx = cfg.send_index_by_name("GroupedRainbows").expect("GroupedRainbows");
        let red_idx = cfg.send_index_by_name("GroupedReds").expect("GroupedReds");
        let mask = (1u64 << zebra_idx) | (1u64 << rbw_idx);

        let mut slot = EnvSlot::new(cfg.clone(), &map_pool, 0, 17, 0, 13);
        slot.bot_rush_lock_until_round = 18;
        slot.bot_rush_lock_send_mask = mask;
        slot.bot_act_buf = vec![
            Action::SendBloon { send_idx: zebra_idx },
            Action::SendBloon { send_idx: red_idx },
            Action::SendBloon { send_idx: rbw_idx },
            Action::TowerBoost,
        ];
        slot.filter_bot_rush_lock_actions();
        assert_eq!(slot.bot_act_buf.len(), 2);
        assert!(matches!(slot.bot_act_buf[0], Action::SendBloon { send_idx } if send_idx == red_idx));
        assert!(matches!(slot.bot_act_buf[1], Action::TowerBoost));

        // At R18+, locked sends are allowed again!
        slot.state.round = 18;
        slot.bot_act_buf = vec![
            Action::SendBloon { send_idx: zebra_idx },
            Action::SendBloon { send_idx: rbw_idx },
        ];
        slot.filter_bot_rush_lock_actions();
        assert_eq!(slot.bot_act_buf.len(), 2);
    }

    #[test]
    fn bot_rush_lock_per_env_unlock_rounds_work_independently() {
        let (cfg, map_pool) = load_py_test_fixtures();
        let moab_idx = cfg.send_index_by_name("Moab").expect("Moab");
        let bfb_idx = cfg.send_index_by_name("Bfb").expect("Bfb");
        let red_idx = cfg.send_index_by_name("GroupedReds").expect("GroupedReds");
        let mask = (1u64 << moab_idx) | (1u64 << bfb_idx);

        // Slot A unlocks at R15; Slot B unlocks at R24. Evaluate both at R18.
        let mut slot_a = EnvSlot::new(cfg.clone(), &map_pool, 0, 1, 0, 18);
        slot_a.bot_rush_lock_until_round = 15;
        slot_a.bot_rush_lock_send_mask = mask;
        slot_a.bot_act_buf = vec![
            Action::SendBloon { send_idx: moab_idx },
            Action::SendBloon { send_idx: red_idx },
        ];
        slot_a.filter_bot_rush_lock_actions();
        assert_eq!(slot_a.bot_act_buf.len(), 2, "Slot A unlocked at R15 <= R18");

        let mut slot_b = EnvSlot::new(cfg.clone(), &map_pool, 0, 2, 0, 18);
        slot_b.bot_rush_lock_until_round = 24;
        slot_b.bot_rush_lock_send_mask = mask;
        slot_b.bot_act_buf = vec![
            Action::SendBloon { send_idx: moab_idx },
            Action::SendBloon { send_idx: bfb_idx },
            Action::SendBloon { send_idx: red_idx },
        ];
        slot_b.filter_bot_rush_lock_actions();
        assert_eq!(slot_b.bot_act_buf.len(), 1, "Slot B still locked until R24 > R18");
        assert!(matches!(slot_b.bot_act_buf[0], Action::SendBloon { send_idx } if send_idx == red_idx));
    }

    #[test]
    fn mode28_high_external_anchor_slot_distribution_and_parity() {
        let modes28 = assign_modes(512, 28);
        assert_eq!(modes28.len(), 512);
        let n_ext = modes28.iter().filter(|&&m| m == 0).count();
        let n_dfaref = modes28.iter().filter(|&&m| m == 22).count();
        let n_profarm = modes28.iter().filter(|&&m| m == 5).count();
        let n_nfm = modes28.iter().filter(|&&m| m == 9).count();
        let n_hfi = modes28.iter().filter(|&&m| m == 12).count();
        let n_tfw = modes28.iter().filter(|&&m| m == 7).count();
        assert_eq!(n_ext, 416, "mode=28 must allocate 26/32 = 416/512 external neural slots");
        assert_eq!(n_dfaref, 64, "mode=28 must allocate 4/32 = 64/512 DfaReferenceBot slots");
        assert_eq!(n_profarm, 16, "mode=28 must allocate 1/32 = 16/512 ProFarmBot slots");
        assert_eq!(n_nfm + n_hfi + n_tfw, 16, "mode=28 must allocate 1/32 = 16/512 rotating Meta slots");
        assert_eq!((n_nfm, n_hfi, n_tfw), (6, 5, 5));

        // Exact 3-even / 3-odd bot-slot parity per 32-env block (for M=30 map pools!)
        let mut even_bots = 0usize;
        let mut odd_bots = 0usize;
        for (i, &m) in modes28[..32].iter().enumerate() {
            if m != 0 {
                if i % 2 == 0 { even_bots += 1; } else { odd_bots += 1; }
            }
        }
        assert_eq!((even_bots, odd_bots), (3, 3), "mode=28 must have exact 3-even/3-odd bot-slot parity");
        assert_eq!(modes28[2], 22);
        assert_eq!(modes28[11], 22);
        assert_eq!(modes28[18], 22);
        assert_eq!(modes28[27], 22);
        assert_eq!(modes28[6], 5);
        assert_eq!(modes28[23], 9);
        assert_eq!(modes28[32 + 23], 12);
        assert_eq!(modes28[64 + 23], 7);

        // Verify mode=27 remains unchanged (320/512 external)
        let modes27 = assign_modes(512, 27);
        assert_eq!(modes27.iter().filter(|&&m| m == 0).count(), 320);
        assert_eq!(V5_OBS_DIM, 1102);
        assert_eq!(V4_OBS_DIM, 1066);
    }

    #[test]
    fn mode29_generalist_slot_distribution_and_parity() {
        let modes29 = assign_modes(512, 29);
        assert_eq!(modes29.len(), 512);
        let n_ext = modes29.iter().filter(|&&m| m == 0).count();
        let n_dfaref = modes29.iter().filter(|&&m| m == 22).count();
        let n_gm = modes29.iter().filter(|&&m| m == 21).count();
        let n_profarm = modes29.iter().filter(|&&m| m == 5).count();
        let n_fao = modes29.iter().filter(|&&m| m == 17).count();
        let n_greedy = modes29.iter().filter(|&&m| m == 19).count();
        let n_tfw = modes29.iter().filter(|&&m| m == 7).count();
        let n_nfm = modes29.iter().filter(|&&m| m == 9).count();
        let n_hfi = modes29.iter().filter(|&&m| m == 12).count();
        let n_niv = modes29.iter().filter(|&&m| m == 14).count();

        assert_eq!(n_ext, 320, "mode=29 must allocate 20/32 = 320/512 external neural slots");
        assert_eq!(n_dfaref, 64, "mode=29 must allocate 4/32 = 64/512 DfaReferenceBot slots");
        assert_eq!(n_gm, 32, "mode=29 must allocate 2/32 = 32/512 GrandmasterDfaBot slots");
        assert_eq!(n_profarm, 32, "mode=29 must allocate 2/32 = 32/512 ProFarmBot slots");
        assert_eq!(n_fao, 8, "mode=29 must allocate 8/512 FarmAllOutBot slots");
        assert_eq!(n_greedy, 8, "mode=29 must allocate 8/512 GreedyBot slots");
        assert_eq!((n_tfw, n_nfm, n_hfi, n_niv), (12, 12, 12, 12), "mode=29 must allocate 12 each of TFW/NFM/HFI/NIV");
        assert_eq!(n_ext + n_dfaref + n_gm + n_profarm + n_fao + n_greedy + n_tfw + n_nfm + n_hfi + n_niv, 512);

        // Exact 6-even / 6-odd bot-slot parity per 32-env block (and 10-even / 10-odd external neural parity)
        for blk in 0..16 {
            let mut even_bots = 0usize;
            let mut odd_bots = 0usize;
            for s in 0..32 {
                if modes29[blk * 32 + s] != 0 {
                    if s % 2 == 0 { even_bots += 1; } else { odd_bots += 1; }
                }
            }
            assert_eq!((even_bots, odd_bots), (6, 6), "mode=29 block {blk} must have exact 6-even/6-odd bot-slot parity");
        }
    }

    #[test]
    fn assign_modes_30_31_32_parity_and_counts() {
        // mode=30 (R17 Specialists/Counters — 26/32 External = 416/512)
        let modes30 = assign_modes(512, 30);
        assert_eq!(modes30.len(), 512);
        let n30_ext = modes30.iter().filter(|&&m| m == 0).count();
        let n30_dfaref = modes30.iter().filter(|&&m| m == 22).count();
        let n30_r13p = modes30.iter().filter(|&&m| m == 23).count();
        let n30_profarm = modes30.iter().filter(|&&m| m == 5).count();
        let n30_tfw = modes30.iter().filter(|&&m| m == 7).count();
        let n30_nfm = modes30.iter().filter(|&&m| m == 9).count();
        let n30_hfi = modes30.iter().filter(|&&m| m == 12).count();
        let n30_niv = modes30.iter().filter(|&&m| m == 14).count();
        assert_eq!(n30_ext, 416, "mode=30 must allocate 26/32 = 416/512 external neural slots");
        assert_eq!(n30_dfaref, 32, "mode=30 must allocate 2/32 = 32/512 DfaReferenceBot slots");
        assert_eq!(n30_r13p, 32, "mode=30 must allocate 2/32 = 32/512 R13AllOutPunisherBot slots");
        assert_eq!(n30_profarm, 16, "mode=30 must allocate 1/32 = 16/512 ProFarmBot slots");
        assert_eq!((n30_tfw, n30_nfm, n30_hfi, n30_niv), (4, 4, 4, 4), "mode=30 must rotate [TFW,NFM,HFI,NIV] evenly");
        assert_eq!(n30_ext + n30_dfaref + n30_r13p + n30_profarm + n30_tfw + n30_nfm + n30_hfi + n30_niv, 512);
        for blk in 0..16 {
            let mut even_bots = 0usize;
            let mut odd_bots = 0usize;
            for s in 0..32 {
                if modes30[blk * 32 + s] != 0 {
                    if s % 2 == 0 { even_bots += 1; } else { odd_bots += 1; }
                }
            }
            assert_eq!((even_bots, odd_bots), (3, 3), "mode=30 block {blk} must have exact 3-even/3-odd parity");
        }
        assert_eq!((modes30[2], modes30[19]), (22, 22));
        assert_eq!((modes30[11], modes30[26]), (23, 23));
        assert_eq!(modes30[6], 5);
        assert_eq!((modes30[23], modes30[32 + 23], modes30[64 + 23], modes30[96 + 23]), (7, 9, 12, 14));

        // mode=31 (R17 Generalist — 20/32 External = 320/512)
        let modes31 = assign_modes(512, 31);
        assert_eq!(modes31.len(), 512);
        let n31_ext = modes31.iter().filter(|&&m| m == 0).count();
        let n31_dfaref = modes31.iter().filter(|&&m| m == 22).count();
        let n31_r13p = modes31.iter().filter(|&&m| m == 23).count();
        let n31_gm = modes31.iter().filter(|&&m| m == 21).count();
        let n31_profarm = modes31.iter().filter(|&&m| m == 5).count();
        let n31_fao = modes31.iter().filter(|&&m| m == 17).count();
        let n31_greedy = modes31.iter().filter(|&&m| m == 19).count();
        let n31_tfw = modes31.iter().filter(|&&m| m == 7).count();
        let n31_nfm = modes31.iter().filter(|&&m| m == 9).count();
        let n31_hfi = modes31.iter().filter(|&&m| m == 12).count();
        let n31_niv = modes31.iter().filter(|&&m| m == 14).count();
        assert_eq!(n31_ext, 320, "mode=31 must allocate 20/32 = 320/512 external neural slots");
        assert_eq!(n31_dfaref, 48, "mode=31 must allocate 3/32 = 48/512 DfaReferenceBot slots");
        assert_eq!(n31_r13p, 32, "mode=31 must allocate 2/32 = 32/512 R13AllOutPunisherBot slots");
        assert_eq!(n31_gm, 32, "mode=31 must allocate 2/32 = 32/512 GrandmasterDfaBot slots");
        assert_eq!(n31_profarm, 16, "mode=31 must allocate 1/32 = 16/512 ProFarmBot slots");
        assert_eq!((n31_fao, n31_greedy), (8, 8), "mode=31 must alternate FAO/Greedy (8 each)");
        assert_eq!((n31_tfw, n31_nfm, n31_hfi, n31_niv), (12, 12, 12, 12), "mode=31 must rotate [TFW,NFM,HFI,NIV] evenly");
        assert_eq!(
            n31_ext + n31_dfaref + n31_r13p + n31_gm + n31_profarm + n31_fao + n31_greedy + n31_tfw + n31_nfm + n31_hfi + n31_niv,
            512
        );
        for blk in 0..16 {
            let mut even_bots = 0usize;
            let mut odd_bots = 0usize;
            for s in 0..32 {
                if modes31[blk * 32 + s] != 0 {
                    if s % 2 == 0 { even_bots += 1; } else { odd_bots += 1; }
                }
            }
            assert_eq!((even_bots, odd_bots), (6, 6), "mode=31 block {blk} must have exact 6-even/6-odd parity");
        }
        assert_eq!((modes31[2], modes31[11], modes31[27]), (22, 22, 22));
        assert_eq!((modes31[18], modes31[21]), (23, 23));
        assert_eq!((modes31[5], modes31[24]), (21, 21));
        assert_eq!(modes31[8], 5);
        assert_eq!((modes31[17], modes31[32 + 17]), (17, 19));

        // mode=32 (Standalone 100% R13AllOutPunisherBot)
        let modes32 = assign_modes(512, 32);
        assert_eq!(modes32.len(), 512);
        assert!(modes32.iter().all(|&m| m == 23), "mode=32 must allocate 100% bot=23 slots");

        // Verify mode=29 stays 100% unchanged!
        let modes29 = assign_modes(512, 29);
        assert_eq!(modes29.iter().filter(|&&m| m == 0).count(), 320);
        assert_eq!(modes29.iter().filter(|&&m| m == 22).count(), 64);
        assert_eq!(modes29.iter().filter(|&&m| m == 23).count(), 0);
    }

    #[test]
    fn mode33_offside_farm_outscale_slot_distribution_and_parity() {
        let modes33 = assign_modes(512, 33);
        assert_eq!(modes33.len(), 512);
        let n_ext = modes33.iter().filter(|&&m| m == 0).count();
        let n_dfaref = modes33.iter().filter(|&&m| m == 22).count();
        let n_r13p = modes33.iter().filter(|&&m| m == 23).count();
        let n_profarm = modes33.iter().filter(|&&m| m == 5).count();
        let n_gm = modes33.iter().filter(|&&m| m == 21).count();
        let n_fao = modes33.iter().filter(|&&m| m == 17).count();

        assert_eq!(n_ext, 256, "mode=33 must allocate 16/32 = 256/512 external neural slots");
        assert_eq!(n_dfaref, 128, "mode=33 must allocate 8/32 = 128/512 DfaReferenceBot slots");
        assert_eq!(n_r13p, 64, "mode=33 must allocate 4/32 = 64/512 R13AllOutPunisherBot slots");
        assert_eq!(n_profarm, 32, "mode=33 must allocate 2/32 = 32/512 ProFarmBot slots");
        assert_eq!(n_gm, 16, "mode=33 must allocate 1/32 = 16/512 GrandmasterDfaBot slots");
        assert_eq!(n_fao, 16, "mode=33 must allocate 1/32 = 16/512 FarmAllOutBot slots");
        assert_eq!(n_ext + n_dfaref + n_r13p + n_profarm + n_gm + n_fao, 512);

        let (ext_mask, ext_indices, slot_to_ext) = build_external_p1_maps(&modes33);
        assert_eq!(ext_indices.len(), 256);
        for (i, &m) in modes33.iter().enumerate() {
            assert_eq!(ext_mask[i], m == 0);
            if m == 0 {
                assert_ne!(slot_to_ext[i], usize::MAX);
            } else {
                assert_eq!(slot_to_ext[i], usize::MAX);
            }
        }

        // Exact 8-even / 8-odd bot-slot parity per 32-env block (matching mode=30/31 parity discipline)
        for blk in 0..16 {
            let mut even_bots = 0usize;
            let mut odd_bots = 0usize;
            for s in 0..32 {
                if modes33[blk * 32 + s] != 0 {
                    if s % 2 == 0 { even_bots += 1; } else { odd_bots += 1; }
                }
            }
            assert_eq!((even_bots, odd_bots), (8, 8), "mode=33 block {blk} must have exact 8-even/8-odd bot-slot parity");
        }
    }

    #[test]
    fn mode34_offside_farm_mastery_slot_distribution_parity_and_10bot_coverage() {
        let modes34 = assign_modes(512, 34);
        assert_eq!(modes34.len(), 512);

        let count = |id: u8| modes34.iter().filter(|&&m| m == id).count();
        let n_ext = count(0);
        let n_dfaref = count(22);
        let n_r13p = count(23);
        let n_gm = count(21);
        let n_greedy = count(19);
        let n_profarm = count(5);
        let n_fao = count(17);
        let n_tfw = count(7);
        let n_nfm = count(9);
        let n_niv = count(14);
        let n_hfi = count(12);
        let n_nfi = count(6);
        let n_cbm = count(11);

        assert_eq!(n_ext, 320, "mode=34 must allocate 20/32 = 320/512 external neural slots");
        assert_eq!(n_dfaref, 80, "mode=34 must allocate 5/32 = 80/512 DfaReferenceBot slots");
        assert_eq!(n_r13p, 32, "mode=34 must allocate 2/32 = 32/512 R13AllOutPunisherBot slots");
        assert_eq!((n_gm, n_greedy), (8, 8), "mode=34 slot 10 must alternate GM(21)/Greedy(19)");
        assert_eq!((n_profarm, n_fao), (8, 8), "mode=34 slot 25 must alternate ProFarm(5)/FAO(17)");
        assert_eq!(
            (n_tfw, n_nfm, n_niv, n_hfi, n_nfi, n_cbm),
            (12, 12, 6, 6, 6, 6),
            "mode=34 must rotate weighted META_ROT [7,9,14,12,7,9,6,11] cleanly across 48 meta slots"
        );
        assert_eq!(
            n_ext + n_dfaref + n_r13p + n_gm + n_greedy + n_profarm + n_fao + n_tfw + n_nfm + n_niv + n_hfi + n_nfi + n_cbm,
            512
        );

        // Verify build_external_p1_maps marks exact 20/32 = 320/512 external slots
        let (ext_mask, ext_indices, slot_to_ext) = build_external_p1_maps(&modes34);
        assert_eq!(ext_indices.len(), 320);
        for (i, &m) in modes34.iter().enumerate() {
            assert_eq!(ext_mask[i], m == 0);
            if m == 0 {
                assert_ne!(slot_to_ext[i], usize::MAX);
            } else {
                assert_eq!(slot_to_ext[i], usize::MAX);
            }
        }

        // Exact 6-even {4,6,10,14,20,22} / 6-odd {1,13,19,25,27,31} bot-slot parity per 32-env block
        // (and 10-even / 10-odd external neural parity)
        let expected_even_bots = [4usize, 6, 10, 14, 20, 22];
        let expected_odd_bots = [1usize, 13, 19, 25, 27, 31];
        for blk in 0..16 {
            let mut even_bot_slots = Vec::new();
            let mut odd_bot_slots = Vec::new();
            let mut even_ext = 0usize;
            let mut odd_ext = 0usize;
            for s in 0..32 {
                if modes34[blk * 32 + s] != 0 {
                    if s % 2 == 0 { even_bot_slots.push(s); } else { odd_bot_slots.push(s); }
                } else if s % 2 == 0 {
                    even_ext += 1;
                } else {
                    odd_ext += 1;
                }
            }
            assert_eq!(even_bot_slots, expected_even_bots, "mode=34 block {blk} even bot slots mismatch");
            assert_eq!(odd_bot_slots, expected_odd_bots, "mode=34 block {blk} odd bot slots mismatch");
            assert_eq!((even_ext, odd_ext), (10, 10), "mode=34 block {blk} must have 10-even/10-odd external parity");
        }

        // Verify exact slot assignments in block 0 & block 1 and 100% 10-Bot (+2 extra) coverage across blocks
        for &s in &[1usize, 6, 13, 20, 27] {
            assert_eq!(modes34[s], 22);
        }
        assert_eq!((modes34[4], modes34[19]), (23, 23));
        assert_eq!((modes34[10], modes34[32 + 10]), (21, 19));
        assert_eq!((modes34[25], modes34[32 + 25]), (5, 17));
        assert_eq!((modes34[14], modes34[22], modes34[31]), (7, 9, 14));
        assert_eq!((modes34[32 + 14], modes34[32 + 22], modes34[32 + 31]), (12, 7, 9));
        assert_eq!((modes34[64 + 14], modes34[64 + 22], modes34[64 + 31]), (6, 11, 7));

        for &bot_id in &[5u8, 6, 7, 9, 11, 12, 14, 17, 19, 21, 22, 23] {
            assert!(count(bot_id) > 0, "mode=34 must cover bot_id={bot_id} across blocks");
        }
    }

    #[test]
    fn mode35_high_external_gm_slot_distribution_and_parity() {
        let modes35 = assign_modes(256, 35);
        assert_eq!(modes35.len(), 256);

        let count_parity = |id: u8| -> (usize, usize, usize) {
            let mut even = 0usize;
            let mut odd = 0usize;
            for (i, &m) in modes35.iter().enumerate() {
                if m == id {
                    if i % 2 == 0 {
                        even += 1;
                    } else {
                        odd += 1;
                    }
                }
            }
            (even + odd, even, odd)
        };

        assert_eq!(
            count_parity(0),
            (208, 104, 104),
            "mode=35 must allocate 26/32 = 208/256 external neural slots (104 even, 104 odd)"
        );
        assert_eq!(
            count_parity(21),
            (16, 8, 8),
            "mode=35 must allocate 2/32 = 16/256 GrandmasterDfaBot slots (8 even, 8 odd)"
        );
        assert_eq!(
            count_parity(22),
            (8, 8, 0),
            "mode=35 must allocate 1/32 = 8/256 DfaReferenceBot slots (all even)"
        );
        assert_eq!(
            count_parity(23),
            (8, 0, 8),
            "mode=35 must allocate 1/32 = 8/256 R13AllOutPunisherBot slots (all odd)"
        );
        assert_eq!(
            count_parity(5),
            (8, 8, 0),
            "mode=35 must allocate 1/32 = 8/256 ProFarmBot slots (all even)"
        );
        for &meta_id in &[7u8, 9, 12, 14] {
            assert_eq!(
                count_parity(meta_id),
                (2, 0, 2),
                "mode=35 must allocate 2/256 rotating Hard Meta bot_id={meta_id} slots (all odd)"
            );
        }

        let total_even_bots = modes35
            .iter()
            .enumerate()
            .filter(|&(i, &m)| m != 0 && i % 2 == 0)
            .count();
        let total_odd_bots = modes35
            .iter()
            .enumerate()
            .filter(|&(i, &m)| m != 0 && i % 2 == 1)
            .count();
        assert_eq!(
            (total_even_bots, total_odd_bots),
            (24, 24),
            "mode=35 must have exact 24 even / 24 odd bot slots total for num_envs=256"
        );

        let (ext_mask, ext_indices, slot_to_ext) = build_external_p1_maps(&modes35);
        assert_eq!(ext_indices.len(), 208);
        for (i, &m) in modes35.iter().enumerate() {
            assert_eq!(ext_mask[i], m == 0);
            if m == 0 {
                assert_ne!(slot_to_ext[i], usize::MAX);
            } else {
                assert_eq!(slot_to_ext[i], usize::MAX);
            }
        }

        // Exact 3-even {2, 18, 24} / 3-odd {5, 11, 27} bot-slot parity per 32-env block
        let expected_even_bots = [2usize, 18, 24];
        let expected_odd_bots = [5usize, 11, 27];
        for blk in 0..8 {
            let mut even_bot_slots = Vec::new();
            let mut odd_bot_slots = Vec::new();
            let mut even_ext = 0usize;
            let mut odd_ext = 0usize;
            for s in 0..32 {
                if modes35[blk * 32 + s] != 0 {
                    if s % 2 == 0 {
                        even_bot_slots.push(s);
                    } else {
                        odd_bot_slots.push(s);
                    }
                } else if s % 2 == 0 {
                    even_ext += 1;
                } else {
                    odd_ext += 1;
                }
            }
            assert_eq!(even_bot_slots, expected_even_bots, "mode=35 block {blk} even bot slots mismatch");
            assert_eq!(odd_bot_slots, expected_odd_bots, "mode=35 block {blk} odd bot slots mismatch");
            assert_eq!((even_ext, odd_ext), (13, 13), "mode=35 block {blk} must have 13-even/13-odd external parity");
        }
    }

    #[test]
    fn expert_dfa_ref_v5_labels_lossless_and_100pct_legal_on_offside() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut env = VecOffsideEnv::new(
            data_dir.to_string_lossy().into_owned(),
            4,
            6,
            20000,
            33,
            0.0,
            false,
            None,
            0,
            true,
            true,
            42,
        )
        .expect("construct VecOffsideEnv mode=33");

        assert_eq!(
            env.sim_hash(),
            "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7",
            "Canonical Offside sim_hash must remain bit-identical!"
        );

        env.ensure_v5_oracles_ready_inner(V5_ORACLE_K_DEFAULT);

        let n = env.envs.len();
        let mut out_at = vec![0i64; n];
        let mut out_a1 = vec![0i64; n];
        let mut total_raw = 0usize;
        let mut total_mapped = 0usize;
        let mut saw_place_dart = false;
        let mut saw_place_farm = false;
        let mut saw_upgrade_p1 = false;
        let mut saw_upgrade_p2 = false;
        let mut saw_send = false;
        let mut scratch = SpatialScratch::new();

        for _step in 0..320 {
            let (raw_c, map_c) = env.compute_expert_dfa_ref_v5_labels_inner(0, false, &mut out_at, &mut out_a1);
            total_raw += raw_c;
            total_mapped += map_c;

            // Verify 100% of emitted (at5, arg1_5) are strictly legal under V5 masks!
            for i in 0..n {
                let at5 = out_at[i] as usize;
                let a1 = out_a1[i] as usize;
                let slot = &mut env.envs[i];
                let cache = &env.map_pool[slot.map_idx].cache;
                let oracle_opt = env.v5_oracles[slot.map_idx].as_ref();
                let mut tmask = [false; V5_NUM_TYPES];
                let mut pmask = [0u32; V5_NUM_PTR_TYPES];
                compute_v5_masks_into_ext(
                    &slot.state,
                    0,
                    &mut slot.v5_mdp[0],
                    V5PlaceMode::OraclePtr,
                    slot.map_idx,
                    oracle_opt,
                    None,
                    cache.sends_for_round(slot.state.round),
                    &cache.send_costs,
                    env.disable_reserve,
                    env.wait1_only_p0,
                    &mut tmask,
                    &mut pmask,
                );
                if env.forbid_subbrf_farm_p2_p0 {
                    apply_forbid_subbrf_farm_p2_mask(&slot.state, 0, &mut tmask, &mut pmask);
                }
                assert!(at5 < V5_NUM_TYPES && tmask[at5], "Env {i} emitted illegal V5 type {at5}!");
                if (3..=5).contains(&at5) {
                    let k = at5 - 3;
                    assert!(
                        a1 < 128 && (slot.v5_mdp[0].cand_masks[k][a1 >> 6] & (1u64 << (a1 & 63))) != 0,
                        "Env {i} emitted illegal V5 oracle cand ({at5}, {a1})!"
                    );
                } else if (V5_PTR_TYPE_START..V5_PTR_TYPE_START + V5_NUM_PTR_TYPES).contains(&at5) {
                    assert!(
                        a1 < 24 && (pmask[at5 - V5_PTR_TYPE_START] & (1u32 << a1)) != 0,
                        "Env {i} emitted illegal V5 ptr ({at5}, {a1})!"
                    );
                } else {
                    assert_eq!(a1, 0, "Non-arg V5 type {at5} must emit arg1=0");
                }

                match at5 {
                    3 => saw_place_dart = true,
                    4 => saw_place_farm = true,
                    6 => saw_upgrade_p1 = true,
                    7 => saw_upgrade_p2 = true,
                    28..=51 => saw_send = true,
                    _ => {}
                }

                // Step P0 using the emitted V5 action directly so the episode progresses through R1..R10+
                let p0_act = decode_v5_action(
                    &slot.state,
                    0,
                    V5Action { action_type: at5, arg1: a1, arg2: 0 },
                    &mut slot.v5_mdp[0],
                    V5PlaceMode::OraclePtr,
                    oracle_opt,
                );
                step_v5_one_macro_frame_rl(
                    &mut slot.state,
                    &mut slot.v5_mdp,
                    p0_act,
                    &[],
                    env.frame_skip,
                    env.max_ticks,
                    false,
                    &mut scratch,
                );
                if slot.state.is_done() {
                    slot.reset_in_place(&env.config, &env.map_pool, env.env_modes[i], 1, false);
                }
            }
        }

        assert!(total_raw >= 40, "Teacher must emit plenty of non-Wait actions, got total_raw={total_raw}");
        let map_rate = total_mapped as f64 / total_raw.max(1) as f64;
        assert!(
            map_rate >= 0.98,
            "At least 98% of DfaReferenceBot non-Wait actions must map cleanly to legal V5 labels! mapped={total_mapped}/{total_raw} ({:.2}%)",
            map_rate * 100.0
        );
        assert!(saw_place_dart, "Must emit V5 PlaceDart (3) labels on Offside");
        assert!(saw_place_farm, "Must emit V5 PlaceFarm (4) labels on Offside");
        assert!(saw_upgrade_p1, "Must emit V5 UpgradeP1 (6) labels on Offside");
        assert!(saw_upgrade_p2, "Must emit V5 UpgradeP2 (7) labels on Offside");

        // Also verify R22+ SendBloon (28..=51) & BloonBoost (25) mapping cleanly via a calm R22 macro state
        let slot0 = &mut env.envs[0];
        slot0.state.reset_at_round(22);
        slot0.state.pregame_remaining_s = 0.0;
        slot0.state.players[0].towers.clear();
        slot0.state.players[0].cash = 150_000.0;
        slot0.state.players[0].eco = 1_000.0;
        let oracle0 = env.v5_oracles[slot0.map_idx].as_ref().unwrap();
        // Place full macro board (2x 4-2 Jugg + 1x 2-4 SMFC + 6x 2-3 Trips + 1x 1-4 GZ + 1x 4-2 BRF) so Priority 5 fires immediately!
        let mut placed_darts = 0usize;
        for &[dx, dy] in &oracle0.cand_xy[0] {
            if placed_darts >= 9 {
                break;
            }
            if slot0.state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: dx, y: dy }) == btdb_sim::ActionResult::Applied {
                let tid = slot0.state.players[0].towers.last().unwrap().id;
                if placed_darts < 2 {
                    for p_i in [0, 0, 0, 0, 1, 1] { let _ = slot0.state.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                    let _ = slot0.state.apply_action(0, Action::SetTarget { tower_id: tid, mode: TargetMode::Strong });
                } else if placed_darts == 2 {
                    for p_i in [0, 0, 1, 1, 1, 1] { let _ = slot0.state.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                } else {
                    for p_i in [0, 0, 1, 1, 1] { let _ = slot0.state.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                }
                placed_darts += 1;
            }
        }
        assert_eq!(placed_darts, 9);
        for &[ax, ay] in &oracle0.cand_xy[2] {
            if slot0.state.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ax, y: ay }) == btdb_sim::ActionResult::Applied {
                let aid = slot0.state.players[0].towers.last().unwrap().id;
                for p_i in [1, 1, 1, 1, 0] { let _ = slot0.state.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
                let _ = slot0.state.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });
                break;
            }
        }
        for &[fx, fy] in &oracle0.cand_xy[1] {
            if slot0.state.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fx, y: fy }) == btdb_sim::ActionResult::Applied {
                let fid = slot0.state.players[0].towers.last().unwrap().id;
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = slot0.state.apply_action(0, Action::Upgrade { tower_id: fid, path: p_i }); }
                break;
            }
        }
        slot0.state.players[0].cash = 20_000.0;
        slot0.state.players[0].bloon_boost_cooldown_s = 0.0;
        slot0.v5_mdp[0].reset();
        let mut saw_bb = false;
        let mut r22_types = Vec::new();
        for _ in 0..16 {
            let _ = env.compute_expert_dfa_ref_v5_labels_inner(0, false, &mut out_at, &mut out_a1);
            let at5 = out_at[0] as usize;
            let a1 = out_a1[0] as usize;
            r22_types.push((at5, a1));
            if at5 == 25 {
                saw_bb = true;
            }
            if (28..=51).contains(&at5) {
                saw_send = true;
            }
            let slot = &mut env.envs[0];
            let oracle_opt = env.v5_oracles[slot.map_idx].as_ref();
            let p0_act = decode_v5_action(
                &slot.state,
                0,
                V5Action { action_type: at5, arg1: a1, arg2: 0 },
                &mut slot.v5_mdp[0],
                V5PlaceMode::OraclePtr,
                oracle_opt,
            );
            step_v5_one_macro_frame_rl(
                &mut slot.state,
                &mut slot.v5_mdp,
                p0_act,
                &[],
                env.frame_skip,
                env.max_ticks,
                false,
                &mut scratch,
            );
        }
        assert!(saw_bb, "Must emit V5 BloonBoost (25) label on R22+ closing; r22_types={r22_types:?}");
        assert!(saw_send, "Must emit V5 SendBloon (28..=51) labels on R22+ closing; r22_types={r22_types:?}");
    }
}
