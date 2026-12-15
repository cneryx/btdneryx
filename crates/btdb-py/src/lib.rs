use btdb_sim::bots::{find_best_spot, Bot, DfaStandardBot, ProFarmBot};
use btdb_sim::{
    extract_global_scalars_into, extract_global_scalars_into_bf16, extract_observation,
    extract_observation_into, extract_observation_into_bf16, extract_observations_both_into,
    extract_observations_both_into_bf16, AceFlightPath, Action, GameConfig, MatchState, OffsideMap,
    ReplayFile, SpatialScratch, TargetMode, TowerKind, Winner, GLOBAL_FEAT_DIM, OBS_DIM, TICK_HZ,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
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
///   31       : Cycle Ace flight path (Circle / FigInf / Fig8 / Centered, 1.5s cooldown)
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

/// 16 tactical Dart Monkey anchor zones along Offside's empirically calibrated track (synced with live BTDB1 Offside!).
const DART_ZONES: [[f32; 2]; 16] = [
    [444.0, 168.0], // 0: Entrance anti-stall upper (clear of track/wall seam)
    [418.0, 290.0], // 1: Entrance anti-stall inner
    [340.0, 112.0], // 2: Top-right peak outer
    [344.0, 190.0], // 3: Upper pocket inside U-turn
    [244.0, 154.0], // 4: Upper-left corner outer
    [294.0, 256.0], // 5: Main diagonal left side (prime Juggernaut / Trip Dart!)
    [372.0, 272.0], // 6: Main diagonal right side (36px clear of diagonal track)
    [348.0, 384.0], // 7: Mid-right elbow inner
    [426.0, 394.0], // 8: Mid-right elbow outer
    [268.0, 474.0], // 9: Bottom-right valley inner
    [354.0, 578.0], // 10: Bottom-right valley outer (clear of bottom W-vertex)
    [238.0, 316.0], // 11: Center-pitch peak upper (covers 2 diagonals!)
    [242.0, 434.0], // 12: Center-pitch peak inner (31px clear of W-peak)
    [124.0, 525.0], // 13: Bottom-left valley outer (verified clear of W-vertex)
    [102.0, 432.0], // 14: Penalty box approach
    [136.0, 286.0], // 15: Goal mouth last-line defense (clear of track collar)
];

/// 4 Monkey Ace runway anchor zones on Offside (synced with live BTDB1 Offside!).
const ACE_ZONES: [[f32; 2]; 4] = [
    [150.0, 205.0], // 0: Center-left open pitch (clear of diagonal track)
    [428.0, 535.0], // 1: Bottom-right open corner (clear of lower-right track)
    [135.0, 145.0], // 2: Top-left open pitch
    [430.0, 120.0], // 3: Top-right corner
];

/// Dense Banana Farm packing order across Offside's open green turf (synced with live BTDB1 Offside!).
const FARM_SLOTS: [[f32; 2]; 16] = [
    [74.0, 82.0],
    [144.0, 82.0],
    [214.0, 82.0],
    [284.0, 82.0],
    [74.0, 148.0],
    [144.0, 148.0],
    [214.0, 148.0],
    [74.0, 214.0],
    [144.0, 214.0],
    [426.0, 84.0],
    [74.0, 548.0],
    [426.0, 482.0],
    [246.0, 548.0],
    [426.0, 552.0],
    [74.0, 482.0],
    [246.0, 482.0],
];

/// Precomputed static map validity for fixed anchor zones + per-round available send bitmasks.
#[derive(Clone, Copy)]
struct StaticPlacementCache {
    dart_ok: [bool; 16],
    farm_ok: [bool; 16],
    ace_ok: [bool; 4],
    round_send_mask: [u32; 48],
    freeplay_send_mask: u32,
}

impl StaticPlacementCache {
    fn new(map: &OffsideMap, cfg: &GameConfig) -> Self {
        let mut dart_ok = [false; 16];
        let dart_r = cfg.towers.dart_monkey.footprint_radius;
        for (i, &[x, y]) in DART_ZONES.iter().enumerate() {
            dart_ok[i] = map.can_place_static(x, y, dart_r);
        }
        let mut farm_ok = [false; 16];
        let farm_r = cfg.towers.banana_farm.footprint_radius;
        for (i, &[x, y]) in FARM_SLOTS.iter().enumerate() {
            farm_ok[i] = map.can_place_static(x, y, farm_r);
        }
        let mut ace_ok = [false; 4];
        let ace_r = cfg.towers.monkey_ace.footprint_radius;
        for (i, &[x, y]) in ACE_ZONES.iter().enumerate() {
            ace_ok[i] = map.can_place_static(x, y, ace_r);
        }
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
        for (i, spec) in cfg.sends.iter().enumerate().take(NUM_SENDS) {
            if spec.is_available(100) {
                freeplay_send_mask |= 1u32 << i;
            }
        }
        Self {
            dart_ok,
            farm_ok,
            ace_ok,
            round_send_mask,
            freeplay_send_mask,
        }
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
    for (i, &[x, y]) in FARM_SLOTS.iter().enumerate() {
        if cache.farm_ok[i] && tower_overlap_free(&p.towers, x, y, farm_r, tcfg) {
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
) -> Action {
    let p = &state.players[player_idx];
    match action_id {
        0 => Action::Noop,
        1..=16 => {
            let [x, y] = DART_ZONES[action_id - 1];
            Action::Place {
                kind: TowerKind::DartMonkey,
                x,
                y,
            }
        }
        17 => {
            if let Some((x, y)) = next_farm_slot_cached(state, player_idx, cache) {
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
            let [x, y] = ACE_ZONES[action_id - 18];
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
            .find(|t| t.kind == TowerKind::MonkeyAce && t.ace_path_cd_s <= 0.0)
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
    decode_action_cached(state, player_idx, action_id, &cache)
}

/// Per-player cached placement validity keyed by `PlayerState::towers_version`.
/// Avoids 38x tower-overlap scans and fallback grid searches on ~95% of RL steps!
#[derive(Clone, Copy)]
struct PlayerMaskCache {
    towers_version: u32,
    dart_free_mask: u16,
    ace_free_mask: u8,
    next_farm_spot: Option<(f32, f32)>,
}

impl PlayerMaskCache {
    #[inline]
    fn empty() -> Self {
        Self {
            towers_version: u32::MAX,
            dart_free_mask: 0,
            ace_free_mask: 0,
            next_farm_spot: None,
        }
    }

    #[inline]
    fn ensure_fresh(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        static_cache: &StaticPlacementCache,
    ) {
        let p = &state.players[player_idx];
        if self.towers_version == p.towers_version {
            return;
        }
        self.towers_version = p.towers_version;
        let tcfg = &state.config.towers;
        if p.towers.len() >= 24 {
            self.dart_free_mask = 0;
            self.ace_free_mask = 0;
            self.next_farm_spot = None;
            return;
        }
        let dart_r = tcfg.dart_monkey.footprint_radius;
        let mut dm = 0u16;
        for (i, &[x, y]) in DART_ZONES.iter().enumerate() {
            if static_cache.dart_ok[i] && tower_overlap_free(&p.towers, x, y, dart_r, tcfg) {
                dm |= 1u16 << i;
            }
        }
        self.dart_free_mask = dm;

        let ace_r = tcfg.monkey_ace.footprint_radius;
        let mut am = 0u8;
        for (i, &[x, y]) in ACE_ZONES.iter().enumerate() {
            if static_cache.ace_ok[i] && tower_overlap_free(&p.towers, x, y, ace_r, tcfg) {
                am |= 1u8 << i;
            }
        }
        self.ace_free_mask = am;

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
        mask_cache.ensure_fresh(state, player_idx, static_cache);
        // 1..=16: Place Dart Monkey
        let mut dm = mask_cache.dart_free_mask;
        while dm != 0 {
            let i = dm.trailing_zeros() as usize;
            dm &= dm - 1;
            mask[1 + i] = true;
        }

        // 17: Place Banana Farm
        if cash_eps >= tcfg.banana_farm.base_cost && mask_cache.next_farm_spot.is_some() {
            mask[17] = true;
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

    // 22..=33: Upgrades (any AFFORDABLE eligible tower!), Sell, Bank, Ace flight path, Activated abilities
    for t in &p.towers {
        let base_k = match t.kind {
            TowerKind::DartMonkey => {
                mask[29] = true;
                if t.path2 == 4 && t.ability_cooldown <= 0.0 {
                    mask[32] = true;
                }
                if t.path1 < 4 && (t.path1 >= 2 || t.path2 >= 2) && p.target_toggle_cd_s <= 0.0 {
                    mask[62] = true;
                }
                0usize
            }
            TowerKind::BananaFarm => {
                mask[28] = true;
                if t.is_bank() && t.bank_balance > 0.0 {
                    mask[30] = true;
                }
                2usize
            }
            TowerKind::MonkeyAce => {
                mask[61] = true;
                if p.ace_path_toggle_cd_s <= 0.0 && t.ace_path_cd_s <= 0.0 {
                    mask[31] = true;
                }
                if t.path2 == 4 && t.ability_cooldown <= 0.0 {
                    mask[33] = true;
                }
                4usize
            }
        };
        if let Some(cost) = t.upgrade_cost(0, tcfg) {
            if cash_eps >= cost {
                mask[22 + base_k] = true;
            }
        }
        if let Some(cost) = t.upgrade_cost(1, tcfg) {
            if cash_eps >= cost {
                mask[22 + base_k + 1] = true;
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
        while avail != 0 {
            let i = avail.trailing_zeros() as usize;
            avail &= avail - 1;
            let spec = unsafe { cfg.sends.get_unchecked(i) };
            if p.send_cooldowns[i] <= 0.0 && cash_eps >= spec.cost {
                mask[36 + i] = true;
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
}

struct EnvSlot {
    state: MatchState,
    opponent: OpponentKind,
    bot_act_buf: Vec<Action>,
    mask_cache: [PlayerMaskCache; 2],
    last_work: u16,
    start_round: u32,
    prev_round: u32,
    prev_lives: [i32; 2],
    prev_worth: [f32; 2],
}

impl EnvSlot {
    fn new(cfg: Arc<GameConfig>, map: Arc<OffsideMap>, mode: u8, start_round: u32) -> Self {
        let state = MatchState::new_at_round(cfg.clone(), map, start_round);
        let opponent = match mode {
            1 => OpponentKind::ScriptedMacro(DfaStandardBot::new(false)),
            2 => OpponentKind::ScriptedAgro(DfaStandardBot::new(true)),
            5 => OpponentKind::ScriptedProFarm(ProFarmBot::new()),
            _ => OpponentKind::ExternalPolicy,
        };
        let cost_worth = |p_idx: usize| -> f32 {
            let p = &state.players[p_idx];
            let inv: f32 = p.towers.iter().map(|t| t.total_invested + t.bank_balance).sum();
            p.cash + inv + p.eco * 1.5
        };
        let nw0 = cost_worth(0);
        let nw1 = cost_worth(1);
        let init_work = if start_round >= 17 { 32 } else if start_round >= 11 { 16 } else { 0 };
        Self {
            start_round,
            prev_round: state.round,
            prev_lives: [state.players[0].lives, state.players[1].lives],
            prev_worth: [nw0, nw1],
            state,
            opponent,
            bot_act_buf: Vec::with_capacity(8),
            mask_cache: [PlayerMaskCache::empty(); 2],
            last_work: init_work,
        }
    }

    /// Zero-allocation in-place reset preserving Vec capacities inside MatchState.
    #[inline]
    fn reset_in_place(&mut self, _cfg: &GameConfig, mode: u8, start_round: u32) {
        self.start_round = start_round;
        self.state.reset_at_round(start_round);
        self.mask_cache = [PlayerMaskCache::empty(); 2];
        self.last_work = if start_round >= 17 { 32 } else if start_round >= 11 { 16 } else { 0 };
        match (mode, &mut self.opponent) {
            (1, OpponentKind::ScriptedMacro(bot)) => bot.reset(),
            (2, OpponentKind::ScriptedAgro(bot)) => bot.reset(),
            (5, OpponentKind::ScriptedProFarm(bot)) => bot.reset(),
            (1, _) => self.opponent = OpponentKind::ScriptedMacro(DfaStandardBot::new(false)),
            (2, _) => self.opponent = OpponentKind::ScriptedAgro(DfaStandardBot::new(true)),
            (5, _) => self.opponent = OpponentKind::ScriptedProFarm(ProFarmBot::new()),
            (_, OpponentKind::ExternalPolicy) => {}
            _ => self.opponent = OpponentKind::ExternalPolicy,
        }
        self.bot_act_buf.clear();
        self.prev_round = self.state.round;
        self.prev_lives = [self.state.players[0].lives, self.state.players[1].lives];
        let cost_worth = |p_idx: usize| -> f32 {
            let p = &self.state.players[p_idx];
            let inv: f32 = p.towers.iter().map(|t| t.total_invested + t.bank_balance).sum();
            p.cash + inv + p.eco * 1.5
        };
        self.prev_worth = [cost_worth(0), cost_worth(1)];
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
        cache: &StaticPlacementCache,
        scratch: &mut SpatialScratch,
    ) -> (f32, f32, bool, i32, i32) {
        let act0 = decode_action_cached(&self.state, 0, a0.max(0) as usize, cache);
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
            let act1 = decode_action_cached(&self.state, 1, a1.max(0) as usize, cache);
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
            self.reset_in_place(cfg, mode, self.start_round);
        } else {
            let w = self.state.players[0].bloons.len()
                + self.state.players[0].projectiles.len()
                + self.state.players[1].bloons.len()
                + self.state.players[1].projectiles.len();
            self.last_work = w.min(u16::MAX as usize) as u16;
        }

        (r0, r1, done, cur_round as i32, win_code)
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
    FullObs,    // OBS_DIM (796)
    GlobalOnly, // GLOBAL_FEAT_DIM (28); GPU reconstructs swapped 768 features from obs_p0!
}

/// Vectorized multi-threaded Offside DFA RL environment (GIL-free Rayon stepping).
#[pyclass]
pub struct VecOffsideEnv {
    config: Arc<GameConfig>,
    map: Arc<OffsideMap>,
    placement_cache: StaticPlacementCache,
    envs: Vec<EnvSlot>,
    env_modes: Vec<u8>,
    env_start_rounds: Vec<u32>,
    /// Execution permutation sorted heavy-first (R21 -> R17 -> R11 -> R01) so Rayon avoids tail stragglers.
    exec_order: Vec<usize>,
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
    // 75% Round 1 full matches (balances episode-completion rate vs shorter drills!),
    // 10% R11 (R13 Rainbow drill), 10% R17 (R18/R20 MOAB/BFB drill), 5% R21 (R22 ZOMG/GZ drill)
    (0..num_envs)
        .map(|i| {
            let bucket = (i * 20) / num_envs.max(1);
            match bucket {
                0..=14 => 1,
                15..=16 => 11,
                17..=18 => 17,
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
        let is_ext = m != 1 && m != 2 && m != 5;
        mask.push(is_ext);
        if is_ext {
            slot_to_ext[i] = indices.len();
            indices.push(i as i64);
        }
    }
    (mask, indices, slot_to_ext)
}

impl VecOffsideEnv {
    /// Partitions `exec_order` in O(N) so live heavy envs (work >= 16) run first 1-by-1,
    /// avoiding Rayon tail stragglers while light envs run in cache-friendly chunks of 4.
    #[inline]
    fn partition_exec_order(&mut self) -> usize {
        let n = self.envs.len();
        let mut head = 0usize;
        let mut tail = n;
        for i in 0..n {
            if self.envs[i].last_work >= 16 {
                self.exec_order[head] = i;
                head += 1;
            } else {
                tail -= 1;
                self.exec_order[tail] = i;
            }
        }
        head
    }
}

fn validate_p1_obs_mask<'py, T: numpy::Element>(
    obs_p1: Option<&mut PyReadwriteArray2<'py, T>>,
    mask_p1: Option<&mut PyReadwriteArray2<'py, bool>>,
    n: usize,
    n_ext: usize,
) -> PyResult<(P1Layout, P1ObsWidth, SendMutPtr<T>, SendMutPtr<bool>)> {
    match (obs_p1, mask_p1) {
        (None, None) => Ok((
            P1Layout::None,
            P1ObsWidth::FullObs,
            SendMutPtr(std::ptr::null_mut()),
            SendMutPtr(std::ptr::null_mut()),
        )),
        (Some(o1), Some(m1)) => {
            let rows = o1.shape()[0];
            let cols = o1.shape()[1];
            let width = if cols == OBS_DIM {
                P1ObsWidth::FullObs
            } else if cols == GLOBAL_FEAT_DIM {
                P1ObsWidth::GlobalOnly
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "obs_p1 cols must be {OBS_DIM} or {GLOBAL_FEAT_DIM}, got {cols}"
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
    #[pyo3(signature = (data_dir, num_envs=64, frame_skip=5, max_ticks=20000, mode=0, shaping_weight=0.0, drill_mix=true))]
    pub fn new(
        data_dir: String,
        num_envs: usize,
        frame_skip: usize,
        max_ticks: u64,
        mode: u8, // 0 = self-play, 1 = MacroBot, 2 = AgroBot, 3 = 50/50 scripted, 4 = 75% league + 25% scripted
        shaping_weight: f32,
        drill_mix: bool,
    ) -> PyResult<Self> {
        let cfg = Arc::new(
            GameConfig::load_from_dir(PathBuf::from(data_dir))
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?,
        );
        let map = Arc::new(OffsideMap::from_config(&cfg.map));
        let placement_cache = StaticPlacementCache::new(&map, &cfg);
        let env_modes = assign_modes(num_envs, mode);
        let env_start_rounds = assign_start_rounds(num_envs, drill_mix);
        let mut exec_order: Vec<usize> = (0..num_envs).collect();
        exec_order.sort_by(|&a, &b| env_start_rounds[b].cmp(&env_start_rounds[a]).then_with(|| a.cmp(&b)));
        let (external_p1_mask, external_p1_indices, slot_to_ext_idx) =
            build_external_p1_maps(&env_modes);
        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            envs.push(EnvSlot::new(
                cfg.clone(),
                map.clone(),
                env_modes[i],
                env_start_rounds[i],
            ));
        }

        Ok(Self {
            config: cfg,
            map,
            placement_cache,
            envs,
            env_modes,
            env_start_rounds,
            exec_order,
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
        OBS_DIM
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
        for (i, slot) in self.envs.iter_mut().enumerate() {
            slot.reset_in_place(cfg, self.env_modes[i], self.env_start_rounds[i]);
        }
    }

    /// Zero-allocation reset directly into preallocated contiguous numpy arrays (e.g. pinned torch buffers).
    /// `obs_p1` may be `None`, `(0, ...)`, `(n_ext, 796)`, `(n_ext, 28)`, `(n, 796)`, or `(n, 28)`.
    #[pyo3(signature = (obs_p0, mask_p0, obs_p1=None, mask_p1=None))]
    pub fn reset_into<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_p0: PyReadwriteArray2<'py, f32>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut obs_p1: Option<PyReadwriteArray2<'py, f32>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();

        if obs_p0.shape() != [n, OBS_DIM] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "obs_p0 must have shape ({n}, {OBS_DIM}), got {:?}",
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
        let (p1_layout, p1_width, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;

        let cfg = &self.config;
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        let slot_to_ext = &self.slot_to_ext_idx;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, modes[idx], start_rounds[idx]);
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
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
                            extract_observation_into(&slot.state, 0, o0_row);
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
                                match p1_width {
                                    P1ObsWidth::FullObs => {
                                        let o1_row =
                                            unsafe { o1_ptr.slice_mut(ext_i * OBS_DIM, OBS_DIM) };
                                        extract_observations_both_into(&slot.state, o0_row, o1_row);
                                    }
                                    P1ObsWidth::GlobalOnly => {
                                        let o1_row = unsafe {
                                            o1_ptr.slice_mut(
                                                ext_i * GLOBAL_FEAT_DIM,
                                                GLOBAL_FEAT_DIM,
                                            )
                                        };
                                        extract_observation_into(&slot.state, 0, o0_row);
                                        extract_global_scalars_into(&slot.state, 1, o1_row);
                                    }
                                }
                            } else {
                                extract_observation_into(&slot.state, 0, o0_row);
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
                                match p1_width {
                                    P1ObsWidth::FullObs => {
                                        let o1_row =
                                            unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                                        extract_observations_both_into(&slot.state, o0_row, o1_row);
                                    }
                                    P1ObsWidth::GlobalOnly => {
                                        let o1_row = unsafe {
                                            o1_ptr.slice_mut(idx * GLOBAL_FEAT_DIM, GLOBAL_FEAT_DIM)
                                        };
                                        extract_observation_into(&slot.state, 0, o0_row);
                                        extract_global_scalars_into(&slot.state, 1, o1_row);
                                    }
                                }
                            } else {
                                extract_observation_into(&slot.state, 0, o0_row);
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
    /// `obs_p1` may be `None`, `(0, ...)`, `(n_ext, 28)` [globals only!], `(n_ext, 796)`, `(n, 28)`, or `(n, 796)`.
    #[pyo3(signature = (obs_p0, mask_p0, obs_p1=None, mask_p1=None))]
    pub fn reset_into_bf16<'py>(
        &mut self,
        py: Python<'py>,
        mut obs_p0: PyReadwriteArray2<'py, u16>,
        mut mask_p0: PyReadwriteArray2<'py, bool>,
        mut obs_p1: Option<PyReadwriteArray2<'py, u16>>,
        mut mask_p1: Option<PyReadwriteArray2<'py, bool>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let n_ext = self.external_p1_indices.len();

        if obs_p0.shape() != [n, OBS_DIM] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "obs_p0 must have shape ({n}, {OBS_DIM}), got {:?}",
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
        let (p1_layout, p1_width, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;

        let cfg = &self.config;
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;
        let slot_to_ext = &self.slot_to_ext_idx;

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, modes[idx], start_rounds[idx]);
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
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
                            extract_observation_into_bf16(&slot.state, 0, o0_row);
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
                                match p1_width {
                                    P1ObsWidth::FullObs => {
                                        let o1_row =
                                            unsafe { o1_ptr.slice_mut(ext_i * OBS_DIM, OBS_DIM) };
                                        extract_observations_both_into_bf16(
                                            &slot.state,
                                            o0_row,
                                            o1_row,
                                        );
                                    }
                                    P1ObsWidth::GlobalOnly => {
                                        let o1_row = unsafe {
                                            o1_ptr.slice_mut(
                                                ext_i * GLOBAL_FEAT_DIM,
                                                GLOBAL_FEAT_DIM,
                                            )
                                        };
                                        extract_observation_into_bf16(&slot.state, 0, o0_row);
                                        extract_global_scalars_into_bf16(&slot.state, 1, o1_row);
                                    }
                                }
                            } else {
                                extract_observation_into_bf16(&slot.state, 0, o0_row);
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
                                match p1_width {
                                    P1ObsWidth::FullObs => {
                                        let o1_row =
                                            unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                                        extract_observations_both_into_bf16(
                                            &slot.state,
                                            o0_row,
                                            o1_row,
                                        );
                                    }
                                    P1ObsWidth::GlobalOnly => {
                                        let o1_row = unsafe {
                                            o1_ptr.slice_mut(idx * GLOBAL_FEAT_DIM, GLOBAL_FEAT_DIM)
                                        };
                                        extract_observation_into_bf16(&slot.state, 0, o0_row);
                                        extract_global_scalars_into_bf16(&slot.state, 1, o1_row);
                                    }
                                }
                            } else {
                                extract_observation_into_bf16(&slot.state, 0, o0_row);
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
    /// Supports both full `(rows, 796)` and global-only `(rows, 28)` `obs_p1` layouts.
    /// Returns `done_count` (number of envs that finished an episode on this step).
    #[pyo3(signature = (actions_p0, actions_p1, obs_p0, mask_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, mask_p1=None))]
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

        if obs_p0.shape() != [n, OBS_DIM] || mask_p0.shape() != [n, NUM_ACTIONS] {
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

        let (p1_out_layout, p1_width, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        let done_count: usize = py.allow_threads(|| {
            let cursor = AtomicUsize::new(0);
            let done_total = AtomicUsize::new(0);
            rayon::broadcast(|_| {
                WORKER_SCRATCH.with(|cell| {
                let mut scratch_guard = cell.borrow_mut();
                let scratch = &mut *scratch_guard;
                let mut local_done = 0usize;
                loop {
                    let cur = cursor.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let chunk = if cur < n_heavy { 2 } else { 8 };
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

                        let (r0, _r1, done, cur_round, win_code) = slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, false, cfg, cache,
                            scratch,
                        );

                        unsafe {
                            r0_ptr.write_at(idx, r0);
                            done_ptr.write_at(idx, if done { 1.0 } else { 0.0 });
                            rnd_ptr.write_at(idx, cur_round);
                            win_ptr.write_at(idx, win_code);
                        }

                        let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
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
                                extract_observation_into(&slot.state, 0, o0_row);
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
                                    match p1_width {
                                        P1ObsWidth::FullObs => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(ext_i * OBS_DIM, OBS_DIM)
                                            };
                                            extract_observations_both_into(
                                                &slot.state,
                                                o0_row,
                                                o1_row,
                                            );
                                        }
                                        P1ObsWidth::GlobalOnly => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(
                                                    ext_i * GLOBAL_FEAT_DIM,
                                                    GLOBAL_FEAT_DIM,
                                                )
                                            };
                                            extract_observation_into(&slot.state, 0, o0_row);
                                            extract_global_scalars_into(&slot.state, 1, o1_row);
                                        }
                                    }
                                } else {
                                    extract_observation_into(&slot.state, 0, o0_row);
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
                                    match p1_width {
                                        P1ObsWidth::FullObs => {
                                            let o1_row =
                                                unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                                            extract_observations_both_into(
                                                &slot.state,
                                                o0_row,
                                                o1_row,
                                            );
                                        }
                                        P1ObsWidth::GlobalOnly => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(
                                                    idx * GLOBAL_FEAT_DIM,
                                                    GLOBAL_FEAT_DIM,
                                                )
                                            };
                                            extract_observation_into(&slot.state, 0, o0_row);
                                            extract_global_scalars_into(&slot.state, 1, o1_row);
                                        }
                                    }
                                } else {
                                    extract_observation_into(&slot.state, 0, o0_row);
                                    m1_row.fill(false);
                                    m1_row[0] = true;
                                }
                            }
                        }

                        local_done += usize::from(done);
                    }
                }
                if local_done > 0 {
                    done_total.fetch_add(local_done, Ordering::Relaxed);
                }
                });
            });
            done_total.into_inner()
        });

        Ok(done_count)
    }

    /// Zero-allocation fused parallel step writing IEEE RNE bf16 (`uint16`) observations directly into pinned RAM.
    /// `obs_p1` may be `None`, `(n_ext, 28)` [globals only — 28x less P1 write/H2D!], `(n_ext, 796)`, `(n, 28)`, or `(n, 796)`.
    #[pyo3(signature = (actions_p0, actions_p1, obs_p0, mask_p0, rew_p0, dones_f32, rounds, winners, obs_p1=None, mask_p1=None))]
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

        if obs_p0.shape() != [n, OBS_DIM] || mask_p0.shape() != [n, NUM_ACTIONS] {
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

        let (p1_out_layout, p1_width, o1_ptr, m1_ptr) =
            validate_p1_obs_mask(obs_p1.as_mut(), mask_p1.as_mut(), n, n_ext)?;

        let n_heavy = self.partition_exec_order();
        let frame_skip = self.frame_skip;
        let max_ticks = self.max_ticks;
        let shaping = self.shaping_weight;
        let cfg = &self.config;
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let slot_to_ext = &self.slot_to_ext_idx;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        let done_count: usize = py.allow_threads(|| {
            let cursor = AtomicUsize::new(0);
            let done_total = AtomicUsize::new(0);
            rayon::broadcast(|_| {
                WORKER_SCRATCH.with(|cell| {
                let mut scratch_guard = cell.borrow_mut();
                let scratch = &mut *scratch_guard;
                let mut local_done = 0usize;
                loop {
                    let cur = cursor.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let chunk = if cur < n_heavy { 2 } else { 8 };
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

                        let (r0, _r1, done, cur_round, win_code) = slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, false, cfg, cache,
                            scratch,
                        );

                        unsafe {
                            r0_ptr.write_at(idx, r0);
                            done_ptr.write_at(idx, if done { 1.0 } else { 0.0 });
                            rnd_ptr.write_at(idx, cur_round);
                            win_ptr.write_at(idx, win_code);
                        }

                        let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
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
                                extract_observation_into_bf16(&slot.state, 0, o0_row);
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
                                    match p1_width {
                                        P1ObsWidth::FullObs => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(ext_i * OBS_DIM, OBS_DIM)
                                            };
                                            extract_observations_both_into_bf16(
                                                &slot.state,
                                                o0_row,
                                                o1_row,
                                            );
                                        }
                                        P1ObsWidth::GlobalOnly => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(
                                                    ext_i * GLOBAL_FEAT_DIM,
                                                    GLOBAL_FEAT_DIM,
                                                )
                                            };
                                            extract_observation_into_bf16(&slot.state, 0, o0_row);
                                            extract_global_scalars_into_bf16(&slot.state, 1, o1_row);
                                        }
                                    }
                                } else {
                                    extract_observation_into_bf16(&slot.state, 0, o0_row);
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
                                    match p1_width {
                                        P1ObsWidth::FullObs => {
                                            let o1_row =
                                                unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                                            extract_observations_both_into_bf16(
                                                &slot.state,
                                                o0_row,
                                                o1_row,
                                            );
                                        }
                                        P1ObsWidth::GlobalOnly => {
                                            let o1_row = unsafe {
                                                o1_ptr.slice_mut(
                                                    idx * GLOBAL_FEAT_DIM,
                                                    GLOBAL_FEAT_DIM,
                                                )
                                            };
                                            extract_observation_into_bf16(&slot.state, 0, o0_row);
                                            extract_global_scalars_into_bf16(&slot.state, 1, o1_row);
                                        }
                                    }
                                } else {
                                    extract_observation_into_bf16(&slot.state, 0, o0_row);
                                    m1_row.fill(false);
                                    m1_row[0] = true;
                                }
                            }
                        }

                        local_done += usize::from(done);
                    }
                }
                if local_done > 0 {
                    done_total.fetch_add(local_done, Ordering::Relaxed);
                }
                });
            });
            done_total.into_inner()
        });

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
        let cfg = &self.config;
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let start_rounds = &self.env_start_rounds;

        let mut o0_flat = vec![0.0_f32; n * OBS_DIM];
        let mut m0_flat = vec![false; n * NUM_ACTIONS];
        let mut o1_flat = vec![0.0_f32; n * OBS_DIM];
        let mut m1_flat = vec![false; n * NUM_ACTIONS];

        let o0_ptr = SendMutPtr(o0_flat.as_mut_ptr());
        let m0_ptr = SendMutPtr(m0_flat.as_mut_ptr());
        let o1_ptr = SendMutPtr(o1_flat.as_mut_ptr());
        let m1_ptr = SendMutPtr(m1_flat.as_mut_ptr());

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, slot)| {
                    slot.reset_in_place(cfg, modes[idx], start_rounds[idx]);
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                    let o1_row = unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    let m1_row = unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    extract_observations_both_into(&slot.state, o0_row, o1_row);
                    compute_action_mask_into(&slot.state, 0, cache, m0_row);
                    compute_action_mask_into(&slot.state, 1, cache, m1_row);
                });
        });

        (
            PyArray1::from_vec(py, o0_flat).reshape([n, OBS_DIM]).unwrap(),
            PyArray1::from_vec(py, m0_flat).reshape([n, NUM_ACTIONS]).unwrap(),
            PyArray1::from_vec(py, o1_flat).reshape([n, OBS_DIM]).unwrap(),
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
        if a0_slice.len() != n || a1_slice.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Action array length must equal num_envs",
            ));
        }

        let a0_ptr = SendConstPtr(a0_slice.as_ptr());
        let a1_ptr = SendConstPtr(a1_slice.as_ptr());

        let mut o0_flat = vec![0.0_f32; n * OBS_DIM];
        let mut m0_flat = vec![false; n * NUM_ACTIONS];
        let mut o1_flat = vec![0.0_f32; n * OBS_DIM];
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
        let cache = &self.placement_cache;
        let modes = &self.env_modes;
        let exec_order = &self.exec_order;
        let envs_ptr = SendMutPtr(self.envs.as_mut_ptr());

        py.allow_threads(|| {
            exec_order
                .par_iter()
                .with_max_len(1)
                .for_each(|&idx| {
                    let slot = unsafe { envs_ptr.get_mut(idx) };
                    let a0 = unsafe { a0_ptr.read_at(idx) };
                    let a1 = unsafe { a1_ptr.read_at(idx) };
                    let (r0, r1, done, cur_round, win_code) = {
                        let mut scratch = SpatialScratch::new();
                        slot.step_slot(
                            a0, a1, modes[idx], frame_skip, max_ticks, shaping, true, cfg, cache,
                            &mut scratch,
                        )
                    };
                    unsafe {
                        r0_ptr.write_at(idx, r0);
                        r1_ptr.write_at(idx, r1);
                        done_ptr.write_at(idx, done);
                        rnd_ptr.write_at(idx, cur_round);
                        win_ptr.write_at(idx, win_code);
                    }
                    let o0_row = unsafe { o0_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                    let o1_row = unsafe { o1_ptr.slice_mut(idx * OBS_DIM, OBS_DIM) };
                    let m0_row = unsafe { m0_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    let m1_row = unsafe { m1_ptr.slice_mut(idx * NUM_ACTIONS, NUM_ACTIONS) };
                    extract_observations_both_into(&slot.state, o0_row, o1_row);
                    compute_action_mask_into(&slot.state, 0, cache, m0_row);
                    compute_action_mask_into(&slot.state, 1, cache, m1_row);
                });
        });

        Ok((
            PyArray1::from_vec(py, o0_flat).reshape([n, OBS_DIM]).unwrap(),
            PyArray1::from_vec(py, m0_flat).reshape([n, NUM_ACTIONS]).unwrap(),
            PyArray1::from_vec(py, o1_flat).reshape([n, OBS_DIM]).unwrap(),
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
        let mut st = MatchState::new(self.config.clone(), self.map.clone());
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
                let obs = extract_observation(&st, 0);
                let mut mask = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 0, &self.placement_cache, &mut mask);
                let obs_arr = PyArray1::from_vec(py, obs);
                let mask_arr = PyArray1::from_vec(py, mask);
                let act_id: usize = policy_fn.call1(py, (obs_arr, mask_arr))?.extract(py)?;
                let act = decode_action_cached(&st, 0, act_id, &self.placement_cache);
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
        let mut st = MatchState::new_at_round(self.config.clone(), self.map.clone(), start_round);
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
                let obs0 = extract_observation(&st, 0);
                let mut mask0 = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 0, &self.placement_cache, &mut mask0);
                let act0_id: usize = p0_fn
                    .call1(py, (PyArray1::from_vec(py, obs0), PyArray1::from_vec(py, mask0)))?
                    .extract(py)?;
                let act0 = decode_action_cached(&st, 0, act0_id, &self.placement_cache);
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

                let obs1 = extract_observation(&st, 1);
                let mut mask1 = vec![false; NUM_ACTIONS];
                compute_action_mask_into(&st, 1, &self.placement_cache, &mut mask1);
                let act1_id: usize = p1_fn
                    .call1(py, (PyArray1::from_vec(py, obs1), PyArray1::from_vec(py, mask1)))?
                    .extract(py)?;
                let act1 = decode_action_cached(&st, 1, act1_id, &self.placement_cache);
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
    /// Enables fast parallel Behavior Cloning & DAgger collection against any scripted or neural opponent!
    pub fn expert_profarm_actions<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let placement_cache = &self.placement_cache;
        let acts: Vec<i64> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .map(|slot| {
                    let mut mask = [false; NUM_ACTIONS];
                    compute_action_mask_cached_into(
                        &slot.state,
                        0,
                        placement_cache,
                        &mut slot.mask_cache[0],
                        &mut mask,
                    );
                    let mut bot = ProFarmBot::new();
                    let mut raw_acts = Vec::with_capacity(4);
                    bot.decide_into(&slot.state, 0, &mut raw_acts);
                    map_profarm_actions_to_discrete(&slot.state, 0, &raw_acts, &mask) as i64
                })
                .collect()
        });
        PyArray1::from_vec(py, acts)
    }
}

fn map_profarm_actions_to_discrete(
    state: &MatchState,
    player_idx: usize,
    raw_acts: &[Action],
    mask: &[bool; NUM_ACTIONS],
) -> usize {
    let p = &state.players[player_idx];
    for &act in raw_acts {
        let mapped: Option<usize> = match act {
            Action::Noop => None,
            Action::Place { kind: TowerKind::DartMonkey, x, y } => (0..16)
                .filter(|&i| mask[1 + i])
                .min_by(|&a, &b| {
                    let da = (DART_ZONES[a][0] - x).powi(2) + (DART_ZONES[a][1] - y).powi(2);
                    let db = (DART_ZONES[b][0] - x).powi(2) + (DART_ZONES[b][1] - y).powi(2);
                    da.total_cmp(&db)
                })
                .map(|i| 1 + i),
            Action::Place { kind: TowerKind::BananaFarm, .. } => {
                if mask[17] { Some(17) } else { None }
            }
            Action::Place { kind: TowerKind::MonkeyAce, x, y } => (0..4)
                .filter(|&i| mask[18 + i])
                .min_by(|&a, &b| {
                    let da = (ACE_ZONES[a][0] - x).powi(2) + (ACE_ZONES[a][1] - y).powi(2);
                    let db = (ACE_ZONES[b][0] - x).powi(2) + (ACE_ZONES[b][1] - y).powi(2);
                    da.total_cmp(&db)
                })
                .map(|i| 18 + i),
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

#[pymodule]
fn btdb_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecOffsideEnv>()?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    Ok(())
}
