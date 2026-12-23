//! Map-agnostic Micro-Aware Offline Placement Oracle powered by authentic `btdb-sim` physics & Rayon parallelism.
//!
//! Exhaustively evaluates every statically legal `(x, y)` grid spot across any `BattleMap` for each
//! key DFA role (`dart_trip`, `dart_jugg`, `dart_smfc`, `ace_ods`, `farm_pack`) with full Dart
//! targeting micro (`First`/`Last`/`Strong`/`Close` respecting `target_cd_s`) and full Monkey Ace
//! lobe-switching micro (`Circle`/`FigureEight`/`FigureInfinite` respecting continuous turn physics
//! & `ace_path_cd_s`), plus broad map-agnostic Option A V5 candidate pool construction.

use crate::action::{Action, ActionResult};
use crate::bloon::Bloon;
use crate::config::{BloonKind, GameConfig, TICK_HZ};
use crate::map::BattleMap;
use crate::state::{MatchState, SpatialScratch};
use crate::tower::{AceFlightPath, TargetMode, TowerKind};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

/// Default number of V5 Option A placement candidates per tower kind (`Dart`, `Farm`, `Ace`).
pub const V5_ORACLE_K_DEFAULT: usize = 128;
/// Static feature dimension per V5 Option A placement candidate:
/// `[valid, x_norm, y_norm, score_ai, score_sent, score_total, pct,
///   dist_track, cov55, cov132, straight, bend, ai_frac, sent_frac, clearance]`
pub const V5_ORACLE_FEAT_DIM: usize = 15;

/// Scored placement candidate for a single tower role.
#[derive(Debug, Clone, Copy)]
pub struct PlacementSpot {
    pub x: f32,
    pub y: f32,
    pub score_ai: f32,
    pub score_sent: f32,
    pub score_total: f32,
    pub percentile: f32,
}

/// Complete evaluation output for a single DFA role.
#[derive(Debug, Clone)]
pub struct RoleOracleResult {
    pub role: &'static str,
    pub all_spots: Vec<PlacementSpot>,
    pub top_k: Vec<PlacementSpot>,
    pub elapsed_s: f64,
}

/// Configuration for the map-agnostic offline placement oracle.
#[derive(Debug, Clone, Copy)]
pub struct PlacementOracleConfig {
    pub grid_step: f32,
    pub top_k: usize,
    pub min_dist_px: f32,
}

impl Default for PlacementOracleConfig {
    fn default() -> Self {
        Self {
            grid_step: 8.0,
            top_k: 64,
            min_dist_px: 24.0,
        }
    }
}

/// Full oracle report across all 5 DFA roles for a map.
#[derive(Debug, Clone)]
pub struct PlacementOracleReport {
    pub map_name: String,
    pub map_slug: String,
    pub grid_step: f32,
    pub min_dist_px: f32,
    pub elapsed_s: f64,
    pub dart_trip: RoleOracleResult,
    pub dart_jugg: RoleOracleResult,
    pub dart_smfc: RoleOracleResult,
    pub ace_ods: RoleOracleResult,
    pub farm_pack: RoleOracleResult,
}

/// Broad map-agnostic Option A V5 placement candidate pool across `[Dart, Farm, Ace]`.
#[derive(Debug, Clone)]
pub struct V5OracleCandidates {
    pub map_slug: String,
    pub k_per_kind: usize,
    /// `[3][K][15]` normalized candidate descriptors (`valid, x_norm, y_norm, score_ai, score_sent,
    /// score_total, pct, dist_track, cov55, cov132, straight, bend, ai_frac, sent_frac, clearance`).
    pub cand_feats: [Vec<[f32; V5_ORACLE_FEAT_DIM]>; 3],
    /// `[3][K][2]` raw `(x, y)` map pixel coordinates (`[0.0, 0.0]` for padded invalid slots).
    pub cand_xy: [Vec<[f32; 2]>; 3],
    /// Static 128-bit validity bitmask per tower kind (bit `i` set iff candidate `i` is valid).
    pub static_valid_bits: [[u64; 2]; 3],
    pub elapsed_s: f64,
}

#[derive(Clone, Copy)]
struct SpawnEvent {
    tick: u32,
    kind: BloonKind,
    camo: bool,
    regrow: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CombatRole {
    DartTrip,
    DartJugg,
    DartSmfc,
    AceOds,
}

#[derive(Clone, Copy)]
struct SpotEvalPair {
    x: f32,
    y: f32,
    score_ai: f32,
    score_sent: f32,
    passive_ai: f32,
    passive_sent: f32,
}

/// Builds a standardized deterministic spawn timeline for a wave specification.
fn build_wave_events(groups: &[(BloonKind, u32, f32, bool, bool)], spacing_mult: f32) -> Vec<SpawnEvent> {
    let mut events = Vec::new();
    let mut t_s = 0.0_f32;
    for &(kind, count, spacing_s, camo, regrow) in groups {
        for _ in 0..count {
            events.push(SpawnEvent {
                tick: (t_s * TICK_HZ).round() as u32,
                kind,
                camo,
                regrow,
            });
            t_s += spacing_s * spacing_mult;
        }
    }
    events
}

fn wave_for_role(role: CombatRole) -> (Vec<SpawnEvent>, u32) {
    match role {
        // R10-R13 sustained multi-bloon rush (~1,420 RBE, ~4.7s spawn window)
        CombatRole::DartTrip => (
            build_wave_events(
                &[
                    (BloonKind::Yellow, 24, 0.060, false, false),
                    (BloonKind::Pink, 24, 0.060, false, false),
                    (BloonKind::Zebra, 16, 0.065, false, false),
                    (BloonKind::Rainbow, 12, 0.075, false, false),
                ],
                1.0,
            ),
            13,
        ),
        // Sustained interleaved Ceramic / Lead / Rainbow straightaway rush (~5.8s spawn window:
        // gives 1.40s-cooldown 100-pierce Juggernaut balls 5-8 full shots down long straightaways!)
        CombatRole::DartJugg => (
            build_wave_events(
                &[
                    (BloonKind::Ceramic, 10, 0.11, false, false),
                    (BloonKind::Lead, 16, 0.08, false, false),
                    (BloonKind::Rainbow, 20, 0.075, false, false),
                    (BloonKind::Ceramic, 12, 0.10, false, false),
                    (BloonKind::Lead, 12, 0.08, false, false),
                ],
                1.0,
            ),
            13,
        ),
        // Standardized MOAB + Ceramic burst rush (~3,512 RBE: tests full 11s SMFC burst coverage)
        CombatRole::DartSmfc => (
            build_wave_events(
                &[
                    (BloonKind::Moab, 3, 0.70, false, false),
                    (BloonKind::Ceramic, 16, 0.070, false, false),
                ],
                1.0,
            ),
            18,
        ),
        // Standardized multi-layer + MOAB rush (~3,232 RBE: evaluates 1-3 ODS Circle/Fig8/FigInf + lobe micro)
        CombatRole::AceOds => (
            build_wave_events(
                &[
                    (BloonKind::Moab, 2, 0.70, false, false),
                    (BloonKind::Ceramic, 12, 0.080, false, false),
                    (BloonKind::Rainbow, 16, 0.070, false, false),
                ],
                1.0,
            ),
            18,
        ),
    }
}

/// Enumerates every statically legal `(x, y)` candidate on the regular `grid_step` lattice.
fn collect_legal_spots(map: &BattleMap, footprint_radius: f32, grid_step: f32) -> Vec<[f32; 2]> {
    let step = grid_step.max(2.0);
    let mut spots = Vec::new();
    let y_start = (map.min_y + 0.5 * step).max(0.5 * step);
    let x_start = (map.min_x + 0.5 * step).max(0.5 * step);
    let mut y = y_start;
    while y <= map.max_y {
        let mut x = x_start;
        while x <= map.max_x {
            if map.can_place_static(x, y, footprint_radius) {
                spots.push([x, y]);
            }
            x += step;
        }
        y += step;
    }
    spots
}

/// Lightweight dynamic Dart targeting micro controller evaluating `First`, `Last`, `Strong`, `Close`
/// against the live bloon set while respecting authentic `t.target_cd_s`.
#[inline]
fn choose_dart_micro_target(
    st: &MatchState,
    role: CombatRole,
    x: f32,
    y: f32,
    is_sent: bool,
    tick: u32,
) -> Option<TargetMode> {
    let p = &st.players[0];
    let t = p.towers.first()?;
    if t.target_cd_s > 0.0 || p.bloons.is_empty() {
        return None;
    }
    let r = t.range(&st.config.towers);
    let r2 = r * r;
    let sees_camo = t.detects_camo();
    let inv_len = 1.0 / st.map.path_for(is_sent).total_length.max(1.0);

    let mut i_first: Option<usize> = None;
    let mut best_first_dist = -1.0_f32;
    let mut i_last: Option<usize> = None;
    let mut best_last_dist = f32::INFINITY;
    let mut i_strong: Option<usize> = None;
    let mut best_strong_key = (0u8, -1.0_f32);
    let mut i_close: Option<usize> = None;
    let mut best_close_d2 = f32::INFINITY;

    let mut max_frac = 0.0_f32;
    let mut any_moab = false;

    for (idx, b) in p.bloons.iter().enumerate() {
        if b.camo && !sees_camo {
            continue;
        }
        let dx = b.x - x;
        let dy = b.y - y;
        let d2 = dx * dx + dy * dy;
        if d2 > r2 {
            continue;
        }
        let frac = b.dist * inv_len;
        if frac > max_frac {
            max_frac = frac;
        }
        if st.config.bloons.is_moab[b.kind as usize] {
            any_moab = true;
        }
        if b.dist > best_first_dist {
            best_first_dist = b.dist;
            i_first = Some(idx);
        }
        if b.dist < best_last_dist {
            best_last_dist = b.dist;
            i_last = Some(idx);
        }
        let skey = (b.kind as u8, b.dist);
        if skey.0 > best_strong_key.0 || (skey.0 == best_strong_key.0 && skey.1 > best_strong_key.1) {
            best_strong_key = skey;
            i_strong = Some(idx);
        }
        if d2 < best_close_d2 {
            best_close_d2 = d2;
            i_close = Some(idx);
        }
    }

    let i_first = i_first?;
    let cands = [
        (TargetMode::First, i_first),
        (TargetMode::Last, i_last.unwrap_or(i_first)),
        (TargetMode::Strong, i_strong.unwrap_or(i_first)),
        (TargetMode::Close, i_close.unwrap_or(i_first)),
    ];

    let mut best_mode = t.target_mode;
    let mut best_score = -1.0_f32;
    let mut cur_score = -1.0_f32;

    match role {
        CombatRole::DartJugg => {
            // 100-pierce Juggernaut ball: maximize weighted bloons aligned down the forward shot ray!
            const MAX_RAY: f32 = 540.0;
            const HIT_R: f32 = 34.0;
            for (mode, bi) in cands {
                let tb = &p.bloons[bi];
                let rdx = tb.x - x;
                let rdy = tb.y - y;
                let norm = (rdx * rdx + rdy * rdy).sqrt().max(1e-4);
                let ux = rdx / norm;
                let uy = rdy / norm;
                let mut val = 0.0_f32;
                let mut hits = 0u32;
                for b in &p.bloons {
                    if b.camo && !sees_camo {
                        continue;
                    }
                    let bx = b.x - x;
                    let by = b.y - y;
                    let proj = bx * ux + by * uy;
                    if proj > 0.0 && proj <= MAX_RAY {
                        let perp = (bx * uy - by * ux).abs();
                        if perp <= HIT_R {
                            val += match b.kind {
                                BloonKind::Ceramic => 4.5,
                                BloonKind::Lead => 3.0,
                                BloonKind::Rainbow => 2.5,
                                _ => 1.2,
                            };
                            hits += 1;
                            if hits >= 100 {
                                break;
                            }
                        }
                    }
                }
                if mode == TargetMode::First && max_frac > 0.78 {
                    val *= 1.35;
                }
                if mode == t.target_mode {
                    cur_score = val;
                }
                if val > best_score {
                    best_score = val;
                    best_mode = mode;
                }
            }
        }
        CombatRole::DartTrip => {
            // 0-3 Triple Darts: 3 rays at -12.5°, 0°, +12.5°, 5 pierce per dart, ~200px reach
            const COS_SP: f32 = 0.976_296;
            const SIN_SP: f32 = 0.216_439_6;
            const MAX_RAY: f32 = 205.0;
            const HIT_R: f32 = 21.0;
            for (mode, bi) in cands {
                let tb = &p.bloons[bi];
                let rdx = tb.x - x;
                let rdy = tb.y - y;
                let norm = (rdx * rdx + rdy * rdy).sqrt().max(1e-4);
                let ux0 = rdx / norm;
                let uy0 = rdy / norm;
                let rays = [
                    (ux0, uy0),
                    (ux0 * COS_SP - uy0 * SIN_SP, ux0 * SIN_SP + uy0 * COS_SP),
                    (ux0 * COS_SP + uy0 * SIN_SP, -ux0 * SIN_SP + uy0 * COS_SP),
                ];
                let mut val = 0.0_f32;
                let mut ray_hits = [0u8; 3];
                for b in &p.bloons {
                    if b.camo && !sees_camo {
                        continue;
                    }
                    let bx = b.x - x;
                    let by = b.y - y;
                    if bx * bx + by * by > MAX_RAY * MAX_RAY {
                        continue;
                    }
                    let w = match b.kind {
                        BloonKind::Rainbow => 2.4,
                        BloonKind::Zebra => 1.8,
                        BloonKind::Pink => 1.4,
                        _ => 1.0,
                    };
                    for (ri, &(rx, ry)) in rays.iter().enumerate() {
                        if ray_hits[ri] >= 5 {
                            continue;
                        }
                        let proj = bx * rx + by * ry;
                        if proj > 0.0 && proj <= MAX_RAY && (bx * ry - by * rx).abs() <= HIT_R {
                            ray_hits[ri] += 1;
                            val += w;
                        }
                    }
                }
                if mode == TargetMode::First && max_frac > 0.76 {
                    val *= 1.30;
                }
                if mode == t.target_mode {
                    cur_score = val;
                }
                if val > best_score {
                    best_score = val;
                    best_mode = mode;
                }
            }
        }
        CombatRole::DartSmfc => {
            // 2-4 SMFC rapid-fire plasma darts: prioritize Strong on MOABs while safe, First on exit threats
            let desired = if max_frac >= 0.76 {
                TargetMode::First
            } else if any_moab {
                TargetMode::Strong
            } else {
                TargetMode::First
            };
            if desired != t.target_mode {
                return Some(desired);
            }
            return None;
        }
        CombatRole::AceOds => return None,
    }

    if best_mode != t.target_mode && (tick < 12 || best_score > cur_score * 1.12) {
        Some(best_mode)
    } else {
        None
    }
}

/// Lightweight continuous-physics Monkey Ace lobe-micro controller: evaluates `Circle`, `FigureInfinite`,
/// and `FigureEight` via short-horizon rollouts of `Tower::step_ace_flight` and selects whichever path
/// steers the plane's 16-dart radial volley closest to the live leading MOAB/bloon cluster.
#[inline]
fn choose_ace_micro_path(st: &MatchState) -> Option<AceFlightPath> {
    let p = &st.players[0];
    let t = p.towers.first()?;
    if t.ace_path_cd_s > 0.0 || p.bloons.is_empty() {
        return None;
    }

    // Target cluster: leading MOAB if present, else RBE-weighted centroid of leading bloons
    let mut best_moab: Option<&Bloon> = None;
    for b in &p.bloons {
        if st.config.bloons.is_moab[b.kind as usize] {
            if best_moab.map(|m| b.dist > m.dist).unwrap_or(true) {
                best_moab = Some(b);
            }
        }
    }

    let speed_scale = st.map.effective_red_speed(st.config.bloons.red_speed_px_per_s)
        / st.config.bloons.red_speed_px_per_s.max(1.0);
    let (tx, ty, tvx, tvy) = if let Some(m) = best_moab {
        let path = st.map.path_for_lane(m.is_sent, m.lane_idx);
        let spd = st.config.bloons.get(m.kind).speed_px_per_s * speed_scale;
        let (nx, ny) = path.sample_pos((m.dist + spd * 0.5).min(path.total_length));
        (m.x, m.y, (nx - m.x) * 2.0, (ny - m.y) * 2.0)
    } else {
        let mut wx = 0.0_f32;
        let mut wy = 0.0_f32;
        let mut wvx = 0.0_f32;
        let mut wvy = 0.0_f32;
        let mut wsum = 0.0_f32;
        let mut max_d = 0.0_f32;
        for b in &p.bloons {
            if b.dist > max_d {
                max_d = b.dist;
            }
        }
        let d_cut = (max_d - 160.0).max(0.0);
        for b in &p.bloons {
            if b.dist < d_cut {
                continue;
            }
            let rbe = st.config.bloons.rbe[b.kind as usize] as f32;
            let w = rbe.max(1.0);
            wx += b.x * w;
            wy += b.y * w;
            let path = st.map.path_for_lane(b.is_sent, b.lane_idx);
            let spd = st.config.bloons.get(b.kind).speed_px_per_s * speed_scale;
            let (nx, ny) = path.sample_pos((b.dist + spd * 0.5).min(path.total_length));
            wvx += (nx - b.x) * 2.0 * w;
            wvy += (ny - b.y) * 2.0 * w;
            wsum += w;
        }
        if wsum <= 0.0 {
            return None;
        }
        let inv = 1.0 / wsum;
        (wx * inv, wy * inv, wvx * inv, wvy * inv)
    };

    const PATHS: [AceFlightPath; 3] = [
        AceFlightPath::Circle,
        AceFlightPath::FigureInfinite,
        AceFlightPath::FigureEight,
    ];
    let mut best_path = t.flight_path;
    let mut best_score = -1.0_f32;

    for &cand_path in &PATHS {
        let mut sim_ace = t.clone();
        if cand_path != sim_ace.flight_path {
            sim_ace.set_ace_path(cand_path);
        }
        let mut score = 0.0_f32;
        let dt = 0.12_f32;
        for step_i in 1..=7 {
            sim_ace.step_ace_flight(dt, &st.config);
            let t_ahead = step_i as f32 * dt;
            let bx = tx + tvx * t_ahead;
            let by = ty + tvy * t_ahead;
            let dx = sim_ace.plane_x - bx;
            let dy = sim_ace.plane_y - by;
            let d = (dx * dx + dy * dy).sqrt();
            // Strong inverse-distance reward: ODS 16-dart radial volley shreds MOABs when centered directly overhead!
            score += 1.0 / (d + 22.0);
        }
        if cand_path == t.flight_path {
            score *= 1.04; // Tiny hysteresis to avoid needless switches on ties
        }
        if score > best_score {
            best_score = score;
            best_path = cand_path;
        }
    }

    if best_path != t.flight_path {
        Some(best_path)
    } else {
        None
    }
}

/// Simulates a single tower at `(x, y)` against a standardized wave on either AI (`is_sent=false`)
/// or Sent (`is_sent=true`) track using authentic `btdb-sim` physics and returns total RBE/pops dealt.
#[allow(clippy::too_many_arguments)]
fn simulate_single_trial(
    st: &mut MatchState,
    scratch: &mut SpatialScratch,
    x: f32,
    y: f32,
    role: CombatRole,
    target_mode: TargetMode,
    ace_path: AceFlightPath,
    enable_micro: bool,
    events: &[SpawnEvent],
    spawn_round: u32,
    is_sent: bool,
    max_ticks: u32,
) -> f32 {
    st.reset_at_round(1);
    st.round = spawn_round;
    st.pregame_remaining_s = 10_000.0; // Isolate trial from natural round spawns & progression
    st.players[0].cash = 1_000_000.0;
    st.players[0].lives = 1_000_000;
    st.players[1].lives = 1_000_000;

    let kind = match role {
        CombatRole::AceOds => TowerKind::MonkeyAce,
        _ => TowerKind::DartMonkey,
    };
    if st.apply_action(0, Action::Place { kind, x, y }) != ActionResult::Applied {
        return 0.0;
    }
    debug_assert_eq!(st.players[0].towers.len(), 1);
    let tid = st.players[0].towers[0].id;
    let (p1, p2) = match role {
        CombatRole::DartTrip => (0u8, 3u8),
        CombatRole::DartJugg => (4u8, 2u8),
        CombatRole::DartSmfc => (2u8, 4u8),
        CombatRole::AceOds => (1u8, 3u8),
    };
    for _ in 0..p1 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 });
    }
    for _ in 0..p2 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
    }
    if kind == TowerKind::MonkeyAce {
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: tid, path: ace_path });
        // Clear initial path switch cooldown so micro can respond cleanly on wave arrival
        st.players[0].towers[0].ace_path_cd_s = 0.0;
    } else if target_mode != TargetMode::First {
        let _ = st.apply_action(0, Action::SetTarget { tower_id: tid, mode: target_mode });
        // Setting initial targeting before wave arrives does not consume mid-wave micro cooldown
        st.players[0].towers[0].target_cd_s = 0.0;
    }

    let is_smfc = matches!(role, CombatRole::DartSmfc);
    let smfc_trigger_r2 = if is_smfc {
        let cfg_d = &st.config.towers.dart_monkey;
        let r = cfg_d.smfc_range + cfg_d.long_range_bonus + cfg_d.enhanced_eyesight_bonus + 40.0;
        r * r
    } else {
        0.0
    };
    let mut smfc_triggered = false;

    let n_lanes = if !is_sent || st.map.same_paths {
        st.map.num_ai_lanes().max(1) as u8
    } else {
        st.map.num_sent_lanes().max(1) as u8
    };
    let mut lane_cursor = 0u8;
    let mut ev_idx = 0usize;
    let n_ev = events.len();

    for tick in 0..max_ticks {
        while ev_idx < n_ev && events[ev_idx].tick <= tick {
            let ev = events[ev_idx];
            ev_idx += 1;
            let id = st.players[0].alloc_id();
            let lane = lane_cursor % n_lanes;
            lane_cursor = lane_cursor.wrapping_add(1);
            let b = Bloon::spawn_on_lane(
                id,
                ev.kind,
                ev.kind,
                0.0,
                is_sent,
                lane,
                ev.camo,
                ev.regrow,
                spawn_round,
                &st.config.bloons,
                &st.map,
            );
            st.players[0].bloons.push(b);
        }

        if is_smfc && !smfc_triggered && !st.players[0].bloons.is_empty() {
            let any_in_range = st.players[0].bloons.iter().any(|b| {
                let dx = b.x - x;
                let dy = b.y - y;
                dx * dx + dy * dy <= smfc_trigger_r2
            });
            if any_in_range {
                let _ = st.apply_action(0, Action::ActivateAbility { tower_id: tid });
                smfc_triggered = true;
            }
        }

        // Dynamic mid-wave micro controller respecting authentic cooldowns
        if enable_micro && !st.players[0].bloons.is_empty() {
            if kind == TowerKind::MonkeyAce {
                if tick % 12 == 0 {
                    if let Some(next_path) = choose_ace_micro_path(st) {
                        let _ = st.apply_action(0, Action::SetAcePath { tower_id: tid, path: next_path });
                    }
                }
            } else if tick % 6 == 0 {
                if let Some(next_mode) = choose_dart_micro_target(st, role, x, y, is_sent, tick) {
                    let _ = st.apply_action(0, Action::SetTarget { tower_id: tid, mode: next_mode });
                }
            }
        }

        st.step_with_scratch(&[], &[], scratch);

        if ev_idx >= n_ev && st.players[0].bloons.is_empty() && st.players[0].projectiles.is_empty() {
            break;
        }
    }

    st.players[0].total_pops as f32
}

/// Returns `(micro_ceiling_score, passive_best_score)` for `(x, y)` on AI or Sent track.
#[allow(clippy::too_many_arguments)]
fn eval_role_at_spot(
    st: &mut MatchState,
    scratch: &mut SpatialScratch,
    x: f32,
    y: f32,
    role: CombatRole,
    events: &[SpawnEvent],
    spawn_round: u32,
    is_sent: bool,
    max_ticks: u32,
) -> (f32, f32) {
    match role {
        CombatRole::DartTrip => {
            let s_first = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_close = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::Close, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_passive = s_first.max(s_close);
            let init_mode = if s_close > s_first { TargetMode::Close } else { TargetMode::First };
            let s_micro = simulate_single_trial(
                st, scratch, x, y, role, init_mode, AceFlightPath::Circle, true,
                events, spawn_round, is_sent, max_ticks,
            );
            (s_passive.max(s_micro), s_passive)
        }
        CombatRole::DartJugg => {
            let s_last = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::Last, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_first = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_close = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::Close, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let (s_passive, init_mode) = if s_last >= s_first && s_last >= s_close {
                (s_last, TargetMode::Last)
            } else if s_first >= s_close {
                (s_first, TargetMode::First)
            } else {
                (s_close, TargetMode::Close)
            };
            let s_micro = simulate_single_trial(
                st, scratch, x, y, role, init_mode, AceFlightPath::Circle, true,
                events, spawn_round, is_sent, max_ticks,
            );
            (s_passive.max(s_micro), s_passive)
        }
        CombatRole::DartSmfc => {
            let s_passive = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_micro = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::Strong, AceFlightPath::Circle, true,
                events, spawn_round, is_sent, max_ticks,
            );
            (s_passive.max(s_micro), s_passive)
        }
        CombatRole::AceOds => {
            // Evaluate all 3 static BTDB1 flight paths (Circle, FigureEight, FigureInfinite)
            // PLUS continuous lobe-switching micro (`SetAcePath`)!
            let s_circ = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::Circle, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_fig8 = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::FigureEight, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let s_figinf = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, AceFlightPath::FigureInfinite, false,
                events, spawn_round, is_sent, max_ticks,
            );
            let (s_passive, init_path) = if s_fig8 >= s_figinf && s_fig8 >= s_circ {
                (s_fig8, AceFlightPath::FigureEight)
            } else if s_figinf >= s_circ {
                (s_figinf, AceFlightPath::FigureInfinite)
            } else {
                (s_circ, AceFlightPath::Circle)
            };
            let s_micro = simulate_single_trial(
                st, scratch, x, y, role, TargetMode::First, init_path, true,
                events, spawn_round, is_sent, max_ticks,
            );
            (s_passive.max(s_micro), s_passive)
        }
    }
}

/// Assigns `[0.0, 1.0]` percentiles across all evaluated spots and selects greedy diverse top-K
/// candidates with Euclidean non-maximum suppression (`min_dist_px`).
fn finalize_role_spots(
    role: &'static str,
    mut spots: Vec<PlacementSpot>,
    top_k: usize,
    min_dist_px: f32,
    elapsed_s: f64,
) -> RoleOracleResult {
    let n = spots.len();
    if n == 0 {
        return RoleOracleResult {
            role,
            all_spots: spots,
            top_k: Vec::new(),
            elapsed_s,
        };
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        spots[b]
            .score_total
            .total_cmp(&spots[a].score_total)
            .then_with(|| spots[b].score_ai.total_cmp(&spots[a].score_ai))
            .then_with(|| spots[a].x.total_cmp(&spots[b].x))
            .then_with(|| spots[a].y.total_cmp(&spots[b].y))
    });

    let denom = (n.saturating_sub(1)).max(1) as f32;
    for (rank, &idx) in order.iter().enumerate() {
        spots[idx].percentile = 1.0 - (rank as f32 / denom);
    }

    let min_d2 = min_dist_px.max(0.0) * min_dist_px.max(0.0);
    let mut selected: Vec<PlacementSpot> = Vec::with_capacity(top_k.min(n));
    for &idx in &order {
        if selected.len() >= top_k {
            break;
        }
        let cand = spots[idx];
        let far_enough = selected.iter().all(|s| {
            let dx = cand.x - s.x;
            let dy = cand.y - s.y;
            dx * dx + dy * dy >= min_d2
        });
        if far_enough {
            selected.push(cand);
        }
    }

    RoleOracleResult {
        role,
        all_spots: spots,
        top_k: selected,
        elapsed_s,
    }
}

fn evaluate_combat_role_detailed(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    role: CombatRole,
    role_name: &'static str,
    ocfg: &PlacementOracleConfig,
) -> (RoleOracleResult, Vec<PlacementSpot>) {
    let t0 = Instant::now();
    let footprint = match role {
        CombatRole::AceOds => cfg.towers.monkey_ace.footprint_radius,
        _ => cfg.towers.dart_monkey.footprint_radius,
    };
    let coords = collect_legal_spots(map, footprint, ocfg.grid_step);
    let (events, spawn_round) = wave_for_role(role);

    let range_cutoff = match role {
        CombatRole::DartTrip => Some(cfg.towers.dart_monkey.base_range + 28.0),
        CombatRole::DartJugg => Some(
            cfg.towers.dart_monkey.base_range
                + cfg.towers.dart_monkey.long_range_bonus
                + cfg.towers.dart_monkey.enhanced_eyesight_bonus
                + cfg.towers.dart_monkey.juggernaut_range_bonus
                + 28.0,
        ),
        CombatRole::DartSmfc => Some(
            cfg.towers.dart_monkey.smfc_range
                + cfg.towers.dart_monkey.long_range_bonus
                + cfg.towers.dart_monkey.enhanced_eyesight_bonus
                + 48.0,
        ),
        CombatRole::AceOds => None,
    };

    let red_spd = map.effective_red_speed(cfg.bloons.red_speed_px_per_s).max(1.0);
    let max_rbs = map.ai_rbs(red_spd).max(map.sent_rbs(red_spd)).clamp(8.0, 40.0);
    let spawn_span_s = events.last().map(|e| e.tick as f32 / TICK_HZ).unwrap_or(2.0);
    let min_speed_mult = match role {
        CombatRole::DartTrip => 1.75,
        _ => 0.95,
    };
    let max_ticks = (((spawn_span_s + max_rbs / min_speed_mult + 1.5) * TICK_HZ).ceil() as u32).clamp(160, 1200);
    let same_paths = map.same_paths;

    let pairs: Vec<SpotEvalPair> = coords
        .par_iter()
        .map_init(
            || (MatchState::new(cfg.clone(), map.clone()), SpatialScratch::new()),
            |(st, scratch), &[x, y]| {
                if let Some(cutoff) = range_cutoff {
                    if map.dist_to_track_fast(x, y) > cutoff {
                        return SpotEvalPair {
                            x,
                            y,
                            score_ai: 0.0,
                            score_sent: 0.0,
                            passive_ai: 0.0,
                            passive_sent: 0.0,
                        };
                    }
                }
                let (score_ai, passive_ai) = eval_role_at_spot(
                    st, scratch, x, y, role, &events, spawn_round, false, max_ticks,
                );
                let (score_sent, passive_sent) = if same_paths {
                    (score_ai, passive_ai)
                } else {
                    eval_role_at_spot(
                        st, scratch, x, y, role, &events, spawn_round, true, max_ticks,
                    )
                };
                SpotEvalPair {
                    x,
                    y,
                    score_ai,
                    score_sent,
                    passive_ai,
                    passive_sent,
                }
            },
        )
        .collect();

    let micro_spots: Vec<PlacementSpot> = pairs
        .iter()
        .map(|p| PlacementSpot {
            x: p.x,
            y: p.y,
            score_ai: p.score_ai,
            score_sent: p.score_sent,
            score_total: 0.5 * (p.score_ai + p.score_sent),
            percentile: 0.0,
        })
        .collect();
    let passive_spots: Vec<PlacementSpot> = pairs
        .iter()
        .map(|p| PlacementSpot {
            x: p.x,
            y: p.y,
            score_ai: p.passive_ai,
            score_sent: p.passive_sent,
            score_total: 0.5 * (p.passive_ai + p.passive_sent),
            percentile: 0.0,
        })
        .collect();

    let res = finalize_role_spots(role_name, micro_spots, ocfg.top_k, ocfg.min_dist_px, t0.elapsed().as_secs_f64());
    (res, passive_spots)
}

/// Pure geometry packing & non-interference oracle for `2-0` Banana Farm.
/// Works seamlessly on both land-rich maps (Offside) and tight 1%-land maps (Shipwreck).
fn evaluate_farm_pack(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    dart_trip: &RoleOracleResult,
    dart_jugg: &RoleOracleResult,
    dart_smfc: &RoleOracleResult,
    ace_ods: &RoleOracleResult,
    ocfg: &PlacementOracleConfig,
) -> RoleOracleResult {
    let t0 = Instant::now();
    let farm_r = cfg.towers.banana_farm.footprint_radius;
    let dart_r = cfg.towers.dart_monkey.footprint_radius;
    let ace_r = cfg.towers.monkey_ace.footprint_radius;
    let coords = collect_legal_spots(map, farm_r, ocfg.grid_step);

    let collect_top_decile = |res: &RoleOracleResult, use_sent: bool| -> Vec<[f32; 2]> {
        if res.all_spots.is_empty() {
            return Vec::new();
        }
        let mut vals: Vec<f32> = res
            .all_spots
            .iter()
            .map(|s| if use_sent { s.score_sent } else { s.score_ai })
            .filter(|&v| v > 0.0)
            .collect();
        if vals.is_empty() {
            return Vec::new();
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let thr_idx = ((vals.len() as f32 * 0.90).floor() as usize).min(vals.len() - 1);
        let thr = vals[thr_idx];
        res.all_spots
            .iter()
            .filter(|s| (if use_sent { s.score_sent } else { s.score_ai }) >= thr)
            .map(|s| [s.x, s.y])
            .collect()
    };

    let mut top_dart_ai = collect_top_decile(dart_trip, false);
    top_dart_ai.extend(collect_top_decile(dart_jugg, false));
    top_dart_ai.extend(collect_top_decile(dart_smfc, false));
    let top_ace_ai = collect_top_decile(ace_ods, false);

    let mut top_dart_sent = collect_top_decile(dart_trip, true);
    top_dart_sent.extend(collect_top_decile(dart_jugg, true));
    top_dart_sent.extend(collect_top_decile(dart_smfc, true));
    let top_ace_sent = collect_top_decile(ace_ods, true);

    let dart_block_r = farm_r + dart_r;
    let dart_block_r2 = dart_block_r * dart_block_r;
    let ace_block_r = farm_r + ace_r;
    let ace_block_r2 = ace_block_r * ace_block_r;

    let pack_d = 2.0 * farm_r + 2.0;
    let mut ring_dirs = [[0.0_f32; 2]; 12];
    for i in 0..12 {
        let ang = (i as f32) * (TAU / 12.0);
        ring_dirs[i] = [ang.cos() * pack_d, ang.sin() * pack_d];
    }

    let mut hug_dirs = [[0.0_f32; 2]; 8];
    for i in 0..8 {
        let ang = (i as f32) * (TAU / 8.0);
        hug_dirs[i] = [ang.cos(), ang.sin()];
    }

    let step = ocfg.grid_step.max(2.0);
    let norm_dart_cap = ((std::f32::consts::PI * dart_block_r2) / (step * step) * 0.45).max(3.0);
    let norm_ace_cap = ((std::f32::consts::PI * ace_block_r2) / (step * step) * 0.35).max(2.0);

    let non_interference = |fx: f32, fy: f32, top_d: &[[f32; 2]], top_a: &[[f32; 2]]| -> f32 {
        let mut d_hits = 0usize;
        for &[dx0, dy0] in top_d {
            let dx = dx0 - fx;
            let dy = dy0 - fy;
            if dx * dx + dy * dy <= dart_block_r2 {
                d_hits += 1;
            }
        }
        let mut a_hits = 0usize;
        for &[ax0, ay0] in top_a {
            let dx = ax0 - fx;
            let dy = ay0 - fy;
            if dx * dx + dy * dy <= ace_block_r2 {
                a_hits += 1;
            }
        }
        let dart_pen = (d_hits as f32 / norm_dart_cap).clamp(0.0, 1.0);
        let ace_pen = (a_hits as f32 / norm_ace_cap).clamp(0.0, 1.0);
        (1.0 - (0.75 * dart_pen + 0.25 * ace_pen)).clamp(0.0, 1.0)
    };

    let spots: Vec<PlacementSpot> = coords
        .par_iter()
        .map(|&[fx, fy]| {
            let ni_ai = non_interference(fx, fy, &top_dart_ai, &top_ace_ai);
            let ni_sent = non_interference(fx, fy, &top_dart_sent, &top_ace_sent);

            let mut valid_neighbors = 0usize;
            for &[ox, oy] in &ring_dirs {
                if map.can_place_static(fx + ox, fy + oy, farm_r) {
                    valid_neighbors += 1;
                }
            }
            let neighbor_density = valid_neighbors as f32 / 12.0;

            let mut blocked_probes = 0usize;
            for &[dx, dy] in &hug_dirs {
                if !map.can_place_static(fx + dx * 12.0, fy + dy * 12.0, farm_r) {
                    blocked_probes += 1;
                }
            }
            let wall_hug = match blocked_probes {
                0 => 0.20,
                1 => 0.55,
                2..=5 => 1.0,
                6 => 0.75,
                _ => 0.45,
            };

            let pack_term = 0.65 * neighbor_density + 0.35 * wall_hug;
            let score_ai = 100.0 * (0.60 * ni_ai + 0.40 * pack_term);
            let score_sent = 100.0 * (0.60 * ni_sent + 0.40 * pack_term);
            let score_total = 0.5 * (score_ai + score_sent);

            PlacementSpot {
                x: fx,
                y: fy,
                score_ai,
                score_sent,
                score_total,
                percentile: 0.0,
            }
        })
        .collect();

    finalize_role_spots("farm_pack", spots, ocfg.top_k, ocfg.min_dist_px, t0.elapsed().as_secs_f64())
}

/// Computes the complete map-agnostic micro-aware offline placement oracle across all 5 DFA roles.
pub fn compute_placement_oracle(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    ocfg: &PlacementOracleConfig,
) -> PlacementOracleReport {
    let t_all = Instant::now();
    let (dart_trip, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartTrip, "dart_trip", ocfg);
    let (dart_jugg, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartJugg, "dart_jugg", ocfg);
    let (dart_smfc, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartSmfc, "dart_smfc", ocfg);
    let (ace_ods, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::AceOds, "ace_ods", ocfg);
    let farm_pack = evaluate_farm_pack(cfg, map, &dart_trip, &dart_jugg, &dart_smfc, &ace_ods, ocfg);

    PlacementOracleReport {
        map_name: map.name.clone(),
        map_slug: map.slug.clone(),
        grid_step: ocfg.grid_step,
        min_dist_px: ocfg.min_dist_px,
        elapsed_s: t_all.elapsed().as_secs_f64(),
        dart_trip,
        dart_jugg,
        dart_smfc,
        ace_ods,
        farm_pack,
    }
}

/// Key quantization for matching `(x, y)` grid spots cleanly without floating-point hash issues.
#[inline]
fn xy_key(x: f32, y: f32) -> (i32, i32) {
    ((x * 4.0).round() as i32, (y * 4.0).round() as i32)
}

/// Greedily adds up to `quota` spots from `ranked` respecting `min_dist_px` against `selected`.
fn add_nms_spots(
    selected: &mut Vec<[f32; 2]>,
    ranked: &[PlacementSpot],
    quota: usize,
    total_cap: usize,
    min_dist_px: f32,
) {
    let min_d2 = min_dist_px * min_dist_px;
    let mut added = 0usize;
    let mut order: Vec<usize> = (0..ranked.len()).collect();
    order.sort_by(|&a, &b| {
        ranked[b]
            .score_total
            .total_cmp(&ranked[a].score_total)
            .then_with(|| ranked[b].score_ai.total_cmp(&ranked[a].score_ai))
            .then_with(|| ranked[a].x.total_cmp(&ranked[b].x))
            .then_with(|| ranked[a].y.total_cmp(&ranked[b].y))
    });
    for idx in order {
        if added >= quota || selected.len() >= total_cap {
            break;
        }
        let s = ranked[idx];
        let ok = selected.iter().all(|p| {
            let dx = s.x - p[0];
            let dy = s.y - p[1];
            dx * dx + dy * dy >= min_d2
        });
        if ok {
            selected.push([s.x, s.y]);
            added += 1;
        }
    }
}

/// Fills remaining slots up to `total_cap` via spatial farthest-point sampling (FPS) across all
/// statically legal spots on the map, guaranteeing broad coverage (including offset Ace micro pads!).
fn fill_farthest_point_coverage(
    selected: &mut Vec<[f32; 2]>,
    all_legal: &[[f32; 2]],
    total_cap: usize,
) {
    if all_legal.is_empty() || selected.len() >= total_cap {
        return;
    }
    let n = all_legal.len();
    let mut min_d2 = vec![f32::INFINITY; n];
    if selected.is_empty() {
        selected.push(all_legal[0]);
    }
    for &[sx, sy] in selected.iter() {
        for (i, &[ax, ay]) in all_legal.iter().enumerate() {
            let dx = ax - sx;
            let dy = ay - sy;
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
        }
    }
    while selected.len() < total_cap {
        let mut best_i = None;
        let mut best_d2 = 1e-3_f32; // Must not duplicate an already-selected point
        for (i, &d2) in min_d2.iter().enumerate() {
            if d2 > best_d2 {
                best_d2 = d2;
                best_i = Some(i);
            }
        }
        let Some(bi) = best_i else {
            break;
        };
        let pt = all_legal[bi];
        selected.push(pt);
        for (i, &[ax, ay]) in all_legal.iter().enumerate() {
            let dx = ax - pt[0];
            let dy = ay - pt[1];
            let d2 = dx * dx + dy * dy;
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
        }
    }
}

/// Looks up neutral geometric features `[dist_track, cov55, cov132, straight, bend, ai_frac, sent_frac, clearance]`
/// for `(x, y)` directly from the map's precomputed `SpatialGrid` + fast LUTs.
#[inline]
fn geom_feats_at_xy(map: &BattleMap, x: f32, y: f32) -> [f32; 8] {
    let sg = &map.spatial_grid;
    let gx = ((x * sg.inv_cell_w) as isize).clamp(0, crate::map::SPATIAL_W as isize - 1) as usize;
    let gy = ((y * sg.inv_cell_h) as isize).clamp(0, crate::map::SPATIAL_H as isize - 1) as usize;
    let cf = sg.cell_feats[gy * crate::map::SPATIAL_W + gx];
    // cf layout: [valid_dart, x_norm, y_norm, dist_track, cov55, cov132, straight, bend, ai_frac, clearance, sent_frac]
    let dist_track = (map.dist_to_track_fast(x, y) / 160.0).clamp(0.0, 1.0);
    [
        dist_track,
        cf[4],  // cov55
        cf[5],  // cov132
        cf[6],  // straight
        cf[7],  // bend
        cf[8],  // ai_frac
        cf[10], // sent_frac
        cf[9],  // clearance
    ]
}

/// Builds the broad map-agnostic Option A V5 placement candidate pool `(3, K, 15)` + `(3, K, 2)`
/// with default `PlacementOracleConfig` (`grid_step=8.0, min_dist_px=20.0`).
pub fn build_v5_oracle_candidates(
    map: &Arc<BattleMap>,
    cfg: &Arc<GameConfig>,
    k_per_kind: usize,
) -> V5OracleCandidates {
    let ocfg = PlacementOracleConfig {
        grid_step: 8.0,
        top_k: k_per_kind.max(64),
        min_dist_px: 20.0,
    };
    build_v5_oracle_candidates_with_config(map, cfg, &ocfg, k_per_kind)
}

/// Builds the broad map-agnostic Option A V5 placement candidate pool with custom oracle config.
/// Works across all 66 maps (including tiny-land maps like `shipwreck`, zero-padding unused slots).
pub fn build_v5_oracle_candidates_with_config(
    map: &Arc<BattleMap>,
    cfg: &Arc<GameConfig>,
    ocfg: &PlacementOracleConfig,
    k_per_kind: usize,
) -> V5OracleCandidates {
    let t0 = Instant::now();
    let k = k_per_kind.max(1);

    let (dart_trip, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartTrip, "dart_trip", ocfg);
    let (dart_jugg, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartJugg, "dart_jugg", ocfg);
    let (dart_smfc, _) = evaluate_combat_role_detailed(cfg, map, CombatRole::DartSmfc, "dart_smfc", ocfg);
    let (ace_ods, ace_passive_raw) = evaluate_combat_role_detailed(cfg, map, CombatRole::AceOds, "ace_ods", ocfg);
    let farm_pack = evaluate_farm_pack(cfg, map, &dart_trip, &dart_jugg, &dart_smfc, &ace_ods, ocfg);

    let ace_passive = finalize_role_spots("ace_ods_passive", ace_passive_raw, k, ocfg.min_dist_px, 0.0);

    // Collect all legal spots for each kind (if tiny map has < K spots on grid_step, fall back to 4px lattice!)
    let get_legal_pool = |radius: f32| -> Vec<[f32; 2]> {
        let pts = collect_legal_spots(map, radius, ocfg.grid_step);
        if pts.len() < k && ocfg.grid_step > 4.0 {
            collect_legal_spots(map, radius, 4.0)
        } else {
            pts
        }
    };
    let all_dart_legal = get_legal_pool(cfg.towers.dart_monkey.footprint_radius);
    let all_farm_legal = get_legal_pool(cfg.towers.banana_farm.footprint_radius);
    let all_ace_legal = get_legal_pool(cfg.towers.monkey_ace.footprint_radius);

    // 1. Dart (kind = 0): diverse NMS union of micro-scored dart_trip + dart_jugg + dart_smfc + FPS coverage
    let mut dart_pts: Vec<[f32; 2]> = Vec::with_capacity(k);
    let q_trip = (k * 28 / 100).max(1);
    let q_jugg = (k * 28 / 100).max(1);
    let q_smfc = (k * 20 / 100).max(1);
    add_nms_spots(&mut dart_pts, &dart_trip.all_spots, q_trip, k, 18.0);
    add_nms_spots(&mut dart_pts, &dart_jugg.all_spots, q_jugg, k, 16.0);
    add_nms_spots(&mut dart_pts, &dart_smfc.all_spots, q_smfc, k, 16.0);
    fill_farthest_point_coverage(&mut dart_pts, &all_dart_legal, k);

    // 2. Farm (kind = 1): diverse NMS farm_pack + FPS coverage
    let mut farm_pts: Vec<[f32; 2]> = Vec::with_capacity(k);
    let q_farm = (k * 65 / 100).max(1);
    add_nms_spots(&mut farm_pts, &farm_pack.all_spots, q_farm, k, 20.0);
    fill_farthest_point_coverage(&mut farm_pts, &all_farm_legal, k);

    // 3. Ace (kind = 2): diverse NMS union of micro-scored ace_ods + passive ace_ods + FPS coverage
    let mut ace_pts: Vec<[f32; 2]> = Vec::with_capacity(k);
    let q_ace_micro = (k * 45 / 100).max(1);
    let q_ace_pass = (k * 20 / 100).max(1);
    add_nms_spots(&mut ace_pts, &ace_ods.all_spots, q_ace_micro, k, 18.0);
    add_nms_spots(&mut ace_pts, &ace_passive.all_spots, q_ace_pass, k, 16.0);
    fill_farthest_point_coverage(&mut ace_pts, &all_ace_legal, k);

    // Build lookup maps for fast normalized score & percentile enrichment
    let index_role = |res: &RoleOracleResult| -> (HashMap<(i32, i32), PlacementSpot>, f32) {
        let mut hm = HashMap::with_capacity(res.all_spots.len());
        let mut max_s = 1.0_f32;
        for &s in &res.all_spots {
            if s.score_total > max_s {
                max_s = s.score_total;
            }
            hm.insert(xy_key(s.x, s.y), s);
        }
        (hm, max_s)
    };
    let (hm_trip, max_trip) = index_role(&dart_trip);
    let (hm_jugg, max_jugg) = index_role(&dart_jugg);
    let (hm_smfc, max_smfc) = index_role(&dart_smfc);
    let (hm_farm, max_farm) = index_role(&farm_pack);
    let (hm_ace, max_ace) = index_role(&ace_ods);

    let inv_w = 1.0 / map.width.max(1.0);
    let inv_h = 1.0 / map.height.max(1.0);

    let mut cand_feats = [
        vec![[0.0_f32; V5_ORACLE_FEAT_DIM]; k],
        vec![[0.0_f32; V5_ORACLE_FEAT_DIM]; k],
        vec![[0.0_f32; V5_ORACLE_FEAT_DIM]; k],
    ];
    let mut cand_xy = [
        vec![[0.0_f32; 2]; k],
        vec![[0.0_f32; 2]; k],
        vec![[0.0_f32; 2]; k],
    ];
    let mut static_valid_bits = [[0u64; 2]; 3];

    let lookup_nearest = |hm: &HashMap<(i32, i32), PlacementSpot>, all: &[PlacementSpot], x: f32, y: f32| -> Option<PlacementSpot> {
        if let Some(&s) = hm.get(&xy_key(x, y)) {
            return Some(s);
        }
        all.iter()
            .min_by(|a, b| {
                let da = (a.x - x) * (a.x - x) + (a.y - y) * (a.y - y);
                let db = (b.x - x) * (b.x - x) + (b.y - y) * (b.y - y);
                da.total_cmp(&db)
            })
            .copied()
    };

    // Populate Dart (0), Farm (1), Ace (2)
    for (i, &[x, y]) in dart_pts.iter().enumerate().take(k) {
        let mut s_ai = 0.0_f32;
        let mut s_sent = 0.0_f32;
        let mut s_tot = 0.0_f32;
        let mut pct = 0.0_f32;
        for (hm, all, norm) in [
            (&hm_trip, &dart_trip.all_spots, max_trip),
            (&hm_jugg, &dart_jugg.all_spots, max_jugg),
            (&hm_smfc, &dart_smfc.all_spots, max_smfc),
        ] {
            if let Some(sp) = lookup_nearest(hm, all, x, y) {
                let inv = 1.0 / norm;
                s_ai = s_ai.max(sp.score_ai * inv);
                s_sent = s_sent.max(sp.score_sent * inv);
                s_tot = s_tot.max(sp.score_total * inv);
                pct = pct.max(sp.percentile);
            }
        }
        let g = geom_feats_at_xy(map, x, y);
        cand_xy[0][i] = [x, y];
        cand_feats[0][i] = [
            1.0,
            (x * inv_w).clamp(0.0, 1.0),
            (y * inv_h).clamp(0.0, 1.0),
            s_ai.clamp(0.0, 2.0),
            s_sent.clamp(0.0, 2.0),
            s_tot.clamp(0.0, 2.0),
            pct.clamp(0.0, 1.0),
            g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7],
        ];
        if i < 128 {
            static_valid_bits[0][i >> 6] |= 1u64 << (i & 63);
        }
    }

    for (i, &[x, y]) in farm_pts.iter().enumerate().take(k) {
        let (s_ai, s_sent, s_tot, pct) = if let Some(sp) = lookup_nearest(&hm_farm, &farm_pack.all_spots, x, y) {
            let inv = 1.0 / max_farm;
            (sp.score_ai * inv, sp.score_sent * inv, sp.score_total * inv, sp.percentile)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let g = geom_feats_at_xy(map, x, y);
        cand_xy[1][i] = [x, y];
        cand_feats[1][i] = [
            1.0,
            (x * inv_w).clamp(0.0, 1.0),
            (y * inv_h).clamp(0.0, 1.0),
            s_ai.clamp(0.0, 2.0),
            s_sent.clamp(0.0, 2.0),
            s_tot.clamp(0.0, 2.0),
            pct.clamp(0.0, 1.0),
            g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7],
        ];
        if i < 128 {
            static_valid_bits[1][i >> 6] |= 1u64 << (i & 63);
        }
    }

    for (i, &[x, y]) in ace_pts.iter().enumerate().take(k) {
        let (s_ai, s_sent, s_tot, pct) = if let Some(sp) = lookup_nearest(&hm_ace, &ace_ods.all_spots, x, y) {
            let inv = 1.0 / max_ace;
            (sp.score_ai * inv, sp.score_sent * inv, sp.score_total * inv, sp.percentile)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        let g = geom_feats_at_xy(map, x, y);
        cand_xy[2][i] = [x, y];
        cand_feats[2][i] = [
            1.0,
            (x * inv_w).clamp(0.0, 1.0),
            (y * inv_h).clamp(0.0, 1.0),
            s_ai.clamp(0.0, 2.0),
            s_sent.clamp(0.0, 2.0),
            s_tot.clamp(0.0, 2.0),
            pct.clamp(0.0, 1.0),
            g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7],
        ];
        if i < 128 {
            static_valid_bits[2][i >> 6] |= 1u64 << (i & 63);
        }
    }

    V5OracleCandidates {
        map_slug: map.slug.clone(),
        k_per_kind: k,
        cand_feats,
        cand_xy,
        static_valid_bits,
        elapsed_s: t0.elapsed().as_secs_f64(),
    }
}
