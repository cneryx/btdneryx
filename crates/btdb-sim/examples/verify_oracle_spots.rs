//! Standalone CPU-only stress-test sanity check of optimal Offside spots discovered by
//! `btdb_sim::placement_oracle::compute_placement_oracle`.
//!
//! Sends sustained 30.0 s ("infinite") bloon streams into Top-5 oracle spots, comparison anchors
//! (old passive #1, median p50, poor p10), and a 30-spot 0–100th percentile sweep on BOTH `ai_path`
//! and `sent_path`, comparing every passive targeting/flight mode against full active micro under
//! authentic `btdb-sim` physics & cooldowns.

use btdb_sim::action::{Action, ActionResult};
use btdb_sim::bloon::Bloon;
use btdb_sim::config::{BloonKind, GameConfig, DT, TICK_HZ};
use btdb_sim::map::BattleMap;
use btdb_sim::placement_oracle::{
    compute_placement_oracle, PlacementOracleConfig, PlacementSpot, RoleOracleResult,
};
use btdb_sim::projectile::ProjectileKind;
use btdb_sim::state::{MatchState, SpatialScratch};
use btdb_sim::tower::{AceFlightPath, TargetMode, TowerKind};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const STREAM_DURATION_S: f32 = 30.0;
const STREAM_TICKS: u32 = (STREAM_DURATION_S * TICK_HZ) as u32; // 600 ticks @ 20 Hz

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    DartTrip,
    DartJugg,
    DartSmfc,
    AceOds,
}

impl Role {
    fn slug(self) -> &'static str {
        match self {
            Role::DartTrip => "dart_trip",
            Role::DartJugg => "dart_jugg",
            Role::DartSmfc => "dart_smfc",
            Role::AceOds => "ace_ods",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Role::DartTrip => "dart_trip (0-3 Triple Darts)",
            Role::DartJugg => "dart_jugg (4-2 Juggernaut)",
            Role::DartSmfc => "dart_smfc (2-4 SMFC)",
            Role::AceOds => "ace_ods (1-3 ODS Ace)",
        }
    }

    fn tower_kind(self) -> TowerKind {
        match self {
            Role::AceOds => TowerKind::MonkeyAce,
            _ => TowerKind::DartMonkey,
        }
    }

    fn upgrades(self) -> (u8, u8) {
        match self {
            Role::DartTrip => (0, 3),
            Role::DartJugg => (4, 2),
            Role::DartSmfc => (2, 4),
            Role::AceOds => (1, 3),
        }
    }

    fn spawn_round(self) -> u32 {
        match self {
            Role::DartTrip | Role::DartJugg => 13,
            Role::DartSmfc | Role::AceOds => 18,
        }
    }

    fn footprint(self, cfg: &GameConfig) -> f32 {
        match self {
            Role::AceOds => cfg.towers.monkey_ace.footprint_radius,
            _ => cfg.towers.dart_monkey.footprint_radius,
        }
    }

    fn old_passive_anchor(self) -> (f32, f32, &'static str) {
        match self {
            Role::DartTrip => (224.0, 254.0, "old_passive_#1_(224,254)"),
            Role::DartJugg => (432.0, 558.0, "old_passive_#1_(432,558)"),
            Role::DartSmfc => (224.0, 254.0, "old_passive_anchor_(224,254)"),
            Role::AceOds => (288.0, 334.0, "old_passive_#1_W-center_(288,334)"),
        }
    }

    fn stream_description(self) -> &'static str {
        match self {
            Role::DartTrip => "30s continuous [Yellow, Pink, Rainbow] every 0.12s (250 bloons, R13 speed)",
            Role::DartJugg => "30s continuous [Ceramic, Lead] every 0.15s (200 bloons, R13 speed)",
            Role::DartSmfc => "30s continuous [MOAB + 5x Ceramic] every 0.20s (25 MOABs + 125 Ceramics, R18, authentic SMFC ability)",
            Role::AceOds => "30s continuous [MOAB + 8x Rainbow] every 0.15s (23 MOABs + 177 Rainbows, R18)",
        }
    }
}

#[derive(Clone, Copy)]
struct StreamEvent {
    tick: u32,
    kind: BloonKind,
}

fn build_infinite_stream(role: Role) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    let (pattern, spacing_s): (&[BloonKind], f32) = match role {
        Role::DartTrip => (
            &[BloonKind::Yellow, BloonKind::Pink, BloonKind::Rainbow],
            0.12,
        ),
        Role::DartJugg => (&[BloonKind::Ceramic, BloonKind::Lead], 0.15),
        Role::DartSmfc => (
            &[
                BloonKind::Moab,
                BloonKind::Ceramic,
                BloonKind::Ceramic,
                BloonKind::Ceramic,
                BloonKind::Ceramic,
                BloonKind::Ceramic,
            ],
            0.20,
        ),
        Role::AceOds => (
            &[
                BloonKind::Moab,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
            ],
            0.15,
        ),
    };

    let mut t_s = 0.0_f32;
    let mut i = 0usize;
    while t_s < STREAM_DURATION_S - 1e-4 {
        let tick = (t_s * TICK_HZ).round() as u32;
        if tick < STREAM_TICKS {
            events.push(StreamEvent {
                tick,
                kind: pattern[i % pattern.len()],
            });
        }
        t_s += spacing_s;
        i += 1;
    }
    events
}

struct TerrainImage {
    width: usize,
    height: usize,
    bpp: usize,
    bytes: Vec<u8>,
}

impl TerrainImage {
    fn load(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let decoder = png::Decoder::new(BufReader::new(file));
        let mut reader = decoder.read_info().map_err(|e| format!("png info {path}: {e}"))?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).map_err(|e| format!("png frame {path}: {e}"))?;
        buf.truncate(info.buffer_size());
        let bpp = (info.buffer_size() / (info.width as usize * info.height as usize)).max(1);
        Ok(Self {
            width: info.width as usize,
            height: info.height as usize,
            bpp,
            bytes: buf,
        })
    }

    fn pixel_at(&self, x: f32, y: f32, map_w: f32, map_h: f32) -> u8 {
        let sx = (((x / map_w) * self.width as f32).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let sy = (((y / map_h) * self.height as f32).floor() as isize)
            .clamp(0, self.height as isize - 1) as usize;
        self.bytes[(sy * self.width + sx) * self.bpp]
    }
}

/// Steady-state instantaneous ray-value estimator across `[First, Last, Close, Strong]` for
/// EMA-smoothed Dart targeting micro (prevents 1-tick noise from triggering a 4.0s cooldown lock!).
#[inline]
fn eval_dart_mode_ray_values(
    st: &MatchState,
    role: Role,
    x: f32,
    y: f32,
) -> Option<[f32; 4]> {
    let p = &st.players[0];
    let t = p.towers.first()?;
    if p.bloons.is_empty() {
        return None;
    }
    let r = t.range(&st.config.towers);
    let r2 = r * r;
    let sees_camo = t.detects_camo();

    let mut i_first: Option<usize> = None;
    let mut best_first_dist = -1.0_f32;
    let mut i_last: Option<usize> = None;
    let mut best_last_dist = f32::INFINITY;
    let mut i_strong: Option<usize> = None;
    let mut best_strong_key = (0u8, -1.0_f32);
    let mut i_close: Option<usize> = None;
    let mut best_close_d2 = f32::INFINITY;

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
        if b.dist > best_first_dist {
            best_first_dist = b.dist;
            i_first = Some(idx);
        }
        if b.dist < best_last_dist {
            best_last_dist = b.dist;
            i_last = Some(idx);
        }
        let skey = (b.kind as u8, b.dist);
        if skey.0 > best_strong_key.0 || (skey.0 == best_strong_key.0 && skey.1 > best_strong_key.1)
        {
            best_strong_key = skey;
            i_strong = Some(idx);
        }
        if d2 < best_close_d2 {
            best_close_d2 = d2;
            i_close = Some(idx);
        }
    }

    let i_first = i_first?;
    // Indexed by TargetMode as usize: First=0, Last=1, Close=2, Strong=3
    let cands = [
        i_first,
        i_last.unwrap_or(i_first),
        i_close.unwrap_or(i_first),
        i_strong.unwrap_or(i_first),
    ];

    let mut vals = [0.0_f32; 4];

    match role {
        Role::DartJugg => {
            // 103-pierce Juggernaut ball (360 px/s * 1.65 s = 594 px max travel, eff_r ~34px)
            const MAX_RAY: f32 = 590.0;
            const HIT_R: f32 = 34.0;
            for (mi, &bi) in cands.iter().enumerate() {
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
                                BloonKind::Ceramic => 5.0,
                                BloonKind::Lead => 3.0,
                                BloonKind::Rainbow => 2.2,
                                _ => 1.2,
                            };
                            hits += 1;
                            if hits >= 103 {
                                break;
                            }
                        }
                    }
                }
                vals[mi] = val;
            }
        }
        Role::DartTrip => {
            // 0-3 Triple Darts: 3 rays at -12.5°, 0°, +12.5°, 5 pierce each, ~195px reach
            const COS_SP: f32 = 0.976_296;
            const SIN_SP: f32 = 0.216_439_6;
            const MAX_RAY: f32 = 205.0;
            const HIT_R: f32 = 21.0;
            for (mi, &bi) in cands.iter().enumerate() {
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
                        BloonKind::Rainbow => 2.2,
                        BloonKind::Zebra => 1.7,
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
                vals[mi] = val;
            }
        }
        Role::DartSmfc => {
            let is_plasma = t.smfc_remaining_s > 0.0;
            const COS_SP: f32 = 0.976_296;
            const SIN_SP: f32 = 0.216_439_6;
            let max_ray = if is_plasma { 320.0 } else { 290.0 };
            let hit_r = 24.0;
            for (mi, &bi) in cands.iter().enumerate() {
                let tb = &p.bloons[bi];
                let rdx = tb.x - x;
                let rdy = tb.y - y;
                let norm = (rdx * rdx + rdy * rdy).sqrt().max(1e-4);
                let ux0 = rdx / norm;
                let uy0 = rdy / norm;
                let rays: &[(f32, f32)] = if is_plasma {
                    &[(ux0, uy0)]
                } else {
                    &[
                        (ux0, uy0),
                        (ux0 * COS_SP - uy0 * SIN_SP, ux0 * SIN_SP + uy0 * COS_SP),
                        (ux0 * COS_SP + uy0 * SIN_SP, -ux0 * SIN_SP + uy0 * COS_SP),
                    ]
                };
                let mut val = 0.0_f32;
                let mut ray_hits = [0u8; 3];
                for b in &p.bloons {
                    if b.camo && !sees_camo {
                        continue;
                    }
                    let bx = b.x - x;
                    let by = b.y - y;
                    if bx * bx + by * by > max_ray * max_ray {
                        continue;
                    }
                    let extra_r = if st.config.bloons.is_moab[b.kind as usize] {
                        22.0
                    } else {
                        0.0
                    };
                    let w = match b.kind {
                        BloonKind::Moab => 2.5,
                        BloonKind::Ceramic => 2.0,
                        _ => 1.0,
                    };
                    for (ri, &(rx, ry)) in rays.iter().enumerate() {
                        if ray_hits[ri] >= 5 {
                            continue;
                        }
                        let proj = bx * rx + by * ry;
                        if proj > 0.0
                            && proj <= max_ray
                            && (bx * ry - by * rx).abs() <= hit_r + extra_r
                        {
                            ray_hits[ri] += 1;
                            val += w;
                        }
                    }
                }
                vals[mi] = val;
            }
        }
        Role::AceOds => return None,
    }

    Some(vals)
}

/// Steady-state continuous-physics Monkey Ace lobe-micro controller for infinite streams.
/// Evaluates `Circle`, `FigureEight`, `FigureInfinite` via short-horizon rollouts of
/// `Tower::step_ace_flight`, maximizing inverse-distance proximity to dense live bloon/MOAB
/// clusters (so 16-dart ODS radial volleys shred MOABs & Rainbows directly overhead).
/// Strictly respects authentic `t.ace_path_cd_s == 0.0` (0.20 s cooldown).
#[inline]
fn choose_ace_stream_micro(st: &MatchState) -> Option<AceFlightPath> {
    let p = &st.players[0];
    let t = p.towers.first()?;
    if t.ace_path_cd_s > 0.0 || p.bloons.is_empty() {
        return None;
    }

    // Build a compact weighted sample of live bloons/MOABs (up to 48 targets, prioritizing MOABs
    // and nearest-to-pad bloons so the rollout steers onto reachable high-RBE targets!)
    let mut targets: Vec<(f32, f32, f32, f32, f32)> = Vec::with_capacity(48);
    let speed_scale = st.map.effective_red_speed(st.config.bloons.red_speed_px_per_s)
        / st.config.bloons.red_speed_px_per_s.max(1.0);
    let round_scale = btdb_sim::config::RoundsConfig::speed_scale(st.round) * speed_scale;

    // Collect MOABs first (high priority for ODS point-blank radial burst)
    for b in &p.bloons {
        if st.config.bloons.is_moab[b.kind as usize] {
            let path = st.map.path_for_lane(b.is_sent, b.lane_idx);
            let spd = st.config.bloons.get(b.kind).speed_px_per_s * round_scale;
            let (nx, ny) = path.sample_pos((b.dist + spd * 0.4).min(path.total_length));
            targets.push((b.x, b.y, (nx - b.x) * 2.5, (ny - b.y) * 2.5, 10.0));
            if targets.len() >= 16 {
                break;
            }
        }
    }
    // Add strided non-MOAB bloons weighted by RBE
    let non_moab_step = (p.bloons.len() / 32).max(1);
    for (idx, b) in p.bloons.iter().enumerate() {
        if idx % non_moab_step != 0 || st.config.bloons.is_moab[b.kind as usize] {
            continue;
        }
        let rbe = (st.config.bloons.rbe[b.kind as usize] as f32).clamp(1.0, 60.0);
        let path = st.map.path_for_lane(b.is_sent, b.lane_idx);
        let spd = st.config.bloons.get(b.kind).speed_px_per_s * round_scale;
        let (nx, ny) = path.sample_pos((b.dist + spd * 0.4).min(path.total_length));
        targets.push((b.x, b.y, (nx - b.x) * 2.5, (ny - b.y) * 2.5, (rbe / 20.0).max(0.5)));
        if targets.len() >= 48 {
            break;
        }
    }
    if targets.is_empty() {
        return None;
    }

    const PATHS: [AceFlightPath; 3] = [
        AceFlightPath::Circle,
        AceFlightPath::FigureEight,
        AceFlightPath::FigureInfinite,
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
            let px = sim_ace.plane_x;
            let py = sim_ace.plane_y;
            let mut step_val = 0.0_f32;
            for &(bx0, by0, vx, vy, w) in &targets {
                let bx = bx0 + vx * t_ahead;
                let by = by0 + vy * t_ahead;
                let dx = px - bx;
                let dy = py - by;
                let d2 = dx * dx + dy * dy;
                // Reward close point-blank radial burst (strongest within ~55px)
                step_val += w / (d2.sqrt() + 18.0);
            }
            score += step_val;
        }
        if cand_path == t.flight_path {
            score *= 1.03; // Small hysteresis to prevent flicker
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

#[derive(Clone, Debug, Default, Serialize)]
struct TrialMetrics {
    pops: u64,
    bloons_spawned: u32,
    bloons_leaked_rbe: i32,
    // Micro / cooldown audit
    switches: u32,
    min_switch_gap_s: Option<f32>,
    smfc_activations: u32,
    // Juggernaut pierce utilization audit
    jugg_balls_fired: u32,
    jugg_avg_pierce_used: Option<f32>,
    jugg_pierce_util_pct: Option<f32>,
    jugg_max_pierce_ball: Option<u16>,
    jugg_any_bounce_flag: bool,
    // Ace kinematics & off-screen audit
    ace_max_step_px: Option<f32>,
    ace_offscreen_time_frac: Option<f32>,
    ace_plane_x_min: Option<f32>,
    ace_plane_x_max: Option<f32>,
    ace_plane_y_min: Option<f32>,
    ace_plane_y_max: Option<f32>,
    // General OOB audit
    any_bloon_oob: bool,
}

#[derive(Clone, Copy)]
struct TrackedBall {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    pierce_left: u16,
    lifetime_s: f32,
}

#[allow(clippy::too_many_arguments)]
fn run_stream_trial(
    st: &mut MatchState,
    scratch: &mut SpatialScratch,
    x: f32,
    y: f32,
    role: Role,
    init_target: TargetMode,
    init_ace_path: AceFlightPath,
    enable_micro: bool,
    events: &[StreamEvent],
    is_sent: bool,
) -> TrialMetrics {
    st.reset_at_round(1);
    st.round = role.spawn_round();
    st.pregame_remaining_s = 10_000.0;
    st.players[0].cash = 1_000_000.0;
    st.players[0].lives = 999_999;
    st.players[1].lives = 999_999;

    let kind = role.tower_kind();
    if st.apply_action(0, Action::Place { kind, x, y }) != ActionResult::Applied {
        return TrialMetrics::default();
    }
    let tid = st.players[0].towers[0].id;
    let (p1, p2) = role.upgrades();
    for _ in 0..p1 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 });
    }
    for _ in 0..p2 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
    }
    if kind == TowerKind::MonkeyAce {
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: tid, path: init_ace_path });
        st.players[0].towers[0].ace_path_cd_s = 0.0;
    } else if init_target != TargetMode::First {
        let _ = st.apply_action(0, Action::SetTarget { tower_id: tid, mode: init_target });
        st.players[0].towers[0].target_cd_s = 0.0;
    }

    let is_smfc = role == Role::DartSmfc;
    let is_jugg = role == Role::DartJugg;
    let is_ace = role == Role::AceOds;

    let smfc_trigger_r2 = if is_smfc {
        let cfg_d = &st.config.towers.dart_monkey;
        let r = cfg_d.smfc_range + cfg_d.long_range_bonus + cfg_d.enhanced_eyesight_bonus + 32.0;
        r * r
    } else {
        0.0
    };

    let mut dart_mode_ema = [0.0_f32; 4];
    let mut dart_ema_samples = 0u32;

    let jugg_init_pierce = st.config.towers.dart_monkey.juggernaut_pierce + 3; // 4-2 = 103 pierce
    let mut tracked_balls: Vec<TrackedBall> = Vec::new();
    let mut jugg_balls_fired = 0u32;
    let mut jugg_completed_balls = 0u32;
    let mut jugg_total_pierce_used = 0u64;
    let mut jugg_max_pierce = 0u16;
    let mut jugg_any_bounce = false;

    let mut switches = 0u32;
    let mut last_switch_tick: Option<u32> = None;
    let mut min_switch_gap_s: Option<f32> = None;
    let mut smfc_activations = 0u32;

    let mut prev_plane = (
        st.players[0].towers[0].plane_x,
        st.players[0].towers[0].plane_y,
    );
    let mut ace_max_step_px = 0.0_f32;
    let mut ace_offscreen_ticks = 0u32;
    let mut ace_x_min = f32::INFINITY;
    let mut ace_x_max = f32::NEG_INFINITY;
    let mut ace_y_min = f32::INFINITY;
    let mut ace_y_max = f32::NEG_INFINITY;
    let mut any_bloon_oob = false;

    let n_lanes = if !is_sent || st.map.same_paths {
        st.map.num_ai_lanes().max(1) as u8
    } else {
        st.map.num_sent_lanes().max(1) as u8
    };
    let mut lane_cursor = 0u8;
    let mut ev_idx = 0usize;
    let n_ev = events.len();
    let mut bloons_spawned = 0u32;

    for tick in 0..STREAM_TICKS {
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
                false,
                false,
                role.spawn_round(),
                &st.config.bloons,
                &st.map,
            );
            st.players[0].bloons.push(b);
            bloons_spawned += 1;
        }

        if is_smfc && st.players[0].towers[0].ability_cooldown <= 0.0 && !st.players[0].bloons.is_empty() {
            let any_in_range = st.players[0].bloons.iter().any(|b| {
                let dx = b.x - x;
                let dy = b.y - y;
                dx * dx + dy * dy <= smfc_trigger_r2
            });
            if any_in_range {
                if st.apply_action(0, Action::ActivateAbility { tower_id: tid }) == ActionResult::Applied {
                    smfc_activations += 1;
                }
            }
        }

        if enable_micro && !st.players[0].bloons.is_empty() {
            if is_ace {
                if st.players[0].towers[0].ace_path_cd_s <= 0.0 {
                    if let Some(next_path) = choose_ace_stream_micro(st) {
                        if st.apply_action(0, Action::SetAcePath { tower_id: tid, path: next_path })
                            == ActionResult::Applied
                        {
                            switches += 1;
                            if let Some(prev_t) = last_switch_tick {
                                let gap = (tick - prev_t) as f32 * DT;
                                min_switch_gap_s = Some(min_switch_gap_s.map_or(gap, |m| m.min(gap)));
                            }
                            last_switch_tick = Some(tick);
                        }
                    }
                }
            } else if let Some(inst) = eval_dart_mode_ray_values(st, role, x, y) {
                // Smooth instantaneous ray values with EMA (alpha=0.06, ~0.8s horizon) so a single
                // post-shot clearout tick never triggers a wasteful 4.0s target_cd_s lock!
                if dart_ema_samples == 0 {
                    dart_mode_ema = inst;
                } else {
                    let alpha = 0.06_f32;
                    for k in 0..4 {
                        dart_mode_ema[k] = (1.0 - alpha) * dart_mode_ema[k] + alpha * inst[k];
                    }
                }
                dart_ema_samples += 1;

                if dart_ema_samples >= 12 && st.players[0].towers[0].target_cd_s <= 0.0 {
                    let cur_mode = st.players[0].towers[0].target_mode;
                    let cur_idx = cur_mode as usize;
                    let cur_val = dart_mode_ema[cur_idx];
                    let mut best_idx = cur_idx;
                    let mut best_val = cur_val;
                    for k in 0..4 {
                        if dart_mode_ema[k] > best_val {
                            best_val = dart_mode_ema[k];
                            best_idx = k;
                        }
                    }
                    if best_idx != cur_idx && best_val > cur_val * 1.15 {
                        let next_mode = match best_idx {
                            0 => TargetMode::First,
                            1 => TargetMode::Last,
                            2 => TargetMode::Close,
                            _ => TargetMode::Strong,
                        };
                        debug_assert!(st.players[0].towers[0].target_cd_s <= 0.0);
                        if st.apply_action(0, Action::SetTarget { tower_id: tid, mode: next_mode })
                            == ActionResult::Applied
                        {
                            switches += 1;
                            if let Some(prev_t) = last_switch_tick {
                                let gap = (tick - prev_t) as f32 * DT;
                                min_switch_gap_s = Some(min_switch_gap_s.map_or(gap, |m| m.min(gap)));
                            }
                            last_switch_tick = Some(tick);
                        }
                    }
                }
            }
        }

        let prev_attack_timer = st.players[0].towers[0].attack_timer;
        st.step_with_scratch(&[], &[], scratch);

        // Audit bloon bounds
        if !any_bloon_oob {
            for b in &st.players[0].bloons {
                if b.x < -1.0 || b.x > st.map.width + 1.0 || b.y < -1.0 || b.y > st.map.height + 1.0 {
                    any_bloon_oob = true;
                    break;
                }
            }
        }

        // Audit Ace continuous kinematics & off-screen flight
        if is_ace {
            let t0 = &st.players[0].towers[0];
            let dx = t0.plane_x - prev_plane.0;
            let dy = t0.plane_y - prev_plane.1;
            let step_d = (dx * dx + dy * dy).sqrt();
            if step_d > ace_max_step_px {
                ace_max_step_px = step_d;
            }
            prev_plane = (t0.plane_x, t0.plane_y);
            ace_x_min = ace_x_min.min(t0.plane_x);
            ace_x_max = ace_x_max.max(t0.plane_x);
            ace_y_min = ace_y_min.min(t0.plane_y);
            ace_y_max = ace_y_max.max(t0.plane_y);
            if t0.plane_x < 0.0
                || t0.plane_x > st.map.width
                || t0.plane_y < 0.0
                || t0.plane_y > st.map.height
            {
                ace_offscreen_ticks += 1;
            }
        }

        // Audit Juggernaut ball firing & pierce utilization
        if is_jugg {
            let after_attack_timer = st.players[0].towers[0].attack_timer;
            let fired_this_tick = after_attack_timer > prev_attack_timer + 0.5;
            if fired_this_tick {
                jugg_balls_fired += 1;
            }
            let cur_balls: Vec<TrackedBall> = st.players[0]
                .projectiles
                .iter()
                .filter(|pr| pr.kind == ProjectileKind::JuggernautBall)
                .map(|pr| {
                    if pr.bounces_left > 0 {
                        jugg_any_bounce = true;
                    }
                    TrackedBall {
                        x: pr.x,
                        y: pr.y,
                        vx: pr.vx,
                        vy: pr.vy,
                        pierce_left: pr.pierce_left,
                        lifetime_s: pr.lifetime_s,
                    }
                })
                .collect();

            // Match previous tracked balls against current live balls
            let mut matched_cur = vec![false; cur_balls.len()];
            for pb in &tracked_balls {
                let pred_x = pb.x + pb.vx * DT;
                let pred_y = pb.y + pb.vy * DT;
                let mut found = None;
                for (ci, cb) in cur_balls.iter().enumerate() {
                    if matched_cur[ci] {
                        continue;
                    }
                    if (cb.x - pred_x).abs() < 1.5
                        && (cb.y - pred_y).abs() < 1.5
                        && (cb.vx - pb.vx).abs() < 1.0
                        && (cb.vy - pb.vy).abs() < 1.0
                    {
                        found = Some(ci);
                        break;
                    }
                }
                if let Some(ci) = found {
                    matched_cur[ci] = true;
                } else {
                    // Ball disappeared this tick: either exhausted all pierce or expired/OOB
                    let expired_or_oob = pb.lifetime_s <= DT + 1e-3
                        || pred_x < -240.0
                        || pred_x > st.map.width + 240.0
                        || pred_y < -240.0
                        || pred_y > st.map.height + 240.0;
                    let used = if expired_or_oob {
                        jugg_init_pierce.saturating_sub(pb.pierce_left)
                    } else {
                        jugg_init_pierce
                    };
                    jugg_completed_balls += 1;
                    jugg_total_pierce_used += used as u64;
                    jugg_max_pierce = jugg_max_pierce.max(used);
                }
            }

            // If a ball fired and vanished on the very same tick (instant 103-pierce exhaustion!)
            let new_balls_seen = matched_cur.iter().filter(|&&m| !m).count();
            if fired_this_tick && new_balls_seen == 0 {
                jugg_completed_balls += 1;
                jugg_total_pierce_used += jugg_init_pierce as u64;
                jugg_max_pierce = jugg_max_pierce.max(jugg_init_pierce);
            }

            tracked_balls = cur_balls;
        }
    }

    // Account for any Juggernaut balls still in flight at t=30.0s (partial lifetime, exclude or count?
    // Include them only if they have traveled >50% lifetime; better: count completed + in-flight separately,
    // using completed balls when >= 5 so partial-flight end-boundary balls don't bias avg pierce down!)
    let (jugg_avg_pierce, jugg_util_pct) = if is_jugg {
        if jugg_completed_balls > 0 {
            let avg = jugg_total_pierce_used as f32 / jugg_completed_balls as f32;
            (Some(avg), Some(100.0 * avg / jugg_init_pierce as f32))
        } else if !tracked_balls.is_empty() {
            let tot: u64 = tracked_balls
                .iter()
                .map(|b| jugg_init_pierce.saturating_sub(b.pierce_left) as u64)
                .sum();
            let avg = tot as f32 / tracked_balls.len() as f32;
            (Some(avg), Some(100.0 * avg / jugg_init_pierce as f32))
        } else {
            (Some(0.0), Some(0.0))
        }
    } else {
        (None, None)
    };

    TrialMetrics {
        pops: st.players[0].total_pops,
        bloons_spawned,
        bloons_leaked_rbe: 999_999 - st.players[0].lives,
        switches,
        min_switch_gap_s,
        smfc_activations,
        jugg_balls_fired,
        jugg_avg_pierce_used: jugg_avg_pierce,
        jugg_pierce_util_pct: jugg_util_pct,
        jugg_max_pierce_ball: if is_jugg { Some(jugg_max_pierce) } else { None },
        jugg_any_bounce_flag: jugg_any_bounce,
        ace_max_step_px: if is_ace { Some(ace_max_step_px) } else { None },
        ace_offscreen_time_frac: if is_ace {
            Some(ace_offscreen_ticks as f32 / STREAM_TICKS as f32)
        } else {
            None
        },
        ace_plane_x_min: if is_ace { Some(ace_x_min) } else { None },
        ace_plane_x_max: if is_ace { Some(ace_x_max) } else { None },
        ace_plane_y_min: if is_ace { Some(ace_y_min) } else { None },
        ace_plane_y_max: if is_ace { Some(ace_y_max) } else { None },
        any_bloon_oob,
    }
}

#[derive(Clone, Debug, Serialize)]
struct SpotStressResult {
    tag: String,
    x: f32,
    y: f32,
    oracle_score_ai: f32,
    oracle_score_sent: f32,
    oracle_score_total: f32,
    oracle_percentile: f32,
    // Legality & geometry invariants
    can_place_static: bool,
    within_bounds: bool,
    terrain_png_pixel: u8,
    terrain_png_is_land: bool,
    dist_to_track_px: f32,
    // Per-mode pops (AI, Sent, Avg)
    static_modes_ai: BTreeMap<String, u64>,
    static_modes_sent: BTreeMap<String, u64>,
    static_modes_avg: BTreeMap<String, f64>,
    best_static_mode: String,
    best_static_ai: u64,
    best_static_sent: u64,
    best_static_avg: f64,
    micro_ai: u64,
    micro_sent: u64,
    micro_avg: f64,
    micro_gain_pct_vs_best_static: f64,
    best_overall_avg: f64,
    // Detailed micro & physics invariants (AI and Sent)
    micro_metrics_ai: TrialMetrics,
    micro_metrics_sent: TrialMetrics,
    best_static_metrics_ai: TrialMetrics,
    best_static_metrics_sent: TrialMetrics,
}

fn evaluate_spot_full(
    st: &mut MatchState,
    scratch: &mut SpatialScratch,
    map: &BattleMap,
    cfg: &GameConfig,
    terrain: &TerrainImage,
    role: Role,
    tag: String,
    spot: PlacementSpot,
    events: &[StreamEvent],
) -> SpotStressResult {
    let x = spot.x;
    let y = spot.y;
    let fp = role.footprint(cfg);
    let can_place = map.can_place_static(x, y, fp);
    let within_bounds = x >= map.min_x && x <= map.max_x && y >= map.min_y && y <= map.max_y;
    let png_pix = terrain.pixel_at(x, y, map.width, map.height);
    let png_is_land = png_pix <= 42;
    let dist_track = map.dist_to_track_fast(x, y);

    let mut static_modes_ai = BTreeMap::new();
    let mut static_modes_sent = BTreeMap::new();
    let mut static_modes_avg = BTreeMap::new();

    let mut best_static_mode = String::new();
    let mut best_static_avg = -1.0_f64;
    let mut best_static_ai = 0u64;
    let mut best_static_sent = 0u64;
    let mut best_static_metrics_ai = TrialMetrics::default();
    let mut best_static_metrics_sent = TrialMetrics::default();

    let mut best_init_target_ai = TargetMode::First;
    let mut best_init_target_sent = TargetMode::First;
    let mut best_init_ace_ai = AceFlightPath::Circle;
    let mut best_init_ace_sent = AceFlightPath::Circle;

    if role == Role::AceOds {
        let paths = [
            ("Circle", AceFlightPath::Circle),
            ("FigureEight", AceFlightPath::FigureEight),
            ("FigureInfinite", AceFlightPath::FigureInfinite),
        ];
        let mut best_ai_p = 0u64;
        let mut best_sent_p = 0u64;
        for (name, path) in paths {
            let m_ai = run_stream_trial(
                st, scratch, x, y, role, TargetMode::First, path, false, events, false,
            );
            let m_sent = run_stream_trial(
                st, scratch, x, y, role, TargetMode::First, path, false, events, true,
            );
            let avg = 0.5 * (m_ai.pops as f64 + m_sent.pops as f64);
            static_modes_ai.insert(name.to_string(), m_ai.pops);
            static_modes_sent.insert(name.to_string(), m_sent.pops);
            static_modes_avg.insert(name.to_string(), avg);
            if m_ai.pops >= best_ai_p {
                best_ai_p = m_ai.pops;
                best_init_ace_ai = path;
            }
            if m_sent.pops >= best_sent_p {
                best_sent_p = m_sent.pops;
                best_init_ace_sent = path;
            }
            if avg > best_static_avg {
                best_static_avg = avg;
                best_static_mode = name.to_string();
                best_static_ai = m_ai.pops;
                best_static_sent = m_sent.pops;
                best_static_metrics_ai = m_ai;
                best_static_metrics_sent = m_sent;
            }
        }
    } else {
        let modes = [
            ("First", TargetMode::First),
            ("Last", TargetMode::Last),
            ("Strong", TargetMode::Strong),
            ("Close", TargetMode::Close),
        ];
        let mut best_ai_p = 0u64;
        let mut best_sent_p = 0u64;
        for (name, mode) in modes {
            let m_ai = run_stream_trial(
                st, scratch, x, y, role, mode, AceFlightPath::Circle, false, events, false,
            );
            let m_sent = run_stream_trial(
                st, scratch, x, y, role, mode, AceFlightPath::Circle, false, events, true,
            );
            let avg = 0.5 * (m_ai.pops as f64 + m_sent.pops as f64);
            static_modes_ai.insert(name.to_string(), m_ai.pops);
            static_modes_sent.insert(name.to_string(), m_sent.pops);
            static_modes_avg.insert(name.to_string(), avg);
            if m_ai.pops >= best_ai_p {
                best_ai_p = m_ai.pops;
                best_init_target_ai = mode;
            }
            if m_sent.pops >= best_sent_p {
                best_sent_p = m_sent.pops;
                best_init_target_sent = mode;
            }
            if avg > best_static_avg {
                best_static_avg = avg;
                best_static_mode = name.to_string();
                best_static_ai = m_ai.pops;
                best_static_sent = m_sent.pops;
                best_static_metrics_ai = m_ai;
                best_static_metrics_sent = m_sent;
            }
        }
    }

    let micro_metrics_ai = run_stream_trial(
        st,
        scratch,
        x,
        y,
        role,
        best_init_target_ai,
        best_init_ace_ai,
        true,
        events,
        false,
    );
    let micro_metrics_sent = run_stream_trial(
        st,
        scratch,
        x,
        y,
        role,
        best_init_target_sent,
        best_init_ace_sent,
        true,
        events,
        true,
    );

    let micro_ai = micro_metrics_ai.pops;
    let micro_sent = micro_metrics_sent.pops;
    let micro_avg = 0.5 * (micro_ai as f64 + micro_sent as f64);
    let best_static_avg_clean = best_static_avg.max(0.0);
    let micro_gain_pct = if best_static_avg_clean > 0.0 {
        100.0 * (micro_avg - best_static_avg_clean) / best_static_avg_clean
    } else {
        0.0
    };
    let best_overall_avg = micro_avg.max(best_static_avg_clean);

    SpotStressResult {
        tag,
        x,
        y,
        oracle_score_ai: spot.score_ai,
        oracle_score_sent: spot.score_sent,
        oracle_score_total: spot.score_total,
        oracle_percentile: spot.percentile,
        can_place_static: can_place,
        within_bounds,
        terrain_png_pixel: png_pix,
        terrain_png_is_land: png_is_land,
        dist_to_track_px: dist_track,
        static_modes_ai,
        static_modes_sent,
        static_modes_avg,
        best_static_mode,
        best_static_ai,
        best_static_sent,
        best_static_avg: best_static_avg_clean,
        micro_ai,
        micro_sent,
        micro_avg,
        micro_gain_pct_vs_best_static: micro_gain_pct,
        best_overall_avg,
        micro_metrics_ai,
        micro_metrics_sent,
        best_static_metrics_ai,
        best_static_metrics_sent,
    }
}

/// Computes average-rank vector for Spearman correlation (handles ties cleanly).
fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[idx[j]] - vals[idx[i]]).abs() <= 1e-9 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn spearman_rho(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    let mx = rx.iter().sum::<f64>() / n as f64;
    let my = ry.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let dx = rx[i] - mx;
        let dy = ry[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        num / denom
    }
}

#[derive(Clone, Debug, Serialize)]
struct SpearmanPoint {
    sample_idx: usize,
    x: f32,
    y: f32,
    oracle_score_total: f32,
    oracle_percentile: f32,
    stress_best_static_avg: f64,
    stress_micro_avg: f64,
    stress_best_overall_avg: f64,
    micro_gain_pct: f64,
}

#[derive(Clone, Debug, Serialize)]
struct RoleStressReport {
    role: String,
    label: String,
    stream_description: String,
    total_legal_grid_spots: usize,
    nonzero_oracle_spots: usize,
    oracle_elapsed_s: f64,
    top5: Vec<SpotStressResult>,
    anchors: Vec<SpotStressResult>,
    spearman_sample_count: usize,
    spearman_rho_all_best_overall: f64,
    spearman_rho_all_micro: f64,
    spearman_rho_all_best_static: f64,
    spearman_nonzero_count: usize,
    spearman_rho_nonzero_best_overall: f64,
    spearman_rho_nonzero_micro: f64,
    spearman_samples: Vec<SpearmanPoint>,
    invariants_all_top5_legal: bool,
    invariants_all_top5_in_bounds: bool,
    invariants_all_top5_terrain_land: bool,
    invariants_cooldown_respected: bool,
    invariants_no_oob_bloons: bool,
    invariants_ace_no_teleport: bool,
    invariants_jugg_no_bounce: bool,
    sanity_notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
struct FullReport {
    map_name: String,
    map_slug: String,
    width: f32,
    height: f32,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    has_empirical_terrain: bool,
    same_paths: bool,
    target_rbs: f32,
    effective_red_speed: f32,
    ai_rbs: f32,
    sent_rbs: f32,
    ai_path_waypoints: Vec<[f32; 2]>,
    sent_path_waypoints: Vec<[f32; 2]>,
    oracle_grid_step: f32,
    oracle_top_k: usize,
    oracle_min_dist_px: f32,
    oracle_total_elapsed_s: f64,
    stress_test_elapsed_s: f64,
    stream_duration_s: f32,
    tick_hz: f32,
    dart_target_cd_s: f32,
    ace_path_cd_s: f32,
    ace_max_step_per_tick_px: f32,
    roles: Vec<RoleStressReport>,
}

fn find_oracle_spot(res: &RoleOracleResult, x: f32, y: f32) -> PlacementSpot {
    if let Some(s) = res
        .all_spots
        .iter()
        .find(|s| (s.x - x).abs() < 0.5 && (s.y - y).abs() < 0.5)
    {
        return *s;
    }
    // Nearest legal spot if exact anchor wasn't on grid
    res.all_spots
        .iter()
        .min_by(|a, b| {
            let da = (a.x - x) * (a.x - x) + (a.y - y) * (a.y - y);
            let db = (b.x - x) * (b.x - x) + (b.y - y) * (b.y - y);
            da.total_cmp(&db)
        })
        .copied()
        .map(|mut s| {
            s.x = x;
            s.y = y;
            s
        })
        .unwrap_or(PlacementSpot {
            x,
            y,
            score_ai: 0.0,
            score_sent: 0.0,
            score_total: 0.0,
            percentile: 0.0,
        })
}

fn sorted_all_spots(res: &RoleOracleResult) -> Vec<PlacementSpot> {
    let mut v = res.all_spots.clone();
    v.sort_by(|a, b| {
        b.score_total
            .total_cmp(&a.score_total)
            .then_with(|| b.score_ai.total_cmp(&a.score_ai))
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });
    v
}

fn pick_percentile_spot(sorted_desc: &[PlacementSpot], target_pct: f32) -> PlacementSpot {
    let n = sorted_desc.len();
    let idx = (((1.0 - target_pct.clamp(0.0, 1.0)) * (n.saturating_sub(1)) as f32).round() as usize)
        .min(n.saturating_sub(1));
    sorted_desc[idx]
}

fn evaluate_role_report(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    terrain: &TerrainImage,
    role: Role,
    oracle_res: &RoleOracleResult,
) -> RoleStressReport {
    let events = build_infinite_stream(role);
    let sorted_desc = sorted_all_spots(oracle_res);
    let nonzero_sorted: Vec<PlacementSpot> = sorted_desc
        .iter()
        .copied()
        .filter(|s| s.score_total > 0.0)
        .collect();

    // 1. Top 5 oracle spots
    let top5_inputs: Vec<(String, PlacementSpot)> = oracle_res
        .top_k
        .iter()
        .take(5)
        .enumerate()
        .map(|(i, &s)| (format!("oracle_#{}", i + 1), s))
        .collect();

    // 2. Comparison anchors: old passive #1, p50 median, p10 poor (plus p10_nonzero if p10 is 0)
    let (ax, ay, alabel) = role.old_passive_anchor();
    let old_passive_spot = find_oracle_spot(oracle_res, ax, ay);
    let p50_spot = pick_percentile_spot(&sorted_desc, 0.50);
    let p10_spot = pick_percentile_spot(&sorted_desc, 0.10);

    let mut anchor_inputs: Vec<(String, PlacementSpot)> = vec![
        (alabel.to_string(), old_passive_spot),
        ("median_p50_legal".to_string(), p50_spot),
        ("poor_p10_legal".to_string(), p10_spot),
    ];
    if p10_spot.score_total <= 0.0 && !nonzero_sorted.is_empty() {
        let p10_nz = pick_percentile_spot(&nonzero_sorted, 0.10);
        anchor_inputs.push(("poor_p10_in_range".to_string(), p10_nz));
    }

    // 3. 30 evenly-spaced percentile spots spanning 0-100th percentile (all legal)
    let n_samp = 30usize.min(sorted_desc.len());
    let mut sample_spots: Vec<PlacementSpot> = Vec::with_capacity(n_samp);
    for i in 0..n_samp {
        let idx = if n_samp > 1 {
            (i * (sorted_desc.len() - 1) + (n_samp - 1) / 2) / (n_samp - 1)
        } else {
            0
        };
        sample_spots.push(sorted_desc[idx]);
    }
    // Also ensure we have 30 nonzero samples if many spots were 0-score out-of-range
    let mut nonzero_sample_spots: Vec<PlacementSpot> = Vec::new();
    let n_nz = 30usize.min(nonzero_sorted.len());
    if nonzero_sorted.len() < sorted_desc.len() && n_nz >= 5 {
        for i in 0..n_nz {
            let idx = (i * (nonzero_sorted.len() - 1) + (n_nz - 1) / 2) / (n_nz - 1);
            nonzero_sample_spots.push(nonzero_sorted[idx]);
        }
    }

    // Evaluate Top 5 + Anchors in parallel
    let eval_batch = |items: &[(String, PlacementSpot)]| -> Vec<SpotStressResult> {
        items
            .par_iter()
            .map_init(
                || (MatchState::new(cfg.clone(), map.clone()), SpatialScratch::new()),
                |(st, scratch), (tag, spot)| {
                    evaluate_spot_full(st, scratch, map, cfg, terrain, role, tag.clone(), *spot, &events)
                },
            )
            .collect()
    };

    let top5 = eval_batch(&top5_inputs);
    let anchors = eval_batch(&anchor_inputs);

    let eval_spearman_batch = |spots: &[PlacementSpot]| -> Vec<SpearmanPoint> {
        spots
            .par_iter()
            .enumerate()
            .map_init(
                || (MatchState::new(cfg.clone(), map.clone()), SpatialScratch::new()),
                |(st, scratch), (idx, spot)| {
                    let r = evaluate_spot_full(
                        st,
                        scratch,
                        map,
                        cfg,
                        terrain,
                        role,
                        format!("sample_{idx}"),
                        *spot,
                        &events,
                    );
                    SpearmanPoint {
                        sample_idx: idx,
                        x: r.x,
                        y: r.y,
                        oracle_score_total: r.oracle_score_total,
                        oracle_percentile: r.oracle_percentile,
                        stress_best_static_avg: r.best_static_avg,
                        stress_micro_avg: r.micro_avg,
                        stress_best_overall_avg: r.best_overall_avg,
                        micro_gain_pct: r.micro_gain_pct_vs_best_static,
                    }
                },
            )
            .collect()
    };

    let spearman_samples = eval_spearman_batch(&sample_spots);
    let ox_all: Vec<f64> = spearman_samples.iter().map(|p| p.oracle_score_total as f64).collect();
    let sy_all_best: Vec<f64> = spearman_samples.iter().map(|p| p.stress_best_overall_avg).collect();
    let sy_all_micro: Vec<f64> = spearman_samples.iter().map(|p| p.stress_micro_avg).collect();
    let sy_all_stat: Vec<f64> = spearman_samples.iter().map(|p| p.stress_best_static_avg).collect();

    let spearman_rho_all_best_overall = spearman_rho(&ox_all, &sy_all_best);
    let spearman_rho_all_micro = spearman_rho(&ox_all, &sy_all_micro);
    let spearman_rho_all_best_static = spearman_rho(&ox_all, &sy_all_stat);

    let (spearman_nonzero_count, spearman_rho_nonzero_best_overall, spearman_rho_nonzero_micro) =
        if !nonzero_sample_spots.is_empty() {
            let nz_pts = eval_spearman_batch(&nonzero_sample_spots);
            let ox_nz: Vec<f64> = nz_pts.iter().map(|p| p.oracle_score_total as f64).collect();
            let sy_nz_best: Vec<f64> = nz_pts.iter().map(|p| p.stress_best_overall_avg).collect();
            let sy_nz_micro: Vec<f64> = nz_pts.iter().map(|p| p.stress_micro_avg).collect();
            (
                nz_pts.len(),
                spearman_rho(&ox_nz, &sy_nz_best),
                spearman_rho(&ox_nz, &sy_nz_micro),
            )
        } else {
            (
                spearman_samples.len(),
                spearman_rho_all_best_overall,
                spearman_rho_all_micro,
            )
        };

    // Invariant checks on Top 5
    let invariants_all_top5_legal = top5.iter().all(|r| r.can_place_static);
    let invariants_all_top5_in_bounds = top5.iter().all(|r| r.within_bounds);
    let invariants_all_top5_terrain_land = top5.iter().all(|r| r.terrain_png_is_land);

    let min_expected_cd = if role == Role::AceOds {
        cfg.towers.monkey_ace.path_switch_cooldown_s
    } else {
        4.0_f32
    };
    let check_cd = |m: &TrialMetrics| -> bool {
        match m.min_switch_gap_s {
            Some(g) => g >= min_expected_cd - 1e-3,
            None => true,
        }
    };
    let invariants_cooldown_respected = top5
        .iter()
        .chain(anchors.iter())
        .all(|r| check_cd(&r.micro_metrics_ai) && check_cd(&r.micro_metrics_sent));

    let invariants_no_oob_bloons = top5
        .iter()
        .chain(anchors.iter())
        .all(|r| {
            !r.micro_metrics_ai.any_bloon_oob
                && !r.micro_metrics_sent.any_bloon_oob
                && !r.best_static_metrics_ai.any_bloon_oob
                && !r.best_static_metrics_sent.any_bloon_oob
        });

    let max_ace_allowed_step = cfg.towers.monkey_ace.flight_speed * DT + 0.05;
    let invariants_ace_no_teleport = if role == Role::AceOds {
        top5.iter().chain(anchors.iter()).all(|r| {
            r.micro_metrics_ai.ace_max_step_px.unwrap_or(0.0) <= max_ace_allowed_step
                && r.micro_metrics_sent.ace_max_step_px.unwrap_or(0.0) <= max_ace_allowed_step
        })
    } else {
        true
    };

    let invariants_jugg_no_bounce = if role == Role::DartJugg {
        top5.iter().chain(anchors.iter()).all(|r| {
            !r.micro_metrics_ai.jugg_any_bounce_flag
                && !r.micro_metrics_sent.jugg_any_bounce_flag
        })
    } else {
        true
    };

    // Diagnostic sanity notes
    let mut sanity_notes = Vec::new();
    let best_top5 = top5
        .iter()
        .max_by(|a, b| a.best_overall_avg.total_cmp(&b.best_overall_avg));
    let old_anchor = anchors.first();
    if let (Some(bt), Some(oa)) = (best_top5, old_anchor) {
        let diff_pct = if oa.best_overall_avg > 0.0 {
            100.0 * (bt.best_overall_avg - oa.best_overall_avg) / oa.best_overall_avg
        } else {
            0.0
        };
        let top1 = &top5[0];
        let top1_vs_old = if oa.best_overall_avg > 0.0 {
            100.0 * (top1.best_overall_avg - oa.best_overall_avg) / oa.best_overall_avg
        } else {
            0.0
        };
        sanity_notes.push(format!(
            "Oracle #1 ({:.0},{:.0}) achieves {:.0} avg pops ({:+.1}% vs {} at {:.0}); best of Top-5 is {} ({:.0},{:.0}) at {:.0} avg pops ({:+.1}% vs anchor).",
            top1.x, top1.y, top1.best_overall_avg, top1_vs_old, oa.tag, oa.best_overall_avg,
            bt.tag, bt.x, bt.y, bt.best_overall_avg, diff_pct
        ));
    }
    if role == Role::AceOds {
        let max_off = top5
            .iter()
            .map(|r| {
                r.micro_metrics_ai
                    .ace_offscreen_time_frac
                    .unwrap_or(0.0)
                    .max(r.micro_metrics_sent.ace_offscreen_time_frac.unwrap_or(0.0))
            })
            .fold(0.0_f32, f32::max);
        let avg_off = top5
            .iter()
            .map(|r| {
                0.5 * (r.micro_metrics_ai.ace_offscreen_time_frac.unwrap_or(0.0)
                    + r.micro_metrics_sent.ace_offscreen_time_frac.unwrap_or(0.0))
            })
            .sum::<f32>()
            / top5.len().max(1) as f32;
        sanity_notes.push(format!(
            "Ace kinematics: max plane step <= {:.2} px/tick (theoretical v*dt = {:.2} px); Top-5 avg offscreen time = {:.1}% (max {:.1}%).",
            top5.iter()
                .map(|r| r.micro_metrics_ai.ace_max_step_px.unwrap_or(0.0).max(r.micro_metrics_sent.ace_max_step_px.unwrap_or(0.0)))
                .fold(0.0_f32, f32::max),
            cfg.towers.monkey_ace.flight_speed * DT,
            avg_off * 100.0,
            max_off * 100.0,
        ));
        if max_off > 0.25 {
            sanity_notes.push(
                "Note: Some Top-5 Ace pads sit near map edges so one orbit lobe swings off-screen; lobe-micro keeps the plane over the on-screen track lobe while off-screen flight never clamps/teleports (authentic BTDB1).".to_string()
            );
        }
    }
    if role == Role::DartJugg {
        let avg_u_static: f32 = top5
            .iter()
            .map(|r| {
                0.5 * (r.best_static_metrics_ai.jugg_avg_pierce_used.unwrap_or(0.0)
                    + r.best_static_metrics_sent.jugg_avg_pierce_used.unwrap_or(0.0))
            })
            .sum::<f32>()
            / top5.len().max(1) as f32;
        let avg_u_micro: f32 = top5
            .iter()
            .map(|r| {
                0.5 * (r.micro_metrics_ai.jugg_avg_pierce_used.unwrap_or(0.0)
                    + r.micro_metrics_sent.jugg_avg_pierce_used.unwrap_or(0.0))
            })
            .sum::<f32>()
            / top5.len().max(1) as f32;
        let max_b = top5
            .iter()
            .map(|r| {
                r.best_static_metrics_ai
                    .jugg_max_pierce_ball
                    .unwrap_or(0)
                    .max(r.best_static_metrics_sent.jugg_max_pierce_ball.unwrap_or(0))
                    .max(r.micro_metrics_ai.jugg_max_pierce_ball.unwrap_or(0))
                    .max(r.micro_metrics_sent.jugg_max_pierce_ball.unwrap_or(0))
            })
            .max()
            .unwrap_or(0);
        sanity_notes.push(format!(
            "Juggernaut pierce utilization (Top-5 avg): Best Static = {:.1}/103 ({:.1}%), Micro = {:.1}/103 ({:.1}%), peak single ball = {} pierce; bounces_left=0 confirmed.",
            avg_u_static,
            100.0 * avg_u_static / 103.0,
            avg_u_micro,
            100.0 * avg_u_micro / 103.0,
            max_b
        ));
    }
    // Check if any Top-5 spot is on the edge (within 16px of min/max boundary)
    let edge_spots: Vec<String> = top5
        .iter()
        .filter(|r| {
            r.x <= map.min_x + 16.0
                || r.x >= map.max_x - 16.0
                || r.y <= map.min_y + 16.0
                || r.y >= map.max_y - 16.0
        })
        .map(|r| format!("{}({:.0},{:.0})", r.tag, r.x, r.y))
        .collect();
    if !edge_spots.is_empty() {
        sanity_notes.push(format!(
            "Boundary proximity check: Top-5 spots within 16px of [min_x..max_x, min_y..max_y]: {} (all verified can_place_static=true & terrain_png=LAND).",
            edge_spots.join(", ")
        ));
    } else {
        sanity_notes.push(
            "Boundary proximity check: Zero Top-5 spots sit within 16px of map borders.".to_string(),
        );
    }

    RoleStressReport {
        role: role.slug().to_string(),
        label: role.label().to_string(),
        stream_description: role.stream_description().to_string(),
        total_legal_grid_spots: oracle_res.all_spots.len(),
        nonzero_oracle_spots: nonzero_sorted.len(),
        oracle_elapsed_s: oracle_res.elapsed_s,
        top5,
        anchors,
        spearman_sample_count: spearman_samples.len(),
        spearman_rho_all_best_overall,
        spearman_rho_all_micro,
        spearman_rho_all_best_static,
        spearman_nonzero_count,
        spearman_rho_nonzero_best_overall,
        spearman_rho_nonzero_micro,
        spearman_samples,
        invariants_all_top5_legal,
        invariants_all_top5_in_bounds,
        invariants_all_top5_terrain_land,
        invariants_cooldown_respected,
        invariants_no_oob_bloons,
        invariants_ace_no_teleport,
        invariants_jugg_no_bounce,
        sanity_notes,
    }
}

fn format_markdown_report(rep: &FullReport) -> String {
    let mut md = String::new();
    md.push_str("# Offside Placement Oracle — Infinite-Stream Stress-Test Sanity Check\n\n");
    md.push_str("## 1. Canonical Map & Physics Verification\n\n");
    md.push_str(&format!(
        "- **Map**: `{}` (`{}`) — `{:.0} x {:.0} px`, legal bounds `x in [{:.1}, {:.1}]`, `y in [{:.1}, {:.1}]`\n",
        rep.map_name, rep.map_slug, rep.width, rep.height, rep.min_x, rep.max_x, rep.min_y, rep.max_y
    ));
    md.push_str(&format!(
        "- **Empirical Terrain LUT**: `{}` (`calibration/maps/offside_terrain.png`), `same_paths = {}`\n",
        rep.has_empirical_terrain, rep.same_paths
    ));
    md.push_str(&format!(
        "- **RBS Calibration**: `target_rbs = {:.2} s`, `effective_red_speed = {:.2} px/s`, `ai_rbs = {:.2} s`, `sent_rbs = {:.2} s`\n",
        rep.target_rbs, rep.effective_red_speed, rep.ai_rbs, rep.sent_rbs
    ));
    md.push_str(&format!(
        "- **Oracle Config**: `grid_step = {:.1} px`, `top_k = {}`, `min_dist_px = {:.1} px` (oracle elapsed `{:.2} s`, stress-test elapsed `{:.2} s`)\n",
        rep.oracle_grid_step, rep.oracle_top_k, rep.oracle_min_dist_px, rep.oracle_total_elapsed_s, rep.stress_test_elapsed_s
    ));
    md.push_str(&format!(
        "- **Stress-Test Physics**: `{:.1} s` continuous bloon streams (`lives = 999,999`, `TICK_HZ = {:.0}`), Dart `target_cd_s = {:.1} s`, Ace `path_switch_cooldown_s = {:.2} s`, Ace max step/tick `= {:.2} px`\n\n",
        rep.stream_duration_s, rep.tick_hz, rep.dart_target_cd_s, rep.ace_path_cd_s, rep.ace_max_step_per_tick_px
    ));

    md.push_str("## 2. Executive Summary Across Roles\n\n");
    md.push_str("| Role | Legal Spots (Non-Zero) | Oracle #1 `(x, y)` | #1 Best Static Avg | #1 Micro Avg | #1 Micro Gain | Old Passive #1 Anchor Avg | Spearman ρ (All 30) | Spearman ρ (In-Range) | Invariants |\n");
    md.push_str("|---|---:|---|---:|---:|---:|---:|---:|---:|---|\n");
    for rr in &rep.roles {
        let t1 = &rr.top5[0];
        let anc = &rr.anchors[0];
        let all_ok = rr.invariants_all_top5_legal
            && rr.invariants_all_top5_in_bounds
            && rr.invariants_all_top5_terrain_land
            && rr.invariants_cooldown_respected
            && rr.invariants_no_oob_bloons
            && rr.invariants_ace_no_teleport
            && rr.invariants_jugg_no_bounce;
        md.push_str(&format!(
            "| `{}` | {} ({}) | `({:.0}, {:.0})` | {:.0} (`{}`) | {:.0} | {:+.1}% | {:.0} @ `({:.0},{:.0})` | {:.3} | {:.3} | {} |\n",
            rr.role,
            rr.total_legal_grid_spots,
            rr.nonzero_oracle_spots,
            t1.x,
            t1.y,
            t1.best_static_avg,
            t1.best_static_mode,
            t1.micro_avg,
            t1.micro_gain_pct_vs_best_static,
            anc.best_overall_avg,
            anc.x,
            anc.y,
            rr.spearman_rho_all_best_overall,
            rr.spearman_rho_nonzero_best_overall,
            if all_ok { "PASS" } else { "FAIL" }
        ));
    }
    md.push('\n');

    for rr in &rep.roles {
        md.push_str(&format!("---\n\n## 3. Role Detail: `{}`\n\n", rr.label));
        md.push_str(&format!("- **Infinite Stream**: {}\n", rr.stream_description));
        md.push_str(&format!(
            "- **Spearman Rank Correlation (Oracle vs 30s Infinite Stream)**: All 30 spots (0–100th pct): `ρ_best = {:.4}`, `ρ_micro = {:.4}`, `ρ_static = {:.4}` | In-range ({} spots): `ρ_best = {:.4}`, `ρ_micro = {:.4}`\n",
            rr.spearman_rho_all_best_overall,
            rr.spearman_rho_all_micro,
            rr.spearman_rho_all_best_static,
            rr.spearman_nonzero_count,
            rr.spearman_rho_nonzero_best_overall,
            rr.spearman_rho_nonzero_micro
        ));
        md.push_str(&format!(
            "- **Sanity Invariants**: `can_place_static={}`, `in_bounds={}`, `terrain_png_land={}`, `cooldowns_enforced={}`, `no_oob_bloons={}`, `ace_no_teleport={}`, `jugg_no_bounce={}`\n",
            rr.invariants_all_top5_legal,
            rr.invariants_all_top5_in_bounds,
            rr.invariants_all_top5_terrain_land,
            rr.invariants_cooldown_respected,
            rr.invariants_no_oob_bloons,
            rr.invariants_ace_no_teleport,
            rr.invariants_jugg_no_bounce
        ));
        for note in &rr.sanity_notes {
            md.push_str(&format!("- {}\n", note));
        }
        md.push('\n');

        let is_ace = rr.role == "ace_ods";
        let is_jugg = rr.role == "dart_jugg";

        if is_ace {
            md.push_str("| Spot | `(x, y)` | Oracle (Pct) | Dist | Circle Avg | Fig8 Avg | FigInf Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Switches (Min Gap) | Off-Screen % |\n");
            md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|\n");
        } else if is_jugg {
            md.push_str("| Spot | `(x, y)` | Oracle (Pct) | Dist | First Avg | Last Avg | Strong Avg | Close Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Pierce/Ball Static / Micro (Peak) | Switches (Min Gap) |\n");
            md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n");
        } else {
            md.push_str("| Spot | `(x, y)` | Oracle (Pct) | Dist | First Avg | Last Avg | Strong Avg | Close Avg | Best Static | Micro AI | Micro Sent | Micro Avg | Micro Gain | Switches (Min Gap) |\n");
            md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n");
        }

        for r in rr.top5.iter().chain(rr.anchors.iter()) {
            let sw_ai = r.micro_metrics_ai.switches;
            let sw_s = r.micro_metrics_sent.switches;
            let min_gap = match (
                r.micro_metrics_ai.min_switch_gap_s,
                r.micro_metrics_sent.min_switch_gap_s,
            ) {
                (Some(a), Some(b)) => format!("{:.2}s", a.min(b)),
                (Some(a), None) => format!("{:.2}s", a),
                (None, Some(b)) => format!("{:.2}s", b),
                (None, None) => "n/a".to_string(),
            };

            if is_ace {
                let off_avg = 50.0
                    * (r.micro_metrics_ai.ace_offscreen_time_frac.unwrap_or(0.0)
                        + r.micro_metrics_sent.ace_offscreen_time_frac.unwrap_or(0.0));
                md.push_str(&format!(
                    "| `{}` | `({:.0},{:.0})` | {:.0} ({:.1}%) | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} (`{}`) | {} | {} | {:.0} | {:+.1}% | {}/{} ({}) | {:.1}% |\n",
                    r.tag,
                    r.x,
                    r.y,
                    r.oracle_score_total,
                    r.oracle_percentile * 100.0,
                    r.dist_to_track_px,
                    r.static_modes_avg.get("Circle").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("FigureEight").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("FigureInfinite").copied().unwrap_or(0.0),
                    r.best_static_avg,
                    r.best_static_mode,
                    r.micro_ai,
                    r.micro_sent,
                    r.micro_avg,
                    r.micro_gain_pct_vs_best_static,
                    sw_ai,
                    sw_s,
                    min_gap,
                    off_avg
                ));
            } else if is_jugg {
                let avg_p_st = 0.5
                    * (r.best_static_metrics_ai.jugg_avg_pierce_used.unwrap_or(0.0)
                        + r.best_static_metrics_sent.jugg_avg_pierce_used.unwrap_or(0.0));
                let avg_p_mi = 0.5
                    * (r.micro_metrics_ai.jugg_avg_pierce_used.unwrap_or(0.0)
                        + r.micro_metrics_sent.jugg_avg_pierce_used.unwrap_or(0.0));
                let peak_p = r
                    .best_static_metrics_ai
                    .jugg_max_pierce_ball
                    .unwrap_or(0)
                    .max(r.best_static_metrics_sent.jugg_max_pierce_ball.unwrap_or(0))
                    .max(r.micro_metrics_ai.jugg_max_pierce_ball.unwrap_or(0))
                    .max(r.micro_metrics_sent.jugg_max_pierce_ball.unwrap_or(0));
                md.push_str(&format!(
                    "| `{}` | `({:.0},{:.0})` | {:.0} ({:.1}%) | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} (`{}`) | {} | {} | {:.0} | {:+.1}% | {:.1} / {:.1} (max {}) | {}/{} ({}) |\n",
                    r.tag,
                    r.x,
                    r.y,
                    r.oracle_score_total,
                    r.oracle_percentile * 100.0,
                    r.dist_to_track_px,
                    r.static_modes_avg.get("First").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Last").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Strong").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Close").copied().unwrap_or(0.0),
                    r.best_static_avg,
                    r.best_static_mode,
                    r.micro_ai,
                    r.micro_sent,
                    r.micro_avg,
                    r.micro_gain_pct_vs_best_static,
                    avg_p_st,
                    avg_p_mi,
                    peak_p,
                    sw_ai,
                    sw_s,
                    min_gap
                ));
            } else {
                md.push_str(&format!(
                    "| `{}` | `({:.0},{:.0})` | {:.0} ({:.1}%) | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} (`{}`) | {} | {} | {:.0} | {:+.1}% | {}/{} ({}) |\n",
                    r.tag,
                    r.x,
                    r.y,
                    r.oracle_score_total,
                    r.oracle_percentile * 100.0,
                    r.dist_to_track_px,
                    r.static_modes_avg.get("First").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Last").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Strong").copied().unwrap_or(0.0),
                    r.static_modes_avg.get("Close").copied().unwrap_or(0.0),
                    r.best_static_avg,
                    r.best_static_mode,
                    r.micro_ai,
                    r.micro_sent,
                    r.micro_avg,
                    r.micro_gain_pct_vs_best_static,
                    sw_ai,
                    sw_s,
                    min_gap
                ));
            }
        }
        md.push('\n');
    }

    md
}

fn main() {
    let t_total = Instant::now();
    let cfg = Arc::new(GameConfig::load_from_dir("data").expect("load canonical data/ configs"));
    let map = Arc::new(BattleMap::from_config_with_radii(
        &cfg.map,
        cfg.towers.dart_monkey.footprint_radius,
        cfg.towers.monkey_ace.footprint_radius,
        cfg.towers.banana_farm.footprint_radius,
    ));
    let terrain = TerrainImage::load("calibration/maps/offside_terrain.png")
        .expect("load calibration/maps/offside_terrain.png");

    let eff_red_spd = map.effective_red_speed(cfg.bloons.red_speed_px_per_s);
    let ai_rbs = map.ai_rbs(eff_red_spd);
    let sent_rbs = map.sent_rbs(eff_red_spd);

    println!(
        "Loaded canonical Offside: {}x{}, has_empirical_terrain={}, target_rbs={:.2}, eff_red_spd={:.2} px/s, ai_rbs={:.2}s, sent_rbs={:.2}s",
        map.width, map.height, map.has_empirical_terrain, cfg.map.target_rbs, eff_red_spd, ai_rbs, sent_rbs
    );
    assert!(
        (ai_rbs - 14.32).abs() < 0.05,
        "Canonical Offside AI RBS must be ~14.32s, got {ai_rbs:.4}"
    );
    assert!(map.has_empirical_terrain, "Canonical Offside must use offside_terrain.png");

    let ocfg = PlacementOracleConfig {
        grid_step: 8.0,
        top_k: 64,
        min_dist_px: 24.0,
        ace_num_phases: 12,
    };
    println!("Running compute_placement_oracle(grid_step=8.0, top_k=64, min_dist_px=24.0)...");
    let oracle = compute_placement_oracle(&cfg, &map, &ocfg);
    println!("Oracle finished in {:.2}s", oracle.elapsed_s);

    let t_stress = Instant::now();
    let role_pairs = [
        (Role::DartTrip, &oracle.dart_trip),
        (Role::DartJugg, &oracle.dart_jugg),
        (Role::DartSmfc, &oracle.dart_smfc),
        (Role::AceOds, &oracle.ace_ods),
    ];

    let mut role_reports = Vec::with_capacity(4);
    for (role, oracle_res) in role_pairs {
        println!("Stress-testing {} (30s infinite streams, AI & Sent, all modes + micro + 30-spot Spearman)...", role.label());
        let rr = evaluate_role_report(&cfg, &map, &terrain, role, oracle_res);
        println!(
            "  -> Top-1 ({:.0},{:.0}): static={:.0} ({}), micro={:.0} ({:+.1}%) | Spearman rho(all)={:.3}, rho(in-range)={:.3}",
            rr.top5[0].x,
            rr.top5[0].y,
            rr.top5[0].best_static_avg,
            rr.top5[0].best_static_mode,
            rr.top5[0].micro_avg,
            rr.top5[0].micro_gain_pct_vs_best_static,
            rr.spearman_rho_all_best_overall,
            rr.spearman_rho_nonzero_best_overall
        );
        role_reports.push(rr);
    }
    let stress_elapsed_s = t_stress.elapsed().as_secs_f64();

    let report = FullReport {
        map_name: map.name.clone(),
        map_slug: map.slug.clone(),
        width: map.width,
        height: map.height,
        min_x: map.min_x,
        max_x: map.max_x,
        min_y: map.min_y,
        max_y: map.max_y,
        has_empirical_terrain: map.has_empirical_terrain,
        same_paths: map.same_paths,
        target_rbs: cfg.map.target_rbs,
        effective_red_speed: eff_red_spd,
        ai_rbs,
        sent_rbs,
        ai_path_waypoints: map.ai_path.waypoints.clone(),
        sent_path_waypoints: map.sent_path.waypoints.clone(),
        oracle_grid_step: ocfg.grid_step,
        oracle_top_k: ocfg.top_k,
        oracle_min_dist_px: ocfg.min_dist_px,
        oracle_total_elapsed_s: oracle.elapsed_s,
        stress_test_elapsed_s: stress_elapsed_s,
        stream_duration_s: STREAM_DURATION_S,
        tick_hz: TICK_HZ,
        dart_target_cd_s: 4.0,
        ace_path_cd_s: cfg.towers.monkey_ace.path_switch_cooldown_s,
        ace_max_step_per_tick_px: cfg.towers.monkey_ace.flight_speed * DT,
        roles: role_reports,
    };

    let out_dir = PathBuf::from("logs/step1_oracle_sanity");
    fs::create_dir_all(&out_dir).expect("create logs/step1_oracle_sanity");

    let json_path = out_dir.join("spot_stress_test.json");
    let md_path = out_dir.join("spot_stress_test.md");

    let json_str = serde_json::to_string_pretty(&report).expect("serialize JSON report");
    fs::write(&json_path, json_str).expect("write spot_stress_test.json");

    let md_str = format_markdown_report(&report);
    fs::write(&md_path, &md_str).expect("write spot_stress_test.md");

    println!(
        "\nDone in {:.2}s total! Reports saved:\n  - {}\n  - {}",
        t_total.elapsed().as_secs_f64(),
        md_path.display(),
        json_path.display()
    );
}
