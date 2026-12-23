//! Fast Sim-vs-Live Sandbox Parity Diagnostic Harness for `btdb-sim` (Offside, BTDB1 v6.24).
//!
//! Replays the EXACT live BTDB1 v6.24 Sandbox AI-path waves from `scripts/sandbox_verify_spots.py`:
//!   1. `0-3` Triple Darts (`dense_rainbow_yellow_36`: [Rainbow, Yellow, Yellow] x 36 @ 0.10s)
//!   2. `4-2` Juggernaut   (`dense_ceramic_lead_30`:   [Ceramic, Lead] x 30 @ 0.12s)
//!   3. `1-3` ODS Ace      (`dense_moab_rainbow_28`:   [MOAB, 6x Rainbow] x 28 @ 0.15s)
//! across all 11 live-tested spots and prints side-by-side Sim vs Live pops, ratios,
//! and Spearman rho / Kendall tau rank correlations.

use btdb_sim::action::{Action, ActionResult};
use btdb_sim::bloon::Bloon;
use btdb_sim::config::{BloonKind, GameConfig, MapConfig, DT, TICK_HZ};
use btdb_sim::map::BattleMap;
use btdb_sim::placement_oracle::{compute_placement_oracle, PlacementOracleConfig};
use btdb_sim::state::{MatchState, SpatialScratch};
use btdb_sim::tower::{AceFlightPath, TargetMode, TowerKind};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct DartSpot {
    id: &'static str,
    x: f32,
    y: f32,
    live_first: f64,
    live_close: f64,
    live_last: Option<f64>,
    live_best: f64,
}

#[derive(Clone, Copy)]
struct JuggSpot {
    id: &'static str,
    x: f32,
    y: f32,
    live_first: f64,
    live_last: f64,
    live_best: f64,
}

#[derive(Clone, Copy)]
struct AceSpot {
    id: &'static str,
    x: f32,
    y: f32,
    live_circle: f64,
    live_fig8: f64,
    live_figinf: Option<f64>,
}

const DART_SPOTS: [DartSpot; 5] = [
    DartSpot {
        id: "user_dart (238.6,335.0)",
        x: 238.6,
        y: 335.0,
        live_first: 115.0,
        live_close: 125.0,
        live_last: Some(119.0),
        live_best: 125.0,
    },
    DartSpot {
        id: "trip_oracle_3 (224,254)",
        x: 224.0,
        y: 254.0,
        live_first: 99.0,
        live_close: 98.0,
        live_last: None,
        live_best: 100.0,
    },
    DartSpot {
        id: "trip_oracle_2 (248,334)",
        x: 248.0,
        y: 334.0,
        live_first: 98.0,
        live_close: 97.0,
        live_last: None,
        live_best: 98.0,
    },
    DartSpot {
        id: "trip_median (120,558)",
        x: 120.0,
        y: 558.0,
        live_first: 85.0,
        live_close: 83.0,
        live_last: None,
        live_best: 86.0,
    },
    DartSpot {
        id: "trip_oracle_1 (200,230)",
        x: 200.0,
        y: 230.0,
        live_first: 58.0,
        live_close: 59.0,
        live_last: None,
        live_best: 59.0,
    },
];

const JUGG_SPOTS: [JuggSpot; 3] = [
    JuggSpot {
        id: "jugg_oracle_1 (336,454)",
        x: 336.0,
        y: 454.0,
        live_first: 358.0,
        live_last: 299.0,
        live_best: 358.0,
    },
    JuggSpot {
        id: "jugg_old_passive (432,558)",
        x: 432.0,
        y: 558.0,
        live_first: 149.0,
        live_last: 277.0,
        live_best: 277.0,
    },
    JuggSpot {
        id: "jugg_oracle_2 (456,486)",
        x: 456.0,
        y: 486.0,
        live_first: 275.0,
        live_last: 179.0,
        live_best: 275.0,
    },
];

const ACE_SPOTS: [AceSpot; 4] = [
    AceSpot {
        id: "ace_old_passive (288,334)",
        x: 288.0,
        y: 334.0,
        live_circle: 913.0,
        live_fig8: 1013.0,
        live_figinf: Some(797.0),
    },
    AceSpot {
        id: "ace_oracle_2 (224,238)",
        x: 224.0,
        y: 238.0,
        live_circle: 924.0,
        live_fig8: 882.0,
        live_figinf: Some(757.0),
    },
    AceSpot {
        id: "ace_oracle_1 (240,206)",
        x: 240.0,
        y: 206.0,
        live_circle: 783.0,
        live_fig8: 791.0,
        live_figinf: Some(702.0),
    },
    AceSpot {
        id: "ace_under_w (254,520)",
        x: 254.0,
        y: 520.0,
        live_circle: 737.0,
        live_fig8: 612.0,
        live_figinf: None,
    },
];

fn build_events(pattern: &[BloonKind], total: usize, interval_s: f32) -> Vec<(u32, BloonKind)> {
    (0..total)
        .map(|i| {
            let tick = ((i as f32) * interval_s * TICK_HZ).round() as u32;
            (tick, pattern[i % pattern.len()])
        })
        .collect()
}

fn run_single_dart(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    x: f32,
    y: f32,
    p1: u8,
    p2: u8,
    mode: TargetMode,
    events: &[(u32, BloonKind)],
) -> u64 {
    let mut st = MatchState::new(cfg.clone(), map.clone());
    let mut scratch = SpatialScratch::new();
    st.reset_at_round(1);
    st.round = 1;
    st.pregame_remaining_s = 10_000.0;
    st.players[0].cash = 1_000_000.0;
    st.players[0].lives = 999_999;
    st.players[1].lives = 999_999;

    assert_eq!(
        st.apply_action(
            0,
            Action::Place {
                kind: TowerKind::DartMonkey,
                x,
                y
            }
        ),
        ActionResult::Applied,
        "failed to place Dart at ({x},{y})"
    );
    let tid = st.players[0].towers[0].id;
    for _ in 0..p1 {
        assert_eq!(
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }),
            ActionResult::Applied
        );
    }
    for _ in 0..p2 {
        assert_eq!(
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }),
            ActionResult::Applied
        );
    }
    if mode != TargetMode::First {
        let _ = st.apply_action(0, Action::SetTarget { tower_id: tid, mode });
        st.players[0].towers[0].target_cd_s = 0.0;
    }

    let mut ev_idx = 0usize;
    for tick in 0..700u32 {
        while ev_idx < events.len() && events[ev_idx].0 <= tick {
            let kind = events[ev_idx].1;
            ev_idx += 1;
            let id = st.players[0].alloc_id();
            let b = Bloon::spawn_on_lane(
                id,
                kind,
                kind,
                0.0,
                false,
                0,
                false,
                false,
                1,
                &st.config.bloons,
                &st.map,
            );
            st.players[0].bloons.push(b);
        }
        st.step_with_scratch(&[], &[], &mut scratch);
        if ev_idx >= events.len() && st.players[0].bloons.is_empty() && st.players[0].projectiles.is_empty() {
            break;
        }
    }
    st.players[0].towers[0].pops
}

/// Runs a 1-3 ODS Ace trial averaged over `n_phases` uniform orbit warmups so initial
/// plane angle jitter does not confound flight-path geometry comparison.
fn run_ace_phase_avg(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    x: f32,
    y: f32,
    path: AceFlightPath,
    events: &[(u32, BloonKind)],
    n_phases: usize,
) -> (f64, u64, u64) {
    let ace_cfg = &cfg.towers.monkey_ace;
    let orbit_len = match path {
        AceFlightPath::Circle | AceFlightPath::CenteredPath => {
            std::f32::consts::TAU * ace_cfg.circle_radius
        }
        AceFlightPath::FigureEight | AceFlightPath::FigureInfinite => {
            2.0 * std::f32::consts::TAU * ace_cfg.figure_radius
        }
    };
    let orbit_s = orbit_len / ace_cfg.flight_speed.max(1.0);
    // Warm up at least 1 full orbit so continuous steering settles onto the exact path,
    // then sample n_phases uniformly over the next full orbit.
    let base_warmup_ticks = (orbit_s * TICK_HZ).round() as u32;

    let mut sum = 0u64;
    let mut mn = u64::MAX;
    let mut mx = 0u64;
    for ph in 0..n_phases {
        let extra_ticks = ((ph as f32 / n_phases as f32) * orbit_s * TICK_HZ).round() as u32;
        let warmup_ticks = base_warmup_ticks + extra_ticks;

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut scratch = SpatialScratch::new();
        st.reset_at_round(1);
        st.round = 1;
        st.pregame_remaining_s = 10_000.0;
        st.players[0].cash = 1_000_000.0;
        st.players[0].lives = 999_999;
        st.players[1].lives = 999_999;

        assert_eq!(
            st.apply_action(
                0,
                Action::Place {
                    kind: TowerKind::MonkeyAce,
                    x,
                    y
                }
            ),
            ActionResult::Applied,
            "failed to place Ace at ({x},{y})"
        );
        let tid = st.players[0].towers[0].id;
        assert_eq!(
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }),
            ActionResult::Applied
        );
        for _ in 0..3 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }),
                ActionResult::Applied
            );
        }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: tid, path });
        st.players[0].towers[0].ace_path_cd_s = 0.0;

        // Warmup flight onto steady-state orbit
        for _ in 0..warmup_ticks {
            st.step_with_scratch(&[], &[], &mut scratch);
        }
        // Clear any leftover pineapples/projectiles from warmup
        st.players[0].projectiles.clear();
        st.players[0].proj_hits.clear();
        st.players[0].towers[0].pops = 0;

        let mut ev_idx = 0usize;
        for tick in 0..900u32 {
            while ev_idx < events.len() && events[ev_idx].0 <= tick {
                let kind = events[ev_idx].1;
                ev_idx += 1;
                let id = st.players[0].alloc_id();
                let b = Bloon::spawn_on_lane(
                    id,
                    kind,
                    kind,
                    0.0,
                    false,
                    0,
                    false,
                    false,
                    1,
                    &st.config.bloons,
                    &st.map,
                );
                st.players[0].bloons.push(b);
            }
            st.step_with_scratch(&[], &[], &mut scratch);
            if ev_idx >= events.len() && st.players[0].bloons.is_empty() && st.players[0].projectiles.is_empty() {
                break;
            }
        }
        let pops = st.players[0].towers[0].pops;
        sum += pops;
        mn = mn.min(pops);
        mx = mx.max(pops);
    }
    (sum as f64 / n_phases as f64, mn, mx)
}

fn ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap());
    let mut out = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[order[j]] - vals[order[i]]).abs() < 1e-9 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            out[order[k]] = avg_rank;
        }
        i = j;
    }
    out
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if dx2 <= 1e-12 || dy2 <= 1e-12 {
        0.0
    } else {
        num / (dx2 * dy2).sqrt()
    }
}

fn spearman(xs: &[f64], ys: &[f64]) -> f64 {
    pearson(&ranks(xs), &ranks(ys))
}

fn kendall_tau(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    let mut conc = 0i32;
    let mut disc = 0i32;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = xs[i] - xs[j];
            let dy = ys[i] - ys[j];
            if dx.abs() < 1e-9 || dy.abs() < 1e-9 {
                continue;
            }
            if dx * dy > 0.0 {
                conc += 1;
            } else {
                disc += 1;
            }
        }
    }
    let denom = (conc + disc) as f64;
    if denom == 0.0 {
        0.0
    } else {
        (conc - disc) as f64 / denom
    }
}

fn track_coverage_px(cfg: &GameConfig, x: f32, y: f32, radius: f32) -> (f32, f32) {
    let map = btdb_sim::map::BattleMap::from_config(&cfg.map);
    let path = map.path_for_lane(false, 0);
    let step = 2.0_f32;
    let mut covered = 0.0_f32;
    let mut min_d = f32::INFINITY;
    let mut d = 0.0_f32;
    while d <= path.total_length {
        let (px, py) = path.sample_pos(d);
        let dist = ((px - x).powi(2) + (py - y).powi(2)).sqrt();
        if dist < min_d {
            min_d = dist;
        }
        if dist <= radius {
            covered += step;
        }
        d += step;
    }
    (min_d, covered)
}

fn run_single_dart_trace(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    x: f32,
    y: f32,
    p1: u8,
    p2: u8,
    mode: TargetMode,
    events: &[(u32, BloonKind)],
    verbose: bool,
) -> (u64, u32) {
    let mut st = MatchState::new(cfg.clone(), map.clone());
    let mut scratch = SpatialScratch::new();
    st.reset_at_round(1);
    st.round = 1;
    st.pregame_remaining_s = 10_000.0;
    st.players[0].cash = 1_000_000.0;
    st.players[0].lives = 999_999;
    st.players[1].lives = 999_999;

    assert_eq!(
        st.apply_action(
            0,
            Action::Place {
                kind: TowerKind::DartMonkey,
                x,
                y
            }
        ),
        ActionResult::Applied
    );
    let tid = st.players[0].towers[0].id;
    for _ in 0..p1 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 });
    }
    for _ in 0..p2 {
        let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
    }
    if mode != TargetMode::First {
        let _ = st.apply_action(0, Action::SetTarget { tower_id: tid, mode });
        st.players[0].towers[0].target_cd_s = 0.0;
    }

    let mut ev_idx = 0usize;
    let mut shots = 0u32;
    let mut prev_pops = 0u64;
    for tick in 0..700u32 {
        while ev_idx < events.len() && events[ev_idx].0 <= tick {
            let kind = events[ev_idx].1;
            ev_idx += 1;
            let id = st.players[0].alloc_id();
            let b = Bloon::spawn_on_lane(
                id,
                kind,
                kind,
                0.0,
                false,
                0,
                false,
                false,
                1,
                &st.config.bloons,
                &st.map,
            );
            st.players[0].bloons.push(b);
        }
        let prev_timer = st.players[0].towers[0].attack_timer;
        let prev_proj = st.players[0].projectiles.len();
        st.step_with_scratch(&[], &[], &mut scratch);
        let after_timer = st.players[0].towers[0].attack_timer;
        let after_pops = st.players[0].towers[0].pops;
        if after_timer > prev_timer + 0.3 {
            shots += 1;
            if verbose {
                let aim_str = if let Some(pr) = st.players[0].projectiles.last() {
                    let ang = pr.vy.atan2(pr.vx).to_degrees();
                    format!("ang={ang:+6.1}deg, projs={}", st.players[0].projectiles.len())
                } else {
                    format!("projs={}->{}", prev_proj, st.players[0].projectiles.len())
                };
                println!(
                    "    t={:5.2}s shot #{:2} | {} | bloons={:3} | cum_pops={:3} (+{})",
                    tick as f32 * DT,
                    shots,
                    aim_str,
                    st.players[0].bloons.len(),
                    after_pops,
                    after_pops - prev_pops
                );
            }
            prev_pops = after_pops;
        }
        if ev_idx >= events.len() && st.players[0].bloons.is_empty() && st.players[0].projectiles.is_empty() {
            break;
        }
    }
    (st.players[0].towers[0].pops, shots)
}

fn run_ace_breakdown(
    cfg: &Arc<GameConfig>,
    map: &Arc<BattleMap>,
    x: f32,
    y: f32,
    path: AceFlightPath,
    events: &[(u32, BloonKind)],
    n_phases: usize,
) -> (f64, f64, f64) {
    // Compare 1-3 ODS (with pineapples) vs pineapple-disabled (pineapple_pierce = 0)
    // AND compute fraction of orbit time off-screen
    let (total_avg, _, _) = run_ace_phase_avg(cfg, map, x, y, path, events, n_phases);
    let mut cfg_nopine = (**cfg).clone();
    cfg_nopine.towers.monkey_ace.pineapple_pierce = 0;
    let cfg_nopine = Arc::new(cfg_nopine);
    let (dart_avg, _, _) = run_ace_phase_avg(&cfg_nopine, map, x, y, path, events, n_phases);

    // Measure off-screen time fraction over 1 full orbit
    let mut st = MatchState::new(cfg.clone(), map.clone());
    st.reset_at_round(1);
    st.pregame_remaining_s = 10_000.0;
    st.players[0].cash = 1_000_000.0;
    let _ = st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x, y });
    let tid = st.players[0].towers[0].id;
    let _ = st.apply_action(0, Action::SetAcePath { tower_id: tid, path });
    let mut scratch = SpatialScratch::new();
    for _ in 0..300 {
        st.step_with_scratch(&[], &[], &mut scratch);
    }
    let mut off = 0u32;
    let n_samp = 400u32;
    for _ in 0..n_samp {
        st.step_with_scratch(&[], &[], &mut scratch);
        let t = &st.players[0].towers[0];
        if t.plane_x < 0.0 || t.plane_x > map.width || t.plane_y < 0.0 || t.plane_y > map.height {
            off += 1;
        }
    }
    (total_avg, dart_avg, off as f64 / n_samp as f64)
}

fn main() {
    let diag = std::env::args().any(|a| a == "--diag");
    let sweep = std::env::args().any(|a| a == "--sweep");
    let oracle = std::env::args().any(|a| a == "--oracle");
    let mut cfg_raw = GameConfig::load_from_dir("data").expect("load_from_dir(data)");
    cfg_raw.map = MapConfig::load_from_file("data/maps/offside.toml").expect("load offside");
    let map = Arc::new(BattleMap::from_config(&cfg_raw.map));
    let cfg = Arc::new(cfg_raw);

    println!("================================================================================");
    println!(" BTDB1 v6.24 SANDBOX PARITY DIAGNOSTIC (Offside, AI-Path Only, 480x640)");
    println!("================================================================================");
    println!(
        "Dart cfg: base_range={:.2}, proj_spd={:.1}, proj_r={:.1}, life={:.3}s (max_travel={:.1}px), spread={:.2}deg",
        cfg.towers.dart_monkey.base_range,
        cfg.towers.dart_monkey.base_projectile_speed,
        cfg.towers.dart_monkey.base_projectile_radius,
        cfg.towers.dart_monkey.base_projectile_lifetime_s,
        cfg.towers.dart_monkey.base_projectile_speed * cfg.towers.dart_monkey.base_projectile_lifetime_s,
        cfg.towers.dart_monkey.triple_dart_spread_deg,
    );
    println!(
        "Jugg cfg: range={:.2}, cd={:.2}s, spd={:.1}, proj_r={:.1}, life={:.2}s",
        cfg.towers.dart_monkey.base_range
            + cfg.towers.dart_monkey.long_range_bonus
            + cfg.towers.dart_monkey.enhanced_eyesight_bonus
            + cfg.towers.dart_monkey.juggernaut_range_bonus,
        cfg.towers.dart_monkey.juggernaut_cooldown_s,
        cfg.towers.dart_monkey.juggernaut_projectile_speed,
        cfg.towers.dart_monkey.juggernaut_projectile_radius,
        cfg.towers.dart_monkey.juggernaut_lifetime_s,
    );
    println!(
        "Ace  cfg: speed={:.1}, circle_r={:.1}, figure_r={:.1}, turn_r={:.1}, ods_cd={:.2}*{:.2}={:.3}s, dart_spd={:.1}, dart_life={:.2}s",
        cfg.towers.monkey_ace.flight_speed,
        cfg.towers.monkey_ace.circle_radius,
        cfg.towers.monkey_ace.figure_radius,
        cfg.towers.monkey_ace.turn_radius,
        cfg.towers.monkey_ace.ods_cooldown_s,
        cfg.towers.monkey_ace.ods_rapid_fire_mult,
        cfg.towers.monkey_ace.ods_cooldown_s * cfg.towers.monkey_ace.ods_rapid_fire_mult,
        cfg.towers.monkey_ace.dart_speed,
        cfg.towers.monkey_ace.dart_lifetime_s,
    );
    println!();

    // 1. 0-3 Triple Darts (dense_rainbow_yellow_36)
    let dart_events = build_events(
        &[BloonKind::Rainbow, BloonKind::Yellow, BloonKind::Yellow],
        36,
        0.10,
    );
    println!("--- 1. 0-3 TRIPLE DARTS (dense_rainbow_yellow_36: 12 Rainbow + 24 Yellow @ 0.10s) ---");
    println!(
        "{:<26} | {:>5} | {:>7} {:>7} | {:>10} {:>10} {:>10} | {:>9} {:>6}",
        "Spot", "Dist", "Cov129", "Cov152", "First S/L", "Close S/L", "Last S/L", "Best S/L", "Ratio"
    );
    let mut dart_sim_best = Vec::new();
    let mut dart_live_best = Vec::new();
    let mut dart_sim_all = Vec::new();
    let mut dart_live_all = Vec::new();
    for sp in &DART_SPOTS {
        let (min_d, cov_129) = track_coverage_px(&cfg, sp.x, sp.y, cfg.towers.dart_monkey.base_range);
        let (_, cov_152) = track_coverage_px(&cfg, sp.x, sp.y, cfg.towers.dart_monkey.base_range + 23.0);
        let sf = run_single_dart(&cfg, &map, sp.x, sp.y, 0, 3, TargetMode::First, &dart_events) as f64;
        let sc = run_single_dart(&cfg, &map, sp.x, sp.y, 0, 3, TargetMode::Close, &dart_events) as f64;
        let sl = run_single_dart(&cfg, &map, sp.x, sp.y, 0, 3, TargetMode::Last, &dart_events) as f64;
        let sb = sf.max(sc).max(if sp.live_last.is_some() { sl } else { 0.0 });
        dart_sim_best.push(sb);
        dart_live_best.push(sp.live_best);
        dart_sim_all.push(sf);
        dart_live_all.push(sp.live_first);
        dart_sim_all.push(sc);
        dart_live_all.push(sp.live_close);
        if let Some(ll) = sp.live_last {
            dart_sim_all.push(sl);
            dart_live_all.push(ll);
        }
        let last_str = match sp.live_last {
            Some(ll) => format!("{:3.0}/{:3.0}", sl, ll),
            None => format!("{:3.0}/ - ", sl),
        };
        println!(
            "{:<26} | {:5.1} | {:7.0} {:7.0} | {:4.0}/{:<5.0} {:4.0}/{:<5.0} {:>10} | {:4.0}/{:<4.0} {:6.3}",
            sp.id, min_d, cov_129, cov_152, sf, sp.live_first, sc, sp.live_close, last_str, sb, sp.live_best, sb / sp.live_best
        );
    }
    println!(
        "  -> Dart Best (5 spots): Spearman rho = {:+.3}, Kendall tau = {:+.3}, Pearson r = {:+.3}",
        spearman(&dart_sim_best, &dart_live_best),
        kendall_tau(&dart_sim_best, &dart_live_best),
        pearson(&dart_sim_best, &dart_live_best),
    );
    println!(
        "  -> Dart All  (11 runs): Spearman rho = {:+.3}, Kendall tau = {:+.3}, Pearson r = {:+.3}",
        spearman(&dart_sim_all, &dart_live_all),
        kendall_tau(&dart_sim_all, &dart_live_all),
        pearson(&dart_sim_all, &dart_live_all),
    );
    println!();

    // 2. 4-2 Juggernaut (dense_ceramic_lead_30)
    let jugg_events = build_events(&[BloonKind::Ceramic, BloonKind::Lead], 30, 0.12);
    println!("--- 2. 4-2 JUGGERNAUT (dense_ceramic_lead_30: 15 Ceramic + 15 Lead @ 0.12s) ---");
    println!(
        "{:<28} | {:>5} | {:>12} {:>12} | {:>10} {:>6}",
        "Spot", "Dist", "First S/L", "Last S/L", "Best S/L", "Ratio"
    );
    let mut jugg_sim_best = Vec::new();
    let mut jugg_live_best = Vec::new();
    let mut jugg_sim_all = Vec::new();
    let mut jugg_live_all = Vec::new();
    for sp in &JUGG_SPOTS {
        let (min_d, _) = track_coverage_px(&cfg, sp.x, sp.y, 225.75);
        let sf = run_single_dart(&cfg, &map, sp.x, sp.y, 4, 2, TargetMode::First, &jugg_events) as f64;
        let sl = run_single_dart(&cfg, &map, sp.x, sp.y, 4, 2, TargetMode::Last, &jugg_events) as f64;
        let sb = sf.max(sl);
        jugg_sim_best.push(sb);
        jugg_live_best.push(sp.live_best);
        jugg_sim_all.push(sf);
        jugg_live_all.push(sp.live_first);
        jugg_sim_all.push(sl);
        jugg_live_all.push(sp.live_last);
        println!(
            "{:<28} | {:5.1} | {:5.0}/{:<6.0} {:5.0}/{:<6.0} | {:4.0}/{:<5.0} {:6.3}",
            sp.id, min_d, sf, sp.live_first, sl, sp.live_last, sb, sp.live_best, sb / sp.live_best
        );
    }
    println!(
        "  -> Jugg Best (3 spots): Spearman rho = {:+.3}, Kendall tau = {:+.3}, Pearson r = {:+.3}",
        spearman(&jugg_sim_best, &jugg_live_best),
        kendall_tau(&jugg_sim_best, &jugg_live_best),
        pearson(&jugg_sim_best, &jugg_live_best),
    );
    println!(
        "  -> Jugg All  (6 runs):  Spearman rho = {:+.3}, Kendall tau = {:+.3}, Pearson r = {:+.3}",
        spearman(&jugg_sim_all, &jugg_live_all),
        kendall_tau(&jugg_sim_all, &jugg_live_all),
        pearson(&jugg_sim_all, &jugg_live_all),
    );
    println!();

    // 3. 1-3 ODS Ace (dense_moab_rainbow_28)
    let ace_events = build_events(
        &[
            BloonKind::Moab,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
        ],
        28,
        0.15,
    );
    println!("--- 3. 1-3 ODS ACE (dense_moab_rainbow_28: 4 MOAB + 24 Rainbow @ 0.15s, 16-phase avg) ---");
    println!(
        "{:<28} | {:>16} | {:>16} | {:>16} | {:>18}",
        "Spot", "O Circle S/L", "8 Fig8 S/L", "Inf FigInf S/L", "Sim Order vs Live"
    );
    let mut ace_sim_all = Vec::new();
    let mut ace_live_all = Vec::new();
    let mut fig8_beats_inf = 0;
    let mut circ_beats_inf = 0;
    let mut inf_spots = 0;
    for sp in &ACE_SPOTS {
        let (sc, c_mn, c_mx) = run_ace_phase_avg(&cfg, &map, sp.x, sp.y, AceFlightPath::Circle, &ace_events, 16);
        let (s8, e_mn, e_mx) = run_ace_phase_avg(&cfg, &map, sp.x, sp.y, AceFlightPath::FigureEight, &ace_events, 16);
        let (si, i_mn, i_mx) = run_ace_phase_avg(&cfg, &map, sp.x, sp.y, AceFlightPath::FigureInfinite, &ace_events, 16);
        ace_sim_all.extend_from_slice(&[sc, s8]);
        ace_live_all.extend_from_slice(&[sp.live_circle, sp.live_fig8]);
        if let Some(li) = sp.live_figinf {
            inf_spots += 1;
            ace_sim_all.push(si);
            ace_live_all.push(li);
            if s8 > si {
                fig8_beats_inf += 1;
            }
            if sc > si {
                circ_beats_inf += 1;
            }
        }
        let mut s_ord = [("O", sc), ("8", s8), ("Inf", si)];
        s_ord.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let (inf_str, l_ord_str) = match sp.live_figinf {
            Some(li) => {
                let mut l_ord = [("O", sp.live_circle), ("8", sp.live_fig8), ("Inf", li)];
                l_ord.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                (
                    format!("{:5.0}/{:<4.0}[{:3}-{:4}]", si, li, i_mn, i_mx),
                    format!("{}>{}>{}", l_ord[0].0, l_ord[1].0, l_ord[2].0),
                )
            }
            None => (
                format!("{:5.0}/ -  [{:3}-{:4}]", si, i_mn, i_mx),
                if sp.live_circle >= sp.live_fig8 {
                    "O>8".to_string()
                } else {
                    "8>O".to_string()
                },
            ),
        };
        println!(
            "{:<28} | {:5.0}/{:<4.0}[{:3}-{:4}] | {:5.0}/{:<4.0}[{:3}-{:4}] | {:>16} | {}>{}>{} vs {}",
            sp.id,
            sc, sp.live_circle, c_mn, c_mx,
            s8, sp.live_fig8, e_mn, e_mx,
            inf_str,
            s_ord[0].0, s_ord[1].0, s_ord[2].0,
            l_ord_str,
        );
    }
    println!(
        "  -> Ace All  ({:2} runs):  Spearman rho = {:+.3}, Kendall tau = {:+.3}, Pearson r = {:+.3}",
        ace_sim_all.len(),
        spearman(&ace_sim_all, &ace_live_all),
        kendall_tau(&ace_sim_all, &ace_live_all),
        pearson(&ace_sim_all, &ace_live_all),
    );
    println!(
        "  -> Path dominance: 8>Inf in {}/{} spots (live: {}/{}), O>Inf in {}/{} spots (live: {}/{})",
        fig8_beats_inf, inf_spots, inf_spots, inf_spots,
        circ_beats_inf, inf_spots, inf_spots, inf_spots,
    );

    if diag {
        println!("\n================================================================================");
        println!(" DETAILED PHYSICS DIAGNOSTICS (--diag)");
        println!("================================================================================");

        println!("\n[DIAG 1] 0-3 Triple Darts shot count & trace:");
        for sp in &DART_SPOTS {
            let (pf, sf) = run_single_dart_trace(&cfg, &map, sp.x, sp.y, 0, 3, TargetMode::First, &dart_events, false);
            let (pc, sc) = run_single_dart_trace(&cfg, &map, sp.x, sp.y, 0, 3, TargetMode::Close, &dart_events, false);
            println!(
                "  {:<26}: First={:3} ({:2} shots, {:.2} pops/shot) [Live {:3.0}] | Close={:3} ({:2} shots, {:.2} pops/shot) [Live {:3.0}]",
                sp.id, pf, sf, pf as f64 / sf.max(1) as f64, sp.live_first,
                pc, sc, pc as f64 / sc.max(1) as f64, sp.live_close,
            );
        }

        println!("\n[DIAG 2] 4-2 Juggernaut shot-by-shot trace:");
        for sp in &JUGG_SPOTS {
            println!("  * {} [First: Live={:.0}]", sp.id, sp.live_first);
            let (pf, sf) = run_single_dart_trace(&cfg, &map, sp.x, sp.y, 4, 2, TargetMode::First, &jugg_events, true);
            println!("    => TOTAL First={pf} ({sf} shots, {:.1} pops/shot)", pf as f64 / sf.max(1) as f64);
            println!("  * {} [Last: Live={:.0}]", sp.id, sp.live_last);
            let (pl, sl) = run_single_dart_trace(&cfg, &map, sp.x, sp.y, 4, 2, TargetMode::Last, &jugg_events, true);
            println!("    => TOTAL Last ={pl} ({sl} shots, {:.1} pops/shot)", pl as f64 / sl.max(1) as f64);
        }

        println!("\n[DIAG 3] 1-3 ODS Ace Dart vs Pineapple breakdown & Off-screen fraction:");
        for sp in &ACE_SPOTS {
            for (pname, path, live_opt) in [
                ("Circle", AceFlightPath::Circle, Some(sp.live_circle)),
                ("Fig8  ", AceFlightPath::FigureEight, Some(sp.live_fig8)),
                ("FigInf", AceFlightPath::FigureInfinite, sp.live_figinf),
            ] {
                let (tot, darts, off) = run_ace_breakdown(&cfg, &map, sp.x, sp.y, path, &ace_events, 12);
                let live_s = match live_opt {
                    Some(v) => format!("{:4.0}", v),
                    None => "  - ".to_string(),
                };
                println!(
                    "  {:<28} {} | tot={:6.1} (darts={:6.1}, pine={:5.1}) vs Live={} | offscreen={:5.1}%",
                    sp.id, pname, tot, darts, tot - darts, live_s, off * 100.0
                );
            }
        }

        println!("\n[DIAG 4] 1-3 ODS Ace figure_radius & circle_radius sensitivity sweep:");
        for &(cr, fr) in &[
            (196.0_f32, 120.0_f32),
            (196.0, 124.0),
            (196.0, 128.0),
            (196.0, 132.0),
            (196.0, 136.0),
        ] {
            let mut c2 = (*cfg).clone();
            c2.towers.monkey_ace.circle_radius = cr;
            c2.towers.monkey_ace.figure_radius = fr;
            let c2 = Arc::new(c2);
            let mut sim_v = Vec::new();
            let mut live_v = Vec::new();
            let mut n8 = 0;
            let mut no = 0;
            let mut summaries = Vec::new();
            for sp in &ACE_SPOTS {
                let (sc, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::Circle, &ace_events, 12);
                let (s8, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::FigureEight, &ace_events, 12);
                let (si, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::FigureInfinite, &ace_events, 12);
                sim_v.extend_from_slice(&[sc, s8]);
                live_v.extend_from_slice(&[sp.live_circle, sp.live_fig8]);
                if let Some(li) = sp.live_figinf {
                    sim_v.push(si);
                    live_v.push(li);
                    if s8 > si { n8 += 1; }
                    if sc > si { no += 1; }
                }
                summaries.push(format!("O={:.0}/8={:.0}/I={:.0}", sc, s8, si));
            }
            println!(
                "  cr={:5.1} fr={:5.1} | rho={:+.3} tau={:+.3} r={:+.3} | 8>I:{}/3 O>I:{}/3 | {}",
                cr, fr,
                spearman(&sim_v, &live_v),
                kendall_tau(&sim_v, &live_v),
                pearson(&sim_v, &live_v),
                n8, no,
                summaries.join(" | ")
            );
        }
    }
    if sweep {
        println!("\n================================================================================");
        println!(" PHYSICS HYPOTHESIS SWEEP (--sweep)");
        println!("================================================================================");

        println!("\n[SWEEP 1] 0-3 Triple Darts: effective targeting range (129 + delta) & proj_r & spread:");
        println!("  Live: user=115/125/119(125) | or3=99/98(100) | or2=98/97(98) | med=85/83(86) | or1=58/59(59)");
        for &(delta_r, proj_r, spread_deg, life_s) in &[
            (0.0_f32, 8.0_f32, 12.5_f32, 0.20_f32),
            (4.0, 8.0, 12.5, 0.20),
            (6.0, 8.0, 12.5, 0.20),
            (8.0, 8.0, 12.5, 0.20),
            (10.0, 8.0, 12.5, 0.20),
            (12.0, 8.0, 12.5, 0.20),
            (14.0, 8.0, 12.5, 0.20),
            (16.0, 8.0, 12.5, 0.20),
            (23.0, 8.0, 12.5, 0.20),
            (0.0, 5.5, 12.5, 0.20),
            (8.0, 5.5, 12.5, 0.20),
            (10.0, 5.5, 12.5, 0.20),
            (12.0, 5.5, 12.5, 0.20),
            (0.0, 8.0, 12.5, 0.25),
            (0.0, 8.0, 12.5, 0.30),
            (8.0, 8.0, 12.5, 0.25),
            (0.0, 8.0, 20.0, 0.20),
            (0.0, 8.0, 30.0, 0.20),
            (10.0, 8.0, 20.0, 0.20),
            (10.0, 8.0, 30.0, 0.20),
        ] {
            let mut c2 = (*cfg).clone();
            c2.towers.dart_monkey.base_range = 129.0 + delta_r;
            c2.towers.dart_monkey.base_projectile_radius = proj_r;
            c2.towers.dart_monkey.triple_dart_spread_deg = spread_deg;
            c2.towers.dart_monkey.base_projectile_lifetime_s = life_s;
            let c2 = Arc::new(c2);
            let mut sb_v = Vec::new();
            let mut lb_v = Vec::new();
            let mut sa_v = Vec::new();
            let mut la_v = Vec::new();
            for sp in &DART_SPOTS {
                let sf = run_single_dart(&c2, &map, sp.x, sp.y, 0, 3, TargetMode::First, &dart_events) as f64;
                let sc = run_single_dart(&c2, &map, sp.x, sp.y, 0, 3, TargetMode::Close, &dart_events) as f64;
                let sl = run_single_dart(&c2, &map, sp.x, sp.y, 0, 3, TargetMode::Last, &dart_events) as f64;
                let sb = sf.max(sc).max(if sp.live_last.is_some() { sl } else { 0.0 });
                sb_v.push(sb);
                lb_v.push(sp.live_best);
                sa_v.extend_from_slice(&[sf, sc]);
                la_v.extend_from_slice(&[sp.live_first, sp.live_close]);
                if let Some(ll) = sp.live_last {
                    sa_v.push(sl);
                    la_v.push(ll);
                }
            }
            println!(
                "  dr={:+4.1} pr={:3.1} sp={:4.1} lf={:.2} | best_rho={:+.3} all_rho={:+.3} all_r={:+.3} | best=[{:3.0},{:3.0},{:3.0},{:3.0},{:3.0}]",
                delta_r, proj_r, spread_deg, life_s,
                spearman(&sb_v, &lb_v),
                spearman(&sa_v, &la_v),
                pearson(&sa_v, &la_v),
                sb_v[0], sb_v[1], sb_v[2], sb_v[3], sb_v[4],
            );
        }

        println!("\n[SWEEP 2] 4-2 Juggernaut: range delta & proj_r & cooldown:");
        println!("  Live: or1=358/299 | old=149/277 | or2=275/179  (Live/2: or1=179/150 | old=75/139 | or2=138/90)");
        for &(delta_r, proj_r, cd_s, spd) in &[
            (0.0_f32, 16.5_f32, 1.40_f32, 360.0_f32),
            (10.0, 16.5, 1.40, 360.0),
            (12.5, 16.5, 1.40, 360.0),
            (25.0, 16.5, 1.40, 360.0),
            (0.0, 16.5, 1.05, 360.0),
            (0.0, 22.0, 1.40, 360.0),
            (0.0, 16.5, 1.40, 460.0),
            (-15.0, 16.5, 1.40, 360.0),
        ] {
            let mut c2 = (*cfg).clone();
            c2.towers.dart_monkey.juggernaut_range_bonus = 32.25 + delta_r;
            c2.towers.dart_monkey.juggernaut_projectile_radius = proj_r;
            c2.towers.dart_monkey.juggernaut_cooldown_s = cd_s;
            c2.towers.dart_monkey.juggernaut_projectile_speed = spd;
            let c2 = Arc::new(c2);
            let mut sa = Vec::new();
            let mut la = Vec::new();
            let mut s_str = Vec::new();
            for sp in &JUGG_SPOTS {
                let sf = run_single_dart(&c2, &map, sp.x, sp.y, 4, 2, TargetMode::First, &jugg_events) as f64;
                let sl = run_single_dart(&c2, &map, sp.x, sp.y, 4, 2, TargetMode::Last, &jugg_events) as f64;
                sa.extend_from_slice(&[sf, sl]);
                la.extend_from_slice(&[sp.live_first, sp.live_last]);
                s_str.push(format!("{:3.0}/{:3.0}", sf, sl));
            }
            println!(
                "  dr={:+5.1} pr={:4.1} cd={:.2} spd={:3.0} | all_rho={:+.3} all_r={:+.3} | {}",
                delta_r, proj_r, cd_s, spd,
                spearman(&sa, &la),
                pearson(&sa, &la),
                s_str.join(" | "),
            );
        }

        println!("\n[SWEEP 3] 1-3 ODS Ace: dart_lifetime_s & figure_radius around live-measured (cr=196, v=185, dspd=364):");
        println!("  Live: (288,334)=O913/8:1013/I797 | (224,238)=O924/8:882/I757 | (240,206)=O783/8:791/I702 | (254,520)=O737/8:612");
        for &(cr, fr, dlife, fspd) in &[
            (196.0_f32, 120.0_f32, 0.95_f32, 185.0_f32),
            (196.0, 124.0, 0.95, 185.0),
            (196.0, 128.0, 0.95, 185.0),
            (196.0, 128.0, 1.00, 185.0),
            (196.0, 128.0, 1.05, 185.0),
            (196.0, 132.0, 1.00, 185.0),
        ] {
            let mut c2 = (*cfg).clone();
            c2.towers.monkey_ace.circle_radius = cr;
            c2.towers.monkey_ace.figure_radius = fr;
            c2.towers.monkey_ace.dart_lifetime_s = dlife;
            c2.towers.monkey_ace.flight_speed = fspd;
            let c2 = Arc::new(c2);
            let mut sim_v = Vec::new();
            let mut live_v = Vec::new();
            let mut n8 = 0;
            let mut no = 0;
            let mut summaries = Vec::new();
            for sp in &ACE_SPOTS {
                let (sc, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::Circle, &ace_events, 12);
                let (s8, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::FigureEight, &ace_events, 12);
                let (si, _, _) = run_ace_phase_avg(&c2, &map, sp.x, sp.y, AceFlightPath::FigureInfinite, &ace_events, 12);
                sim_v.extend_from_slice(&[sc, s8]);
                live_v.extend_from_slice(&[sp.live_circle, sp.live_fig8]);
                if let Some(li) = sp.live_figinf {
                    sim_v.push(si);
                    live_v.push(li);
                    if s8 > si { n8 += 1; }
                    if sc > si { no += 1; }
                }
                summaries.push(format!("O={:.0}/8={:.0}/I={:.0}", sc, s8, si));
            }
            println!(
                "  cr={:5.1} fr={:5.1} dl={:.2} v={:3.0} | rho={:+.3} tau={:+.3} r={:+.3} | 8>I:{}/3 O>I:{}/3 | {}",
                cr, fr, dlife, fspd,
                spearman(&sim_v, &live_v),
                kendall_tau(&sim_v, &live_v),
                pearson(&sim_v, &live_v),
                n8, no,
                summaries.join(" | ")
            );
        }
    }

    if oracle {
        println!("\n================================================================================");
        println!(" CALIBRATED OFFSIDE PLACEMENT ORACLE (Top-5 per role + User Dart Spot Ranking)");
        println!("================================================================================");
        let rep = compute_placement_oracle(&cfg, &map, &PlacementOracleConfig::default());
        println!("sim_hash = {}", cfg.sim_hash(&[map.as_ref()]));
        for role_res in [&rep.dart_trip, &rep.dart_jugg, &rep.dart_smfc, &rep.ace_ods] {
            println!("\n[{}] ({} legal spots, {:.2}s):", role_res.role, role_res.all_spots.len(), role_res.elapsed_s);
            for (rank, sp) in role_res.top_k.iter().take(5).enumerate() {
                println!(
                    "  #{}: ({:5.1}, {:5.1}) | total={:6.1} (ai={:6.1}, sent={:6.1}) | p={:.2}%",
                    rank + 1, sp.x, sp.y, sp.score_total, sp.score_ai, sp.score_sent, sp.percentile * 100.0
                );
            }
        }
        // Check exact rank of user_dart (238.6, 335.0) / nearest grid point (240, 334) and old spots!
        let mut sorted = rep.dart_trip.all_spots.clone();
        sorted.sort_by(|a, b| b.score_total.total_cmp(&a.score_total));
        println!("\n[dart_trip] Live-tested spots in calibrated oracle (N={}):", sorted.len());
        for &(label, qx, qy) in &[
            ("user_dart (238.6,335.0)", 238.6_f32, 335.0_f32),
            ("trip_oracle_3 (224,254)", 224.0, 254.0),
            ("trip_oracle_2 (248,334)", 248.0, 334.0),
            ("trip_median (120,558)", 120.0, 558.0),
            ("trip_oracle_1 (200,230)", 200.0, 230.0),
        ] {
            if let Some((rank0, sp)) = sorted
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.x - qx).hypot(a.y - qy);
                    let db = (b.x - qx).hypot(b.y - qy);
                    da.total_cmp(&db)
                })
            {
                println!(
                    "  {:<25} -> grid ({:5.1},{:5.1}) d={:.1}px | rank #{:4}/{} (p={:5.2}%) | total={:5.1} (ai={:5.1}, sent={:5.1})",
                    label, sp.x, sp.y, (sp.x - qx).hypot(sp.y - qy),
                    rank0 + 1, sorted.len(), sp.percentile * 100.0,
                    sp.score_total, sp.score_ai, sp.score_sent
                );
            }
        }
    }
    let _ = DT;
}
