use btdb_sim::bots::{find_best_spot, Bot, DfaStandardBot};
use btdb_sim::{
    Action, ActionResult, GameConfig, MatchState, OffsideMap, ReplayFile, TowerKind, Winner,
    OBS_DIM, TICK_HZ,
};
use rayon::prelude::*;
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn data_dir() -> PathBuf {
    let cwd_data = PathBuf::from("data");
    if cwd_data.exists() {
        return cwd_data;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

fn load_env() -> (Arc<GameConfig>, Arc<OffsideMap>) {
    let dir = data_dir();
    let cfg = Arc::new(GameConfig::load_from_dir(&dir).unwrap_or_else(|e| {
        eprintln!("Error loading config from {}: {e}", dir.display());
        std::process::exit(1);
    }));
    let map = Arc::new(OffsideMap::from_config(&cfg.map));
    (cfg, map)
}

fn cmd_bench(matches: usize) {
    let (cfg, map) = load_env();
    let threads = rayon::current_num_threads();
    println!(
        "Benchmarking Offside DFA simulator: {matches} full matches across {threads} threads (OBS_DIM={OBS_DIM})..."
    );

    let start = Instant::now();
    let results: Vec<(u64, u32, Option<Winner>)> = (0..matches)
        .into_par_iter()
        .map(|i| {
            let mut st = MatchState::new(cfg.clone(), map.clone());
            let mut b0 = DfaStandardBot::new(i % 2 == 0);
            let mut b1 = DfaStandardBot::new(i % 2 == 1);
            // Cap at 60,000 ticks (~16.6 min game time) per bench match
            while !st.is_done() && st.tick < 60_000 {
                let a0 = b0.decide(&st, 0);
                let a1 = b1.decide(&st, 1);
                st.step(&a0, &a1);
            }
            (st.tick, st.round, st.winner)
        })
        .collect();

    let elapsed = start.elapsed().as_secs_f64();
    let total_ticks: u64 = results.iter().map(|r| r.0).sum();
    let avg_ticks = total_ticks as f64 / matches.max(1) as f64;
    let avg_round: f64 =
        results.iter().map(|r| r.1 as f64).sum::<f64>() / matches.max(1) as f64;
    let p0_wins = results
        .iter()
        .filter(|r| r.2 == Some(Winner::Player0))
        .count();
    let p1_wins = results
        .iter()
        .filter(|r| r.2 == Some(Winner::Player1))
        .count();

    let ticks_per_sec = total_ticks as f64 / elapsed.max(1e-9);
    let realtime_x = ticks_per_sec / TICK_HZ as f64;
    let matches_per_hr = (matches as f64 / elapsed.max(1e-9)) * 3600.0;

    println!("--------------------------------------------------");
    println!("Wall time        : {:.3} s", elapsed);
    println!("Total ticks      : {}", total_ticks);
    println!("Throughput       : {:.0} ticks/sec ({:.0}x real-time)", ticks_per_sec, realtime_x);
    println!("Match rate       : {:.0} full matches/hour", matches_per_hr);
    println!("Avg match length : {:.0} ticks ({:.1}s game time), avg round {:.1}", avg_ticks, avg_ticks / TICK_HZ as f64, avg_round);
    println!("Outcomes         : P0 wins={p0_wins}, P1 wins={p1_wins}, other={}", matches - p0_wins - p1_wins);
    println!("--------------------------------------------------");
}

fn cmd_demo(out_path: &str) {
    let (cfg, map) = load_env();
    let mut st = MatchState::new(cfg.clone(), map.clone());
    let mut b0 = DfaStandardBot::new(false);
    let mut b1 = DfaStandardBot::new(true);

    let sample_every_ticks: u64 = 6; // 10 Hz replay snapshots
    let mut replay = ReplayFile::new(&st, TICK_HZ / sample_every_ticks as f32, b0.name(), b1.name());
    replay.push_frame(&st);

    let mut last_printed_round = 0u32;
    while !st.is_done() && st.tick < 60_000 {
        let a0 = b0.decide(&st, 0);
        let a1 = b1.decide(&st, 1);
        st.step(&a0, &a1);

        if st.tick % sample_every_ticks == 0 {
            replay.push_frame(&st);
        }
        if st.round != last_printed_round {
            last_printed_round = st.round;
            println!(
                "R{:02} @ {:5.1}s | P0: ${:6.0} eco={:4.0} lives={:3} towers={:2} | P1: ${:6.0} eco={:4.0} lives={:3} towers={:2}",
                st.round,
                st.time_s,
                st.players[0].cash,
                st.players[0].eco,
                st.players[0].lives,
                st.players[0].towers.len(),
                st.players[1].cash,
                st.players[1].eco,
                st.players[1].lives,
                st.players[1].towers.len(),
            );
        }
    }

    replay.winner = st.winner;
    replay.push_frame(&st);
    replay.save_json(out_path).unwrap_or_else(|e| {
        eprintln!("Failed saving replay: {e}");
        std::process::exit(1);
    });

    println!(
        "\nDemo finished on Round {} ({:.1}s, {} ticks). Winner: {:?}. Saved {} frames to {}",
        st.round,
        st.time_s,
        st.tick,
        st.winner,
        replay.frames.len(),
        out_path
    );
}

fn cmd_calibrate() {
    let (cfg, map) = load_env();
    println!("=== Offside DFA Calibration Report ===");
    println!("Half-field size        : {:.0} x {:.0} px (canonical left side)", map.width, map.height);
    println!(
        "AI track length        : {:.1} px ({:.2} RBS @ {:.1} px/s)",
        map.ai_path.total_length,
        map.ai_rbs(cfg.bloons.red_speed_px_per_s),
        cfg.bloons.red_speed_px_per_s
    );
    println!(
        "Sent track length      : {:.1} px ({:.2} RBS @ {:.1} px/s)",
        map.sent_path.total_length,
        map.sent_path.total_length / cfg.bloons.red_speed_px_per_s,
        cfg.bloons.red_speed_px_per_s
    );
    println!("Track collision half-w : {:.1} px", map.track_collision_half_width);
    println!(
        "Footprints (Dart/Farm/Ace): {:.1} / {:.1} / {:.1} px",
        cfg.towers.dart_monkey.footprint_radius,
        cfg.towers.banana_farm.footprint_radius,
        cfg.towers.monkey_ace.footprint_radius
    );

    // Measure greedy max Banana Farm packing capacity on Offside
    let mut pack_st = MatchState::new(cfg.clone(), map.clone());
    pack_st.players[0].cash = 1_000_000.0;
    let mut farms_packed = 0usize;
    for &[x, y] in &map.rl_grid_points {
        if pack_st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x, y })
            == ActionResult::Applied
        {
            farms_packed += 1;
        }
    }
    println!("Greedy Farm packing    : {farms_packed} Banana Farms fit on 8px grid");

    // Solo 0-0 Dart vs Round 1 natural Reds
    let mut r1 = MatchState::new(cfg.clone(), map.clone());
    if let Some((x, y)) = find_best_spot(&r1, 0, TowerKind::DartMonkey, 265.0, 178.0) {
        r1.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y });
    }
    while r1.round == 1 && r1.tick < 2400 {
        r1.step(&[], &[]);
    }
    println!(
        "Solo 0-0 Dart vs R1    : finished R1 @ {:.2}s | lives={}/{} | pops={}",
        r1.time_s,
        r1.players[0].lives,
        cfg.rounds.starting_lives,
        r1.players[0].total_pops
    );

    // Solo 0-3 Trip Dart vs R1..R5
    let mut r5 = MatchState::new(cfg.clone(), map.clone());
    r5.players[0].cash = 2000.0;
    if let Some((x, y)) = find_best_spot(&r5, 0, TowerKind::DartMonkey, 265.0, 178.0) {
        r5.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y });
        let tid = r5.players[0].towers[0].id;
        for _ in 0..3 {
            r5.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
        }
    }
    while r5.round <= 5 && r5.tick < 12_000 && !r5.is_done() {
        r5.step(&[], &[]);
    }
    println!(
        "Solo 0-3 Dart vs R1-R5 : reached R{} @ {:.2}s | lives={}/{} | pops={}",
        r5.round,
        r5.time_s,
        r5.players[0].lives,
        cfg.rounds.starting_lives,
        r5.players[0].total_pops
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
            cmd_bench(n);
        }
        Some("demo") => {
            let out = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("replays/demo_offside.json");
            cmd_demo(out);
        }
        Some("calibrate") => cmd_calibrate(),
        _ => {
            println!("btdneryx Offside DFA Simulator CLI");
            println!("Usage:");
            println!("  btdb-cli calibrate              Run Offside geometry & micro calibration report");
            println!("  btdb-cli demo [out.json]        Simulate a DFA match & export replay JSON");
            println!("  btdb-cli bench [num_matches]    Multi-threaded throughput benchmark");
        }
    }
}
