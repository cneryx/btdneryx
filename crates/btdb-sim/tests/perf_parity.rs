use btdb_sim::bots::{MetaLoadout, MetaLoadoutBot, ProFarmBot};
use btdb_sim::obs::{extract_observation_into_bf16, OBS_DIM};
use btdb_sim::{Action, BattleMap, GameConfig, MapConfig, MatchState, SpatialScratch, TowerKind};
use std::path::PathBuf;
use std::sync::Arc;

fn fnv_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x100000001b3)
}

fn state_checksum(st: &MatchState) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv_u64(h, st.tick);
    h = fnv_u64(h, st.round as u64);
    for p in &st.players {
        h = fnv_u64(h, p.lives as u64);
        h = fnv_u64(h, p.cash.to_bits() as u64);
        h = fnv_u64(h, p.eco.to_bits() as u64);
        h = fnv_u64(h, p.total_pops);
        h = fnv_u64(h, p.bloons.len() as u64);
        h = fnv_u64(h, p.projectiles.len() as u64);
        h = fnv_u64(h, p.towers.len() as u64);
        for b in &p.bloons {
            h = fnv_u64(h, b.id as u64);
            h = fnv_u64(h, ((b.kind as u64) << 32) | (b.hp as u32 as u64));
            h = fnv_u64(h, b.dist.to_bits() as u64);
        }
        for pr in &p.projectiles {
            h = fnv_u64(h, pr.x.to_bits() as u64);
            h = fnv_u64(h, pr.y.to_bits() as u64);
            h = fnv_u64(h, pr.pierce_left as u64);
        }
    }
    let mut obs = [0u16; OBS_DIM];
    extract_observation_into_bf16(st, 0, &mut obs);
    for &v in &obs {
        h = fnv_u64(h, v as u64);
    }
    h
}

fn load_maps(cfg: &GameConfig) -> Vec<Arc<BattleMap>> {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let dr = cfg.towers.dart_monkey.footprint_radius;
    let ar = cfg.towers.monkey_ace.footprint_radius;
    let fr = cfg.towers.banana_farm.footprint_radius;
    let mut maps = Vec::new();
    for slug in ["offside", "battle_river", "indoor_pools", "yin_yang"] {
        let p = data_dir.join("maps").join(format!("{slug}.toml"));
        let mc = MapConfig::load_from_file(&p).expect("load map");
        maps.push(Arc::new(BattleMap::from_config_with_radii(&mc, dr, ar, fr)));
    }
    maps.push(Arc::new(BattleMap::generate_synthetic(1001, dr, ar, fr)));
    maps.push(Arc::new(BattleMap::generate_synthetic(1007, dr, ar, fr)));
    maps
}

#[test]
fn golden_bit_exact_simulation_parity() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load cfg"));
    let maps = load_maps(&cfg);
    let mut sc = SpatialScratch::new();
    let mut a0 = Vec::with_capacity(8);
    let mut a1 = Vec::with_capacity(8);

    // 1. ProFarm mirror across 6 maps (R1 + R17)
    let mut h_profarm = 0xcbf29ce484222325u64;
    for (i, m) in maps.iter().enumerate() {
        let sr = if i % 2 == 0 { 1 } else { 17 };
        let mut st = MatchState::new_at_round(cfg.clone(), m.clone(), sr);
        let mut b0 = ProFarmBot::new();
        let mut b1 = ProFarmBot::new();
        for step in 0..400 {
            if st.is_done() { break; }
            b0.decide_into(&st, 0, &mut a0);
            b1.decide_into(&st, 1, &mut a1);
            for sub in 0..5 {
                if st.is_done() { break; }
                if sub == 0 { st.step_with_scratch(&a0, &a1, &mut sc); }
                else { st.step_with_scratch(&[], &[], &mut sc); }
            }
            if step % 50 == 49 {
                h_profarm = fnv_u64(h_profarm, state_checksum(&st));
            }
        }
        h_profarm = fnv_u64(h_profarm, state_checksum(&st));
    }

    // 2. Heavy RL Combat (12 Darts + 3 Aces + R18 rushes, crossing small & dense counts)
    let r13_idx = cfg.send_index_by_name("CamoRegrowRainbows").unwrap_or(10);
    let mut h_heavy = 0xcbf29ce484222325u64;
    for m in &maps[..4] {
        let mut st = MatchState::new_at_round(cfg.clone(), m.clone(), 18);
        for p_idx in 0..2 {
            st.players[p_idx].cash = 200_000.0;
            st.players[p_idx].lives = 5000;
            let tz = &m.tactical_zones;
            let mut placed = 0;
            for i in 0..16 {
                if tz.dart_valid[i] && placed < 12 {
                    let [x, y] = tz.dart_zones[i];
                    if matches!(st.apply_action(p_idx, Action::Place { kind: TowerKind::DartMonkey, x, y }), btdb_sim::ActionResult::Applied) {
                        let tid = st.players[p_idx].towers.last().unwrap().id;
                        if placed < 2 {
                            for _ in 0..4 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 0 }); }
                            for _ in 0..2 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 1 }); }
                        } else {
                            for _ in 0..2 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 0 }); }
                            for _ in 0..3 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 1 }); }
                        }
                        placed += 1;
                    }
                }
            }
            let mut aces = 0;
            for i in 0..4 {
                if tz.ace_valid[i] && aces < 3 {
                    let [x, y] = tz.ace_zones[i];
                    if matches!(st.apply_action(p_idx, Action::Place { kind: TowerKind::MonkeyAce, x, y }), btdb_sim::ActionResult::Applied) {
                        let tid = st.players[p_idx].towers.last().unwrap().id;
                        if aces < 2 {
                            for _ in 0..2 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 0 }); }
                            for _ in 0..3 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 1 }); }
                        } else {
                            for _ in 0..3 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 0 }); }
                            for _ in 0..2 { st.apply_action(p_idx, Action::Upgrade { tower_id: tid, path: 1 }); }
                        }
                        aces += 1;
                    }
                }
            }
        }
        let send = [Action::SendBloon { send_idx: r13_idx }];
        for step in 0..160 {
            if st.is_done() { break; }
            for sub in 0..5 {
                if sub == 0 && (step % 2 == 0) { st.step_with_scratch(&send, &send, &mut sc); }
                else { st.step_with_scratch(&[], &[], &mut sc); }
            }
            if step % 40 == 39 {
                h_heavy = fnv_u64(h_heavy, state_checksum(&st));
            }
        }
        h_heavy = fnv_u64(h_heavy, state_checksum(&st));
    }

    // 3. All 9 MetaLoadoutBots vs ProFarmBot
    let loadouts = [
        MetaLoadout::NinjaFarmIce, MetaLoadout::TackFarmWiz, MetaLoadout::BoatFarmWiz,
        MetaLoadout::NinjaFarmMortar, MetaLoadout::CobraBombMortar, MetaLoadout::HeliFarmIce,
        MetaLoadout::BoomerFarmSub, MetaLoadout::NinjaIceVillage, MetaLoadout::HeliIceVillage,
    ];
    let mut h_meta = 0xcbf29ce484222325u64;
    for (i, &lo) in loadouts.iter().enumerate() {
        let mut st = MatchState::new_at_round(cfg.clone(), maps[i % maps.len()].clone(), 1);
        let mut b0 = ProFarmBot::new();
        let mut b1 = MetaLoadoutBot::new(lo, true);
        for _ in 0..400 {
            if st.is_done() { break; }
            b0.decide_into(&st, 0, &mut a0);
            b1.decide_into(&st, 1, &mut a1);
            for sub in 0..5 {
                if st.is_done() { break; }
                if sub == 0 { st.step_with_scratch(&a0, &a1, &mut sc); }
                else { st.step_with_scratch(&[], &[], &mut sc); }
            }
        }
        h_meta = fnv_u64(h_meta, state_checksum(&st));
    }

    // Golden checksums locked for btdb-sim-v2026.5-parity (v2026.4 parity + BTDB1 v6.24
    // GroupedRainbows count=3, eco_delta=3.0; SIM-01 SMFC 15s, SIM-02 Plantation $1500 /
    // Long Life $250 / Bank +$30 eco, SIM-03 4s global power/spikes CD, SIM-04 GroupedZebras R11 +
    // plain $550 GroupedRainbows, SIM-05 RoadSpikePile bonus non-cascade, SIM-06 SetTarget 0s CD,
    // SIM-07 3-x Spike-o-pult +1/+3 path-2 pierce crosspath).
    assert_eq!(h_profarm, 0x034a0e97672c941c, "ProFarm mirror parity diverged!");
    assert_eq!(h_heavy, 0x9aa577aa7f07cd64, "Heavy RL combat parity diverged!");
    assert_eq!(h_meta, 0x37d161fede030569, "MetaLoadouts parity diverged!");
}

#[test]
fn grouped_rainbows_v2026_5_parity() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load cfg"));
    let maps = load_maps(&cfg);
    let mut sc = SpatialScratch::new();

    let gr_idx = cfg
        .send_index_by_name("GroupedRainbows")
        .expect("GroupedRainbows must exist in data/sends.toml");
    let spec = &cfg.sends[gr_idx];
    assert_eq!(spec.unlock_round, 13, "GroupedRainbows must unlock at R13");
    assert_eq!(spec.count, 3, "BTDB1 v6.24 GroupedRainbows spawns 3 Rainbows");
    assert!((spec.cost - 550.0).abs() < 1e-4, "GroupedRainbows cost must be $550");
    assert!((spec.eco_delta - 3.0).abs() < 1e-4, "GroupedRainbows eco_delta must be +3.0");
    assert!(!spec.camo && !spec.regrow, "Plain GroupedRainbows must be non-camo, non-regrow");

    // Verify rejected before R13, applied at R13+, deducts $550, adds +3 eco, and spawns 3 plain Rainbows
    let mut st_r12 = MatchState::new_at_round(cfg.clone(), maps[0].clone(), 12);
    st_r12.pregame_remaining_s = 0.0;
    st_r12.players[0].cash = 5_000.0;
    assert_ne!(
        st_r12.apply_action(0, Action::SendBloon { send_idx: gr_idx }),
        btdb_sim::ActionResult::Applied,
        "GroupedRainbows must not be legal on R12"
    );

    let mut st_a = MatchState::new_at_round(cfg.clone(), maps[0].clone(), 13);
    st_a.pregame_remaining_s = 0.0;
    st_a.players[0].cash = 5_000.0;
    st_a.players[0].lives = 5_000;
    st_a.players[1].lives = 5_000;
    let eco_before = st_a.players[0].eco;
    let cash_before = st_a.players[0].cash;
    assert_eq!(
        st_a.apply_action(0, Action::SendBloon { send_idx: gr_idx }),
        btdb_sim::ActionResult::Applied,
        "GroupedRainbows must be legal on R13"
    );
    assert!((st_a.players[0].cash - (cash_before - 550.0)).abs() < 1e-3);
    assert!((st_a.players[0].eco - (eco_before + 3.0)).abs() < 1e-3);

    // Run 15 ticks (0.75s, > 2 * 0.15s spacing) so all 3 Rainbows are live on opponent's track
    let mut st_b = MatchState::new_at_round(cfg.clone(), maps[0].clone(), 13);
    st_b.pregame_remaining_s = 0.0;
    st_b.players[0].cash = 5_000.0;
    st_b.players[0].lives = 5_000;
    st_b.players[1].lives = 5_000;
    assert_eq!(
        st_b.apply_action(0, Action::SendBloon { send_idx: gr_idx }),
        btdb_sim::ActionResult::Applied
    );
    for _ in 0..15 {
        st_a.step_with_scratch(&[], &[], &mut sc);
        st_b.step_with_scratch(&[], &[], &mut sc);
    }
    let spawned_rainbows = st_a.players[1]
        .bloons
        .iter()
        .filter(|b| b.kind == btdb_sim::BloonKind::Rainbow && !b.camo && !b.regrow)
        .count();
    assert_eq!(
        spawned_rainbows, 3,
        "Expected 3 plain non-camo non-regrow Rainbows on opponent track, got {spawned_rainbows}"
    );
    assert_eq!(
        state_checksum(&st_a),
        state_checksum(&st_b),
        "GroupedRainbows simulation must be bit-exact deterministic"
    );
}
