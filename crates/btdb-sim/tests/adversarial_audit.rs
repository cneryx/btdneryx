use std::path::PathBuf;
use std::sync::Arc;

use btdb_sim::action::{Action, ActionResult};
use btdb_sim::bloon::{Bloon, BloonStatusTable, DamageType};
use btdb_sim::bots::{MetaLoadout, MetaLoadoutBot, ProFarmBot};
use btdb_sim::config::{BloonKind, GameConfig, MapConfig};
use btdb_sim::map::{BattleMap, NUM_DART_ZONES};
use btdb_sim::obs::{
    extract_global_scalars_into_bf16, extract_global_scalars_p1_from_p0_bf16,
    extract_observation_into_bf16, extract_observation_into_bf16_cached,
    extract_observation_v3_into_bf16, extract_observations_both_into_bf16,
    f32_slice_to_bf16, f32_to_bf16_rne, GLOBAL_FEAT_DIM, OBS_DIM, V3_OBS_DIM,
};
use btdb_sim::projectile::{HitIdArena, HitIds};
use btdb_sim::state::MatchState;
use btdb_sim::tower::{TargetMode, Tower, TowerKind};

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
}

fn load_cfg_and_maps() -> (Arc<GameConfig>, Vec<Arc<BattleMap>>) {
    let dir = data_dir();
    let cfg = Arc::new(GameConfig::load_from_dir(&dir).expect("load GameConfig"));
    let mut maps = Vec::new();
    let maps_dir = dir.join("maps");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&maps_dir)
        .expect("read data/maps")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
        .collect();
    paths.sort();
    for p in paths {
        let mc = MapConfig::load_from_file(&p).expect("load map toml");
        maps.push(Arc::new(BattleMap::from_config(&mc)));
    }
    // Also add 4 synthetic maps (including 2-lane)
    let dr = cfg.towers.dart_monkey.footprint_radius;
    let ar = cfg.towers.monkey_ace.footprint_radius;
    let fr = cfg.towers.banana_farm.footprint_radius;
    for seed in [11u64, 22, 33, 44] {
        maps.push(Arc::new(BattleMap::generate_synthetic(seed, dr, ar, fr)));
    }
    (cfg, maps)
}

#[test]
fn audit_1_bf16_simd_exact_match_and_edge_cases() {
    let specials: [f32; 16] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        1e-40, // subnormal
        -1e-40,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x3F80_8000), // exact tie -> even (0)
        f32::from_bits(0x3F81_8000), // exact tie -> even (round up)
        f32::from_bits(0xBF80_8000), // negative exact tie -> even
        f32::from_bits(0xBF81_8000), // negative exact tie -> round up
    ];
    let mut dst_sp = [0u16; 16];
    f32_slice_to_bf16(&specials, &mut dst_sp);
    for (i, &v) in specials.iter().enumerate() {
        let exp = f32_to_bf16_rne(v);
        assert_eq!(
            dst_sp[i], exp,
            "f32_slice_to_bf16 mismatch on special[{i}]={v:?} (bits={:#010x}): got {:#06x} vs {:#06x}",
            v.to_bits(), dst_sp[i], exp
        );
    }

    // Fuzz all tail lengths 1..=135 with pseudo-random finite & extreme floats
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u32 = || -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32
    };
    for len in 1..=135 {
        let mut src = Vec::with_capacity(len);
        for _ in 0..len {
            let b = next_u32();
            src.push(f32::from_bits(b));
        }
        let mut dst = vec![0u16; len];
        f32_slice_to_bf16(&src, &mut dst);
        for i in 0..len {
            let exp = f32_to_bf16_rne(src[i]);
            assert_eq!(
                dst[i], exp,
                "f32_slice_to_bf16 mismatch at len={len}, i={i}, bits={:#010x}",
                src[i].to_bits()
            );
        }
    }
    println!("[PASS] audit_1_bf16_simd_exact_match_and_edge_cases");
}

#[test]
fn audit_2_hit_ids_high_pierce_and_large_entity_ids() {
    let mut h = HitIds::new();
    let mut arena = HitIdArena::new();
    assert!(h.is_empty());
    // Push 120 bloon IDs crossing u16::MAX (65535 -> 65655) and crossing Inline(7) -> Arena spill!
    let base = 65530u32;
    for k in 0..120u32 {
        let id = base + k;
        assert!(!h.contains(id, &arena), "false positive before push id={id}");
        h.push(id, &mut arena);
        assert!(h.contains(id, &arena), "missing id={id} immediately after push");
    }
    // Ensure NO u16 aliasing (id + 65536 must NOT match id!)
    for k in 0..120u32 {
        let id = base + k;
        assert!(h.contains(id, &arena));
        assert!(
            !h.contains(id.wrapping_add(65536), &arena),
            "CRITICAL: HitIds u16 truncation/aliasing detected for id={id}!"
        );
    }
    h.clear();
    assert!(h.is_empty());
    assert!(!h.contains(base, &arena));
    h.release(&mut arena);

    // Live Juggernaut (pierce=100) + Spike-o-pult (pierce=50) vs 110 high-ID bloons
    let (cfg, maps) = load_cfg_and_maps();
    let offside = maps.iter().find(|m| m.slug == "offside").unwrap().clone();
    let mut st = MatchState::new_at_round(cfg.clone(), offside.clone(), 1);
    st.pregame_remaining_s = 0.0;
    st.players[0].cash = 50_000.0;
    st.players[0].next_entity_id = 70_000; // > u16::MAX!
    // Place 4-0 Juggernaut on Offside's first valid tactical zone
    let [jx, jy] = offside.tactical_zones.dart_zones[0];
    let res = st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: jx, y: jy });
    assert_eq!(res, ActionResult::Applied);
    let jid = st.players[0].towers.last().unwrap().id;
    for _ in 0..4 {
        assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: jid, path: 0 }), ActionResult::Applied);
    }
    // Find a track distance right next to (jx, jy) so the Juggernaut ball hits the stack!
    let mut best_d = 100.0_f32;
    let mut best_dist2 = f32::INFINITY;
    let mut d = 40.0_f32;
    while d < offside.ai_path.total_length - 160.0 {
        let (px, py) = offside.ai_path.sample_pos(d);
        let d2 = (px - jx) * (px - jx) + (py - jy) * (py - jy);
        if d2 < best_dist2 {
            best_dist2 = d2;
            best_d = d;
        }
        d += 4.0;
    }
    // Spawn 110 Blues tightly spaced right in front of Juggernaut (pierce = 100)
    for k in 0..110u32 {
        let id = st.players[0].next_entity_id;
        st.players[0].next_entity_id += 1;
        let b = btdb_sim::bloon::Bloon::spawn(
            id,
            BloonKind::Blue,
            BloonKind::Blue,
            (best_d + (k as f32) * 0.5).min(offside.ai_path.total_length - 10.0),
            false,
            false,
            false,
            12,
            &cfg.bloons,
            &offside,
        );
        st.players[0].bloons.push(b);
    }
    // Step 15 ticks so Juggernaut fires 1 ball (cooldown ~1.0s = 20 ticks)
    for _ in 0..12 {
        st.step(&[], &[]);
    }
    let pops = st.players[0].towers[0].pops;
    // 1 Juggernaut ball (damage=2, pierce=100) against Blues (2 RBE each, 1 damage pops Blue->Red, leftover=1 pops Red->dead!)
    // Max possible pops from 1 ball = 100 * 2 = 200 (must NOT exceed 200 by re-hitting the same bloon!)
    assert!(
        pops > 0 && pops <= 200,
        "Juggernaut single ball pops out of authentic range (0..=200): got {pops}"
    );
    println!("[PASS] audit_2_hit_ids_high_pierce_and_large_entity_ids (1 Jugg ball pops={pops})");
}

#[test]
fn audit_3_chaotic_1500_steps_cached_obs_and_cobra_count_exact() {
    let (cfg, maps) = load_cfg_and_maps();
    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut next_u = || -> usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as usize
    };

    let mut st = MatchState::new_at_round(cfg.clone(), maps[0].clone(), 1);
    let mut cached_buf = vec![0xBEEFu16; OBS_DIM];
    let mut last_ver = [u32::MAX; 2];
    let mut last_dyn = [true; 2];
    let mut last_ptr = 0usize;

    let mut fresh0 = vec![0u16; OBS_DIM];
    let mut fresh1 = vec![0u16; OBS_DIM];
    let mut both0 = vec![0u16; OBS_DIM];
    let mut both1 = vec![0u16; OBS_DIM];
    let mut g1_from_g0 = vec![0u16; GLOBAL_FEAT_DIM];
    let mut g1_fresh = vec![0u16; GLOBAL_FEAT_DIM];
    let mut v3_buf = vec![0u16; V3_OBS_DIM];

    let mut bot0 = ProFarmBot::new();
    let mut bot1 = MetaLoadoutBot::new(MetaLoadout::CobraBombMortar, true);
    let mut a0 = Vec::new();
    let mut a1 = Vec::new();

    let loadouts = [
        MetaLoadout::NinjaFarmIce,
        MetaLoadout::TackFarmWiz,
        MetaLoadout::BoatFarmWiz,
        MetaLoadout::NinjaFarmMortar,
        MetaLoadout::CobraBombMortar,
        MetaLoadout::HeliFarmIce,
        MetaLoadout::BoomerFarmSub,
        MetaLoadout::NinjaIceVillage,
        MetaLoadout::HeliIceVillage,
    ];

    for step in 0..1500usize {
        // Periodically reset / swap map / change drill round / switch meta bot!
        if step > 0 && step % 150 == 0 {
            let mi = next_u() % maps.len();
            let start_rnd = [1u32, 11, 17, 21][next_u() % 4];
            st.reset_with_map(maps[mi].clone(), start_rnd);
            bot0.reset();
            bot1 = MetaLoadoutBot::new(loadouts[next_u() % loadouts.len()], true);
            // Mirror EnvSlot::reset_in_place: clear last_ptr!
            last_ptr = 0;
        }

        // Inject chaotic actions on top of bots (Banks, SMFC, GZ, Sell, SetTarget, Boosts, Spikes, Sends)
        bot0.decide_into(&st, 0, &mut a0);
        bot1.decide_into(&st, 1, &mut a1);

        if step % 17 == 0 {
            st.players[0].cash += 5000.0;
            st.players[1].cash += 5000.0;
        }
        if step % 23 == 0 {
            // Try placing & upgrading a Bank (0-3 Farm) or SMFC or GZ or COBRA
            let pid = step % 2;
            let kind = [
                TowerKind::BananaFarm,
                TowerKind::DartMonkey,
                TowerKind::MonkeyAce,
                TowerKind::Cobra,
                TowerKind::MonkeyVillage,
                TowerKind::SpikeFactory,
            ][next_u() % 6];
            if let Some((x, y)) = btdb_sim::bots::pick_best_coverage_zone(&st, pid, kind, 0) {
                let act = Action::Place { kind, x, y };
                if pid == 0 { a0.push(act); } else { a1.push(act); }
            }
        }
        if step % 19 == 0 {
            // Upgrade path 1 (Banks, SMFC, GZ, abilities)
            for pid in 0..2 {
                if !st.players[pid].towers.is_empty() {
                    let ti = next_u() % st.players[pid].towers.len();
                    let tid = st.players[pid].towers[ti].id;
                    let path = (next_u() % 2) as u8;
                    let act = Action::Upgrade { tower_id: tid, path };
                    if pid == 0 { a0.push(act); } else { a1.push(act); }
                }
            }
        }
        if step % 29 == 0 {
            // Toggle TargetMode
            for pid in 0..2 {
                if !st.players[pid].towers.is_empty() {
                    let ti = next_u() % st.players[pid].towers.len();
                    let tid = st.players[pid].towers[ti].id;
                    let mode = [TargetMode::First, TargetMode::Last, TargetMode::Close, TargetMode::Strong][next_u() % 4];
                    let act = Action::SetTarget { tower_id: tid, mode };
                    if pid == 0 { a0.push(act); } else { a1.push(act); }
                }
            }
        }
        if step % 31 == 0 {
            // Activate abilities & CollectBank & PlaceSpikes
            for pid in 0..2 {
                for t in &st.players[pid].towers {
                    if t.has_activated_ability() && t.ability_cooldown <= 0.0 {
                        let act = Action::ActivateAbility { tower_id: t.id };
                        if pid == 0 { a0.push(act); } else { a1.push(act); }
                        break;
                    }
                    if t.is_bank() && t.bank_balance > 0.0 {
                        let act = Action::CollectBank { tower_id: t.id };
                        if pid == 0 { a0.push(act); } else { a1.push(act); }
                        break;
                    }
                }
            }
        }
        if step % 41 == 0 {
            // Sell a random tower (including COBRAs, Villages, Banks, SMFCs!)
            for pid in 0..2 {
                if st.players[pid].towers.len() > 2 {
                    let ti = next_u() % st.players[pid].towers.len();
                    let tid = st.players[pid].towers[ti].id;
                    let act = Action::Sell { tower_id: tid };
                    if pid == 0 { a0.push(act); } else { a1.push(act); }
                }
            }
        }

        st.step(&a0, &a1);

        // 1. Verify cobra_count invariant on BOTH players!
        for pid in 0..2 {
            let actual_cobras = st.players[pid]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::Cobra)
                .count();
            assert_eq!(
                st.players[pid].cobra_count as usize, actual_cobras,
                "step={step} P{pid}: cobra_count={} != actual={actual_cobras}",
                st.players[pid].cobra_count
            );
        }

        // 2. Verify cached tower-skip bf16 extraction matches fresh uncached bit-for-bit!
        let ptr = cached_buf.as_ptr() as usize;
        let same_buf = last_ptr == ptr;
        let v0 = st.players[0].towers_obs_version;
        let v1 = st.players[1].towers_obs_version;
        let mode0 = if same_buf && last_ver[0] == v0 {
            if last_dyn[0] { 2 } else { 1 }
        } else {
            0
        };
        let mode1 = if same_buf && last_ver[1] == v1 {
            if last_dyn[1] { 2 } else { 1 }
        } else {
            0
        };
        let (d0, d1) = extract_observation_into_bf16_cached(&st, &mut cached_buf, mode0, mode1);
        last_ptr = ptr;
        if mode0 != 1 {
            last_ver[0] = v0;
            last_dyn[0] = d0;
        }
        if mode1 != 1 {
            last_ver[1] = v1;
            last_dyn[1] = d1;
        }

        extract_observation_into_bf16(&st, 0, &mut fresh0);
        if cached_buf != fresh0 {
            let diffs: Vec<(usize, u16, u16)> = cached_buf
                .iter()
                .zip(fresh0.iter())
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (&a, &b))| (i, a, b))
                .collect();
            panic!(
                "CRITICAL: cached bf16 obs mismatch at step={step} R{} mode=({mode0},{mode1}) ver=({v0},{v1}): first diffs={:?}",
                st.round,
                &diffs[..diffs.len().min(8)]
            );
        }

        // 3. Verify P1 global derivation from P0 matches fresh P1 global extraction bit-for-bit!
        extract_global_scalars_p1_from_p0_bf16(&st, &fresh0[..GLOBAL_FEAT_DIM], &mut g1_from_g0);
        extract_global_scalars_into_bf16(&st, 1, &mut g1_fresh);
        assert_eq!(
            g1_from_g0, g1_fresh,
            "CRITICAL: extract_global_scalars_p1_from_p0_bf16 mismatch at step={step} R{}",
            st.round
        );

        // 4. Verify extract_observations_both_into_bf16 matches fresh P0 and P1!
        extract_observation_into_bf16(&st, 1, &mut fresh1);
        extract_observations_both_into_bf16(&st, &mut both0, &mut both1);
        assert_eq!(both0, fresh0, "both0 mismatch at step={step}");
        assert_eq!(both1, fresh1, "both1 mismatch at step={step}");

        // 5. Verify v3 bf16 obs has zero NaN/Inf!
        extract_observation_v3_into_bf16(&st, 0, &st.map.tactical_zones, &mut v3_buf);
        for (i, &bits) in v3_buf.iter().enumerate() {
            let f = f32::from_bits((bits as u32) << 16);
            assert!(f.is_finite(), "Non-finite v3 bf16 obs at step={step} idx={i}: {f}");
        }

        if st.is_done() {
            let mi = next_u() % maps.len();
            st.reset_with_map(maps[mi].clone(), 1);
            bot0.reset();
            bot1.reset();
            last_ptr = 0;
        }
    }
    println!("[PASS] audit_3_chaotic_1500_steps_cached_obs_and_cobra_count_exact");
}

#[test]
fn audit_4_zone_lane_masks_and_tower_pops_lead_consistency() {
    let (cfg, maps) = load_cfg_and_maps();
    let r2 = 92.0_f32 * 92.0_f32;
    for map in &maps {
        let tz = &map.tactical_zones;
        let n_ai = map.ai_paths.len().min(4);
        let n_sent = if map.same_paths { 0 } else { map.sent_paths.len().min(4) };
        for i in 0..NUM_DART_ZONES {
            let mut exp_ai = 0u8;
            let mut exp_sent = 0u8;
            if tz.dart_valid[i] {
                let [x, y] = tz.dart_zones[i];
                for li in 0..n_ai {
                    if map.ai_paths[li].min_dist_to_point_sq(x, y) <= r2 {
                        exp_ai |= 1u8 << li;
                    }
                }
                for li in 0..n_sent {
                    if map.sent_paths[li].min_dist_to_point_sq(x, y) <= r2 {
                        exp_sent |= 1u8 << li;
                    }
                }
            }
            assert_eq!(
                tz.dart_zone_ai_lane_mask[i], exp_ai,
                "map={} zone={i} ai_lane_mask mismatch",
                map.slug
            );
            assert_eq!(
                tz.dart_zone_sent_lane_mask[i], exp_sent,
                "map={} zone={i} sent_lane_mask mismatch",
                map.slug
            );
        }
    }

    // Verify pops_lead() == capability_tags()[1] across ALL 17 TowerKinds and ALL valid BTDB1 (p1, p2) paths
    let all_kinds = [
        TowerKind::DartMonkey,
        TowerKind::BananaFarm,
        TowerKind::MonkeyAce,
        TowerKind::NinjaMonkey,
        TowerKind::WizardMonkey,
        TowerKind::TackShooter,
        TowerKind::MonkeyBuccaneer,
        TowerKind::MonkeySub,
        TowerKind::BombTower,
        TowerKind::MortarTower,
        TowerKind::IceTower,
        TowerKind::MonkeyVillage,
        TowerKind::Cobra,
        TowerKind::HeliPilot,
        TowerKind::BoomerangThrower,
        TowerKind::SuperMonkey,
        TowerKind::SpikeFactory,
    ];
    for kind in all_kinds {
        for p1 in 0..=4u8 {
            for p2 in 0..=4u8 {
                if p1 >= 3 && p2 >= 3 {
                    continue;
                }
                let mut t = Tower::new(1, kind, 100.0, 100.0, &cfg.towers);
                t.path1 = p1;
                t.path2 = p2;
                let tags = t.capability_tags();
                assert_eq!(
                    t.pops_lead(),
                    tags[1] > 0.5,
                    "pops_lead vs capability_tags mismatch for {kind:?} ({p1}-{p2})"
                );
                assert_eq!(
                    t.detects_camo(),
                    tags[0] > 0.5,
                    "detects_camo vs capability_tags mismatch for {kind:?} ({p1}-{p2})"
                );
            }
        }
    }
    // Spot-check key authentic BTDB1 v6.24 Lead & Camo rules
    let mk = |kind, p1, p2| {
        let mut t = Tower::new(1, kind, 100.0, 100.0, &cfg.towers);
        t.path1 = p1;
        t.path2 = p2;
        t
    };
    assert!(!mk(TowerKind::DartMonkey, 3, 0).pops_lead(), "3-0 Spike-o-pult must NOT pop Leads");
    assert!(mk(TowerKind::DartMonkey, 4, 0).pops_lead(), "4-0 Juggernaut MUST pop Leads");
    assert!(!mk(TowerKind::WizardMonkey, 0, 0).pops_lead(), "0-0 Wizard must NOT pop Leads");
    assert!(mk(TowerKind::WizardMonkey, 2, 0).pops_lead(), "2-0 Lightning Wizard MUST pop Leads");
    assert!(mk(TowerKind::WizardMonkey, 0, 1).pops_lead(), "0-1 Fireball Wizard MUST pop Leads");
    assert!(!mk(TowerKind::SpikeFactory, 0, 2).pops_lead(), "0-2 Spactory must NOT pop Leads");
    assert!(mk(TowerKind::SpikeFactory, 2, 0).pops_lead(), "2-0 White Hot Spikes MUST pop Leads");
    assert!(!mk(TowerKind::HeliPilot, 2, 0).pops_lead(), "2-0 Heli must NOT pop Leads");
    assert!(mk(TowerKind::HeliPilot, 3, 0).pops_lead(), "3-0 Razor Rotors MUST pop Leads");
    assert!(mk(TowerKind::DartMonkey, 2, 0).detects_camo(), "2-0 Dart sees Camo");
    assert!(!mk(TowerKind::DartMonkey, 0, 3).detects_camo(), "0-3 Dart does NOT see Camo");

    // Verify send_cooldowns capacity >= cfg.sends.len()
    assert!(
        cfg.sends.len() <= 24,
        "CRITICAL: cfg.sends.len()={} exceeds PlayerState::send_cooldowns [f32; 24]!",
        cfg.sends.len()
    );
    println!("[PASS] audit_4_zone_lane_masks_and_tower_pops_lead_consistency (maps={}, sends={})", maps.len(), cfg.sends.len());
}

#[test]
fn audit_5_inplace_pop_vs_out_of_place_pop_exact_equivalence() {
    let (cfg, maps) = load_cfg_and_maps();
    let map = maps.iter().find(|m| m.slug == "offside").unwrap().clone();

    let kinds = [
        BloonKind::Red,
        BloonKind::Blue,
        BloonKind::Green,
        BloonKind::Yellow,
        BloonKind::Pink,
        BloonKind::Black,
        BloonKind::White,
        BloonKind::Lead,
        BloonKind::Zebra,
        BloonKind::Rainbow,
        BloonKind::Ceramic,
        BloonKind::Moab,
        BloonKind::Bfb,
        BloonKind::Zomg,
    ];
    let dmg_types = [
        DamageType::Sharp,
        DamageType::Explosion,
        DamageType::Normal,
        DamageType::Fire,
        DamageType::Cold,
    ];

    let mut total_cases = 0usize;
    for &kind in &kinds {
        for &dt in &dmg_types {
            for &dmg in &[1, 2, 10, 200, 400] {
                for &camo in &[false, true] {
                    for &regrow in &[false, true] {
                        for &is_sent in &[false, true] {
                            let mut b_ref = Bloon::spawn(
                                42, kind, kind, 500.0, is_sent, camo, regrow, 20, &cfg.bloons, &map,
                            );
                            let mut b_inp = b_ref.clone();
                            let mut nid_ref = 1000u32;
                            let mut nid_inp = 1000u32;
                            let mut ch_ref = Vec::new();
                            let mut ch_inp = Vec::new();
                            let mut st_ref = BloonStatusTable::new();
                            let mut st_inp = BloonStatusTable::new();

                            let (p_ref, c_ref, a_ref) = b_ref.apply_damage_ext(
                                dmg, dt, 2, 10, &cfg.bloons, &map, &mut nid_ref, &mut ch_ref, &mut st_ref,
                            );
                            let (p_inp, c_inp, a_inp) = b_inp.apply_damage_ext_inplace(
                                dmg, dt, 2, 10, &cfg.bloons, &map, &mut nid_inp, &mut ch_inp, &mut st_inp,
                            );

                            assert_eq!(p_ref, p_inp, "pops mismatch kind={kind:?} dt={dt:?} dmg={dmg}");
                            assert_eq!(c_ref, c_inp, "cash mismatch kind={kind:?} dt={dt:?} dmg={dmg}");
                            assert_eq!(nid_ref, nid_inp, "next_id mismatch kind={kind:?} dt={dt:?} dmg={dmg}");

                            // Reconstruct full resulting bloon list for both paths (in same order: siblings + child 0)
                            let mut list_ref = Vec::new();
                            if a_ref {
                                list_ref.push(b_ref);
                            }
                            list_ref.extend(ch_ref);

                            let mut list_inp = Vec::new();
                            list_inp.extend(ch_inp);
                            if a_inp {
                                list_inp.push(b_inp);
                            }

                            assert_eq!(
                                list_ref.len(), list_inp.len(),
                                "bloon count mismatch kind={kind:?} dt={dt:?} dmg={dmg}"
                            );
                            for (r, x) in list_ref.iter().zip(list_inp.iter()) {
                                assert_eq!(r.id, x.id, "id mismatch kind={kind:?}");
                                assert_eq!(r.kind, x.kind, "kind mismatch kind={kind:?}");
                                assert_eq!(r.original_kind, x.original_kind);
                                assert_eq!(r.hp, x.hp, "hp mismatch kind={kind:?}");
                                assert_eq!(r.dist.to_bits(), x.dist.to_bits());
                                assert_eq!(r.x.to_bits(), x.x.to_bits());
                                assert_eq!(r.y.to_bits(), x.y.to_bits());
                                assert_eq!(r.is_sent, x.is_sent);
                                assert_eq!(r.lane_idx, x.lane_idx);
                                assert_eq!(r.camo, x.camo);
                                assert_eq!(r.regrow, x.regrow);
                                assert_eq!(r.regrow_timer.to_bits(), x.regrow_timer.to_bits());
                                assert_eq!(r.status_flags, x.status_flags);
                                let rs = st_ref.get_copied(r.id);
                                let xs = st_inp.get_copied(x.id);
                                assert_eq!(rs.freeze_s.to_bits(), xs.freeze_s.to_bits());
                                assert_eq!(rs.stun_s.to_bits(), xs.stun_s.to_bits());
                                assert_eq!(rs.slow_s.to_bits(), xs.slow_s.to_bits());
                                assert_eq!(rs.slow_mult.to_bits(), xs.slow_mult.to_bits());
                                assert_eq!(rs.burn_s.to_bits(), xs.burn_s.to_bits());
                                assert_eq!(rs.burn_tick_s.to_bits(), xs.burn_tick_s.to_bits());
                            }
                            total_cases += 1;
                        }
                    }
                }
            }
        }
    }
    println!("[PASS] audit_5_inplace_pop_vs_out_of_place_pop_exact_equivalence ({total_cases} cases)");
}

#[test]
fn audit_6_avx512_targeting_and_boundary_counts() {
    // Exercise EVERY SIMD tail boundary: 1..=300 bloons across First/Last/Close/Strong + camo + homing Neva-Miss + Sub + Wiz!
    let (cfg, maps) = load_cfg_and_maps();
    let map = maps.iter().find(|m| m.slug == "offside").unwrap().clone();
    let counts = [1usize, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 300];
    let modes = [TargetMode::First, TargetMode::Last, TargetMode::Close, TargetMode::Strong];

    let mut checksum: u64 = 0;
    for &n in &counts {
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st.players[0].cash = 100_000.0;
        // Place 4 Darts with all 4 TargetModes (2 camo, 2 non-camo), plus 2-3 Neva-Miss Ace (homing!)
        for mi in 0..4usize {
            let [x, y] = map.tactical_zones.dart_zones[mi];
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y }), ActionResult::Applied);
            let tid = st.players[0].towers.last().unwrap().id;
            if mi % 2 == 1 {
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 });
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 });
            }
            st.apply_action(0, Action::SetTarget { tower_id: tid, mode: modes[mi] });
        }
        let [ax, ay] = map.tactical_zones.ace_zones[0];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ax, y: ay }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        st.apply_action(0, Action::Upgrade { tower_id: aid, path: 0 });
        st.apply_action(0, Action::Upgrade { tower_id: aid, path: 0 });
        st.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 });
        st.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 });
        st.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 });

        // Spawn exact `n` mixed camo/non-camo bloons (Blacks, Whites, Pinks, Leads, Ceramics)
        st.players[0].bloons.clear();
        for k in 0..n {
            let id = st.players[0].next_entity_id;
            st.players[0].next_entity_id += 1;
            let bkind = [BloonKind::Black, BloonKind::White, BloonKind::Pink, BloonKind::Yellow, BloonKind::Ceramic][k % 5];
            let camo = k % 3 == 0;
            let dist = 100.0 + ((k * 37) % 1000) as f32;
            st.players[0].bloons.push(Bloon::spawn(
                id, bkind, bkind, dist, k % 2 == 0, camo, false, 12, &cfg.bloons, &map,
            ));
        }

        // Step 25 ticks (includes projectile flight, homing, swaps, child spawns, and small<->large transitions!)
        for _ in 0..25 {
            st.step(&[], &[]);
        }
        // Check zero NaNs in bloons & projectiles + accumulate deterministic checksum
        for b in &st.players[0].bloons {
            assert!(b.x.is_finite() && b.y.is_finite() && b.dist.is_finite());
        }
        for pr in &st.players[0].projectiles {
            assert!(pr.x.is_finite() && pr.y.is_finite() && pr.vx.is_finite() && pr.vy.is_finite());
        }
        let tot_pops: u64 = st.players[0].towers.iter().map(|t| t.pops).sum();
        checksum = checksum
            .wrapping_mul(1_000_003)
            .wrapping_add(tot_pops)
            .wrapping_add((st.players[0].bloons.len() as u64) << 20)
            .wrapping_add((st.players[0].lives as u64) << 32);
    }
    println!(
        "[PASS] audit_6_avx512_targeting_and_boundary_counts ({} counts, avx512={}, checksum={:#018x})",
        counts.len(),
        cfg!(target_feature = "avx512f"),
        checksum
    );
}
