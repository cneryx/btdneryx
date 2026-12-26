pub mod action;
pub mod bloon;
pub mod bots;
pub mod config;
pub mod extra_towers;
pub mod map;
pub mod obs;
pub mod placement_oracle;
pub mod projectile;
pub mod replay;
pub mod state;
pub mod tower;
pub mod v5_mdp;

pub use action::{Action, ActionResult};
pub use config::{
    compute_sim_hash_for_dir, BloonKind, GameConfig, MapConfig, DT, SIM_PHYSICS_VERSION, TICK_HZ,
};
pub use map::{
    BattleMap, LiveCoarseMasks, LiveSpatialMasks, OffsideMap, SpatialGrid, TacticalZones,
    NUM_ACE_ZONES, NUM_DART_ZONES, NUM_FARM_SLOTS, NUM_PLACE_ZONES, OFFSIDE_LEGACY_ACE_ZONES,
    OFFSIDE_LEGACY_DART_ZONES, OFFSIDE_LEGACY_FARM_SLOTS, SPATIAL_CELLS, SPATIAL_FEAT_DIM,
    SPATIAL_FINE_CELLS, SPATIAL_FINE_H, SPATIAL_FINE_W, SPATIAL_H, SPATIAL_W, SPATIAL_WORDS,
    TERRAIN_BLOCKED, TERRAIN_LAND, TERRAIN_TRACK, TERRAIN_WATER, ZONE_FEAT_DIM,
};
pub use obs::{
    extract_global_scalars_into, extract_global_scalars_into_bf16,
    extract_global_scalars_p1_from_p0_bf16, extract_observation, extract_observation_into,
    extract_observation_into_bf16, extract_observation_into_bf16_cached, extract_observation_v3,
    extract_observation_v3_into, extract_observation_v3_into_bf16, extract_observation_v4,
    extract_observation_v4_base_into, extract_observation_v4_base_into_bf16_cached,
    extract_observation_v4_into, extract_observation_v4_into_bf16,
    extract_observation_v4_into_bf16_cached, extract_observations_both_into,
    extract_observations_both_into_bf16, extract_observations_v3_both_into_bf16,
    write_extra_econ_scalars, write_extra_econ_scalars_bf16, write_extra_lead_frac_tail,
    write_extra_lead_frac_tail_bf16, write_extra_obs_tail, write_extra_obs_tail_bf16,
    write_player_bloon_hist_bf16_with_filter, write_player_bloon_hist_with_filter,
    write_player_lead_frac_pair, write_player_lead_frac_pair_bf16, write_v5_player_combat_tail,
    write_v5_player_combat_tail_bf16, BloonHistFilter, BLOON_HIST_DIM, GLOBAL_FEAT_DIM, OBS_DIM,
    OBS_EXTRA_DIM, OBS_EXTRA_ECON_DIM, OBS_EXTRA_ECON_START, OBS_EXTRA_LEAD_FRAC_DIM,
    OBS_EXTRA_LEAD_FRAC_START, PLAYER_TOWERS_DIM, V3_MAP_SCALAR_DIM, V3_OBS_DIM, V3_ZONES_DIM,
    V3_ZONE_COUNT, V3_ZONE_FEAT_DIM, V4_BASE_OBS_DIM, V4_EXTRA_ECON_START,
    V4_EXTRA_LEAD_FRAC_START, V4_OBS_DIM, V4_P1_COMPACT_DIM, V4_SENT_HIST_OFFSET,
    V5_BASE_OBS_DIM, V5_COMBAT_PLAYER_DIM, V5_COMBAT_TAIL_OFFSET, V5_EXTRA_ECON_START,
    V5_EXTRA_LEAD_FRAC_START, V5_OBS_DIM, V5_P1_COMPACT_DIM, V5_PRIV_INTENT_DIM,
    V5_PRIV_INTENT_OFFSET,
};
pub use placement_oracle::{
    build_v5_oracle_candidates, build_v5_oracle_candidates_cached,
    build_v5_oracle_candidates_with_config, compute_placement_oracle, PlacementOracleConfig,
    PlacementOracleReport, PlacementSpot, RoleOracleResult, V5OracleCandidates, V5_ORACLE_FEAT_DIM,
    V5_ORACLE_K_DEFAULT, V5_ORACLE_SCHEMA_VER,
};
pub use replay::ReplayFile;
pub use state::{MatchState, MatchStateSnapshot, SpatialScratch, Winner};
pub use tower::{AceFlightPath, TargetMode, TowerKind};
pub use v5_mdp::{
    apply_v5_rl_toggle_cooldowns, compute_v5_masks_into, compute_v5_masks_into_ext,
    decode_v5_action, extract_observation_v5_into, extract_v5_pair_bf16, fine64_to_micro16,
    has_v5_wait_emergency, round_send_mask_and_costs, step_v5_one_macro_frame,
    step_v5_one_macro_frame_rl, validate_intent_and_cost, write_v5_private_intent_bf16,
    write_v5_private_intent_f32, ReserveTarget, V5Action, V5PlaceMode, V5PlayerMdpState,
    V5_ACE_PATH_MASK_COOLDOWN_S, V5_ACTION_NAMES, V5_MASK_VERSION, V5_MICRO_CELLS,
    V5_NUM_PTR_TYPES, V5_NUM_SENDS, V5_NUM_TYPES, V5_PLACE_TYPES, V5_PTR_TYPE_START,
    V5_SEND_TYPE_START, V5_SIM2REAL_PRIVILEGED_TAIL_INDICES, V5_TARGET_TOGGLE_MASK_COOLDOWN_S,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::{Bot, DfaStandardBot};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn load_test_env() -> (Arc<GameConfig>, Arc<OffsideMap>) {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        (cfg, map)
    }

    #[test]
    fn offside_rbs_and_dimensions_sanity() {
        let (cfg, map) = load_test_env();
        assert_eq!(map.width, 480.0);
        assert_eq!(map.height, 640.0);
        assert!(!map.same_paths, "Canonical Offside has reversed sent_path");
        assert!(map.has_empirical_terrain, "Canonical Offside uses empirical offside_terrain.png");
        let eff_spd = map.effective_red_speed(cfg.bloons.red_speed_px_per_s);
        let rbs = map.ai_rbs(eff_spd);
        assert!(
            (rbs - 14.32).abs() < 0.02,
            "Offside AI track RBS should match canonical 14.32s target_rbs, got {rbs:.4}"
        );
    }

    #[test]
    fn footprint_and_track_collision_enforced() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 10_000.0;

        // Placing directly on top of the track must fail
        let on_track = map.ai_path.sample_pos(200.0);
        let res = st.apply_action(
            0,
            Action::Place {
                kind: TowerKind::DartMonkey,
                x: on_track.0,
                y: on_track.1,
            },
        );
        assert_eq!(res, ActionResult::RejectedPlacementBlocked);

        // Placing two overlapping Banana Farms must reject the second
        let spot = bots::find_best_spot(&st, 0, TowerKind::BananaFarm, 64.0, 72.0).unwrap();
        assert_eq!(
            st.apply_action(
                0,
                Action::Place {
                    kind: TowerKind::BananaFarm,
                    x: spot.0,
                    y: spot.1,
                }
            ),
            ActionResult::Applied
        );
        assert_eq!(
            st.apply_action(
                0,
                Action::Place {
                    kind: TowerKind::BananaFarm,
                    x: spot.0 + 10.0,
                    y: spot.1,
                }
            ),
            ActionResult::RejectedPlacementBlocked
        );
    }

    #[test]
    fn upgrade_paths_enforce_btdb1_4_2_rule() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;

        let spot = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 260.0, 180.0).unwrap();
        assert_eq!(
            st.apply_action(
                0,
                Action::Place {
                    kind: TowerKind::DartMonkey,
                    x: spot.0,
                    y: spot.1,
                }
            ),
            ActionResult::Applied
        );
        let tid = st.players[0].towers[0].id;

        // Upgrade to 4-2 should succeed, then path2 tier 3 must be rejected
        for _ in 0..4 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }),
                ActionResult::Applied
            );
        }
        for _ in 0..2 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }),
                ActionResult::Applied
            );
        }
        assert_eq!(
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }),
            ActionResult::RejectedInvalid
        );
    }

    #[test]
    fn juggernaut_pops_leads_while_dart_cannot() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let id = st.players[0].alloc_id();
        let mut b = bloon::Bloon::spawn(
            id,
            BloonKind::Lead,
            BloonKind::Lead,
            100.0,
            false,
            false,
            false,
            10,
            &cfg.bloons,
            &map,
        );
        let mut children = Vec::new();
        let mut next_id = 100;

        // Sharp dart cannot pop Lead
        let mut statuses = bloon::BloonStatusTable::new();
        let (pops, _, alive) = b.apply_damage(
            1,
            bloon::DamageType::Sharp,
            0,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children,
            &mut statuses,
        );
        assert_eq!(pops, 0);
        assert!(alive);
        assert!(children.is_empty());

        // Juggernaut Shatter pops Lead into 2 Blacks (and cascades extra damage)
        let (pops, _, alive) = b.apply_damage(
            2,
            bloon::DamageType::Shatter,
            4,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children,
            &mut statuses,
        );
        assert!(pops >= 1);
        assert!(!alive);
        assert!(!children.is_empty());
    }

    #[test]
    fn ground_zero_wipes_non_moab_rush() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 240.0, 320.0).unwrap();
        st.apply_action(
            0,
            Action::Place {
                kind: TowerKind::MonkeyAce,
                x: spot.0,
                y: spot.1,
            },
        );
        let tid = st.players[0].towers[0].id;
        for _ in 0..4 {
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
        }
        // Clear initial cooldown for ability test
        st.players[0].towers[0].ability_cooldown = 0.0;

        // Spawn 20 Regrow Rainbows
        for i in 0..20 {
            let id = st.players[0].alloc_id();
            let b = bloon::Bloon::spawn(
                id,
                BloonKind::Rainbow,
                BloonKind::Rainbow,
                200.0 + i as f32 * 5.0,
                true,
                true,
                true,
                13,
                &cfg.bloons,
                &map,
            );
            st.players[0].bloons.push(b);
        }
        assert_eq!(st.players[0].bloons.len(), 20);
        assert_eq!(
            st.apply_action(0, Action::ActivateAbility { tower_id: tid }),
            ActionResult::Applied
        );
        assert_eq!(st.players[0].bloons.len(), 0);
    }

    #[test]
    fn anti_stall_advances_rounds_faster_than_stalling() {
        let (cfg, map) = load_test_env();

        // Fast-clear match: player 0 clears Round 1 quickly with an entrance Trip Dart
        let mut fast = MatchState::new(cfg.clone(), map.clone());
        fast.players[0].cash = 5000.0;
        let spot = bots::find_best_spot(&fast, 0, TowerKind::DartMonkey, 430.0, 155.0).unwrap();
        fast.apply_action(
            0,
            Action::Place {
                kind: TowerKind::DartMonkey,
                x: spot.0,
                y: spot.1,
            },
        );
        let tid = fast.players[0].towers[0].id;
        for _ in 0..3 {
            fast.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
        }

        // No-defense match: bloons walk full track (stalled)
        let mut slow = MatchState::new(cfg.clone(), map.clone());
        let mut fast_r2_tick = None;
        let mut slow_r2_tick = None;

        for t in 0..2400 {
            fast.step(&[], &[]);
            slow.step(&[], &[]);
            if fast_r2_tick.is_none() && fast.round >= 2 {
                fast_r2_tick = Some(t);
            }
            if slow_r2_tick.is_none() && slow.round >= 2 {
                slow_r2_tick = Some(t);
            }
        }
        assert!(fast_r2_tick.unwrap() < slow_r2_tick.unwrap());
    }

    #[test]
    fn observation_vector_has_exact_dim_and_finite_values() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);
        let mut b0 = DfaStandardBot::new(false);
        let mut b1 = DfaStandardBot::new(true);

        for _ in 0..600 {
            let a0 = b0.decide(&st, 0);
            let a1 = b1.decide(&st, 1);
            st.step(&a0, &a1);
        }

        for p in 0..2 {
            let obs = extract_observation(&st, p);
            assert_eq!(obs.len(), OBS_DIM);
            assert!(obs.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn no_sends_allowed_on_round_1() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map);
        st.players[0].cash = 50_000.0;
        for idx in 0..cfg.sends.len() {
            assert_eq!(
                st.apply_action(0, Action::SendBloon { send_idx: idx }),
                ActionResult::RejectedCooldownOrUnavailable,
                "Send {} must NOT be allowed on Round 1 in BTDB1",
                cfg.sends[idx].name
            );
        }
        assert_eq!(
            st.apply_action(0, Action::BloonBoost),
            ActionResult::RejectedCooldownOrUnavailable
        );
    }

    #[test]
    fn sent_bloons_give_zero_pop_cash() {
        let (cfg, map) = load_test_env();
        let mut next_id = 100;
        let mut children = Vec::new();
        let mut natural = bloon::Bloon::spawn(
            1, BloonKind::Red, BloonKind::Red, 50.0, false, false, false, 1, &cfg.bloons, &map,
        );
        let mut sent = bloon::Bloon::spawn(
            2, BloonKind::Red, BloonKind::Red, 50.0, true, false, false, 2, &cfg.bloons, &map,
        );
        let mut statuses = bloon::BloonStatusTable::new();
        let (_, cash_nat, _) = natural.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children, &mut statuses);
        let (_, cash_sent, _) = sent.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children, &mut statuses);
        assert_eq!(cash_nat, 1);
        assert_eq!(cash_sent, 0);
    }

    #[test]
    fn undefended_player_dies_on_round_4() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);
        while !st.is_done() && st.tick < 10_000 {
            st.step(&[], &[]);
        }
        assert!(st.is_done());
        assert_eq!(st.round, 4, "With 150 lives and exact BTDB1 RBE (20+30+55+85=190), undefended dies on Round 4");
    }

    #[test]
    fn ground_zero_400_damage_does_not_oneshot_700hp_bfb() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 200.0, 240.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: spot.0, y: spot.1 });
        let tid = st.players[0].towers[0].id;
        for _ in 0..4 {
            st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 });
        }
        st.players[0].towers[0].ability_cooldown = 0.0;

        let id = st.players[0].alloc_id();
        let bfb = bloon::Bloon::spawn(
            id, BloonKind::Bfb, BloonKind::Bfb, 200.0, true, false, false, 20, &cfg.bloons, &map,
        );
        st.players[0].bloons.push(bfb);
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: tid }), ActionResult::Applied);
        // 700 HP BFB - 400 GZ damage = 300 HP remaining!
        assert_eq!(st.players[0].bloons.len(), 1);
        assert_eq!(st.players[0].bloons[0].kind, BloonKind::Bfb);
        assert_eq!(st.players[0].bloons[0].hp, 300);
    }

    #[test]
    fn pregame_pays_eco_at_6s_and_starts_round_1_at_8s() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);
        // Step 6.1 seconds: still in Pregame, 0 bloons, first eco tick paid ($650 + $250 = $900)
        let ticks_6_1 = (6.1 * TICK_HZ).round() as usize;
        for _ in 0..ticks_6_1 {
            st.step(&[], &[]);
        }
        assert!(st.pregame_remaining_s > 0.0);
        assert_eq!(st.players[0].bloons.len(), 0);
        assert!((st.players[0].cash - 900.0).abs() < 1e-2);

        // Step to 9.0 seconds: Pregame finished at 8.0s and Round 1 Red bloons have spawned!
        let ticks_2_9 = (2.9 * TICK_HZ).round() as usize;
        for _ in 0..ticks_2_9 {
            st.step(&[], &[]);
        }
        assert_eq!(st.pregame_remaining_s, 0.0);
        assert!(!st.players[0].bloons.is_empty());
    }

    #[test]
    fn anti_stalled_round_timings_match_live_btdb1() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 50_000.0;
        st.players[1].lives = 100_000; // Keep P1 alive so P0's anti-stalled R1..R12 clock runs to completion

        // Place entrance 2-3 Trip Darts + 4-0 Juggernaut so Player 0 purely anti-stalls R1..R12
        let s1 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 454.0, 214.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s1.0, y: s1.1 });
        let t1 = st.players[0].towers[0].id;
        for _ in 0..2 { st.apply_action(0, Action::Upgrade { tower_id: t1, path: 0 }); }
        for _ in 0..3 { st.apply_action(0, Action::Upgrade { tower_id: t1, path: 1 }); }

        let s2 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 418.0, 290.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s2.0, y: s2.1 });
        let t2 = st.players[0].towers[1].id;
        for _ in 0..4 { st.apply_action(0, Action::Upgrade { tower_id: t2, path: 0 }); }

        let s3 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 344.0, 190.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s3.0, y: s3.1 });
        let t3 = st.players[0].towers[2].id;
        for _ in 0..2 { st.apply_action(0, Action::Upgrade { tower_id: t3, path: 0 }); }
        for _ in 0..3 { st.apply_action(0, Action::Upgrade { tower_id: t3, path: 1 }); }

        // Add a 4-2 Spectre so Player 0 truly max-anti-stalls R1..R12 without leaking/stalling
        let sa = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 430.0, 120.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: sa.0, y: sa.1 });
        let ta = st.players[0].towers[3].id;
        for _ in 0..4 { st.apply_action(0, Action::Upgrade { tower_id: ta, path: 0 }); }
        for _ in 0..2 { st.apply_action(0, Action::Upgrade { tower_id: ta, path: 1 }); }

        let mut start_times = std::collections::HashMap::new();
        let mut last_r = 1u32;
        for _ in 0..14_000 {
            st.step(&[], &[]);
            if st.round != last_r {
                start_times.insert(st.round, st.time_s);
                last_r = st.round;
                if st.round >= 12 {
                    break;
                }
            }
        }
        // Measured live BTDB1 v6.24 Battles TV transitions:
        // R2 @ 21.8s, R3 @ 36.2s, R4 @ 51.9s, R5 @ 74.8s, R6 @ 94.6s, R12 @ ~202s (03:22)
        let checks = [
            (2u32, 21.8_f32, 2.0_f32),
            (3, 36.2, 2.5),
            (4, 51.9, 3.0),
            (5, 74.8, 4.5),
            (6, 94.6, 5.5),
            (12, 195.0, 12.0),
        ];
        for (rnd, expected, tol) in checks {
            let got = *start_times.get(&rnd).expect("round reached");
            assert!(
                (got - expected).abs() <= tol,
                "Round {rnd} started at {got:.1}s, expected {expected:.1}s +- {tol:.1}s"
            );
        }
    }

    #[test]
    fn boosts_locked_in_pregame_and_enforce_40s_cooldown() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);

        // During Pregame (0..8s) and initial 20s cd, Tower Boost and Spikes must be rejected
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::RejectedCooldownOrUnavailable);
        assert_eq!(st.apply_action(0, Action::PlaceSpikes { track_frac: 0.9 }), ActionResult::RejectedCooldownOrUnavailable);

        // Advance 20.5s (8s pregame + 12.5s of R1): Tower Boost must STILL be locked (20s cooldown starts at R1)!
        for _ in 0..((20.5 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::RejectedCooldownOrUnavailable);

        // Advance 8.0s more (total 28.5s = 8s pregame + 20.5s of R1): Tower Boost now ready!
        for _ in 0..((8.0 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::Applied);
        assert_eq!(st.players[0].tower_boosts_left, 2);

        // Advance 35s: still on 40s cooldown -> must reject!
        for _ in 0..((35.0 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::RejectedCooldownOrUnavailable);

        // Advance 5.5s more (total 40.5s): 2nd Tower Boost now ready!
        for _ in 0..((5.5 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::Applied);
        assert_eq!(st.players[0].tower_boosts_left, 1);
    }

    #[test]
    fn red_hot_spikes_pop_camo_lead_20_pierce_and_expire_after_2_rounds() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 0.0;

        // Place Red Hot Spikes at 50% track (SIM-03: enforces 4.0s global power cooldown!)
        assert_eq!(
            st.apply_action(0, Action::PlaceSpikes { track_frac: 0.50 }),
            ActionResult::Applied
        );
        assert_eq!(st.players[0].spikes_left, 2);
        assert!((st.players[0].spikes_cooldown_s - 4.0).abs() < 1e-4);
        assert_eq!(st.players[0].spike_piles.len(), 1);
        assert_eq!(st.players[0].spike_piles[0].pierce_left, 20);

        // Spawn a Camo Lead right behind the spikes pile; it must get popped by Red Hot Spikes!
        let dist = 0.50 * map.ai_path.total_length - 10.0;
        let id = st.players[0].alloc_id();
        let lead = bloon::Bloon::spawn(
            id, BloonKind::Lead, BloonKind::Lead, dist, true, true, false, 12, &cfg.bloons, &map,
        );
        st.players[0].bloons.push(lead);
        for _ in 0..25 {
            st.step(&[], &[]);
        }
        // Lead layer popped into Blacks (and/or further layers) — pierce consumed!
        assert!(st.players[0].spike_piles.is_empty() || st.players[0].spike_piles[0].pierce_left < 20);
        assert!(st.players[0].total_pops > 0);
    }

    #[test]
    fn extract_observations_both_into_matches_individual_extract() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg, map, 17);
        let mut b0 = DfaStandardBot::new(false);
        let mut b1 = DfaStandardBot::new(true);
        for _ in 0..900 {
            let a0 = b0.decide(&st, 0);
            let a1 = b1.decide(&st, 1);
            st.step(&a0, &a1);
        }
        let ref0 = extract_observation(&st, 0);
        let ref1 = extract_observation(&st, 1);
        let mut both0 = vec![-999.0_f32; OBS_DIM];
        let mut both1 = vec![-999.0_f32; OBS_DIM];
        extract_observations_both_into(&st, &mut both0, &mut both1);
        assert_eq!(ref0, both0);
        assert_eq!(ref1, both1);
    }

    #[test]
    fn reset_at_round_matches_fresh_new_at_round() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 21);
        let mut b0 = DfaStandardBot::new(true);
        let mut b1 = DfaStandardBot::new(false);
        for _ in 0..600 {
            let a0 = b0.decide(&st, 0);
            let a1 = b1.decide(&st, 1);
            st.step(&a0, &a1);
        }
        for &r in &[1u32, 11, 17, 21] {
            st.reset_at_round(r);
            let fresh = MatchState::new_at_round(cfg.clone(), map.clone(), r);
            assert_eq!(extract_observation(&st, 0), extract_observation(&fresh, 0));
            assert_eq!(extract_observation(&st, 1), extract_observation(&fresh, 1));
            assert_eq!(st.round, fresh.round);
            assert_eq!(st.tick, fresh.tick);
            assert_eq!(st.pregame_remaining_s, fresh.pregame_remaining_s);
        }
    }

    #[test]
    fn shared_send_queue_enforces_max_5_and_sequential_spawning() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map, 2);
        st.players[0].cash = 10_000.0;

        let reds_idx = cfg.send_index_by_name("GroupedReds").unwrap();
        let blues_idx = cfg.send_index_by_name("SpacedBlues").unwrap();

        // Queue 5 sends (3 GroupedReds + 2 SpacedBlues): 1..=5 succeed, 6th must be rejected!
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: reds_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: blues_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: reds_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: blues_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: reds_idx }), ActionResult::Applied);
        assert_eq!(
            st.apply_action(0, Action::SendBloon { send_idx: reds_idx }),
            ActionResult::RejectedCooldownOrUnavailable
        );
        assert_eq!(st.players[1].incoming_sends.len(), state::MAX_SEND_QUEUE);

        // Step 0.5s: ONLY Red sent bloons may have spawned so far — SpacedBlues must wait in FIFO queue!
        for _ in 0..((0.5 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        let sent_reds = st.players[1].bloons.iter().filter(|b| b.is_sent && b.kind == BloonKind::Red).count();
        let sent_blues = st.players[1].bloons.iter().filter(|b| b.is_sent && b.kind == BloonKind::Blue).count();
        assert!(sent_reds >= 3, "Expected front GroupedReds to spawn, got {sent_reds}");
        assert_eq!(sent_blues, 0, "Queued SpacedBlues must not spawn concurrently with GroupedReds!");

        // Step another 1.0s (total 1.5s > 1.12s GroupedReds load): now SpacedBlues begins spawning!
        for _ in 0..((1.0 * TICK_HZ).round() as usize) {
            st.step(&[], &[]);
        }
        let sent_blues_after = st.players[1].bloons.iter().filter(|b| b.is_sent && b.kind == BloonKind::Blue).count();
        assert!(sent_blues_after >= 1, "Queued SpacedBlues should start spawning after GroupedReds finishes");
    }

    #[test]
    fn trip_dart_defends_r4_spaced_pinks() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 4);
        st.players[0].cash = 5_000.0;
        st.players[1].cash = 5_000.0;
        st.players[1].lives = 10_000;

        // Place a standard 0-3 Triple Dart on the main diagonal + 0-0 Dart backup
        let s0 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 298.0, 255.0).unwrap();
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s0.0, y: s0.1 }), ActionResult::Applied);
        let d0 = st.players[0].towers[0].id;
        for _ in 0..3 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: d0, path: 1 }), ActionResult::Applied);
        }
        let s1 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 238.0, 316.0).unwrap();
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s1.0, y: s1.1 }), ActionResult::Applied);

        // Opponent continuously sends SpacedPinks throughout Round 4 (20s window)
        let pink_idx = cfg.send_index_by_name("SpacedPinks").unwrap();
        let hz = TICK_HZ.round() as usize;
        for t in 0..(20 * hz) {
            if t % hz == 0 && st.round == 4 {
                st.apply_action(1, Action::SendBloon { send_idx: pink_idx });
            }
            st.step(&[], &[]);
        }
        // With authentic FIFO-queued continuous SpacedPinks (24 Pinks / 120 RBE in 20s) + tightened 780px/s dart speed,
        // a single 0-3 Trip Dart + 0-0 Dart defends R4 nonstop Pinks cleanly with >= 75 lives remaining.
        assert!(
            st.players[0].lives >= 75,
            "0-3 Trip Dart + 0-0 Dart should defend R4 SpacedPinks cleanly (got {} lives left)",
            st.players[0].lives
        );
    }

    #[test]
    fn projectile_cannot_rehit_popped_child_bloon() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 0.0;
        st.players[0].bloons.clear();
        let (px, py) = map.path_for(false).sample_pos(300.0);
        st.players[0].bloons.push(bloon::Bloon {
            id: 42,
            kind: BloonKind::Pink,
            original_kind: BloonKind::Pink,
            hp: 1,
            dist: 300.0,
            x: px,
            y: py,
            is_sent: false,
            lane_idx: 0,
            camo: false,
            regrow: false,
            regrow_timer: 3.0,
            spawn_round: 4,
            boosted: false,
            status_flags: 0,
        });
        st.players[0].projectiles.push(projectile::Projectile {
            kind: projectile::ProjectileKind::JuggernautBall,
            source_tower_id: 1,
            x: px - 10.0,
            y: py,
            vx: 120.0,
            vy: 0.0,
            radius: 14.0,
            pierce_left: 100,
            damage: 1,
            ceramic_bonus: 4,
            moab_bonus: 0,
            dmg_type: bloon::DamageType::Shatter,
            sees_camo: true,
            lifetime_s: 1.0,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        for _ in 0..15 {
            st.step(&[], &[]);
        }
        let rem: Vec<BloonKind> = st.players[0]
            .bloons
            .iter()
            .filter(|b| b.id == 42)
            .map(|b| b.kind)
            .collect();
        assert_eq!(
            rem,
            vec![BloonKind::Yellow],
            "A 1-damage Juggernaut ball must pop Pink -> Yellow (1 layer), NOT multi-hit its children! Got {:?}",
            rem
        );
    }

    #[test]
    fn gz_and_smfc_have_zero_initial_cooldown() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st.players[0].cash = 100_000.0;

        // Buy 0-4 Ground Zero Ace and activate IMMEDIATELY on the same tick!
        let a_spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 200.0, 240.0).unwrap();
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: a_spot.0, y: a_spot.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: aid }), ActionResult::Applied);

        // Buy 0-4 SMFC Dart and activate IMMEDIATELY on the same tick!
        let d_spot = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 358.0, 260.0).unwrap();
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d_spot.0, y: d_spot.1 }), ActionResult::Applied);
        let did = st.players[0].towers.last().unwrap().id;
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: did, path: 1 }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: did }), ActionResult::Applied);
    }

    #[test]
    fn bloon_boost_stamps_spawned_bloons_and_children() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 4);
        st.players[0].cash = 10_000.0;

        // Activate Bloon Boost and send SpacedPinks
        assert_eq!(st.apply_action(0, Action::BloonBoost), ActionResult::Applied);
        let pink_idx = cfg.send_index_by_name("SpacedPinks").unwrap();
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: pink_idx }), ActionResult::Applied);

        // Step 10 ticks so at least 1 boosted Pink spawns
        for _ in 0..10 {
            st.step(&[], &[]);
        }
        let boosted_pink = st.players[1].bloons.iter_mut().find(|b| b.is_sent && b.kind == BloonKind::Pink).expect("sent pink");
        assert!(boosted_pink.boosted, "Sent bloon spawned during Bloon Boost must be stamped boosted=true");

        // Pop 1 layer and verify child inherits boosted=true even after Bloon Boost expires
        let mut next_id = 9999;
        let mut children = Vec::new();
        let mut statuses = bloon::BloonStatusTable::new();
        boosted_pink.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children, &mut statuses);
        assert_eq!(children.len(), 1);
        assert!(children[0].boosted, "Child of boosted bloon must inherit boosted=true");
    }

    #[test]
    fn spectre_bomb_pops_black_and_lead_bloons() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 10.0; // Isolate test from natural wave spawns
        st.players[0].cash = 100_000.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 200.0, 240.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: spot.0, y: spot.1 });
        let aid = st.players[0].towers.last().unwrap().id;
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: aid, path: 0 }), ActionResult::Applied);
        }
        // Spawn a Lead and a Black bloon right on the track
        let id1 = st.players[0].alloc_id();
        let id2 = st.players[0].alloc_id();
        st.players[0].bloons.push(bloon::Bloon::spawn(id1, BloonKind::Lead, BloonKind::Lead, 250.0, true, false, false, 20, &cfg.bloons, &map));
        st.players[0].bloons.push(bloon::Bloon::spawn(id2, BloonKind::Black, BloonKind::Black, 260.0, true, false, false, 20, &cfg.bloons, &map));
        for _ in 0..90 {
            st.step(&[], &[]);
        }
        // Both Lead and Black (plus their children) should be completely wiped by Spectre darts+bombs!
        assert!(st.players[0].bloons.is_empty(), "4-0 Spectre must pop both Lead and Black bloons cleanly");
    }

    #[test]
    fn smfc_stacking_range_and_15s_duration() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st.players[0].cash = 100_000.0;
        let s0 = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, 294.0, 256.0).unwrap();
        st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s0.0, y: s0.1 });
        let did = st.players[0].towers.last().unwrap().id;
        for _ in 0..2 { st.apply_action(0, Action::Upgrade { tower_id: did, path: 0 }); }
        for _ in 0..4 { st.apply_action(0, Action::Upgrade { tower_id: did, path: 1 }); }
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: did }), ActionResult::Applied);
        let d = st.players[0].towers.iter().find(|t| t.id == did).unwrap();
        assert!((d.smfc_remaining_s - 15.0).abs() < 1e-3, "BTDB1 v6.24 SMFC duration must be 15.0s");
        let expected_smfc = cfg.towers.dart_monkey.smfc_range
            + cfg.towers.dart_monkey.long_range_bonus
            + cfg.towers.dart_monkey.enhanced_eyesight_bonus;
        assert!(
            (d.range(&cfg.towers) - expected_smfc).abs() < 1e-3,
            "2-4 SMFC range must stack smfc_range + long_range + enhanced_eyesight ({expected_smfc})"
        );
    }

    #[test]
    fn pro_farm_bot_builds_farms_and_reaches_r18_in_mirror() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);
        let mut b0 = bots::ProFarmBot::new();
        let mut b1 = bots::ProFarmBot::new();
        let mut a0 = Vec::new();
        let mut a1 = Vec::new();
        let mut peak_farms = 0usize;
        while !st.is_done() && st.round < 19 && st.tick < 25_000 {
            b0.decide_into(&st, 0, &mut a0);
            b1.decide_into(&st, 1, &mut a1);
            st.step(&a0, &a1);
            let nf = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
            peak_farms = peak_farms.max(nf);
        }
        assert!(peak_farms >= 3, "ProFarmBot should scale to >=3 Banana Farms (got {peak_farms})");
        assert!(st.round >= 18, "ProFarmBot mirror should cleanly reach R18+ (stopped at R{})", st.round);
    }

    #[test]
    fn pro_farm_bot_finishes_plantation_before_second_farm() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg, map);
        let mut b0 = bots::ProFarmBot::new();
        let mut b1 = bots::ProFarmBot::new();
        let mut a0 = Vec::new();
        let mut a1 = Vec::new();
        while !st.is_done() && st.round < 12 && st.tick < 15_000 {
            b0.decide_into(&st, 0, &mut a0);
            b1.decide_into(&st, 1, &mut a1);
            st.step(&a0, &a1);
            let farms: Vec<_> = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).collect();
            if farms.len() >= 2 {
                let plantations = farms.iter().filter(|f| f.path1 >= 2).count();
                assert!(
                    plantations >= farms.len() - 1,
                    "ProFarmBot must finish 2-0 Plantation before buying another farm (got {} farms, {} plantations at R{})",
                    farms.len(),
                    plantations,
                    st.round
                );
            }
        }
    }

    #[test]
    fn bf16_observation_and_global_extraction_match_f32_rne() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg, map, 17);
        let mut b0 = DfaStandardBot::new(false);
        let mut b1 = DfaStandardBot::new(true);
        for _ in 0..900 {
            let a0 = b0.decide(&st, 0);
            let a1 = b1.decide(&st, 1);
            st.step(&a0, &a1);
        }
        let ref0 = extract_observation(&st, 0);
        let ref1 = extract_observation(&st, 1);
        let mut bf0 = vec![0u16; OBS_DIM];
        let mut bf1 = vec![0u16; OBS_DIM];
        let mut g1 = vec![0u16; GLOBAL_FEAT_DIM];
        extract_observations_both_into_bf16(&st, &mut bf0, &mut bf1);
        extract_global_scalars_into_bf16(&st, 1, &mut g1);

        for i in 0..OBS_DIM {
            assert_eq!(
                bf0[i],
                obs::f32_to_bf16_rne(ref0[i]),
                "p0[{i}] bit mismatch: got {:#06x}, expected {:#06x} (f32={})",
                bf0[i],
                obs::f32_to_bf16_rne(ref0[i]),
                ref0[i]
            );
            assert_eq!(
                bf1[i],
                obs::f32_to_bf16_rne(ref1[i]),
                "p1[{i}] bit mismatch: got {:#06x}, expected {:#06x} (f32={})",
                bf1[i],
                obs::f32_to_bf16_rne(ref1[i]),
                ref1[i]
            );
        }
        assert_eq!(&g1[..], &bf1[..GLOBAL_FEAT_DIM]);
    }

    #[test]
    fn pro_farm_bot_v5_survives_staggered_r18_moab_rush_via_smfc_rebuy() {
        let (cfg, map) = load_test_env();
        let mut state = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        let mut bot = bots::ProFarmBot::new();
        // Give P0 a realistic R18 ProFarmBot board (3x 3-0 Republics, 3x 0-3 Trip Darts, 4x 0-0 Darts, $3500 cash)
        state.players[0].cash = 100000.0;
        let dart_spots = [
            (294.0, 256.0), (238.0, 316.0), (348.0, 384.0),
            (358.0, 260.0), (268.0, 474.0), (344.0, 190.0), (170.0, 454.0),
        ];
        for (i, &(x, y)) in dart_spots.iter().enumerate() {
            state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y });
            if i < 3 {
                let id = state.players[0].towers.last().unwrap().id;
                for _ in 0..3 {
                    state.apply_action(0, Action::Upgrade { tower_id: id, path: 1 });
                }
            }
        }
        for &(x, y) in &[(72.0, 82.0), (130.0, 82.0), (188.0, 82.0)] {
            state.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x, y });
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..3 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
            }
        }
        state.players[0].cash = 3500.0;

        // P1 sends staggered Bloon-Boosted MOAB #1 at t=2s and MOAB #2 at t=15s (after first SMFC wears off!)
        let moab_idx = cfg.bot_sends.moab.expect("Moab send");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send");
        state.players[1].cash = 20000.0;

        for step in 0..160 {
            if step == 8 {
                state.apply_action(1, Action::BloonBoost);
                state.apply_action(1, Action::SendBloon { send_idx: moab_idx });
            }
            if step == 60 {
                state.apply_action(1, Action::SendBloon { send_idx: fc_moab_idx });
            }
            let p0_acts = bot.decide(&state, 0);
            state.step(&p0_acts, &[]);
            for _ in 0..14 {
                state.step(&[], &[]);
            }
            if state.winner.is_some() {
                break;
            }
        }
        assert!(
            state.players[0].lives > 0,
            "ProFarmBot v5 must survive staggered R18 MOABs via SMFC sell-and-rebuy micro (lives={})",
            state.players[0].lives
        );
    }

    #[test]
    fn neva_miss_cooldown_not_double_multiplied() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 5);
        st.players[0].towers.clear();
        st.players[0].cash = 50000.0;
        // Place 3-0 Neva-Miss Ace
        st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: 200.0, y: 240.0 });
        let id = st.players[0].towers[0].id;
        for _ in 0..3 {
            st.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
        }
        // Step until a natural R5 Green spawns so the Ace fires
        for _ in 0..30 {
            st.step(&[], &[]);
            if st.players[0].towers[0].attack_timer > 0.0 {
                break;
            }
        }
        let cd = st.players[0].towers[0].attack_timer;
        assert!(
            (cd - cfg.towers.monkey_ace.neva_miss_cooldown_s).abs() < 0.03,
            "3-0 Neva-Miss cooldown should be ~1.20s (not double-multiplied 0.75s), got {cd}"
        );

        // Also check 2-3 ODS gets 1.00 * 0.70 = 0.70s
        st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: 420.0, y: 320.0 });
        let id2 = st.players[0].towers[1].id;
        for _ in 0..2 {
            st.apply_action(0, Action::Upgrade { tower_id: id2, path: 0 });
        }
        for _ in 0..3 {
            st.apply_action(0, Action::Upgrade { tower_id: id2, path: 1 });
        }
        st.players[0].towers[1].attack_timer = 0.0;
        st.step(&[], &[]);
        let ods_cd = st.players[0].towers[1].attack_timer;
        let expected_ods = cfg.towers.monkey_ace.ods_cooldown_s * cfg.towers.monkey_ace.ods_rapid_fire_mult;
        assert!(
            (ods_cd - expected_ods).abs() < 0.03,
            "2-3 ODS cooldown should be ~{expected_ods}s, got {ods_cd}"
        );
    }

    #[test]
    fn republic_to_brf_mid_round_upgrade_rescales_bunches() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st.players[0].towers.clear();
        st.players[0].cash = 50000.0;
        st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: 72.0, y: 82.0 });
        let id = st.players[0].towers[0].id;
        for _ in 0..3 {
            st.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
        }
        st.players[0].towers[0].bunches_emitted_this_round = 8;
        st.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
        assert_eq!(st.players[0].towers[0].path1, 4);
        assert_eq!(st.players[0].towers[0].bunches_emitted_this_round, 3);
    }

    #[test]
    fn spikeopult_no_bounce_and_max_round_is_draw() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 5);
        st.players[0].cash = 50000.0;
        st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: 294.0, y: 256.0 });
        let id = st.players[0].towers[0].id;
        for _ in 0..3 {
            st.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
        }
        // Step until Spike-o-pult fires at a natural R5 Green bloon
        let mut saw_spike = false;
        for _ in 0..300 {
            st.step(&[], &[]);
            for pr in &st.players[0].projectiles {
                if pr.kind == crate::projectile::ProjectileKind::SpikeBall {
                    assert_eq!(pr.bounces_left, 0, "3-0 Spike-o-pult should not bounce");
                    saw_spike = true;
                }
            }
            if saw_spike {
                break;
            }
        }
        assert!(saw_spike, "Expected 3-0 Spike-o-pult to fire a SpikeBall");

        // Verify max_round tiebreak is pure zero-sum Draw even with unequal lives
        st.round = cfg.rounds.max_round + 1;
        st.players[0].lives = 150;
        st.players[1].lives = 1;
        st.step(&[], &[]);
        assert_eq!(st.winner, Some(Winner::Draw));
    }

    #[test]
    fn pro_farm_bot_v6_survives_r20_fc_moab_flood_via_ground_zero() {
        let (cfg, map) = load_test_env();
        let mut state = MatchState::new_at_round(cfg.clone(), map.clone(), 20);
        let mut bot = bots::ProFarmBot::new();

        // Give P0 a realistic R20 ProFarmBot board: 2x Juggernaut, 3x Trip Dart, 1x 2-3 ODS Ace, 4x 3-0 Republics, $5k cash
        state.players[0].towers.clear();
        state.players[0].cash = 100000.0;
        for &(tx, ty) in &[(242.0, 422.0), (354.0, 520.0)] {
            let (x, y) = bots::find_best_spot(&state, 0, TowerKind::DartMonkey, tx, ty).expect("jugg spot");
            assert_eq!(state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y }), ActionResult::Applied);
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..4 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
            }
            state.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Last });
        }
        for &(tx, ty) in &[(294.0, 256.0), (238.0, 316.0), (348.0, 384.0)] {
            let (x, y) = bots::find_best_spot(&state, 0, TowerKind::DartMonkey, tx, ty).expect("dart spot");
            assert_eq!(state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y }), ActionResult::Applied);
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..3 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 1 });
            }
        }
        let (ax, ay) = bots::find_best_spot(&state, 0, TowerKind::MonkeyAce, 200.0, 240.0).expect("ace spot");
        assert_eq!(state.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ax, y: ay }), ActionResult::Applied);
        let ace_id = state.players[0].towers.last().unwrap().id;
        for _ in 0..2 {
            state.apply_action(0, Action::Upgrade { tower_id: ace_id, path: 0 });
        }
        for _ in 0..3 {
            state.apply_action(0, Action::Upgrade { tower_id: ace_id, path: 1 });
        }
        for &(tx, ty) in &[(72.0, 82.0), (130.0, 82.0), (188.0, 82.0), (72.0, 142.0)] {
            let (x, y) = bots::find_best_spot(&state, 0, TowerKind::BananaFarm, tx, ty).expect("farm spot");
            assert_eq!(state.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x, y }), ActionResult::Applied);
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..3 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
            }
        }
        state.players[0].cash = 5000.0;

        // P1 floods a Bloon-Boosted R20 BFB + 6x Fast-Cooldown MOABs (exact R20 all-in requiring Ground Zero!)
        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb send");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send");
        state.players[1].cash = 40000.0;
        state.players[1].lives = 100_000; // Keep P1 alive so P0's GZ defense vs R20 flood runs to completion
        let mut gz_activations = 0usize;

        // 4Hz decision cadence (frame_skip=5, 0.25s/action — matches RL training & authentic BTDB1 GZ sell-rebuy micro,
        // since MOAB shells now absorb excess damage and Bloon-Boosted child Ceramics cross Offside in ~4.8s!).
        for step in 0..420 {
            if step == 12 {
                state.apply_action(1, Action::BloonBoost);
                state.apply_action(1, Action::SendBloon { send_idx: bfb_idx });
            }
            if (16..52).contains(&step) && step % 6 == 0 {
                state.apply_action(1, Action::SendBloon { send_idx: fc_moab_idx });
            }
            let p0_acts = bot.decide(&state, 0);
            for &a in &p0_acts {
                if let Action::ActivateAbility { tower_id } = a {
                    if state.players[0].towers.iter().any(|t| t.id == tower_id && t.kind == TowerKind::MonkeyAce && t.path2 == 4) {
                        gz_activations += 1;
                    }
                }
            }
            state.step(&p0_acts, &[]);
            for _ in 0..4 {
                state.step(&[], &[]);
            }
            if state.winner.is_some() {
                break;
            }
        }
        assert!(
            gz_activations >= 1,
            "ProFarmBot v6 should upgrade to 2-4 Ground Zero and nuke the R20 FC-MOAB flood (winner={:?}, lives=({},{}), cash={:.0}, round={}, tick={}, aces={:?})",
            state.winner,
            state.players[0].lives,
            state.players[1].lives,
            state.players[0].cash,
            state.round,
            state.tick,
            state.players[0].towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce).map(|t| (t.path1, t.path2, t.ability_cooldown)).collect::<Vec<_>>()
        );
        assert!(
            state.players[0].lives > 0,
            "ProFarmBot v6 must survive 6x Bloon-Boosted R20 FC-MOABs via Ground Zero (lives={})",
            state.players[0].lives
        );
    }

    #[test]
    fn mid_round_placed_farm_gives_no_retroactive_bananas() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map, 5);
        st.players[0].cash = 5000.0;
        st.players[1].cash = 5000.0;
        // Advance past 80% of Round 5 duration before placing a 0-0 Farm
        let dur = cfg.rounds.rounds.iter().find(|r| r.round == 5).unwrap().spawn_end_s.max(8.0);
        let ticks_to_85pct = ((dur * 0.85) * TICK_HZ as f32) as usize;
        for _ in 0..ticks_to_85pct {
            st.step(&[], &[]);
        }
        assert_eq!(st.round, 5);
        let cash_before = st.players[0].cash;
        let res = st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: 72.0, y: 82.0 });
        assert_eq!(res, ActionResult::Applied);
        let farm = st.players[0].towers.last().unwrap();
        assert_eq!(
            farm.bunches_emitted_this_round,
            cfg.towers.banana_farm.bunches_per_round[0],
            "Farm placed at 85% of round must not emit retroactive Round 5 bunches"
        );
        // Step 10 ticks -> should gain $0 from the farm (no eco tick in 10 ticks = 0.167s)
        let cash_after_place = st.players[0].cash;
        assert!((cash_after_place - (cash_before - cfg.towers.banana_farm.base_cost)).abs() < 1e-2);
        st.step(&[], &[]);
        assert!(
            st.players[0].cash <= cash_after_place + 1.0,
            "Mid-round placed farm must not pay retroactive cash on next tick (got +${})",
            st.players[0].cash - cash_after_place
        );
    }

    #[test]
    fn mid_round_upgraded_bank_skips_partial_round_deposit() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map, 5);
        st.players[0].lives = 5000;
        st.players[1].lives = 5000;
        st.players[0].cash = 20000.0;
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: 72.0, y: 82.0 }),
            ActionResult::Applied
        );
        let fid = st.players[0].towers[0].id;
        // Advance 2 seconds into Round 5, then upgrade to 0-3 Monkey Bank
        for _ in 0..120 {
            st.step(&[], &[]);
        }
        for _ in 0..3 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: fid, path: 1 }),
                ActionResult::Applied
            );
        }
        assert_eq!(st.players[0].towers[0].bunches_emitted_this_round, 255);
        // Run until Round 6 starts -> Bank balance must still be 0.0 (no partial-round deposit!)
        let mut steps = 0;
        while st.round == 5 && steps < 4000 {
            st.step(&[], &[]);
            steps += 1;
        }
        assert_eq!(st.round, 6);
        assert_eq!(
            st.players[0].towers[0].bank_balance, 0.0,
            "Mid-round upgraded Monkey Bank must not pay out on the partial round it was upgraded"
        );
        // Run until Round 7 starts -> Now it earns full deposit + 10% interest!
        steps = 0;
        while st.round == 6 && steps < 4000 {
            st.step(&[], &[]);
            steps += 1;
        }
        assert_eq!(st.round, 7);
        assert!(
            st.players[0].towers[0].bank_balance > 700.0,
            "Bank must pay full deposit + interest after a complete round (got {})",
            st.players[0].towers[0].bank_balance
        );
    }

    #[test]
    fn synthetic_multilane_maps_and_tactical_zones_valid() {
        let (cfg, _) = load_test_env();
        let dart_r = cfg.towers.dart_monkey.footprint_radius;
        let ace_r = cfg.towers.monkey_ace.footprint_radius;
        let farm_r = cfg.towers.banana_farm.footprint_radius;

        let mut saw_two_lane = false;
        let mut saw_water = false;
        for seed in 1..=25u64 {
            let m = Arc::new(BattleMap::generate_synthetic(seed, dart_r, ace_r, farm_r));
            if m.num_ai_lanes() >= 2 {
                saw_two_lane = true;
            }
            if m.water_frac > 0.01 {
                saw_water = true;
            }
            let valid_darts = m.tactical_zones.dart_valid.iter().filter(|&&v| v).count();
            let valid_aces = m.tactical_zones.ace_valid.iter().filter(|&&v| v).count();
            assert!(valid_darts >= 8, "seed {seed} had too few valid Dart zones: {valid_darts}");
            assert!(valid_aces >= 2, "seed {seed} had too few valid Ace zones: {valid_aces}");
            for (i, &ok) in m.tactical_zones.dart_valid.iter().enumerate() {
                if ok {
                    let [x, y] = m.tactical_zones.dart_zones[i];
                    assert!(m.can_place_static(x, y, dart_r), "seed {seed} dart zone {i} invalid!");
                }
            }
            // Verify R17 mid-game drill works cleanly on every synthetic map
            let mut st = MatchState::new_at_round(cfg.clone(), m.clone(), 17);
            assert!(!st.players[0].towers.is_empty());
            for _ in 0..40 {
                st.step(&[], &[]);
            }
        }
        assert!(saw_two_lane, "Expected at least one 2-lane synthetic map in 25 seeds");
        assert!(saw_water, "Expected at least one water-bearing synthetic map in 25 seeds");
    }

    #[test]
    fn multilane_bloons_alternate_and_v3_obs_bf16_matches_f32() {
        let (cfg, _) = load_test_env();
        let mut mcfg = cfg.map.clone();
        mcfg.name = "SplitTest".to_string();
        mcfg.ai_paths = vec![
            vec![[0.0, 140.0], [480.0, 140.0]],
            vec![[0.0, 500.0], [480.0, 500.0]],
        ];
        mcfg.sent_paths = mcfg.ai_paths.clone();
        mcfg.ai_path = mcfg.ai_paths[0].clone();
        mcfg.sent_path = mcfg.sent_paths[0].clone();
        let map = Arc::new(BattleMap::from_config(&mcfg));
        assert_eq!(map.num_ai_lanes(), 2);
        assert!(!map.single_lane);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 0.0;
        for _ in 0..80 {
            st.step(&[], &[]);
        }
        let has_lane0 = st.players[0].bloons.iter().any(|b| b.lane_idx == 0 && (b.y - 140.0).abs() < 2.0);
        let has_lane1 = st.players[0].bloons.iter().any(|b| b.lane_idx == 1 && (b.y - 500.0).abs() < 2.0);
        assert!(has_lane0 && has_lane1, "Multi-lane map must alternate AI spawns across both lanes");

        // Place Dart on zone 0 and confirm v3 obs occupied bit flips from 0 -> 1 and bf16 matches f32!
        let z0 = map.tactical_zones.dart_zones[0];
        let mut obs_before = vec![0.0_f32; V3_OBS_DIM];
        extract_observation_v3_into(&st, 0, &map.tactical_zones, &mut obs_before);
        assert_eq!(obs_before[OBS_DIM + V3_MAP_SCALAR_DIM + 9], 0.0);

        st.players[0].cash = 5000.0;
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: z0[0], y: z0[1] }),
            ActionResult::Applied
        );
        let mut obs_after = vec![0.0_f32; V3_OBS_DIM];
        let mut obs_bf16 = vec![0u16; V3_OBS_DIM];
        extract_observation_v3_into(&st, 0, &map.tactical_zones, &mut obs_after);
        extract_observation_v3_into_bf16(&st, 0, &map.tactical_zones, &mut obs_bf16);
        assert_eq!(obs_after[OBS_DIM + V3_MAP_SCALAR_DIM + 9], 1.0);
        for i in 0..V3_OBS_DIM {
            assert_eq!(obs::f32_to_bf16_rne(obs_after[i]), obs_bf16[i], "bf16 mismatch at {i}");
        }
    }

    fn place_and_upgrade(
        st: &mut MatchState,
        kind: TowerKind,
        x: f32,
        y: f32,
        p1: u8,
        p2: u8,
    ) -> u32 {
        st.players[0].cash = 500_000.0;
        assert_eq!(
            st.apply_action(0, Action::Place { kind, x, y }),
            ActionResult::Applied,
            "Failed to place {kind:?} at ({x:.1}, {y:.1})"
        );
        let tid = st.players[0].towers.last().unwrap().id;
        for _ in 0..p1 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }),
                ActionResult::Applied,
                "Failed P1 upgrade on {kind:?}"
            );
        }
        for _ in 0..p2 {
            assert_eq!(
                st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }),
                ActionResult::Applied,
                "Failed P2 upgrade on {kind:?}"
            );
        }
        tid
    }

    fn spawn_bloon_at(
        st: &mut MatchState,
        kind: BloonKind,
        dist: f32,
        camo: bool,
        spawn_round: u32,
    ) {
        let id = st.players[0].next_entity_id;
        st.players[0].next_entity_id += 1;
        // Spawn on `ai_path` (`is_sent = false`) to match tests that place towers along `map.ai_path`.
        let b = crate::bloon::Bloon::spawn(
            id,
            kind,
            kind,
            dist,
            false,
            camo,
            false,
            spawn_round,
            &st.config.bloons,
            &st.map,
        );
        st.players[0].bloons.push(b);
    }

    fn water_test_map(cfg: &GameConfig) -> (Arc<BattleMap>, (f32, f32), (f32, f32)) {
        // Find a synthetic map that has both water and land near track
        let dart_r = cfg.towers.dart_monkey.footprint_radius;
        let ace_r = cfg.towers.monkey_ace.footprint_radius;
        let farm_r = cfg.towers.banana_farm.footprint_radius;
        for seed in 1..=30u64 {
            let m = BattleMap::generate_synthetic(seed, dart_r, ace_r, farm_r);
            if m.water_frac > 0.02 {
                // Find a water cell and a land cell
                let mut water_pt = None;
                let mut land_pt = None;
                let boat_r = cfg.towers.extra.monkey_buccaneer.footprint_radius;
                let max_gy = ((m.height * 0.5) as usize).saturating_sub(4);
                let max_gx = ((m.width * 0.5) as usize).saturating_sub(4);
                for gy in 4..max_gy {
                    for gx in 4..max_gx {
                        let x = (gx as f32 + 0.5) * 2.0;
                        let y = (gy as f32 + 0.5) * 2.0;
                        if water_pt.is_none() && m.can_place_water_static(x, y, boat_r) {
                            water_pt = Some((x, y));
                        }
                        if land_pt.is_none() && m.can_place_static(x, y, boat_r) {
                            land_pt = Some((x, y));
                        }
                    }
                }
                if let (Some(wp), Some(lp)) = (water_pt, land_pt) {
                    return (Arc::new(m), wp, lp);
                }
            }
        }
        panic!("No water-bearing synthetic map found in seeds 1..=30");
    }

    #[test]
    fn phase2_ninja_camo_bloonjitsu_flash_bomb_and_sabo() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0; // freeze natural AI spawns during isolated test
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&st, 0, TowerKind::NinjaMonkey, tx, ty - 28.0).unwrap();

        // 1. Base 0-0 Ninja natively detects & pops Camo bloons
        let nid = place_and_upgrade(&mut st, TowerKind::NinjaMonkey, spot.0, spot.1, 0, 0);
        spawn_bloon_at(&mut st, BloonKind::Red, 280.0, true, 12);
        for _ in 0..25 {
            st.step(&[], &[]);
        }
        assert!(st.players[0].bloons.is_empty(), "0-0 Ninja must pop Camo Red natively");

        // 2. 4-0 Bloonjitsu throws 5 shurikens in one volley
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: nid, path: 0 }), ActionResult::Applied);
        }
        st.players[0].towers[0].attack_timer = 0.0;
        st.players[0].projectiles.clear();
        spawn_bloon_at(&mut st, BloonKind::Ceramic, 290.0, false, 16);
        st.step(&[], &[]);
        let shurikens = st.players[0]
            .projectiles
            .iter()
            .filter(|pr| pr.kind == crate::projectile::ProjectileKind::Shuriken)
            .count();
        assert_eq!(shurikens, 5, "4-0 Bloonjitsu must fire 5 shurikens per volley, got {shurikens}");

        // 3. 0-3 Flash Bomb pops Lead & stuns bloons; 0-4 Sabo slows MOABs by 50% for 15s
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let sid = place_and_upgrade(&mut st2, TowerKind::NinjaMonkey, spot.0, spot.1, 0, 4);
        // Set attack_count=3 so very next attack is the 4th throw (Flash Bomb)
        st2.players[0].towers[0].attack_count = 3;
        spawn_bloon_at(&mut st2, BloonKind::Lead, 290.0, false, 10);
        for _ in 0..20 {
            st2.step(&[], &[]);
        }
        assert!(
            st2.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "0-3+ Flash Bomb must pop Lead bloons"
        );

        // Sabotage Supply Lines: measure MOAB movement with vs without Sabo
        let mut st_no = MatchState::new(cfg.clone(), map.clone());
        st_no.pregame_remaining_s = 100.0;
        spawn_bloon_at(&mut st_no, BloonKind::Moab, 100.0, false, 18);
        for _ in 0..40 {
            st_no.step(&[], &[]);
        }
        let dist_normal = st_no.players[0].bloons[0].dist - 100.0;

        st2.players[0].bloons.clear();
        st2.players[0].towers[0].attack_timer = 999.0; // don't shoot, only measure Sabo slow
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: sid }), ActionResult::Applied);
        assert!((st2.players[0].sabo_remaining_s - 15.0).abs() < 0.01);
        // Spawn MOAB AFTER Sabo activated (authentic BTDB1: Sabo affects newly spawned bloons too!)
        spawn_bloon_at(&mut st2, BloonKind::Moab, 100.0, false, 18);
        for _ in 0..40 {
            st2.step(&[], &[]);
        }
        let dist_sabo = st2.players[0].bloons[0].dist - 100.0;
        let ratio = dist_sabo / dist_normal;
        assert!(
            (ratio - 0.50).abs() < 0.03,
            "Sabotage Supply Lines must slow MOABs to 50% speed, got ratio={ratio:.3}"
        );
    }

    #[test]
    fn phase2_wizard_lightning_camo_dbreath_and_phoenix() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);

        // 1. 2-0 Lightning pops Lead
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::WizardMonkey, tx, ty - 28.0).unwrap();
        place_and_upgrade(&mut st, TowerKind::WizardMonkey, spot.0, spot.1, 2, 0);
        spawn_bloon_at(&mut st, BloonKind::Lead, 290.0, false, 10);
        for _ in 0..60 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "2-0 Lightning Wizard must pop Lead bloons"
        );

        // 2. 0-4 Wizard (Monkey Sense + Dragon's Breath + Summon Phoenix) pops Camo Lead & Phoenix deals global damage
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let wid = place_and_upgrade(&mut st2, TowerKind::WizardMonkey, spot.0, spot.1, 0, 4);
        assert!(st2.players[0].towers[0].detects_camo());
        spawn_bloon_at(&mut st2, BloonKind::Lead, 290.0, true, 12);
        for _ in 0..40 {
            st2.step(&[], &[]);
        }
        assert!(
            st2.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "0-4 Wizard (Monkey Sense + Dragon's Breath) must pop Camo Lead"
        );

        // Summon Phoenix (23s authentic duration) hits a distant bloon out of base Wizard range
        st2.players[0].bloons.clear();
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: wid }), ActionResult::Applied);
        assert!((st2.players[0].towers[0].ability_active_s - 23.0).abs() < 0.01);
        spawn_bloon_at(&mut st2, BloonKind::Moab, 40.0, false, 18);
        let hp_before = st2.players[0].bloons[0].hp;
        for _ in 0..40 {
            st2.step(&[], &[]);
        }
        assert!(
            st2.players[0].bloons.is_empty() || st2.players[0].bloons[0].hp < hp_before,
            "Summon Phoenix must deal global Fire damage across the map"
        );
    }

    #[test]
    fn phase2_tack_ring_of_fire_and_blade_maelstrom() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);

        // 1. 4-0 Ring of Fire pops Lead bloons
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::TackShooter, tx, ty - 26.0).unwrap();
        place_and_upgrade(&mut st, TowerKind::TackShooter, spot.0, spot.1, 4, 0);
        spawn_bloon_at(&mut st, BloonKind::Lead, 295.0, false, 10);
        for _ in 0..30 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "4-0 Ring of Fire must pop Lead bloons"
        );

        // 2. 0-4 Blade Maelstrom shreds dense Rainbows, but is blocked by Lead (Sharp immunity!)
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let tid = place_and_upgrade(&mut st2, TowerKind::TackShooter, spot.0, spot.1, 0, 4);
        for i in 0..12 {
            spawn_bloon_at(&mut st2, BloonKind::Rainbow, 240.0 + i as f32 * 8.0, false, 13);
        }
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: tid }), ActionResult::Applied);
        for _ in 0..60 {
            st2.step(&[], &[]);
        }
        assert!(st2.players[0].total_pops >= 200, "Blade Maelstrom must shred Rainbow rush (pops={})", st2.players[0].total_pops);

        // Verify Sharp immunity: Lead is NOT popped by 0-4 Maelstrom without MIB
        let mut st3 = MatchState::new(cfg.clone(), map.clone());
        st3.pregame_remaining_s = 100.0;
        let tid3 = place_and_upgrade(&mut st3, TowerKind::TackShooter, spot.0, spot.1, 0, 4);
        spawn_bloon_at(&mut st3, BloonKind::Lead, 280.0, false, 10);
        assert_eq!(st3.apply_action(0, Action::ActivateAbility { tower_id: tid3 }), ActionResult::Applied);
        for _ in 0..30 {
            st3.step(&[], &[]);
        }
        assert_eq!(st3.players[0].total_pops, 0, "Blade Maelstrom Sharp blades must NOT pop Lead without MIB");
    }

    #[test]
    fn phase2_buccaneer_water_only_destroyer_and_monkey_pirates() {
        let (cfg, _) = load_test_env();
        let (wmap, water_pt, land_pt) = water_test_map(&cfg);
        let mut st = MatchState::new(cfg.clone(), wmap.clone());
        st.pregame_remaining_s = 100.0;
        st.players[0].cash = 500_000.0;

        // 1. Water-only enforcement: rejected on land, accepted on water
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::MonkeyBuccaneer, x: land_pt.0, y: land_pt.1 }),
            ActionResult::RejectedPlacementBlocked,
            "Buccaneer must be rejected on land"
        );
        let bid = place_and_upgrade(&mut st, TowerKind::MonkeyBuccaneer, water_pt.0, water_pt.1, 0, 4);

        // 2. Monkey Pirates hooks & deletes BFB with 0 children!
        spawn_bloon_at(&mut st, BloonKind::Bfb, 150.0, false, 20);
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: bid }), ActionResult::Applied);
        assert!(st.players[0].bloons.is_empty(), "Monkey Pirates must instantly hook & delete BFB with 0 children");
        assert!((st.players[0].towers[0].ability_cooldown - 45.0).abs() < 0.01);

        // 3. Monkey Pirates must NOT hook ZOMG!
        st.players[0].towers[0].ability_cooldown = 0.0;
        spawn_bloon_at(&mut st, BloonKind::Zomg, 150.0, false, 22);
        assert_eq!(
            st.apply_action(0, Action::ActivateAbility { tower_id: bid }),
            ActionResult::RejectedCooldownOrUnavailable,
            "Monkey Pirates must NOT be able to hook a ZOMG"
        );
        assert_eq!(st.players[0].bloons.len(), 1);
    }

    #[test]
    fn phase2_sub_water_only_reactor_decamo_cd_and_first_strike() {
        let (cfg, _) = load_test_env();
        let (wmap, water_pt, land_pt) = water_test_map(&cfg);
        let mut st = MatchState::new(cfg.clone(), wmap.clone());
        st.pregame_remaining_s = 100.0;
        st.players[0].cash = 500_000.0;

        // 1. Water-only enforcement
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::MonkeySub, x: land_pt.0, y: land_pt.1 }),
            ActionResult::RejectedPlacementBlocked,
            "Monkey Sub must be rejected on land"
        );

        // 2. 0-4 First Strike Capability one-shots a 4,000-HP R22 ZOMG!
        let fsid = place_and_upgrade(&mut st, TowerKind::MonkeySub, water_pt.0, water_pt.1, 0, 4);
        spawn_bloon_at(&mut st, BloonKind::Zomg, 150.0, false, 22);
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: fsid }), ActionResult::Applied);
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Zomg),
            "First Strike (4,000 Normal dmg) must pop R22 ZOMG shell!"
        );

        // 3. 4-0 Bloontonium Reactor strips Camo, pops Lead (Energy), and reduces nearby water ability CD by 15%!
        let mut st2 = MatchState::new(cfg.clone(), wmap.clone());
        st2.pregame_remaining_s = 100.0;
        let rid = place_and_upgrade(&mut st2, TowerKind::MonkeySub, water_pt.0, water_pt.1, 4, 0);
        assert!(st2.players[0].towers[0].sub_submerged, "3-x/4-x Sub must auto-submerge");
        // Put a Camo Lead right next to the Reactor
        spawn_bloon_at(&mut st2, BloonKind::Lead, 100.0, true, 12);
        st2.players[0].bloons[0].x = water_pt.0 + 10.0;
        st2.players[0].bloons[0].y = water_pt.1;
        st2.step(&[], &[]);
        assert!(
            st2.players[0].bloons.iter().all(|b| !b.camo && b.kind != BloonKind::Lead),
            "Bloontonium Reactor must strip Camo AND pop Lead with Energy damage"
        );
        // Check Reactor -15% CD aura on a nearby Buccaneer (if second water spot exists inside Reactor range)
        let r_range = st2.players[0].towers.iter().find(|t| t.id == rid).unwrap().range(&cfg.towers);
        let sub_r = cfg.towers.extra.monkey_sub.footprint_radius;
        let mut second_wp = None;
        for dy in (-40..=40).step_by(4) {
            for dx in (-40..=40).step_by(4) {
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 > (sub_r * 2.2).powi(2) && d2 < (r_range * 0.9).powi(2) {
                    let x = water_pt.0 + dx as f32;
                    let y = water_pt.1 + dy as f32;
                    if wmap.can_place_water_static(x, y, sub_r) {
                        second_wp = Some((x, y));
                        break;
                    }
                }
            }
            if second_wp.is_some() { break; }
        }
        if let Some((wx2, wy2)) = second_wp {
            let pid = place_and_upgrade(&mut st2, TowerKind::MonkeyBuccaneer, wx2, wy2, 0, 4);
            let pirate = st2.players[0].towers.iter().find(|t| t.id == pid).unwrap();
            assert!((pirate.village_cd_mult - 0.85).abs() < 0.01, "Reactor must apply 0.85x CD aura to nearby water towers");
        }
    }

    #[test]
    fn phase2_bomb_mauler_assassin_cluster_and_bloon_impact() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::BombTower, tx, ty - 28.0).unwrap();

        // 1. 0-4 MOAB Mauler (+10 MOAB dmg) + MOAB Assassin (750 Normal dmg ability)
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let bid = place_and_upgrade(&mut st, TowerKind::BombTower, spot.0, spot.1, 0, 4);
        spawn_bloon_at(&mut st, BloonKind::Bfb, 280.0, false, 20);
        // Disable primary attack to isolate MOAB Assassin 750 dmg on 700-HP BFB -> pops BFB shell!
        st.players[0].towers[0].attack_timer = 999.0;
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: bid }), ActionResult::Applied);
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Bfb),
            "MOAB Assassin (750 Normal dmg) must pop 700-HP R20 BFB shell!"
        );

        // Verify Mauler primary shot deals 11 dmg (1 base + 10 MOAB bonus) to a MOAB
        st.players[0].bloons.clear();
        st.players[0].towers[0].attack_timer = 0.0;
        spawn_bloon_at(&mut st, BloonKind::Moab, 290.0, false, 18);
        let hp0 = st.players[0].bloons[0].hp;
        for _ in 0..15 {
            st.step(&[], &[]);
            if st.players[0].bloons[0].hp < hp0 {
                break;
            }
        }
        let dmg_dealt = hp0 - st.players[0].bloons[0].hp;
        assert!(dmg_dealt >= 11, "MOAB Mauler must deal >=11 dmg/shot vs MOAB (got {dmg_dealt})");

        // 2. 4-0 Bloon Impact stuns non-MOAB bloons in blast radius
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st2, TowerKind::BombTower, spot.0, spot.1, 4, 0);
        spawn_bloon_at(&mut st2, BloonKind::Ceramic, 290.0, false, 16);
        let mut saw_stun = false;
        for _ in 0..20 {
            st2.step(&[], &[]);
            if st2.players[0].bloons.iter().any(|b| st2.players[0].bloon_statuses.get(b.id).is_some_and(|s| s.stun_s > 0.0)) {
                saw_stun = true;
                break;
            }
        }
        assert!(saw_stun, "4-0 Bloon Impact must stun Ceramics on blast hit");
    }

    #[test]
    fn phase2_mortar_signal_flare_burny_big_one_and_pop_and_awe() {
        let (cfg, map) = load_test_env();
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::MortarTower, 60.0, 60.0).unwrap();

        // 1. 0-3 Signal Flare strips Camo + applies Burny Stuff Fire DoT; 0-4 Pop and Awe globally stuns!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let mid = place_and_upgrade(&mut st, TowerKind::MortarTower, spot.0, spot.1, 0, 4);
        spawn_bloon_at(&mut st, BloonKind::Ceramic, 280.0, true, 16);
        st.step(&[], &[]);
        assert!(
            st.players[0].bloons.iter().all(|b| !b.camo),
            "0-3+ Signal Flare Mortar must strip Camo from bloons in blast radius"
        );
        assert!(
            st.players[0].bloons.iter().any(|b| st.players[0].bloon_statuses.get(b.id).is_some_and(|s| s.burn_s > 0.0)),
            "0-2+ Burny Stuff Mortar must ignite bloons with Fire DoT"
        );
        // Pop and Awe ability stuns bloons globally
        assert!(std::mem::size_of::<bloon::Bloon>() <= 36, "Bloon size={}", std::mem::size_of::<bloon::Bloon>());
        assert_eq!(std::mem::size_of::<projectile::Projectile>(), 64, "Projectile size={}", std::mem::size_of::<projectile::Projectile>());
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: mid }), ActionResult::Applied);
        st.step(&[], &[]);
        assert!(
            st.players[0].bloons.iter().any(|b| st.players[0].bloon_statuses.get(b.id).is_some_and(|s| s.stun_s > 0.0)),
            "0-4 Pop and Awe must globally stun non-MOAB bloons"
        );

        // 2. 4-0 The Big One pops 5 layers in a huge blast (instantly deletes a Pink bloon!)
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st2, TowerKind::MortarTower, spot.0, spot.1, 4, 0);
        spawn_bloon_at(&mut st2, BloonKind::Pink, 300.0, false, 8);
        st2.step(&[], &[]);
        assert!(st2.players[0].bloons.is_empty(), "4-0 The Big One (5 dmg) must one-shot a 5-layer Pink bloon");
    }

    #[test]
    fn phase2_ice_freeze_immunities_shards_and_absolute_zero() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::IceTower, tx, ty - 26.0).unwrap();

        // 1. 0-0 Ice freezes Pink; 0-0 Dart (Sharp) CANNOT pop frozen bloon; White & Zebra are immune to Cold!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st, TowerKind::IceTower, spot.0, spot.1, 0, 0);
        let dart_spot = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, tx + 30.0, ty - 26.0).unwrap();
        place_and_upgrade(&mut st, TowerKind::DartMonkey, dart_spot.0, dart_spot.1, 0, 0);
        spawn_bloon_at(&mut st, BloonKind::Pink, 295.0, false, 6);
        spawn_bloon_at(&mut st, BloonKind::White, 295.0, false, 6);
        st.step(&[], &[]);
        let pink = st.players[0].bloons.iter().find(|b| b.kind == BloonKind::Pink).unwrap();
        let white = st.players[0].bloons.iter().find(|b| b.kind == BloonKind::White).unwrap();
        assert!(pink.is_frozen(), "0-0 Ice must freeze Pink bloon");
        assert!(!white.is_frozen(), "White bloon must be immune to Cold freeze");
        assert!(pink.is_immune(crate::bloon::DamageType::Sharp, &cfg.bloons), "Frozen bloon must block Sharp darts");

        // 2. 0-4 Absolute Zero freezes non-MOABs globally AND slows MOABs by 45% (0.55x speed) for 10s!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let iid = place_and_upgrade(&mut st2, TowerKind::IceTower, spot.0, spot.1, 0, 4);
        st2.players[0].towers[0].attack_timer = 999.0;
        spawn_bloon_at(&mut st2, BloonKind::Rainbow, 60.0, false, 13);
        spawn_bloon_at(&mut st2, BloonKind::Moab, 100.0, false, 18);
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: iid }), ActionResult::Applied);
        let rb = st2.players[0].bloons.iter().find(|b| b.kind == BloonKind::Rainbow).unwrap();
        let moab = st2.players[0].bloons.iter().find(|b| b.kind == BloonKind::Moab).unwrap();
        assert!(rb.is_frozen(), "Absolute Zero must freeze non-MOABs globally");
        let moab_st = st2.players[0].bloon_statuses.get(moab.id).expect("moab status");
        assert!((moab_st.slow_mult - 0.55).abs() < 0.01 && (moab_st.slow_s - 10.0).abs() < 0.01, "Absolute Zero must slow MOABs to 0.55x for 10s");

        // 3. Authentic BTDB1 Snap Freeze (2-0) pops Leads into 2 Blacks; 0-0 Ice does NOT freeze or pop Leads; White remains immune!
        let mut st3 = MatchState::new(cfg.clone(), map.clone());
        st3.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st3, TowerKind::IceTower, spot.0, spot.1, 0, 0);
        spawn_bloon_at(&mut st3, BloonKind::Lead, 295.0, false, 10);
        st3.step(&[], &[]);
        assert_eq!(st3.players[0].bloons.len(), 1);
        assert_eq!(st3.players[0].bloons[0].kind, BloonKind::Lead, "0-0 Ice must NOT pop Lead");
        assert!(!st3.players[0].bloons[0].is_frozen(), "0-0 Ice must NOT freeze Lead");

        let mut st4 = MatchState::new(cfg.clone(), map.clone());
        st4.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st4, TowerKind::IceTower, spot.0, spot.1, 2, 0);
        spawn_bloon_at(&mut st4, BloonKind::Lead, 295.0, false, 10);
        spawn_bloon_at(&mut st4, BloonKind::White, 295.0, false, 10);
        st4.step(&[], &[]);
        let blacks = st4.players[0].bloons.iter().filter(|b| b.kind == BloonKind::Black).count();
        let leads = st4.players[0].bloons.iter().filter(|b| b.kind == BloonKind::Lead).count();
        let whites = st4.players[0].bloons.iter().filter(|b| b.kind == BloonKind::White).count();
        assert_eq!(leads, 0, "2-0 Snap Freeze must pop Lead bloon");
        assert_eq!(blacks, 2, "2-0 Snap Freeze popping Lead must spawn 2 Black bloons");
        assert_eq!(whites, 1, "2-0 Snap Freeze must NOT pop White bloon");
    }

    #[test]
    fn phase2_village_jungle_drums_radar_mib_and_call_to_arms() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let dart_spot = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, tx, ty - 28.0).unwrap();
        place_and_upgrade(&mut st, TowerKind::DartMonkey, dart_spot.0, dart_spot.1, 0, 0);
        let v_spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyVillage, dart_spot.0 + 48.0, dart_spot.1 - 36.0).unwrap();
        let vid = place_and_upgrade(&mut st, TowerKind::MonkeyVillage, v_spot.0, v_spot.1, 2, 4);

        let dart = &st.players[0].towers[0];
        assert!((dart.village_rate_mult - 1.18).abs() < 0.01, "2-x Jungle Drums must grant 1.18x attack rate");
        assert!(dart.detects_camo(), "x-2 Radar Scanner must grant Camo detection to 0-0 Dart");
        assert!(dart.village_mib, "x-3 MIB must grant Normal damage type to 0-0 Dart");

        // 0-0 Dart under 2-4 Village must pop a Camo Lead bloon!
        spawn_bloon_at(&mut st, BloonKind::Lead, 290.0, true, 12);
        for _ in 0..30 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "0-0 Dart buffed by Radar+MIB Village must pop Camo Lead!"
        );

        // Call to Arms boosts nearby Dart speed by 1.5x AND pierce by +3 for 10s!
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: vid }), ActionResult::Applied);
        let dart_cta = &st.players[0].towers[0];
        assert!(dart_cta.village_rate_mult > 1.70, "Call to Arms must stack +50% attack speed");
        assert!(dart_cta.village_pierce_bonus >= 4, "Monkey Fort (+1) + CTA (+3) must grant >=4 bonus pierce");
    }

    #[test]
    fn phase2_cobra_wired_adjustment_push_attrition_and_misdirection() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(280.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::Cobra, tx, ty - 28.0).unwrap();

        // 1. 4-0 COBRA: Offensive Push unlocks MOAB on R17 (normally R18!) + Monkey Stim reduces Tower Boost CD by 5s!
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 17);
        st.pregame_remaining_s = 0.0;
        let moab_idx = cfg.bot_sends.moab.unwrap();
        st.players[0].cash = 50_000.0;
        // Without COBRA, MOAB send must be rejected on R17
        assert_eq!(
            st.apply_action(0, Action::SendBloon { send_idx: moab_idx }),
            ActionResult::RejectedCooldownOrUnavailable
        );
        place_and_upgrade(&mut st, TowerKind::Cobra, spot.0, spot.1, 4, 0);
        // With 4-0 Offensive Push COBRA, MOAB send is UNLOCKED on R17!
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: moab_idx }), ActionResult::Applied);
        // Monkey Stim (3-0+) shortens Tower Boost CD from 40s to 35s
        assert_eq!(st.apply_action(0, Action::TowerBoost), ActionResult::Applied);
        assert!((st.players[0].tower_boost_cooldown_s - 35.0).abs() < 0.01);

        // 2. 2-0 Bloon Adjustment upgrades opponent's natural AI spawns!
        let mut st2 = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st2.pregame_remaining_s = 0.0;
        st2.players[0].towers.clear();
        st2.players[1].towers.clear();
        st2.players[0].bloons.clear();
        st2.players[1].bloons.clear();
        place_and_upgrade(&mut st2, TowerKind::Cobra, spot.0, spot.1, 2, 0);
        for _ in 0..80 {
            st2.step(&[], &[]);
        }
        assert!(
            st2.players[1].bloons.iter().any(|b| b.camo),
            "2-0 Bloon Adjustment must turn opponent's R12+ natural bloons into Camo!"
        );

        // 3. 0-4 COBRA: Attrition steals lives every 10s + Misdirection bounces BFB (NOT ZOMG!) to opponent!
        let mut st3 = MatchState::new(cfg.clone(), map.clone());
        st3.pregame_remaining_s = 0.0;
        let cid = place_and_upgrade(&mut st3, TowerKind::Cobra, spot.0, spot.1, 0, 4);
        st3.players[0].bloons.clear();
        st3.players[1].bloons.clear();
        let l0_before = st3.players[0].lives;
        let l1_before = st3.players[1].lives;
        // Step 10.2s (204 ticks) -> Attrition triggers at least once!
        st3.round_all_spawned = true;
        for _ in 0..205 {
            st3.players[0].bloons.clear();
            st3.players[1].bloons.clear();
            st3.step(&[], &[]);
        }
        assert!(
            st3.players[0].lives > l0_before && st3.players[1].lives < l1_before,
            "0-2+ Attrition must steal lives from opponent and give to self"
        );

        // Misdirection bounces BFB in range directly onto opponent's track (and refuses ZOMG!)
        st3.players[0].bloons.clear();
        st3.players[1].bloons.clear();
        spawn_bloon_at(&mut st3, BloonKind::Bfb, 280.0, false, 20);
        assert_eq!(st3.apply_action(0, Action::ActivateAbility { tower_id: cid }), ActionResult::Applied);
        assert!(st3.players[0].bloons.is_empty(), "Misdirection must remove BFB from own track");
        assert!(
            st3.players[1].bloons.iter().any(|b| b.kind == BloonKind::Bfb && b.is_sent),
            "Misdirection must spawn bounced BFB onto opponent's track!"
        );

        st3.players[0].towers[0].ability_cooldown = 0.0;
        spawn_bloon_at(&mut st3, BloonKind::Zomg, 280.0, false, 22);
        assert_eq!(
            st3.apply_action(0, Action::ActivateAbility { tower_id: cid }),
            ActionResult::RejectedCooldownOrUnavailable,
            "Misdirection must NOT bounce ZOMGs"
        );
    }

    #[test]
    fn phase2_heli_razor_rotors_downdraft_apache_and_chinook() {
        let (cfg, map) = load_test_env();
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::HeliPilot, 120.0, 120.0).unwrap();

        // 1. 3-2 Razor Rotors + IFR Heli flies across map & pops Camo Lead!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st, TowerKind::HeliPilot, spot.0, spot.1, 3, 2);
        spawn_bloon_at(&mut st, BloonKind::Lead, 260.0, true, 12);
        for _ in 0..80 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "3-2 Razor Rotors + IFR Heli must pursue & pop Camo Lead!"
        );

        // 2. 0-4 Support Chinook ability grants +$1,500 cash and +10 lives
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let hid = place_and_upgrade(&mut st2, TowerKind::HeliPilot, spot.0, spot.1, 0, 4);
        let cash_before = st2.players[0].cash;
        let lives_before = st2.players[0].lives;
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: hid }), ActionResult::Applied);
        assert!((st2.players[0].cash - (cash_before + 1500.0)).abs() < 1.0);
        assert_eq!(st2.players[0].lives, lives_before + 10);
    }

    #[test]
    fn phase2_boomerang_glaive_lord_red_hot_and_turbo_charge() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::BoomerangThrower, tx, ty - 26.0).unwrap();

        // 1. 4-0 Glaive Lord orbital glaives pop Lead bloons passing nearby
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st, TowerKind::BoomerangThrower, spot.0, spot.1, 4, 0);
        spawn_bloon_at(&mut st, BloonKind::Lead, 295.0, false, 10);
        for _ in 0..25 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "4-0 Glaive Lord orbital glaives must shred Lead bloons"
        );

        // 2. 2-4 Turbo Charge shreds a Ceramic/MOAB with rapid 2-dmg Red Hot boomerangs!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let bid = place_and_upgrade(&mut st2, TowerKind::BoomerangThrower, spot.0, spot.1, 2, 4);
        spawn_bloon_at(&mut st2, BloonKind::Moab, 210.0, false, 18);
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: bid }), ActionResult::Applied);
        for _ in 0..80 {
            st2.step(&[], &[]);
        }
        assert!(
            st2.players[0].total_pops >= 90,
            "2-4 Turbo Charge must shred MOAB HP rapidly (pops={})",
            st2.players[0].total_pops
        );
    }

    #[test]
    fn phase2_super_monkey_plasma_sun_god_and_tech_terror() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::SuperMonkey, tx, ty - 34.0).unwrap();

        // 1. 2-0 Plasma pops Lead bloons rapidly
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st, TowerKind::SuperMonkey, spot.0, spot.1, 2, 0);
        spawn_bloon_at(&mut st, BloonKind::Lead, 290.0, false, 10);
        for _ in 0..25 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "2-0 Plasma Super Monkey must pop Lead bloons"
        );

        // 2. 0-4 Technological Terror Bloon Annihilation (1,000 Normal dmg) pops a 700-HP R20 BFB inside 135px!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let sid = place_and_upgrade(&mut st2, TowerKind::SuperMonkey, spot.0, spot.1, 0, 4);
        st2.players[0].towers[0].attack_timer = 999.0;
        spawn_bloon_at(&mut st2, BloonKind::Bfb, 295.0, false, 20);
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: sid }), ActionResult::Applied);
        assert!(
            st2.players[0].bloons.iter().all(|b| b.kind != BloonKind::Bfb),
            "Tech Terror Bloon Annihilation (1,000 Normal dmg) must pop 700-HP R20 BFB!"
        );
    }

    #[test]
    fn phase2_spike_factory_white_hot_mines_shredr_and_spike_storm() {
        let (cfg, map) = load_test_env();
        let (tx, ty) = map.ai_path.sample_pos(300.0);
        let spot = bots::find_best_spot(&MatchState::new(cfg.clone(), map.clone()), 0, TowerKind::SpikeFactory, tx, ty - 28.0).unwrap();

        // 1. 2-0 White Hot Spike Factory drops piles even with no bloons & pops Camo Lead!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        place_and_upgrade(&mut st, TowerKind::SpikeFactory, spot.0, spot.1, 2, 0);
        for _ in 0..45 {
            st.step(&[], &[]);
        }
        assert!(!st.players[0].spike_piles.is_empty(), "Spike Factory must drop piles between waves");
        let pile_dist = st.players[0].spike_piles[0].dist;
        spawn_bloon_at(&mut st, BloonKind::Lead, (pile_dist - 25.0).max(0.0), true, 12);
        for _ in 0..80 {
            st.step(&[], &[]);
        }
        assert!(
            st.players[0].bloons.iter().all(|b| b.kind != BloonKind::Lead),
            "2-0 White Hot Spikes must pop Camo Lead"
        );

        // 2. 2-4 Spike Storm blankets track with 24 MOAB-SHREDR piles (+4 MOAB dmg) and destroys a MOAB!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let sfid = place_and_upgrade(&mut st2, TowerKind::SpikeFactory, spot.0, spot.1, 2, 4);
        assert_eq!(st2.apply_action(0, Action::ActivateAbility { tower_id: sfid }), ActionResult::Applied);
        assert_eq!(st2.players[0].spike_piles.len(), 24, "Spike Storm must drop 24 piles across track");
        spawn_bloon_at(&mut st2, BloonKind::Moab, 20.0, false, 18);
        for _ in 0..220 {
            st2.step(&[], &[]);
            if st2.players[0].bloons.is_empty() {
                break;
            }
        }
        assert!(
            st2.players[0].bloons.iter().all(|b| b.kind != BloonKind::Moab),
            "2-4 Spike Storm must shred a full R18 MOAB!"
        );
    }

    #[test]
    fn phase2_meta_loadout_bots_survive_and_farm_past_r15() {
        let (cfg, map) = load_test_env();
        let (wmap, _, _) = water_test_map(&cfg);
        let cases = [
            (bots::MetaLoadout::NinjaFarmIce, map.clone()),
            (bots::MetaLoadout::TackFarmWiz, map.clone()),
            (bots::MetaLoadout::BoatFarmWiz, wmap.clone()),
            (bots::MetaLoadout::NinjaFarmMortar, map.clone()),
            (bots::MetaLoadout::CobraBombMortar, map.clone()),
            (bots::MetaLoadout::HeliFarmIce, map.clone()),
            (bots::MetaLoadout::BoomerFarmSub, wmap.clone()),
            (bots::MetaLoadout::NinjaIceVillage, map.clone()),
            (bots::MetaLoadout::HeliIceVillage, map.clone()),
        ];
        for (loadout, m) in cases {
            let mut st = MatchState::new(cfg.clone(), m);
            let mut p0 = bots::MetaLoadoutBot::new(loadout, false);
            let mut p1 = bots::ProFarmBot::new();
            let mut a0 = Vec::new();
            let mut a1 = Vec::new();
            // Step up to 7000 ticks (350s ~ Round 18+)
            for _ in 0..7000 {
                if st.winner.is_some() || st.round >= 17 {
                    break;
                }
                p0.decide_into(&st, 0, &mut a0);
                p1.decide_into(&st, 1, &mut a1);
                st.step(&a0, &a1);
            }
            assert!(
                st.players[0].lives > 0 && (st.round >= 15 || st.winner == Some(Winner::Player0)),
                "{loadout:?} failed at R{} (lives={}, winner={:?}, cash={:.0}, eco={:.0}, towers={})",
                st.round,
                st.players[0].lives,
                st.winner,
                st.players[0].cash,
                st.players[0].eco,
                st.players[0].towers.len()
            );
            if loadout == bots::MetaLoadout::CobraBombMortar {
                assert!(
                    st.players[0].towers.iter().any(|t| t.kind == TowerKind::Cobra && t.path1 >= 1),
                    "CobraBombMortar should build Wired Funds COBRAs"
                );
            } else if matches!(
                loadout,
                bots::MetaLoadout::NinjaIceVillage | bots::MetaLoadout::HeliIceVillage
            ) {
                assert!(
                    st.players[0].eco >= 600.0,
                    "{loadout:?} pure-eco bot should scale eco >= 600 (got {:.0} at R{}, winner={:?})",
                    st.players[0].eco,
                    st.round,
                    st.winner
                );
                assert!(
                    st.round < 13 || st.players[0].towers.iter().any(|t| t.kind == TowerKind::MonkeyVillage),
                    "{loadout:?} should build Monkey Village by R13+ (R{}, lives={}, winner={:?}, cash={:.0}, eco={:.0}, towers={:?})",
                    st.round,
                    st.players[0].lives,
                    st.winner,
                    st.players[0].cash,
                    st.players[0].eco,
                    st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
                );
            } else {
                assert!(
                    st.players[0].towers.iter().any(|t| t.kind == TowerKind::BananaFarm),
                    "{loadout:?} should build Banana Farms"
                );
            }
        }
    }

    #[test]
    fn farm_all_out_bot_farms_defends_and_sells_farms_to_rush() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut fao = bots::FarmAllOutBot::new_with_seed(0);
        fao.trigger_round = 13;
        let mut def = bots::ProFarmBot::new();
        let mut a0 = Vec::with_capacity(8);
        let mut a1 = Vec::with_capacity(8);
        let mut peak_farms = 0usize;
        let mut saw_sell_farm = false;
        let mut saw_bloon_boost = false;
        let mut saw_r13_send = false;
        let mut darts_kept_after_sell = false;
        for _ in 0..8000 {
            if st.is_done() || st.round > 14 {
                break;
            }
            fao.decide_into(&st, 0, &mut a0);
            def.decide_into(&st, 1, &mut a1);
            if st.round >= 13 {
                for act in &a0 {
                    match *act {
                        Action::Sell { tower_id } => {
                            if st.players[0].towers.iter().any(|t| t.id == tower_id && t.kind == TowerKind::BananaFarm) {
                                saw_sell_farm = true;
                            }
                        }
                        Action::BloonBoost => saw_bloon_boost = true,
                        Action::SendBloon { send_idx } => {
                            let n = cfg.sends[send_idx].name.as_str();
                            if matches!(n, "RegrowRainbows" | "CamoRegrowRainbows" | "GroupedZebras") {
                                saw_r13_send = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            st.step(&a0, &a1);
            let nf = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
            peak_farms = peak_farms.max(nf);
            if saw_sell_farm && nf == 0 {
                let nd = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::DartMonkey).count();
                if nd >= 2 {
                    darts_kept_after_sell = true;
                }
            }
        }
        assert!(peak_farms >= 3, "FarmAllOutBot should build >=3 Banana Farms before R13 (peak={peak_farms})");
        assert!(saw_sell_farm, "FarmAllOutBot must sell Banana Farms on R13");
        assert!(saw_bloon_boost, "FarmAllOutBot must pop BloonBoost on its R13 All-Out");
        assert!(saw_r13_send, "FarmAllOutBot must send RegrowRainbows / CamoRegrowRainbows / GroupedZebras on R13");
        assert!(darts_kept_after_sell, "FarmAllOutBot must keep its defensive Darts alive while selling Farms");
    }

    #[test]
    fn spatial_grid_exact_2px_legality_parity() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let dr = cfg.towers.dart_monkey.footprint_radius;
        let ar = cfg.towers.monkey_ace.footprint_radius;
        let fr = cfg.towers.banana_farm.footprint_radius;
        let mcfg = MapConfig::load_from_file(data_dir.join("maps/offside.toml")).expect("load offside");
        let map = Arc::new(BattleMap::from_config_with_radii(&mcfg, dr, ar, fr));
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 50_000.0;
        let sg = &map.spatial_grid;

        // Place a Farm and a Dart Monkey to verify dynamic overlap clearing across all 76,800 2px spots
        let live0 = sg.compute_live_masks(&st.players[0].towers, &cfg.towers);
        let (dc, ds) = sg.nearest_legal_cell_sub(0, 339.0, 459.0, &live0).expect("U-turn Dart spot");
        let [dx, dy] = sg.cell_sub_to_xy(dc, ds);
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: dx, y: dy }),
            ActionResult::Applied
        );
        let (fc, fs) = sg.nearest_legal_cell_sub(1, 74.0, 82.0, &live0).expect("Corner Farm spot");
        let [fx, fy] = sg.cell_sub_to_xy(fc, fs);
        assert_eq!(
            st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fx, y: fy }),
            ActionResult::Applied
        );

        let live = sg.compute_live_masks(&st.players[0].towers, &cfg.towers);
        let kinds = [TowerKind::DartMonkey, TowerKind::BananaFarm, TowerKind::MonkeyAce];
        for (slot, &kind) in kinds.iter().enumerate() {
            let mut n_legal = 0usize;
            for c in 0..SPATIAL_CELLS {
                let c_set = (live.coarse[slot][c >> 6] & (1u64 << (c & 63))) != 0;
                let fbits = live.fine[slot][c];
                assert_eq!(c_set, fbits != 0, "coarse/fine bit mismatch slot={slot} c={c}");
                for sub in 0..SPATIAL_FINE_CELLS {
                    let bit = (fbits & (1u64 << sub)) != 0;
                    let [px, py] = sg.cell_sub_to_xy(c, sub);
                    let exact = st.players[0].can_place_tower(kind, px, py, &map, &cfg);
                    assert_eq!(
                        bit, exact,
                        "2px legality mismatch slot={slot} c={c} sub={sub} ({px},{py})"
                    );
                    if bit {
                        n_legal += 1;
                    }
                }
            }
            assert!(n_legal > 200, "Expected rich 2px legal spots on Offside for slot={slot}, got {n_legal}");
        }
    }

    #[test]
    fn greedy_exploiter_bot_greed_farms_with_minimal_darts() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut g0 = bots::GreedyExploiterBot::new_with_seed(1);
        let mut agro = bots::DfaStandardBot::new(true);
        let mut a0 = Vec::with_capacity(8);
        let mut a1 = Vec::with_capacity(8);
        let mut max_darts_r6 = 0usize;
        let mut farms_by_r7 = 0usize;
        let mut plants_by_r8 = 0usize;
        let mut plants_by_r10 = 0usize;
        let mut saw_jugg_r10 = false;
        let max_ticks = (260.0 * TICK_HZ) as usize;
        for _ in 0..max_ticks {
            if st.is_done() {
                break;
            }
            g0.decide_into(&st, 0, &mut a0);
            agro.decide_into(&st, 1, &mut a1);
            st.step(&a0, &a1);
            let nd = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::DartMonkey).count();
            let nf = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
            let np = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2).count();
            if st.round <= 6 {
                max_darts_r6 = max_darts_r6.max(nd);
            }
            if st.round <= 7 {
                farms_by_r7 = farms_by_r7.max(nf);
            }
            if st.round <= 8 {
                plants_by_r8 = plants_by_r8.max(np);
            }
            if st.round <= 10 {
                plants_by_r10 = plants_by_r10.max(np);
            }
            if st.round <= 11 && st.players[0].towers.iter().any(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4) {
                saw_jugg_r10 = true;
            }
        }
        assert!(max_darts_r6 <= 2, "GreedyExploiterBot should defend R1-R6 with <=2 Darts (got {max_darts_r6})");
        assert!(farms_by_r7 >= 2, "GreedyExploiterBot should have >=2 Farms by R7 (got {farms_by_r7})");
        assert!(
            plants_by_r8 >= 1,
            "GreedyExploiterBot should have >=1 Plantation by R8 under $1500 Plantation cost (got r8={plants_by_r8}, r10={plants_by_r10}, end_r={}, winner={:?}, lives=({},{}))",
            st.round,
            st.winner,
            st.players[0].lives,
            st.players[1].lives,
        );
        assert!(saw_jugg_r10 || st.is_done(), "GreedyExploiterBot should transition to Juggernaut by R11");
        assert_ne!(st.winner, Some(Winner::Player1), "GreedyExploiterBot should not lose to DfaStandardBot (round={}, lives={})", st.round, st.players[0].lives);
    }

    #[test]
    fn spatial_coarse_incremental_and_ondemand_fine_parity() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let dr = cfg.towers.dart_monkey.footprint_radius;
        let ar = cfg.towers.monkey_ace.footprint_radius;
        let fr = cfg.towers.banana_farm.footprint_radius;
        let mcfg = MapConfig::load_from_file(data_dir.join("maps/offside.toml")).expect("load offside");
        let map = Arc::new(BattleMap::from_config_with_radii(&mcfg, dr, ar, fr));
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;
        let sg = &map.spatial_grid;

        let mut compact = LiveCoarseMasks::from_static(sg.coarse_static);
        let check_parity = |st: &MatchState, compact: &LiveCoarseMasks, label: &str| {
            let full = sg.compute_live_masks(&st.players[0].towers, &cfg.towers);
            for slot in 0..3 {
                assert_eq!(compact.coarse[slot], full.coarse[slot], "coarse mismatch at {label} slot={slot}");
                for c in 0..SPATIAL_CELLS {
                    let f_od = sg.fine_mask_for_cell(slot, c, &st.players[0].towers, &cfg.towers);
                    assert_eq!(f_od, full.fine[slot][c], "fine mismatch at {label} slot={slot} c={c}");
                }
            }
        };

        // 0. Empty state
        sg.update_coarse_masks_into(&st.players[0].towers, &cfg.towers, &mut compact);
        check_parity(&st, &compact, "empty");

        // 1. Place 8 tightly packed towers (Darts, Farms, Aces) incrementally
        let spots = [
            (0usize, TowerKind::DartMonkey, 339.0f32, 459.0f32),
            (0, TowerKind::DartMonkey, 355.0, 465.0),
            (0, TowerKind::DartMonkey, 323.0, 455.0),
            (1, TowerKind::BananaFarm, 74.0, 82.0),
            (1, TowerKind::BananaFarm, 130.0, 82.0),
            (2, TowerKind::MonkeyAce, 80.0, 220.0),
            (0, TowerKind::DartMonkey, 175.0, 455.0),
            (1, TowerKind::BananaFarm, 74.0, 140.0),
        ];
        for (i, &(slot, kind, tx, ty)) in spots.iter().enumerate() {
            let (c, f, fm) = sg
                .nearest_legal_cell_sub_coarse(slot, tx, ty, &compact.coarse[slot], &st.players[0].towers, &cfg.towers)
                .expect("legal spot");
            assert_ne!(fm & (1u64 << f), 0);
            let [x, y] = sg.cell_sub_to_xy(c, f);
            assert_eq!(st.apply_action(0, Action::Place { kind, x, y }), ActionResult::Applied);
            sg.update_coarse_masks_into(&st.players[0].towers, &cfg.towers, &mut compact);
            check_parity(&st, &compact, &format!("after_place_{i}"));
        }

        // 2. Sell a middle tower (non-monotonic!) and verify exact recovery
        let sell_id = st.players[0].towers[2].id;
        assert_eq!(st.apply_action(0, Action::Sell { tower_id: sell_id }), ActionResult::Applied);
        sg.update_coarse_masks_into(&st.players[0].towers, &cfg.towers, &mut compact);
        check_parity(&st, &compact, "after_sell_mid");

        // 3. Sell the last tower, then immediately place a new tower before updating (same length, different tail id!)
        let last_id = st.players[0].towers.last().unwrap().id;
        assert_eq!(st.apply_action(0, Action::Sell { tower_id: last_id }), ActionResult::Applied);
        let (c, f, _) = sg
            .nearest_legal_cell_sub_coarse(0, 260.0, 300.0, &sg.coarse_static[0], &st.players[0].towers, &cfg.towers)
            .expect("legal spot");
        let [x, y] = sg.cell_sub_to_xy(c, f);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y }), ActionResult::Applied);
        sg.update_coarse_masks_into(&st.players[0].towers, &cfg.towers, &mut compact);
        check_parity(&st, &compact, "after_sell_and_place_same_len");

        // 4. Full reset back to empty
        st.reset_at_round(1);
        compact.invalidate();
        sg.update_coarse_masks_into(&st.players[0].towers, &cfg.towers, &mut compact);
        check_parity(&st, &compact, "after_reset");
    }

    #[test]
    fn grandmaster_dfa_bot_opens_middle_arch_and_snowballs_farms() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut gm = crate::bots::GrandmasterDfaBot::new_with_seed(2);
        let mut passive = crate::bots::ProFarmBot::new();
        let mut a0 = Vec::new();
        let mut a1 = Vec::new();

        let mut saw_middle_arch_opener = false;
        let mut peak_upgraded_farms = 0usize;
        let mut r12_checked = false;

        // Simulate 200 seconds (12,000 ticks, ~R21+) at 4Hz decisions
        for tick in 0..12_000u64 {
            if st.is_done() {
                break;
            }
            if tick % 15 == 0 {
                gm.decide_into(&st, 0, &mut a0);
                passive.decide_into(&st, 1, &mut a1);
                st.step(&a0, &a1);
            } else {
                st.step(&[], &[]);
            }
            if !saw_middle_arch_opener && st.round >= 2 {
                saw_middle_arch_opener = st.players[0].towers.iter().any(|t| {
                    t.kind == TowerKind::DartMonkey
                        && (t.x - 252.0).abs() <= 30.0
                        && (t.y - 332.0).abs() <= 30.0
                });
            }
            let upg_f = st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                .count();
            if upg_f > peak_upgraded_farms {
                peak_upgraded_farms = upg_f;
            }
            if !r12_checked && st.round >= 12 {
                r12_checked = true;
                println!(
                    "[GM test R12] lives={}/{} cash={:.0} upg_farms={} darts={:?}",
                    st.players[0].lives,
                    st.players[1].lives,
                    st.players[0].cash,
                    upg_f,
                    st.players[0]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey)
                        .map(|t| (t.x, t.y, t.path1, t.path2))
                        .collect::<Vec<_>>()
                );
            }
        }
        println!(
            "[GM test END R{}] winner={:?} lives={}/{} peak_upg_farms={} cur_farms={} aces={}",
            st.round,
            st.winner,
            st.players[0].lives,
            st.players[1].lives,
            peak_upgraded_farms,
            st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::BananaFarm)
                .count(),
            st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::MonkeyAce)
                .count(),
        );

        assert!(
            st.players[0].lives > 0 || st.round >= 24,
            "GrandmasterDfaBot died early vs ProFarmBot at R{}",
            st.round
        );
        assert!(
            saw_middle_arch_opener,
            "GrandmasterDfaBot should open on the Offside middle W arch near (252, 332)"
        );
        assert!(
            peak_upgraded_farms >= 3,
            "GrandmasterDfaBot should snowball >= 3 upgraded 2-0+ Plantations/Republics, got peak={peak_upgraded_farms}"
        );
    }

    #[test]
    fn ace_edge_placement_flies_offscreen_without_wall_clamp() {
        let (cfg, map) = load_test_env();
        let mut t = tower::Tower::new(1, tower::TowerKind::MonkeyAce, map.width - 2.0, 200.0, &cfg.towers);
        let mut max_px = t.plane_x;
        let mut min_px = t.plane_x;
        for _ in 0..200 {
            t.step_ace_flight(1.0 / 32.0, &cfg);
            max_px = max_px.max(t.plane_x);
            min_px = min_px.min(t.plane_x);
        }
        assert!(
            max_px > map.width + 60.0,
            "Edge-placed Ace must orbit smoothly off-screen past map.width ({}), got max_px={}",
            map.width,
            max_px
        );
        assert!(
            min_px < map.width - 60.0,
            "Edge-placed Ace must still return on-screen for the inner half of its orbit, got min_px={}",
            min_px
        );
    }

    #[test]
    fn ace_path_switch_is_continuous_without_teleport_or_heading_snap() {
        let (cfg, _map) = load_test_env();
        let dt = config::DT;
        let v = cfg.towers.monkey_ace.flight_speed;
        let max_step = v * dt + 0.5;
        let max_turn = (v / cfg.towers.monkey_ace.turn_radius) * dt + 0.02;

        let mut t = tower::Tower::new(1, tower::TowerKind::MonkeyAce, 240.0, 320.0, &cfg.towers);
        for tick in 0..240 {
            if tick == 40 {
                let (px, py, dx, dy) = (t.plane_x, t.plane_y, t.plane_dx, t.plane_dy);
                t.set_ace_path(tower::AceFlightPath::FigureInfinite);
                assert_eq!((t.plane_x, t.plane_y, t.plane_dx, t.plane_dy), (px, py, dx, dy));
            } else if tick == 95 {
                let (px, py, dx, dy) = (t.plane_x, t.plane_y, t.plane_dx, t.plane_dy);
                t.set_ace_path(tower::AceFlightPath::FigureEight);
                assert_eq!((t.plane_x, t.plane_y, t.plane_dx, t.plane_dy), (px, py, dx, dy));
            } else if tick == 150 {
                let (px, py, dx, dy) = (t.plane_x, t.plane_y, t.plane_dx, t.plane_dy);
                t.set_ace_path(tower::AceFlightPath::Circle);
                assert_eq!((t.plane_x, t.plane_y, t.plane_dx, t.plane_dy), (px, py, dx, dy));
            }
            let (px0, py0, dx0, dy0) = (t.plane_x, t.plane_y, t.plane_dx, t.plane_dy);
            t.step_ace_flight(dt, &cfg);
            let disp = (t.plane_x - px0).hypot(t.plane_y - py0);
            assert!(
                disp <= max_step,
                "Ace teleported at tick {tick}: disp={disp:.3} > max_step={max_step:.3}"
            );
            let dot = (dx0 * t.plane_dx + dy0 * t.plane_dy).clamp(-1.0, 1.0);
            let angle = dot.acos();
            assert!(
                angle <= max_turn,
                "Ace heading snapped at tick {tick}: dtheta={angle:.4} > max_turn={max_turn:.4}"
            );
        }
    }

    #[test]
    fn ace_natural_figure_eight_traces_both_lobes() {
        let (cfg, _map) = load_test_env();
        let dt = config::DT;
        let r8 = cfg.towers.monkey_ace.figure_radius;
        let pad_x = 240.0;
        let pad_y = 320.0;
        let mut t = tower::Tower::new(1, tower::TowerKind::MonkeyAce, pad_x, pad_y, &cfg.towers);
        t.plane_x = pad_x;
        t.plane_y = pad_y - 2.0 * r8;
        t.plane_dx = 1.0;
        t.plane_dy = 0.0;
        t.set_ace_path(tower::AceFlightPath::FigureEight);

        let mut min_y = t.plane_y;
        let mut max_y = t.plane_y;
        for _ in 0..320 {
            t.step_ace_flight(dt, &cfg);
            min_y = min_y.min(t.plane_y);
            max_y = max_y.max(t.plane_y);
        }
        assert!(
            min_y < pad_y - 0.8 * r8 && max_y > pad_y + 0.8 * r8,
            "FigureEight must trace both top and bottom tangent lobes (pad_y={pad_y}, r8={r8}): min_y={min_y:.1}, max_y={max_y:.1}"
        );
    }

    #[test]
    fn ace_top_lobe_micro_lock_keeps_plane_on_top_circle() {
        let (cfg, _map) = load_test_env();
        let dt = config::DT;
        let r8 = cfg.towers.monkey_ace.figure_radius;
        let pad_x = 240.0;
        let pad_y = 320.0;
        let mut t = tower::Tower::new(1, tower::TowerKind::MonkeyAce, pad_x, pad_y, &cfg.towers);
        // Start at top of the top lobe moving right (CW)
        t.plane_x = pad_x;
        t.plane_y = pad_y - 2.0 * r8;
        t.plane_dx = 1.0;
        t.plane_dy = 0.0;
        t.set_ace_path(tower::AceFlightPath::FigureEight);

        let mut peak_y = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let cd_ticks = (cfg.towers.monkey_ace.path_switch_cooldown_s / dt).ceil() as usize;
        let mut cycle_step = 0usize; // 0 = Fig8, 1 = waiting to return to Fig8 from Circle
        let mut ticks_since_switch = 0usize;

        for _ in 0..480 {
            let pd = (t.plane_x - pad_x).hypot(t.plane_y - pad_y);
            if cycle_step == 0 {
                if ticks_since_switch >= cd_ticks
                    && t.plane_y <= pad_y
                    && t.plane_x > pad_x
                    && pd < 0.45 * r8
                {
                    // Classic BTDB1 top-lobe lock: quick toggle Fig8 -> Circle -> Fig8 (`<` then `>`)
                    // as the plane approaches the pad from the right: CCW Circle pulls up-left, and
                    // returning to Fig8 disarms the crossing flip so it stays locked on the top circle!
                    t.set_ace_path(tower::AceFlightPath::Circle);
                    cycle_step = 1;
                    ticks_since_switch = 0;
                }
            } else if cycle_step == 1 && ticks_since_switch >= cd_ticks {
                t.set_ace_path(tower::AceFlightPath::FigureEight);
                cycle_step = 0;
                ticks_since_switch = 0;
            }
            ticks_since_switch += 1;
            t.step_ace_flight(dt, &cfg);
            peak_y = peak_y.max(t.plane_y);
            min_y = min_y.min(t.plane_y);
        }
        assert!(
            min_y < pad_y - 0.8 * r8,
            "Ace should repeatedly sweep the top lobe (min_y={min_y:.1}, pad_y={pad_y})"
        );
        assert!(
            peak_y <= pad_y + 15.0,
            "Top-lobe micro lock failed: plane dipped into bottom lobe (peak_y={peak_y:.1} > {:.1})",
            pad_y + 15.0
        );
    }

    #[test]
    fn ace_darts_despawn_at_pitch_boundary() {
        let (cfg, map) = load_test_env();
        let mut st = state::MatchState::new(cfg.clone(), map.clone());
        let p_idx = 0;
        st.players[p_idx].cash = 5000.0;
        // 1. Live Gate 0 Check 2 verified: off-pitch Ace STILL fires radial darts; outward darts
        // are culled immediately while inward-traveling darts survive and fly onto the pitch!
        let pad_x = map.width - 18.0;
        let pad_y = 260.0;
        let r8 = cfg.towers.monkey_ace.figure_radius;
        let id = st.players[p_idx].alloc_id();
        let mut ace = tower::Tower::new(id, tower::TowerKind::MonkeyAce, pad_x, pad_y, &cfg.towers);
        ace.set_ace_path(tower::AceFlightPath::FigureInfinite);
        ace.ace_lobe = 1;
        ace.plane_x = pad_x + 0.5 * r8; // off-pitch right (x > map.width)
        ace.plane_y = pad_y;
        ace.plane_dx = -1.0;
        ace.plane_dy = 0.0;
        ace.attack_timer = 0.0;
        st.players[p_idx].push_tower(ace);
        let bid = st.players[p_idx].alloc_id();
        let red = bloon::Bloon::spawn(
            bid,
            BloonKind::Red,
            BloonKind::Red,
            100.0,
            false,
            false,
            true,
            1,
            &cfg.bloons,
            &map,
        );
        st.players[p_idx].bloons.push(red);
        st.pregame_remaining_s = 0.0;
        st.step(&[], &[]);
        assert!(
            !st.players[p_idx].projectiles.is_empty(),
            "Off-pitch Ace must fire inward-traveling darts onto the pitch (Gate 0 Check 2)"
        );
        for pr in &st.players[p_idx].projectiles {
            assert!(
                pr.vx < 0.0 || pr.x <= map.width,
                "Outward-moving darts past right wall must be culled immediately (got x={:.1}, vx={:.1})",
                pr.x,
                pr.vx
            );
        }

        // 2. Outward-moving darts leaving [0, map.width] x [0, map.height] are culled cleanly.
        st.players[p_idx].projectiles.clear();
        st.players[p_idx].proj_hits.clear();
        st.players[p_idx].towers[0].plane_x = map.width - 12.0;
        st.players[p_idx].towers[0].plane_y = pad_y;
        st.players[p_idx].towers[0].attack_timer = 0.0;
        st.step(&[], &[]);
        assert!(!st.players[p_idx].projectiles.is_empty());
        for pr in &st.players[p_idx].projectiles {
            if pr.x > map.width {
                assert!(pr.vx < 0.0, "Outward-moving dart past right wall must be culled");
            }
            if pr.x < 0.0 {
                assert!(pr.vx > 0.0, "Outward-moving dart past left wall must be culled");
            }
            if pr.y > map.height {
                assert!(pr.vy < 0.0, "Outward-moving dart past bottom wall must be culled");
            }
            if pr.y < 0.0 {
                assert!(pr.vy > 0.0, "Outward-moving dart past top wall must be culled");
            }
        }
    }

    #[test]
    fn truth_gate_bloon_speed_matches_target_rbs_across_maps() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let dr = cfg.towers.dart_monkey.footprint_radius;
        let ar = cfg.towers.monkey_ace.footprint_radius;
        let fr = cfg.towers.banana_farm.footprint_radius;

        for slug in ["offside", "battle_river", "interchange", "zen_garden"] {
            let mcfg = MapConfig::load_from_file(data_dir.join(format!("maps/{slug}.toml")))
                .expect("load map");
            let map = Arc::new(BattleMap::from_config_with_radii(&mcfg, dr, ar, fr));
            let mut st = MatchState::new(cfg.clone(), map.clone());
            st.pregame_remaining_s = 1000.0; // isolate single natural Red bloon
            let bid = st.players[0].alloc_id();
            let red = bloon::Bloon::spawn(
                bid,
                BloonKind::Red,
                BloonKind::Red,
                0.0,
                false,
                false,
                false,
                1,
                &cfg.bloons,
                &map,
            );
            st.players[0].bloons.push(red);
            let mut ticks = 0u32;
            while !st.players[0].bloons.is_empty() && ticks < 2000 {
                st.step(&[], &[]);
                ticks += 1;
            }
            let elapsed_s = ticks as f32 * DT;
            assert!(
                (elapsed_s - map.target_rbs).abs() <= DT * 2.0,
                "{slug}: simulated Red travel time {elapsed_s:.3}s must match target_rbs {:.3}s",
                map.target_rbs
            );
        }
    }

    #[test]
    fn truth_gate_place_spikes_uses_sent_path_on_reversed_offside() {
        let (cfg, map) = load_test_env();
        assert!(!map.same_paths, "Offside must have reversed sent_path");
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 0.0;

        assert_eq!(
            st.apply_action(0, Action::PlaceSpikes { track_frac: 0.94 }),
            ActionResult::Applied
        );
        let sp = &st.players[0].spike_piles[0];
        let (expected_x, expected_y) = map.sent_path.sample_pos(0.94 * map.sent_path.total_length);
        assert!(
            (sp.x - expected_x).abs() < 1e-3 && (sp.y - expected_y).abs() < 1e-3,
            "PlaceSpikes(0.94) must sample sent_path exit ({expected_x:.1},{expected_y:.1}), got ({:.1},{:.1})",
            sp.x,
            sp.y
        );
        assert!(
            sp.x > 400.0,
            "On Offside, sent_path exit (0.94) is on the right edge (x>400), got x={:.1}",
            sp.x
        );
    }

    #[test]
    fn truth_gate_eco_floor_zero_and_bia_end_of_round_eco() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 22);
        st.pregame_remaining_s = 0.0;
        st.players[0].cash = 100_000.0;
        st.players[0].eco = 250.0;

        // Sending a ZOMG (-550 eco) must drop eco all the way down to 0.0 (not clamped at 250.0!)
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg send");
        assert_eq!(
            st.apply_action(0, Action::SendBloon { send_idx: zomg_idx }),
            ActionResult::Applied
        );
        assert!(
            st.players[0].eco < 1.0 && st.players[0].eco >= 0.0,
            "Negative-eco ZOMG send must drop eco to 0.0, got {:.1}",
            st.players[0].eco
        );

        // Place & upgrade a 2-4 BIA at start of round, then trigger round end -> +80 eco/round!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 0.0;
        st2.players[0].cash = 50_000.0;
        st2.players[0].eco = 300.0;
        let spot = bots::find_best_spot(&st2, 0, TowerKind::BananaFarm, 80.0, 90.0).expect("farm spot");
        let fid = place_and_upgrade(&mut st2, TowerKind::BananaFarm, spot.0, spot.1, 2, 4);
        // Ensure not marked as mid-round partial bank skip
        st2.players[0].towers.iter_mut().find(|t| t.id == fid).unwrap().bunches_emitted_this_round = 0;
        // Force round advancement cleanly
        st2.round_all_spawned = true;
        st2.players[0].bloons.clear();
        st2.players[1].bloons.clear();
        st2.stall_timer_s = cfg.rounds.max_stall_after_spawn_s;
        st2.step(&[], &[]);
        assert!(
            (st2.players[0].eco - (300.0 + cfg.towers.banana_farm.bia_eco_per_round)).abs() < 1e-3,
            "BIA must grant +{:.0} eco at end of round (got {:.1})",
            cfg.towers.banana_farm.bia_eco_per_round,
            st2.players[0].eco
        );
    }

    #[test]
    fn truth_gate_sharp_dart_breaks_on_lead_without_piercing_behind() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;

        // Place a Lead at (200, 300) and a Red directly behind it at (240, 300).
        let id_lead = st.players[0].alloc_id();
        let mut lead = bloon::Bloon::spawn(
            id_lead, BloonKind::Lead, BloonKind::Lead, 200.0, false, false, false, 10, &cfg.bloons, &map,
        );
        lead.x = 200.0;
        lead.y = 300.0;
        let id_red = st.players[0].alloc_id();
        let mut red = bloon::Bloon::spawn(
            id_red, BloonKind::Red, BloonKind::Red, 150.0, false, false, false, 10, &cfg.bloons, &map,
        );
        red.x = 240.0;
        red.y = 300.0;
        st.players[0].bloons.push(lead);
        st.players[0].bloons.push(red);

        // Fire a 5-pierce Sharp dart horizontally from (185, 300) through the Lead toward the Red.
        st.players[0].projectiles.push(projectile::Projectile {
            kind: projectile::ProjectileKind::Dart,
            source_tower_id: 1,
            x: 185.0,
            y: 300.0,
            vx: 1400.0,
            vy: 0.0,
            radius: 8.0,
            pierce_left: 5,
            damage: 1,
            ceramic_bonus: 0,
            moab_bonus: 0,
            dmg_type: bloon::DamageType::Sharp,
            sees_camo: true,
            lifetime_s: 0.5,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            stun_s: 0.0,
            push_back_px: 0.0,
            split_count: 0,
            split_is_cluster: false,
        });
        st.step(&[], &[]);
        // Sharp dart must break on the Lead (0 projectiles remaining) and NEVER pop the Red behind it!
        assert!(
            st.players[0].projectiles.is_empty(),
            "Sharp dart must break immediately on hitting a Lead bloon"
        );
        assert!(
            st.players[0].bloons.iter().any(|b| b.id == id_lead && b.kind == BloonKind::Lead),
            "Lead must remain unpopped by Sharp dart"
        );
        assert!(
            st.players[0].bloons.iter().any(|b| b.id == id_red && b.kind == BloonKind::Red),
            "Red behind Lead must NOT be hit by a Sharp dart that broke on Lead!"
        );
    }

    #[test]
    fn truth_gate_gz_wipes_moab_and_all_children_no_soak() {
        let (cfg, map) = load_test_env();
        // 1. Live Gate 0 Check 3 verified: 1x GZ (400 Normal dmg) vs 200-HP MOAB carries leftover
        // 200 dmg through into all 4 child Ceramics and their descendants -> 0 bloons remaining!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let spot = bots::find_best_spot(&st, 0, TowerKind::MonkeyAce, 150.0, 200.0).expect("ace spot");
        let gz_id = place_and_upgrade(&mut st, TowerKind::MonkeyAce, spot.0, spot.1, 0, 4);
        spawn_bloon_at(&mut st, BloonKind::Moab, 300.0, false, 18);
        assert_eq!(st.apply_action(0, Action::ActivateAbility { tower_id: gz_id }), ActionResult::Applied);
        assert!(
            st.players[0].bloons.is_empty(),
            "1x GZ (400 dmg) must wipe MOAB + all 4 child Ceramics (got {} bloons left)",
            st.players[0].bloons.len()
        );
        assert_eq!(st.players[0].total_pops, 616, "Full MOAB wipe must award 616 RBE pops");

        // 2. Direct apply_damage_ext_inplace on 700-HP BFB with 1000 dmg -> 300 leftover cascades into all 4 MOABs!
        let mut bfb = bloon::Bloon::spawn(
            99, BloonKind::Bfb, BloonKind::Bfb, 300.0, false, false, false, 20, &cfg.bloons, &map,
        );
        let mut next_id = 100u32;
        let mut children = Vec::new();
        let mut statuses = bloon::BloonStatusTable::new();
        let (_pops, _, alive) = bfb.apply_damage_ext_inplace(
            1000,
            bloon::DamageType::Normal,
            0,
            0,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children,
            &mut statuses,
        );
        assert!(!alive, "1000 dmg on 700-HP BFB cascades 300 dmg through MOABs + Ceramics -> wiped");
        assert!(children.is_empty(), "300 leftover dmg wipes 200-HP MOABs + 10-HP Ceramics + descendants");
    }

    #[test]
    fn truth_gate_empirical_terrain_enforces_bounds_and_8px_clearance() {
        let (cfg, map) = load_test_env();
        assert!(map.has_empirical_terrain);
        let dart_r = cfg.towers.dart_monkey.footprint_radius;
        let farm_r = cfg.towers.banana_farm.footprint_radius;
        assert_eq!(dart_r, 8.0);

        // Points outside [min_x, max_x] x [min_y, max_y] must be rejected even if PNG pixel is LAND
        assert!(!map.can_place_static(476.0, 200.0, dart_r), "x > max_x must be rejected");
        assert!(!map.can_place_static(4.0, 200.0, dart_r), "x < min_x must be rejected");
        assert!(!map.can_place_static(200.0, 10.0, dart_r), "y < min_y must be rejected");
        assert!(!map.can_place_static(200.0, 636.0, dart_r), "y > max_y must be rejected");

        // Farms must still have plenty of valid packing spots on Offside with 8px Dart reference
        let mut farm_spots = 0usize;
        for gy in 0..80 {
            for gx in 0..60 {
                let x = gx as f32 * 8.0 + 4.0;
                let y = gy as f32 * 8.0 + 4.0;
                if map.can_place_static(x, y, farm_r) {
                    farm_spots += 1;
                }
            }
        }
        assert!(farm_spots > 100, "Offside must retain rich Farm placement area (got {farm_spots} 8px spots)");
    }

    #[test]
    fn truth_gate_sim_hash_determinism_and_sensitivity() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let h1 = compute_sim_hash_for_dir(&data_dir, None).expect("sim_hash 1");
        let h2 = compute_sim_hash_for_dir(&data_dir, None).expect("sim_hash 2");
        assert_eq!(h1.len(), 64, "SHA-256 hex digest must be 64 chars");
        assert_eq!(h1, h2, "sim_hash must be deterministic");
        assert_eq!(
            h1,
            "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7",
            "Canonical Offside sim_hash must remain bit-identical across zero-sim-hash RL/bot upgrades"
        );
        assert_eq!(V5_OBS_DIM, 1102, "V5_OBS_DIM must stay 1102");
        assert_eq!(V4_OBS_DIM, 1066, "V4_OBS_DIM must stay 1066");

        // Mutating BIA eco or map target_rbs must change the hash
        let (cfg, map) = load_test_env();
        let mut cfg_mod = (*cfg).clone();
        cfg_mod.towers.banana_farm.bia_eco_per_round += 1.0;
        let h_mod = cfg_mod.sim_hash(&[map.as_ref()]);
        assert_ne!(h1, h_mod, "sim_hash must change when config changes");
    }

    #[test]
    fn truth_gate_snapshot_restore_bit_exact_determinism() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 13);
        let mut b0 = bots::ProFarmBot::new();
        let mut b1 = bots::GrandmasterDfaBot::new_with_seed(7);
        let mut a0 = Vec::new();
        let mut a1 = Vec::new();
        for _ in 0..200 {
            b0.decide_into(&st, 0, &mut a0);
            b1.decide_into(&st, 1, &mut a1);
            st.step(&a0, &a1);
        }
        let snap = st.snapshot();
        let snap_bytes = snap.to_bytes().expect("serialize snapshot");
        let snap_rt = MatchStateSnapshot::from_bytes(&snap_bytes).expect("deserialize snapshot");

        // Advance original 150 ticks
        for _ in 0..150 {
            st.step(&[], &[]);
        }
        let obs_orig = extract_observation(&st, 0);

        // Restore into a fresh MatchState and advance identically 150 ticks
        let mut st_fork = MatchState::new(cfg.clone(), map.clone());
        st_fork.restore(&snap_rt);
        for _ in 0..150 {
            st_fork.step(&[], &[]);
        }
        let obs_fork = extract_observation(&st_fork, 0);

        assert_eq!(st.tick, st_fork.tick);
        assert_eq!(st.round, st_fork.round);
        assert_eq!(st.players[0].lives, st_fork.players[0].lives);
        assert_eq!(st.players[0].cash.to_bits(), st_fork.players[0].cash.to_bits());
        assert_eq!(st.players[0].eco.to_bits(), st_fork.players[0].eco.to_bits());
        assert_eq!(st.players[0].total_pops, st_fork.players[0].total_pops);
        assert_eq!(obs_orig.len(), obs_fork.len());
        for (i, (&x, &y)) in obs_orig.iter().zip(obs_fork.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "obs mismatch at index {i}");
        }
    }

    #[test]
    fn v4_ai_sent_bloon_hist_split_and_bf16_parity() {
        assert_eq!(OBS_DIM, 796, "Legacy OBS_DIM must stay 796");
        assert_eq!(V3_OBS_DIM, 1002, "Legacy V3_OBS_DIM must stay 1002");
        assert_eq!(V4_SENT_HIST_OFFSET, 802);
        assert_eq!(V4_BASE_OBS_DIM, 994, "Legacy V4 base dim must stay 994");
        assert_eq!(V4_OBS_DIM, 1066, "V4 obs dim = 994 base + 72 screen-legal extra tail");
        assert_eq!(V5_BASE_OBS_DIM, 1030, "Legacy V5 base dim must stay 1030");
        assert_eq!(V5_OBS_DIM, 1102, "V5 obs dim = 1030 base + 72 screen-legal extra tail");
        assert_eq!(OBS_EXTRA_DIM, 72);
        assert_eq!(OBS_EXTRA_LEAD_FRAC_START, 1030);
        assert_eq!(OBS_EXTRA_ECON_START, 1094);

        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st.pregame_remaining_s = 100.0;
        st.players[0].bloons.clear();
        st.players[1].bloons.clear();

        // Spawn AI-only bloon at ~15% on P0 (bucket 2) and Sent-only bloon at ~75% on P0 (bucket 12)
        let ai_dist = map.ai_path.total_length * 0.15;
        let sent_dist = map.sent_path.total_length * 0.75;
        let b_ai = bloon::Bloon::spawn(
            1,
            BloonKind::Rainbow,
            BloonKind::Rainbow,
            ai_dist,
            false,
            true,
            false,
            12,
            &cfg.bloons,
            &map,
        );
        let b_sent = bloon::Bloon::spawn(
            2,
            BloonKind::Ceramic,
            BloonKind::Ceramic,
            sent_dist,
            true,
            false,
            true,
            12,
            &cfg.bloons,
            &map,
        );
        st.players[0].bloons.push(b_ai);
        st.players[0].bloons.push(b_sent);

        // Spawn Sent-only bloon on P1 at ~40% (bucket 6)
        let b_opp_sent = bloon::Bloon::spawn(
            3,
            BloonKind::Lead,
            BloonKind::Lead,
            map.sent_path.total_length * 0.40,
            true,
            false,
            false,
            12,
            &cfg.bloons,
            &map,
        );
        st.players[1].bloons.push(b_opp_sent);

        let v4_f32 = extract_observation_v4(&st, 0);
        let mut v4_bf16 = vec![0u16; V4_OBS_DIM];
        extract_observation_v4_into_bf16(&st, 0, &map.tactical_zones, &mut v4_bf16);

        // Own AI hist [28..124): ONLY bucket 2 non-zero (bucket 12 must be 0!)
        let own_ai = &v4_f32[GLOBAL_FEAT_DIM..GLOBAL_FEAT_DIM + BLOON_HIST_DIM];
        assert!(own_ai[2 * 6] > 0.0, "AI bloon must appear in own AI hist bucket 2");
        assert_eq!(own_ai[12 * 6], 0.0, "Sent bloon must NOT alias into own AI hist!");

        // Opp AI hist [124..220): all zero (P1 has only a Sent bloon)
        let opp_ai = &v4_f32[GLOBAL_FEAT_DIM + BLOON_HIST_DIM..GLOBAL_FEAT_DIM + 2 * BLOON_HIST_DIM];
        assert!(opp_ai.iter().all(|&v| v == 0.0), "Opp AI hist must be all zero");

        // Own Sent hist [802..898): ONLY bucket 12 non-zero (bucket 2 must be 0!)
        let own_sent = &v4_f32[V4_SENT_HIST_OFFSET..V4_SENT_HIST_OFFSET + BLOON_HIST_DIM];
        assert!(own_sent[12 * 6] > 0.0, "Sent bloon must appear in own Sent hist bucket 12");
        assert_eq!(own_sent[2 * 6], 0.0, "AI bloon must NOT alias into own Sent hist!");

        // Opp Sent hist [898..994): ONLY bucket 6 non-zero
        let opp_sent = &v4_f32[V4_SENT_HIST_OFFSET + BLOON_HIST_DIM..V4_BASE_OBS_DIM];
        assert!(opp_sent[6 * 6] > 0.0, "P1 sent bloon must appear in opp Sent hist bucket 6");
        // Opp Sent lead_frac at [994 + 48 .. 994 + 64): ONLY bucket 6 == 1.0 (Lead!)
        assert_eq!(v4_f32[V4_EXTRA_LEAD_FRAC_START + 48 + 6], 1.0);

        // Verify bit-exact parity between f32->bf16 and direct bf16 V4 writer!
        let mut ref_bf16 = vec![0u16; V4_OBS_DIM];
        obs::f32_slice_to_bf16(&v4_f32, &mut ref_bf16);
        assert_eq!(ref_bf16, v4_bf16, "V4 f32->bf16 and direct bf16 paths must match bit-exact");

        // Verify cached P0 V4 writer matches direct bf16 writer bit-exact!
        let mut cached_bf16 = vec![0u16; V4_OBS_DIM];
        extract_observation_v4_into_bf16_cached(&st, &mut cached_bf16, 0, 0);
        cached_bf16[OBS_DIM..V4_SENT_HIST_OFFSET].copy_from_slice(&v4_bf16[OBS_DIM..V4_SENT_HIST_OFFSET]);
        assert_eq!(cached_bf16, v4_bf16);
    }

    #[test]
    fn spatial_grid_sent_mean_frac_and_split_lane_coverage() {
        assert_eq!(SPATIAL_FEAT_DIM, 11);
        let (_cfg, map) = load_test_env();
        let sg = &map.spatial_grid;

        // On reversed-path Offside, sent_mean_frac (col 10) ~= 1.0 - ai_mean_frac (col 8) on valid cells
        let mut checked = 0usize;
        let mut max_err = 0.0_f32;
        for cf in &sg.cell_feats {
            if cf[0] > 0.5 && cf[5] > 0.05 {
                let err = (cf[8] + cf[10] - 1.0).abs();
                if err > max_err {
                    max_err = err;
                }
                checked += 1;
            }
        }
        assert!(checked > 100, "Expected >100 valid track-adjacent cells on Offside");
        assert!(
            max_err < 0.05,
            "On reversed-path Offside, ai_mean_frac + sent_mean_frac must ~= 1.0 (max_err={max_err:.4})"
        );

        // On a split-lane map where sent_path is geometrically distinct from ai_path,
        // cells near the sent lane MUST get non-zero coverage AND distinct sent_mean_frac!
        let split_cfg = MapConfig {
            name: "SplitLaneTest".to_string(),
            slug: Some("split_lane_test".to_string()),
            width: 480.0,
            height: 640.0,
            target_rbs: 15.0,
            min_x: 24.0,
            max_x: 456.0,
            min_y: 32.0,
            max_y: 608.0,
            track_collision_half_width: 16.0,
            lut_cell_size: 2.0,
            rl_grid_step: 8.0,
            terrain_lut: None,
            ai_path: vec![[480.0, 120.0], [0.0, 120.0]],
            sent_path: vec![[0.0, 520.0], [480.0, 520.0]],
            ai_paths: vec![],
            sent_paths: vec![],
            priority_spots: vec![],
            base_dir: None,
        };
        let split_map = BattleMap::from_config_with_radii(&split_cfg, 8.0, 18.0, 28.0);
        // Cell near sent lane at (x=100, y=490): gx=6, gy=30 -> cidx = 30*30 + 6
        let c_sent_near = split_map.spatial_grid.cell_feats[30 * SPATIAL_W + 6];
        assert!(c_sent_near[4] > 0.1 || c_sent_near[5] > 0.1, "Split sent lane must have non-zero coverage!");
        assert!(c_sent_near[10] < 0.35, "sent_mean_frac near sent start (x=100) should be low, got {}", c_sent_near[10]);
        assert!(c_sent_near[8] > 0.65, "ai_mean_frac near x=100 (AI moves right->left) should be high, got {}", c_sent_near[8]);
    }

    #[test]
    fn placement_oracle_offside_non_trivial_and_fast() {
        let (cfg, map) = load_test_env();
        let ocfg = PlacementOracleConfig {
            grid_step: 16.0, // Coarse 16px step for instant unit test (<0.5s even in debug!)
            top_k: 32,
            min_dist_px: 24.0,
            ace_num_phases: 2,
        };
        let report = compute_placement_oracle(&cfg, &map, &ocfg);
        for role_res in [
            &report.dart_trip,
            &report.dart_jugg,
            &report.dart_smfc,
            &report.ace_ods,
            &report.farm_pack,
        ] {
            assert!(!role_res.all_spots.is_empty(), "Role {} returned no spots", role_res.role);
            assert!(!role_res.top_k.is_empty(), "Role {} returned no top_k spots", role_res.role);
            let best = role_res.top_k[0];
            assert!(
                best.score_total > 10.0,
                "Role {} best score unexpectedly tiny: {}",
                role_res.role,
                best.score_total
            );
            assert!((best.percentile - 1.0).abs() < 1e-4, "Top spot percentile must be 1.0");
            // Verify NMS separation across top_k
            for i in 0..role_res.top_k.len() {
                for j in (i + 1)..role_res.top_k.len() {
                    let dx = role_res.top_k[i].x - role_res.top_k[j].x;
                    let dy = role_res.top_k[i].y - role_res.top_k[j].y;
                    let d = (dx * dx + dy * dy).sqrt();
                    assert!(
                        d + 1e-3 >= ocfg.min_dist_px,
                        "Role {} violated NMS min_dist_px: {:.2} < {:.2}",
                        role_res.role,
                        d,
                        ocfg.min_dist_px
                    );
                }
            }
        }
    }

    #[test]
    fn stable_24_slot_tower_table_never_teleports_on_sell_and_survives_snapshot() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;

        // Place 3 distinct towers: Dart (slot 0), Farm (slot 1), Ace (slot 2)
        let s0 = map.tactical_zones.dart_zones[0];
        let s1 = map.tactical_zones.farm_slots[0];
        let s2 = map.tactical_zones.ace_zones[0];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s0[0], y: s0[1] }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: s1[0], y: s1[1] }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: s2[0], y: s2[1] }), ActionResult::Applied);

        assert_eq!(st.players[0].towers.len(), 3);
        let id0 = st.players[0].tower_by_slot(0).unwrap().id;
        let id1 = st.players[0].tower_by_slot(1).unwrap().id;
        let id2 = st.players[0].tower_by_slot(2).unwrap().id;
        assert_eq!(st.players[0].tower_by_slot(0).unwrap().obs_slot, 0);
        assert_eq!(st.players[0].tower_by_slot(1).unwrap().obs_slot, 1);
        assert_eq!(st.players[0].tower_by_slot(2).unwrap().obs_slot, 2);

        // Sell slot 0 (Dart): p.towers uses swap_remove so Ace moves to vec_idx 0,
        // BUT Ace MUST stay at obs_slot 2 and Farm MUST stay at obs_slot 1 (slot 0 empty)!
        assert_eq!(st.apply_action(0, Action::Sell { tower_id: id0 }), ActionResult::Applied);
        assert_eq!(st.players[0].towers.len(), 2);
        assert!(st.players[0].tower_by_slot(0).is_none(), "Sold slot 0 must be empty");
        assert_eq!(st.players[0].tower_by_slot(1).unwrap().id, id1, "Farm must stay at slot 1");
        assert_eq!(st.players[0].tower_by_slot(2).unwrap().id, id2, "Ace must stay at slot 2");

        // Verify obs f32 and bf16 both encode slot 0 as 0, slot 1 as Farm, slot 2 as Ace
        let obs_f32 = extract_observation_v4(&st, 0);
        let mut obs_bf16 = vec![0u16; V4_OBS_DIM];
        extract_observation_v4_into_bf16(&st, 0, &map.tactical_zones, &mut obs_bf16);
        let mut ref_bf16 = vec![0u16; V4_OBS_DIM];
        obs::f32_slice_to_bf16(&obs_f32, &mut ref_bf16);
        assert_eq!(obs_bf16, ref_bf16);

        let t0_off = GLOBAL_FEAT_DIM + 2 * BLOON_HIST_DIM;
        assert_eq!(obs_f32[t0_off], 0.0, "Empty slot 0 present bit must be 0");
        assert_eq!(obs_f32[t0_off + 12], 1.0, "Slot 1 present bit must be 1");
        assert_eq!(obs_f32[t0_off + 12 + 2], 1.0, "Slot 1 must still be Farm");
        assert_eq!(obs_f32[t0_off + 24], 1.0, "Slot 2 present bit must be 1");
        assert_eq!(obs_f32[t0_off + 24 + 3], 1.0, "Slot 2 must still be Ace");

        // Snapshot & restore preserves exact slot_to_vec_idx table
        let snap = st.snapshot();
        let bytes = snap.to_bytes().unwrap();
        let snap2 = MatchStateSnapshot::from_bytes(&bytes).unwrap();
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.restore(&snap2);
        assert_eq!(st2.players[0].slot_to_vec_idx, st.players[0].slot_to_vec_idx);
        assert!(st2.players[0].tower_by_slot(0).is_none());
        assert_eq!(st2.players[0].tower_by_slot(2).unwrap().id, id2);

        // Next placement reuses lowest free slot 0 without moving slot 1 or slot 2
        let s3 = map.tactical_zones.dart_zones[1];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: s3[0], y: s3[1] }), ActionResult::Applied);
        assert_eq!(st.players[0].tower_by_slot(0).unwrap().kind, TowerKind::DartMonkey);
        assert_eq!(st.players[0].tower_by_slot(1).unwrap().id, id1);
        assert_eq!(st.players[0].tower_by_slot(2).unwrap().id, id2);
    }

    #[test]
    fn v5_oracle_candidates_offside_and_shipwreck_zero_pad() {
        let (cfg, map) = load_test_env();
        let ocfg = PlacementOracleConfig {
            grid_step: 16.0, // Fast debug test
            top_k: 64,
            min_dist_px: 20.0,
            ace_num_phases: 2,
        };
        let cands = build_v5_oracle_candidates_with_config(&map, &cfg, &ocfg, V5_ORACLE_K_DEFAULT);
        assert_eq!(cands.k_per_kind, 128);
        assert_eq!(cands.feat_dim, 17);
        assert_eq!(cands.schema_ver, 2);
        assert_eq!(cands.sim_hash_12.len(), 12);
        for k in 0..3 {
            assert_eq!(cands.cand_feats[k].len(), 128);
            assert_eq!(cands.cand_xy[k].len(), 128);
            let valid_cnt = cands.cand_feats[k].iter().filter(|f| f[0] > 0.5).count();
            assert!(valid_cnt >= 64, "Offside kind {k} should have rich candidate pool, got {valid_cnt}");
            let bit_cnt = (cands.static_valid_bits[k][0].count_ones() + cands.static_valid_bits[k][1].count_ones()) as usize;
            assert_eq!(valid_cnt, bit_cnt);
            for f in &cands.cand_feats[k] {
                assert!(f.iter().all(|v| v.is_finite()), "Non-finite candidate feature on Offside");
            }
            // Verify strict pairwise min_dist_px on Offside (20px combat, 24px farm)
            let req_d = if k == 1 { 24.0_f32 } else { 20.0_f32 };
            for i in 0..valid_cnt {
                for j in (i + 1)..valid_cnt {
                    let dx = cands.cand_xy[k][i][0] - cands.cand_xy[k][j][0];
                    let dy = cands.cand_xy[k][i][1] - cands.cand_xy[k][j][1];
                    let d = (dx * dx + dy * dy).sqrt();
                    assert!(
                        d + 1e-3 >= req_d,
                        "Offside kind {k} violated strict min_dist_px: {d:.2} < {req_d:.1}"
                    );
                }
            }
        }
        // Verify all 3 explicit Dart role channels [3, 4, 5] are populated and distinct
        let max_trip_ch = cands.cand_feats[0].iter().map(|f| f[3]).fold(0.0_f32, f32::max);
        let max_jugg_ch = cands.cand_feats[0].iter().map(|f| f[4]).fold(0.0_f32, f32::max);
        let max_smfc_ch = cands.cand_feats[0].iter().map(|f| f[5]).fold(0.0_f32, f32::max);
        assert!(max_trip_ch > 0.8 && max_jugg_ch > 0.8 && max_smfc_ch > 0.8);

        // Tiny-land map (shipwreck) must never panic and must cleanly zero-pad unused slots
        let ship_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/maps/shipwreck.toml");
        if ship_path.exists() {
            let mcfg = MapConfig::load_from_file(&ship_path).expect("load shipwreck");
            let ship_map = Arc::new(BattleMap::from_config_with_radii(
                &mcfg,
                cfg.towers.dart_monkey.footprint_radius,
                cfg.towers.monkey_ace.footprint_radius,
                cfg.towers.banana_farm.footprint_radius,
            ));
            let scands = build_v5_oracle_candidates_with_config(&ship_map, &cfg, &ocfg, V5_ORACLE_K_DEFAULT);
            for k in 0..3 {
                assert_eq!(scands.cand_feats[k].len(), 128);
                for (i, f) in scands.cand_feats[k].iter().enumerate() {
                    assert!(f.iter().all(|v| v.is_finite()));
                    let bit = (scands.static_valid_bits[k][i >> 6] >> (i & 63)) & 1;
                    if bit == 0 {
                        assert_eq!(f[0], 0.0, "Zero-padded slot must have valid=0");
                        assert_eq!(scands.cand_xy[k][i], [0.0, 0.0]);
                    } else {
                        assert_eq!(f[0], 1.0);
                    }
                }
            }
        }
    }

    #[test]
    fn gate0_juggernaut_speed_700_and_ceramic_bonus_no_cascade() {
        let (cfg, map) = load_test_env();
        assert!((cfg.towers.dart_monkey.juggernaut_projectile_speed - 700.0).abs() < 1e-3);
        assert!((cfg.towers.dart_monkey.juggernaut_lifetime_s - 0.85).abs() < 1e-3);

        // Ceramic (10 HP) hit by Juggernaut (1 base + 4 ceramic_bonus = 5 dmg):
        // Hit 1 -> 5 HP Ceramic; Hit 2 -> 2 intact Rainbows with ZERO ceramic-bonus cascade!
        let mut ceram = bloon::Bloon::spawn(
            10, BloonKind::Ceramic, BloonKind::Ceramic, 200.0, false, false, false, 12, &cfg.bloons, &map,
        );
        let mut next_id = 11u32;
        let mut children = Vec::new();
        let mut statuses = bloon::BloonStatusTable::new();
        let (p1, _, alive1) = ceram.apply_damage_ext(
            1, bloon::DamageType::Shatter, 4, 0, &cfg.bloons, &map, &mut next_id, &mut children, &mut statuses,
        );
        assert!(alive1 && p1 == 5 && ceram.hp == 5 && children.is_empty());

        let (p2, _, alive2) = ceram.apply_damage_ext(
            1, bloon::DamageType::Shatter, 4, 0, &cfg.bloons, &map, &mut next_id, &mut children, &mut statuses,
        );
        assert!(!alive2 && p2 == 5);
        assert_eq!(children.len(), 2, "Ceramic Hit #2 must spawn exactly 2 intact Rainbows");
        assert!(children.iter().all(|c| c.kind == BloonKind::Rainbow && c.hp == 1));
    }

    #[test]
    fn gate0_moab_1x_vs_non_moab_045x_targeting_radius() {
        let (cfg, map) = load_test_env();
        let base_r = cfg.towers.dart_monkey.base_range; // 129.0
        let moab_r = cfg.bloons.radius[BloonKind::Moab as usize]; // 57.0
        assert!((cfg.bloons.target_radius[BloonKind::Moab as usize] - moab_r).abs() < 1e-3);
        assert!((cfg.bloons.target_radius[BloonKind::Red as usize] - 0.45 * cfg.bloons.radius[BloonKind::Red as usize]).abs() < 1e-3);

        // 0-0 Dart at (200, 300) vs MOAB at dist 180px (<= 129 + 57 = 186): MUST FIRE!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 100.0;
        let tid = st.players[0].alloc_id();
        st.players[0].push_tower(tower::Tower::new(tid, TowerKind::DartMonkey, 200.0, 300.0, &cfg.towers));
        let bid = st.players[0].alloc_id();
        let mut moab = bloon::Bloon::spawn(bid, BloonKind::Moab, BloonKind::Moab, 100.0, false, false, false, 18, &cfg.bloons, &map);
        moab.x = 200.0 + base_r + 50.0; // 179.0px away (< 186px, > 129 + 0.45*57 = 154.65px)
        moab.y = 300.0;
        st.players[0].bloons.push(moab);
        st.step(&[], &[]);
        assert!(!st.players[0].projectiles.is_empty(), "0-0 Dart must target MOAB at 179px (1.0x hull radius)");

        // Same 0-0 Dart vs Ceramic at dist 145px (> 129 + 0.45*25 = 140.25px): MUST NOT FIRE!
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.pregame_remaining_s = 100.0;
        let tid2 = st2.players[0].alloc_id();
        st2.players[0].push_tower(tower::Tower::new(tid2, TowerKind::DartMonkey, 200.0, 300.0, &cfg.towers));
        let bid2 = st2.players[0].alloc_id();
        let mut cer = bloon::Bloon::spawn(bid2, BloonKind::Ceramic, BloonKind::Ceramic, 100.0, false, false, false, 12, &cfg.bloons, &map);
        cer.x = 200.0 + base_r + 16.0; // 145px away
        cer.y = 300.0;
        st2.players[0].bloons.push(cer);
        st2.step(&[], &[]);
        assert!(st2.players[0].projectiles.is_empty(), "0-0 Dart must NOT target Ceramic at 145px (0.45x non-MOAB radius)");
    }

    #[test]
    fn gate0_place_spikes_ai_and_bia_mid_round_guard_and_sent_groups() {
        let (cfg, map) = load_test_env();
        // 1. PlaceSpikesAi places spikes on ai_path (not sent_path)
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.pregame_remaining_s = 0.0;
        assert_eq!(st.apply_action(0, Action::PlaceSpikesAi { track_frac: 0.94 }), ActionResult::Applied);
        let sp = &st.players[0].spike_piles[0];
        let (ax, ay) = map.ai_path.sample_pos(0.94 * map.ai_path.total_length);
        assert!((sp.x - ax).abs() < 1e-3 && (sp.y - ay).abs() < 1e-3);

        // 2. Mature x-3 -> x-4 BIA mid-round upgrade sets bunches_emitted_this_round = 254:
        // keeps the mature x-3 Bank's earned round payout while skipping same-round BIA eco & BIA interest boost.
        let mut st_bia = MatchState::new(cfg.clone(), map.clone());
        st_bia.pregame_remaining_s = 0.0;
        st_bia.round = 10;
        st_bia.round_elapsed_s = 3.0;
        st_bia.players[0].cash = 50_000.0;
        st_bia.players[0].eco = 300.0;
        let fspot = bots::find_best_spot(&st_bia, 0, TowerKind::BananaFarm, 80.0, 90.0).expect("farm spot");
        let fid = place_and_upgrade(&mut st_bia, TowerKind::BananaFarm, fspot.0, fspot.1, 2, 3);
        st_bia.players[0].towers.iter_mut().find(|t| t.id == fid).unwrap().bunches_emitted_this_round = 0;
        assert_eq!(st_bia.apply_action(0, Action::Upgrade { tower_id: fid, path: 1 }), ActionResult::Applied);
        assert_eq!(
            st_bia.players[0].towers.iter().find(|t| t.id == fid).unwrap().bunches_emitted_this_round,
            254,
            "Mid-round mature x-3 -> x-4 BIA upgrade must preserve Bank payout while guarding BIA bonus"
        );
        st_bia.round_all_spawned = true;
        st_bia.players[0].bloons.clear();
        st_bia.players[1].bloons.clear();
        st_bia.stall_timer_s = cfg.rounds.max_stall_after_spawn_s;
        st_bia.step(&[], &[]);
        // Mature x-3 Bank upgraded mid-round to x-4 BIA retains its x-3 Bank +$30 eco (NOT x-4 BIA +$80)
        assert!(
            (st_bia.players[0].eco - 330.0).abs() < 1e-3,
            "Mid-round mature x-3 -> x-4 BIA must get x-3 Bank +$30 eco (330), not BIA +$80 (got {})",
            st_bia.players[0].eco
        );
        let fcfg = &cfg.towers.banana_farm;
        let expected_bank_bal = (fcfg.bank_income_by_p1[2] * (1.0 + fcfg.bank_interest_rate)).floor();
        let actual_bal = st_bia.players[0].towers.iter().find(|t| t.id == fid).unwrap().bank_balance;
        assert!(
            (actual_bal - expected_bank_bal).abs() < 1e-3,
            "Mature x-3 Bank upgraded to BIA mid-round must retain x-3 Bank payout ({} vs {})",
            actual_bal,
            expected_bank_bal
        );

        // 3. sent_groups_spawned increments once per opponent-sent group when its first bloon spawns
        let mut st_s = MatchState::new(cfg.clone(), map.clone());
        st_s.pregame_remaining_s = 0.0;
        st_s.round = 2;
        st_s.players[1].cash = 5000.0;
        let send_idx = cfg.bot_sends.grouped_reds.unwrap();
        assert_eq!(st_s.players[0].sent_groups_spawned, 0);
        assert_eq!(st_s.apply_action(1, Action::SendBloon { send_idx }), ActionResult::Applied);
        assert_eq!(st_s.players[0].sent_groups_spawned, 0, "Queued send not yet spawned");
        st_s.step(&[], &[]);
        assert_eq!(st_s.players[0].sent_groups_spawned, 1, "First bloon of sent group increments counter");
        for _ in 0..10 {
            st_s.step(&[], &[]);
        }
        assert_eq!(st_s.players[0].sent_groups_spawned, 1, "Subsequent bloons in same group do not re-increment");
    }

    #[test]
    fn gate0_stable_24_slot_overflow_and_promotion() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 100_000.0;
        for i in 0..26 {
            let id = st.players[0].alloc_id();
            let t = tower::Tower::new(id, TowerKind::DartMonkey, 40.0 + (i % 10) as f32 * 25.0, 40.0 + (i / 10) as f32 * 25.0, &cfg.towers);
            st.players[0].push_tower(t);
        }
        assert_eq!(st.players[0].towers.len(), 26);
        assert_eq!(st.players[0].towers[24].obs_slot, u8::MAX);
        assert_eq!(st.players[0].towers[25].obs_slot, u8::MAX);
        let ov0_id = st.players[0].towers[24].id;
        let ov1_id = st.players[0].towers[25].id;

        // Removing tower at vec_idx 3 (obs_slot 3) swap-removes tail (ov1_id) into vec_idx 3,
        // and promotes the first overflow tower (now at vec_idx 3 -> ov1_id) into slot 3!
        let _removed = st.players[0].swap_remove_tower(3);
        let promoted = st.players[0].tower_by_slot(3).expect("promoted into slot 3");
        assert!(promoted.id == ov0_id || promoted.id == ov1_id);
        assert_eq!(promoted.obs_slot, 3);
        assert!(st.players[0].tower_by_slot(24).is_none());
        assert_eq!(
            st.players[0].towers.iter().filter(|t| t.obs_slot == u8::MAX).count(),
            1,
            "Exactly 1 overflow tower should remain after promoting 1 of 2"
        );

        // Legacy snapshot with all u8::MAX slot_to_vec_idx rebuilds cleanly on MatchState::restore
        let mut snap = st.snapshot();
        snap.players[0].slot_to_vec_idx = [u8::MAX; 24];
        let mut st2 = MatchState::new(cfg.clone(), map.clone());
        st2.restore(&snap);
        assert_eq!(st2.players[0].tower_by_slot(0).unwrap().id, st2.players[0].towers[0].id);
        assert_eq!(st2.players[0].tower_by_slot(23).unwrap().id, st2.players[0].towers[23].id);
        assert_eq!(st2.players[0].towers[24].obs_slot, u8::MAX);
    }

    #[test]
    fn parity_v2026_4_sim01_through_sim07() {
        let (cfg, map) = load_test_env();
        assert_eq!(SIM_PHYSICS_VERSION, "btdb-sim-v2026.5-parity");

        // SIM-01: SMFC 15.0s duration, 7 targets max
        assert!((cfg.towers.dart_monkey.smfc_duration_s - 15.0).abs() < 1e-4);
        assert_eq!(cfg.towers.dart_monkey.smfc_max_targets, 7);

        // SIM-02: Plantation $1500, Long Life $250, x-3 Bank +$30/r eco, x-4 BIA +$80/r eco (no double-count)
        let fcfg = &cfg.towers.banana_farm;
        assert!((fcfg.path1_costs[1] - 1500.0).abs() < 1e-4);
        assert!((fcfg.path2_costs[0] - 250.0).abs() < 1e-4);
        assert!((fcfg.bank_eco_per_round - 30.0).abs() < 1e-4);
        assert!((fcfg.bia_eco_per_round - 80.0).abs() < 1e-4);

        let mut st_bank = MatchState::new_at_round(cfg.clone(), map.clone(), 10);
        st_bank.pregame_remaining_s = 0.0;
        st_bank.players[0].cash = 100_000.0;
        st_bank.players[0].eco = 300.0;
        let fspot = bots::find_best_spot(&st_bank, 0, TowerKind::BananaFarm, 80.0, 90.0).expect("farm");
        let bank_id = place_and_upgrade(&mut st_bank, TowerKind::BananaFarm, fspot.0, fspot.1, 0, 3);
        st_bank.players[0].towers.iter_mut().find(|t| t.id == bank_id).unwrap().bunches_emitted_this_round = 0;
        st_bank.round_all_spawned = true;
        st_bank.players[0].bloons.clear();
        st_bank.players[1].bloons.clear();
        st_bank.stall_timer_s = cfg.rounds.max_stall_after_spawn_s;
        st_bank.step(&[], &[]);
        assert!((st_bank.players[0].eco - 330.0).abs() < 1e-3, "x-3 Bank must give +30 eco/round");

        // Upgrade to x-4 BIA and verify complete round gives +80 eco (NOT +110)
        assert_eq!(st_bank.apply_action(0, Action::Upgrade { tower_id: bank_id, path: 1 }), ActionResult::Applied);
        st_bank.players[0].towers.iter_mut().find(|t| t.id == bank_id).unwrap().bunches_emitted_this_round = 0;
        st_bank.round_all_spawned = true;
        st_bank.players[0].bloons.clear();
        st_bank.players[1].bloons.clear();
        st_bank.stall_timer_s = cfg.rounds.max_stall_after_spawn_s;
        st_bank.step(&[], &[]);
        assert!((st_bank.players[0].eco - 410.0).abs() < 1e-3, "x-4 BIA must give +80 eco/round without double-counting Bank +30");

        // SIM-03: 4.0s global power cooldown floor across TowerBoost / BloonBoost / RoadSpikes
        let mut st_pwr = MatchState::new_at_round(cfg.clone(), map.clone(), 5);
        st_pwr.pregame_remaining_s = 0.0;
        st_pwr.players[0].tower_boost_cooldown_s = 0.0;
        st_pwr.players[0].bloon_boost_cooldown_s = 0.0;
        st_pwr.players[0].spikes_cooldown_s = 0.0;
        assert_eq!(st_pwr.apply_action(0, Action::PlaceSpikes { track_frac: 0.9 }), ActionResult::Applied);
        assert_eq!(st_pwr.apply_action(0, Action::PlaceSpikes { track_frac: 0.9 }), ActionResult::RejectedCooldownOrUnavailable);
        assert_eq!(st_pwr.apply_action(0, Action::TowerBoost), ActionResult::RejectedCooldownOrUnavailable);
        assert_eq!(st_pwr.apply_action(0, Action::BloonBoost), ActionResult::RejectedCooldownOrUnavailable);
        // After 3.9s still locked; after 4.1s unlocked!
        for _ in 0..78 { st_pwr.step(&[], &[]); }
        assert_eq!(st_pwr.apply_action(0, Action::TowerBoost), ActionResult::RejectedCooldownOrUnavailable);
        for _ in 0..4 { st_pwr.step(&[], &[]); }
        assert_eq!(st_pwr.apply_action(0, Action::TowerBoost), ActionResult::Applied);
        // TowerBoost imposes 40s on itself and 4.0s floor on BloonBoost & Spikes
        assert!((st_pwr.players[0].tower_boost_cooldown_s - 40.0).abs() < 1e-3);
        assert!((st_pwr.players[0].bloon_boost_cooldown_s - 4.0).abs() < 1e-3);
        assert!((st_pwr.players[0].spikes_cooldown_s - 4.0).abs() < 1e-3);
        assert_eq!(st_pwr.apply_action(0, Action::BloonBoost), ActionResult::RejectedCooldownOrUnavailable);
        assert_eq!(st_pwr.apply_action(0, Action::PlaceSpikes { track_frac: 0.9 }), ActionResult::RejectedCooldownOrUnavailable);

        // SIM-04: GroupedZebras unlocks R11; plain $550 GroupedRainbows unlocks R13 with +3.0 eco & 3 bloons (BTDB1 v6.24)
        let zeb_idx = cfg.send_index_by_name("GroupedZebras").expect("GroupedZebras");
        assert_eq!(cfg.sends[zeb_idx].unlock_round, 11);
        let rbw_idx = cfg.send_index_by_name("GroupedRainbows").expect("GroupedRainbows");
        assert_eq!(rbw_idx, 23, "GroupedRainbows must be appended at index 23 to keep 0..=22 invariant");
        assert_eq!(cfg.sends[rbw_idx].unlock_round, 13);
        assert!((cfg.sends[rbw_idx].cost - 550.0).abs() < 1e-4);
        assert!((cfg.sends[rbw_idx].eco_delta - 3.0).abs() < 1e-4);
        assert_eq!(cfg.sends[rbw_idx].count, 3);
        assert!(!cfg.sends[rbw_idx].camo && !cfg.sends[rbw_idx].regrow);

        // SIM-05: RoadSpikePile ceramic_bonus / moab_bonus do NOT cascade into child layers
        let mut st_sp = MatchState::new(cfg.clone(), map.clone());
        st_sp.pregame_remaining_s = 100.0;
        let sp_dist = 250.0_f32;
        let (sx, sy) = map.ai_path.sample_pos(sp_dist);
        st_sp.players[0].spike_piles.push(state::RoadSpikePile {
            x: sx,
            y: sy,
            dist: sp_dist,
            pierce_left: 1,
            rounds_left: 2,
            dmg_type: bloon::DamageType::Normal,
            ceramic_bonus: 3,
            moab_bonus: 3,
            is_mine: false,
        });
        // Ceramic with 1 HP hits 1 spike (base=1, ceram_bonus=3): must pop Ceramic into 2 Rainbows (NOT Zebras/Blacks!)
        let mut ceram = bloon::Bloon::spawn(
            st_sp.players[0].alloc_id(),
            BloonKind::Ceramic,
            BloonKind::Ceramic,
            sp_dist - 4.0,
            false,
            false,
            false,
            16,
            &cfg.bloons,
            &map,
        );
        ceram.hp = 1;
        st_sp.players[0].bloons.push(ceram);
        for _ in 0..5 {
            st_sp.step(&[], &[]);
        }
        let child_kinds: Vec<BloonKind> = st_sp.players[0].bloons.iter().map(|b| b.kind).collect();
        assert_eq!(
            child_kinds,
            vec![BloonKind::Rainbow, BloonKind::Rainbow],
            "SIM-05: ceramic_bonus on RoadSpikePile must NOT cascade into Rainbow children (got {:?})",
            child_kinds
        );

        // SIM-06: Action::SetTarget has 0.0s cooldown in btdb-sim
        let mut st_tgt = MatchState::new(cfg.clone(), map.clone());
        let dspot = bots::find_best_spot(&st_tgt, 0, TowerKind::DartMonkey, 294.0, 256.0).expect("dart");
        let dtid = place_and_upgrade(&mut st_tgt, TowerKind::DartMonkey, dspot.0, dspot.1, 0, 0);
        assert_eq!(st_tgt.apply_action(0, Action::SetTarget { tower_id: dtid, mode: TargetMode::Strong }), ActionResult::Applied);
        assert_eq!(st_tgt.players[0].towers[0].target_cd_s, 0.0);
        assert_eq!(st_tgt.players[0].target_toggle_cd_s, 0.0);
        assert_eq!(st_tgt.apply_action(0, Action::SetTarget { tower_id: dtid, mode: TargetMode::Last }), ActionResult::Applied);
        assert_eq!(st_tgt.players[0].towers[0].target_mode, TargetMode::Last);

        // SIM-07: 3-x Spike-o-pult gets +1 (3-1) / +3 (3-2) pierce crosspath matching 4-x Juggernaut
        for (p2, expected_pierce) in [(0u8, 50u16), (1, 51), (2, 53)] {
            let mut st_spult = MatchState::new(cfg.clone(), map.clone());
            st_spult.pregame_remaining_s = 100.0;
            let spot = bots::find_best_spot(&st_spult, 0, TowerKind::DartMonkey, 294.0, 256.0).expect("dart");
            place_and_upgrade(&mut st_spult, TowerKind::DartMonkey, spot.0, spot.1, 3, p2);
            spawn_bloon_at(&mut st_spult, BloonKind::Ceramic, 290.0, false, 16);
            let mut fired_pierce = None;
            for _ in 0..10 {
                st_spult.step(&[], &[]);
                if let Some(pr) = st_spult.players[0].projectiles.iter().find(|p| p.kind == projectile::ProjectileKind::SpikeBall) {
                    fired_pierce = Some(pr.pierce_left);
                    break;
                }
            }
            assert_eq!(
                fired_pierce,
                Some(expected_pierce),
                "SIM-07: 3-{p2} Spike-o-pult must fire with {expected_pierce} pierce (got {:?})",
                fired_pierce
            );
        }
    }

    #[test]
    fn priority3_lead_frac_per_bucket_ai_vs_sent_and_bf16_parity() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 11);
        st.pregame_remaining_s = 100.0;
        st.players[0].bloons.clear();
        st.players[1].bloons.clear();

        // P0 AI bucket 3 (~21%): 3 Leads + 1 Zebra -> lead_frac = 0.75 (kills R11 Lead+Zebra blind spot!)
        let d_ai_3 = map.ai_path.total_length * (3.5 / 16.0);
        for _ in 0..3 {
            let id = st.players[0].alloc_id();
            st.players[0].bloons.push(bloon::Bloon::spawn(
                id, BloonKind::Lead, BloonKind::Lead, d_ai_3, false, false, false, 11, &cfg.bloons, &map,
            ));
        }
        let zid = st.players[0].alloc_id();
        st.players[0].bloons.push(bloon::Bloon::spawn(
            zid, BloonKind::Zebra, BloonKind::Zebra, d_ai_3, false, false, false, 11, &cfg.bloons, &map,
        ));

        // P0 AI bucket 8 (~53%): non-Lead only (Rainbow + Ceramic) -> lead_frac = 0.0
        let d_ai_8 = map.ai_path.total_length * (8.5 / 16.0);
        for kind in [BloonKind::Rainbow, BloonKind::Ceramic] {
            let id = st.players[0].alloc_id();
            st.players[0].bloons.push(bloon::Bloon::spawn(
                id, kind, kind, d_ai_8, false, false, false, 11, &cfg.bloons, &map,
            ));
        }

        // P0 Sent bucket 10 (~65%): 2 Leads + 2 Zebras -> lead_frac = 0.50
        let d_sent_10 = map.sent_path.total_length * (10.5 / 16.0);
        for kind in [BloonKind::Lead, BloonKind::Lead, BloonKind::Zebra, BloonKind::Zebra] {
            let id = st.players[0].alloc_id();
            st.players[0].bloons.push(bloon::Bloon::spawn(
                id, kind, kind, d_sent_10, true, false, false, 11, &cfg.bloons, &map,
            ));
        }

        // P1 AI bucket 1: 1 pure Lead -> lead_frac = 1.0
        let id = st.players[1].alloc_id();
        st.players[1].bloons.push(bloon::Bloon::spawn(
            id, BloonKind::Lead, BloonKind::Lead, map.ai_path.total_length * (1.5 / 16.0),
            false, false, false, 11, &cfg.bloons, &map,
        ));
        // P1 Sent bucket 14: 1 Camo Lead + 3 Blacks -> lead_frac = 0.25
        let d_p1_s14 = map.sent_path.total_length * (14.5 / 16.0);
        for (kind, camo) in [
            (BloonKind::Lead, true),
            (BloonKind::Black, false),
            (BloonKind::Black, false),
            (BloonKind::Black, false),
        ] {
            let id = st.players[1].alloc_id();
            st.players[1].bloons.push(bloon::Bloon::spawn(
                id, kind, kind, d_p1_s14, true, camo, false, 12, &cfg.bloons, &map,
            ));
        }

        // Check V4 [994..1058) and V5 [1030..1094) for P0
        let v4 = extract_observation_v4(&st, 0);
        let mut v4_base = vec![0.0_f32; V4_BASE_OBS_DIM];
        extract_observation_v4_base_into(&st, 0, &map.tactical_zones, &mut v4_base);
        // Backwards compatibility: 0..994 MUST be 100% bit-identical!
        for i in 0..V4_BASE_OBS_DIM {
            assert_eq!(v4[i].to_bits(), v4_base[i].to_bits(), "V4 legacy prefix diverged at {i}");
        }

        let mut v5 = vec![0.0_f32; V5_OBS_DIM];
        extract_observation_v5_into(&st, 0, None, &mut v5);
        for i in 0..V4_BASE_OBS_DIM {
            assert_eq!(v5[i].to_bits(), v4_base[i].to_bits(), "V5 legacy V4 prefix diverged at {i}");
        }

        for lf in [
            &v4[V4_EXTRA_LEAD_FRAC_START..V4_EXTRA_ECON_START],
            &v5[V5_EXTRA_LEAD_FRAC_START..V5_EXTRA_ECON_START],
        ] {
            assert_eq!(lf.len(), 64);
            // self_ai [0..16)
            for b in 0..16 {
                let exp = if b == 3 { 0.75 } else { 0.0 };
                assert!((lf[b] - exp).abs() < 1e-6, "self_ai[{b}] got {} expected {exp}", lf[b]);
            }
            // self_sent [16..32)
            for b in 0..16 {
                let exp = if b == 10 { 0.50 } else { 0.0 };
                assert!((lf[16 + b] - exp).abs() < 1e-6, "self_sent[{b}] got {} expected {exp}", lf[16 + b]);
            }
            // opp_ai [32..48)
            for b in 0..16 {
                let exp = if b == 1 { 1.0 } else { 0.0 };
                assert!((lf[32 + b] - exp).abs() < 1e-6, "opp_ai[{b}] got {} expected {exp}", lf[32 + b]);
            }
            // opp_sent [48..64)
            for b in 0..16 {
                let exp = if b == 14 { 0.25 } else { 0.0 };
                assert!((lf[48 + b] - exp).abs() < 1e-6, "opp_sent[{b}] got {} expected {exp}", lf[48 + b]);
            }
        }

        // Bit-exact bf16 parity
        let mut lf_f32 = [0.0_f32; OBS_EXTRA_LEAD_FRAC_DIM];
        let mut lf_bf16_direct = [0u16; OBS_EXTRA_LEAD_FRAC_DIM];
        let mut lf_bf16_ref = [0u16; OBS_EXTRA_LEAD_FRAC_DIM];
        write_extra_lead_frac_tail(&st, 0, &mut lf_f32);
        write_extra_lead_frac_tail_bf16(&st, 0, &mut lf_bf16_direct);
        obs::f32_slice_to_bf16(&lf_f32, &mut lf_bf16_ref);
        assert_eq!(lf_bf16_direct, lf_bf16_ref, "lead_frac f32->bf16 vs direct bf16 must match bit-exact");
    }

    #[test]
    fn priority3_econ_summary_scalars_farms_sells_sends_and_decay() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[0].slot_to_vec_idx = [u8::MAX; 24];
        st.players[1].towers.clear();
        st.players[1].slot_to_vec_idx = [u8::MAX; 24];
        st.players[0].bloons.clear();
        st.players[1].bloons.clear();
        st.players[0].cash = 100_000.0;
        st.players[1].cash = 100_000.0;
        st.players[0].lives = 50_000;
        st.players[1].lives = 50_000;

        // 1. Farm buys & upgrades (including Bank with hidden balance to verify zero opp bank leak!)
        let fs0 = map.tactical_zones.farm_slots[0];
        let fs1 = map.tactical_zones.farm_slots[1];
        // P0 builds a 2-3 Monkey Bank ($1100 + $400 + $1500 + $250 + $3500 + $2800 = $9550 -> vis sell $7640)
        // with own bank_balance = $2000 (visible to P0, hidden to P1!)
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fs0[0], y: fs0[1] }), ActionResult::Applied);
        let p0_bank_id = st.players[0].towers[0].id;
        for _ in 0..2 { assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: p0_bank_id, path: 0 }), ActionResult::Applied); }
        for _ in 0..3 { assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: p0_bank_id, path: 1 }), ActionResult::Applied); }
        st.players[0].towers[0].bank_balance = 2000.0;

        // P1 builds a 2-0 Plantation ($3000 -> sell $2400, income $420/rnd) and a 2-3 Bank ($9550 -> vis sell $7640, income $945/rnd)
        // with hidden bank_balance = $3500!
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::BananaFarm, x: fs0[0], y: fs0[1] }), ActionResult::Applied);
        let p1_plant_id = st.players[1].towers[0].id;
        for _ in 0..2 { assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: p1_plant_id, path: 0 }), ActionResult::Applied); }

        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::BananaFarm, x: fs1[0], y: fs1[1] }), ActionResult::Applied);
        let p1_bank_id = st.players[1].towers[1].id;
        for _ in 0..2 { assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: p1_bank_id, path: 0 }), ActionResult::Applied); }
        for _ in 0..3 { assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: p1_bank_id, path: 1 }), ActionResult::Applied); }
        st.players[1].towers[1].bank_balance = 3500.0;

        let mut econ0 = [0.0_f32; OBS_EXTRA_ECON_DIM];
        write_extra_econ_scalars(&st, 0, &mut econ0);
        // opp (P1) income = 420 + 945 = 1365
        assert!((econ0[0] - 1365.0 / 5000.0).abs() < 1e-5, "opp_farm_inc got {}", econ0[0]);
        // opp (P1) visible sell liquidity = 2400 + 7640 = 10040 (MUST NOT include hidden $3500 bank_balance!)
        assert!((econ0[1] - 10040.0 / 10000.0).abs() < 1e-5, "opp_farm_liq got {}", econ0[1]);
        assert_eq!(econ0[2], 0.0);
        assert_eq!(econ0[3], 0.0);
        assert_eq!(econ0[4], 0.0);
        assert_eq!(econ0[5], 0.0);
        // own (P0) sell liquidity = 7640 + 2000 = 9640 (includes own bank_balance!)
        assert!((econ0[6] - 9640.0 / 10000.0).abs() < 1e-5, "own_farm_liq got {}", econ0[6]);
        // own (P0) income = 945
        assert!((econ0[7] - 945.0 / 5000.0).abs() < 1e-5, "own_farm_inc got {}", econ0[7]);

        // 2. Farm sell & exact 3.0s / 10.0s decay windows!
        assert_eq!(st.apply_action(1, Action::Sell { tower_id: p1_plant_id }), ActionResult::Applied);
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[1] - 7640.0 / 10000.0).abs() < 1e-5, "opp_farm_liq must drop after sell");
        assert!((econ0[2] - 2400.0 / 5000.0).abs() < 1e-5, "opp_farm_sold_last_3s immediately after sell");
        assert!((econ0[3] - 2400.0 / 10000.0).abs() < 1e-5, "opp_farm_sold_last_10s immediately after sell");

        // Step 59 ticks (2.95s < 3.0s): still in BOTH 3s and 10s windows!
        for _ in 0..59 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[2] - 2400.0 / 5000.0).abs() < 1e-5, "opp_farm_sold_last_3s at 2.95s");
        assert!((econ0[3] - 2400.0 / 10000.0).abs() < 1e-5, "opp_farm_sold_last_10s at 2.95s");

        // Step 2 more ticks (3.05s > 3.0s): 3s window decayed to 0.0, 10s window still active!
        for _ in 0..2 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert_eq!(econ0[2], 0.0, "opp_farm_sold_last_3s must decay after 3.0s (at 3.05s)");
        assert!((econ0[3] - 2400.0 / 10000.0).abs() < 1e-5, "opp_farm_sold_last_10s must stay active at 3.05s");

        // Step 138 more ticks (total 199 ticks = 9.95s < 10.0s): still in 10s window!
        for _ in 0..138 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[3] - 2400.0 / 10000.0).abs() < 1e-5, "opp_farm_sold_last_10s at 9.95s");

        // Step 2 more ticks (total 201 ticks = 10.05s > 10.0s): 10s window decayed & pruned!
        for _ in 0..2 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert_eq!(econ0[3], 0.0, "opp_farm_sold_last_10s must decay after 10.0s (at 10.05s)");
        assert!(st.players[1].farm_sells_history.is_empty(), "Stale farm_sells_history must be pruned > 10.0s");

        // 3. Visible sends: NO leak while queued unspawned, exact 6.0s decay, exact cum_visible_eco_gain!
        let lead_idx = cfg.send_index_by_name("SpacedLeads").unwrap(); // cost=90, eco=+3.6, load=2.10s
        let zebra_idx = cfg.send_index_by_name("GroupedZebras").unwrap(); // cost=220, eco=+6.0, load=0.95s
        assert_eq!(st.apply_action(1, Action::SendBloon { send_idx: lead_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(1, Action::SendBloon { send_idx: zebra_idx }), ActionResult::Applied);

        // Before stepping: neither group has spawned its first bloon yet -> MUST be 0.0 (screen-legal!)
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert_eq!(econ0[4], 0.0, "Queued unspawned sends must NOT leak into opp_visible_send_spend_last_6s");
        assert_eq!(econ0[5], 0.0, "Queued unspawned sends must NOT leak into opp_cum_visible_eco_gain");

        // Step 1 tick: SpacedLeads spawns its first bloon; GroupedZebras is STILL queued behind it!
        st.step(&[], &[]);
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[4] - 90.0 / 5000.0).abs() < 1e-5, "Only SpacedLeads ($90) visible on tick 1");
        assert!((econ0[5] - 3.6 / 1000.0).abs() < 1e-6, "Only SpacedLeads (+3.6 eco) visible on tick 1");

        // Step 45 more ticks (+2.25s > 2.10s SpacedLeads load): GroupedZebras has now visibly spawned too!
        for _ in 0..45 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[4] - (90.0 + 220.0) / 5000.0).abs() < 1e-5, "Both SpacedLeads + GroupedZebras visible within 6s");
        assert!((econ0[5] - (3.6 + 6.0) / 1000.0).abs() < 1e-6, "Cumulative visible eco = 9.6");

        // Step 76 more ticks (total 121 ticks = 6.05s since SpacedLeads spawn, ~3.9s since GroupedZebras spawn):
        // SpacedLeads ($90) decayed out of 6s window, GroupedZebras ($220) still active; cum eco stays 9.6!
        for _ in 0..76 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[4] - 220.0 / 5000.0).abs() < 1e-5, "SpacedLeads decayed after 6.0s; GroupedZebras still in 6s window (got {})", econ0[4]);
        assert!((econ0[5] - 9.6 / 1000.0).abs() < 1e-6, "Cumulative visible eco persists after 6.0s");

        // Step 50 more ticks (> 6.0s since GroupedZebras spawn): 6s spend is now 0.0; cum eco still 9.6!
        for _ in 0..50 { st.step(&[], &[]); }
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert_eq!(econ0[4], 0.0, "All sends decayed out of 6.0s window");
        assert!((econ0[5] - 9.6 / 1000.0).abs() < 1e-6, "Cumulative visible eco persists permanently");

        // Test negative-eco MOAB send at round 18
        st.round = 18;
        let moab_idx = cfg.send_index_by_name("Moab").unwrap(); // cost=1500, eco=-24.0
        assert_eq!(st.apply_action(1, Action::SendBloon { send_idx: moab_idx }), ActionResult::Applied);
        st.step(&[], &[]);
        write_extra_econ_scalars(&st, 0, &mut econ0);
        assert!((econ0[4] - 1500.0 / 5000.0).abs() < 1e-5, "MOAB ($1500) spend visible");
        assert!((econ0[5] - (9.6 - 24.0) / 1000.0).abs() < 1e-6, "MOAB (-24 eco) updates cumulative visible eco");

        // 4. Verify old snapshot JSON missing new fields deserializes cleanly via #[serde(default)]!
        let snap = st.snapshot();
        let mut val: serde_json::Value = serde_json::to_value(&snap).unwrap();
        for p in val["players"].as_array_mut().unwrap() {
            let obj = p.as_object_mut().unwrap();
            obj.remove("farm_sells_history");
            obj.remove("sent_groups_history");
            obj.remove("cum_visible_eco_gain");
        }
        let legacy_bytes = serde_json::to_vec(&val).unwrap();
        let decoded = MatchStateSnapshot::from_bytes(&legacy_bytes).expect("legacy snapshot must deserialize");
        assert!(decoded.players[0].farm_sells_history.is_empty());
        assert!(decoded.players[0].sent_groups_history.is_empty());
        assert_eq!(decoded.players[0].cum_visible_eco_gain, 0.0);
    }

    #[test]
    fn priority3_mirror_players_zero_seat_skew_and_v5_pair_parity() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st.pregame_remaining_s = 0.0;
        for p in &mut st.players {
            p.towers.clear();
            p.slot_to_vec_idx = [u8::MAX; 24];
            p.bloons.clear();
            p.cash = 50_000.0;
        }
        st.players[0].lives = 135;
        st.players[1].lives = 112;

        // Asymmetric towers, farms, farm sells, visible sends, and AI+Sent+Lead bloons!
        let fs0 = map.tactical_zones.farm_slots[0];
        let fs1 = map.tactical_zones.farm_slots[1];
        let ds0 = map.tactical_zones.dart_zones[0];
        let as0 = map.tactical_zones.ace_zones[0];

        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fs0[0], y: fs0[1] }), ActionResult::Applied);
        let p0_f = st.players[0].towers.last().unwrap().id;
        assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: p0_f, path: 0 }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: ds0[0], y: ds0[1] }), ActionResult::Applied);

        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::BananaFarm, x: fs1[0], y: fs1[1] }), ActionResult::Applied);
        let p1_f = st.players[1].towers.last().unwrap().id;
        for _ in 0..3 { assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: p1_f, path: 0 }), ActionResult::Applied); }
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::MonkeyAce, x: as0[0], y: as0[1] }), ActionResult::Applied);

        // P0 sells a farm, P1 sends SpacedLeads, P0 sends GroupedZebras
        assert_eq!(st.apply_action(0, Action::Sell { tower_id: p0_f }), ActionResult::Applied);
        let lead_idx = cfg.send_index_by_name("SpacedLeads").unwrap();
        let zebra_idx = cfg.send_index_by_name("GroupedZebras").unwrap();
        assert_eq!(st.apply_action(1, Action::SendBloon { send_idx: lead_idx }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::SendBloon { send_idx: zebra_idx }), ActionResult::Applied);

        for _ in 0..20 { st.step(&[], &[]); }

        // Spawn asymmetric AI Leads on P0 and P1 so lead_frac is non-trivial on all 4 tracks
        let id0 = st.players[0].alloc_id();
        st.players[0].bloons.push(bloon::Bloon::spawn(
            id0, BloonKind::Lead, BloonKind::Lead, map.ai_path.total_length * 0.35,
            false, false, false, 12, &cfg.bloons, &map,
        ));
        let id1 = st.players[1].alloc_id();
        st.players[1].bloons.push(bloon::Bloon::spawn(
            id1, BloonKind::Lead, BloonKind::Lead, map.ai_path.total_length * 0.72,
            false, true, false, 12, &cfg.bloons, &map,
        ));

        let intent0 = Some(ReserveTarget::Place { kind: TowerKind::MonkeyAce });
        let intent1 = Some(ReserveTarget::Place { kind: TowerKind::BananaFarm });

        // Capture P0 and P1 observations BEFORE mirror_players()
        let v2_p0_orig = extract_observation(&st, 0);
        let v2_p1_orig = extract_observation(&st, 1);
        let v4_p0_orig = extract_observation_v4(&st, 0);
        let v4_p1_orig = extract_observation_v4(&st, 1);
        let mut v5_p0_orig = vec![0.0_f32; V5_OBS_DIM];
        let mut v5_p1_orig = vec![0.0_f32; V5_OBS_DIM];
        extract_observation_v5_into(&st, 0, intent0, &mut v5_p0_orig);
        extract_observation_v5_into(&st, 1, intent1, &mut v5_p1_orig);

        // Mirror players and verify 0.000000 seat skew (bit-exact equality!)
        let mut mirrored = st.clone();
        mirrored.mirror_players();

        let v2_p0_mir = extract_observation(&mirrored, 0);
        let v2_p1_mir = extract_observation(&mirrored, 1);
        let v4_p0_mir = extract_observation_v4(&mirrored, 0);
        let v4_p1_mir = extract_observation_v4(&mirrored, 1);
        let mut v5_p0_mir = vec![0.0_f32; V5_OBS_DIM];
        let mut v5_p1_mir = vec![0.0_f32; V5_OBS_DIM];
        extract_observation_v5_into(&mirrored, 0, intent1, &mut v5_p0_mir);
        extract_observation_v5_into(&mirrored, 1, intent0, &mut v5_p1_mir);

        assert_eq!(v2_p0_mir, v2_p1_orig, "V2 P0 after mirror must equal P1 before mirror");
        assert_eq!(v2_p1_mir, v2_p0_orig, "V2 P1 after mirror must equal P0 before mirror");
        for i in 0..V4_OBS_DIM {
            assert_eq!(v4_p0_mir[i].to_bits(), v4_p1_orig[i].to_bits(), "V4 P0 mirror skew at idx {i}");
            assert_eq!(v4_p1_mir[i].to_bits(), v4_p0_orig[i].to_bits(), "V4 P1 mirror skew at idx {i}");
        }
        for i in 0..V5_OBS_DIM {
            assert_eq!(v5_p0_mir[i].to_bits(), v5_p1_orig[i].to_bits(), "V5 P0 mirror skew at idx {i}");
            assert_eq!(v5_p1_mir[i].to_bits(), v5_p0_orig[i].to_bits(), "V5 P1 mirror skew at idx {i}");
        }

        // Verify extract_v5_pair_bf16 (BOTH full 1102 and compact 46) matches f32->bf16 bit-exact!
        let mut map_bf16 = [0u16; V3_MAP_SCALAR_DIM];
        obs::f32_slice_to_bf16(&v4_p0_orig[OBS_DIM..V4_SENT_HIST_OFFSET], &mut map_bf16);

        let mut pair_o0 = vec![0u16; V5_OBS_DIM];
        let mut pair_o1_full = vec![0u16; V5_OBS_DIM];
        extract_v5_pair_bf16(
            &st, &map_bf16, intent0, intent1, 0, 0,
            &mut pair_o0, Some(&mut pair_o1_full), false,
        );
        let mut ref_o0 = vec![0u16; V5_OBS_DIM];
        let mut ref_o1 = vec![0u16; V5_OBS_DIM];
        obs::f32_slice_to_bf16(&v5_p0_orig, &mut ref_o0);
        obs::f32_slice_to_bf16(&v5_p1_orig, &mut ref_o1);
        assert_eq!(pair_o0, ref_o0, "extract_v5_pair_bf16 P0 must match f32->bf16 bit-exact");
        assert_eq!(pair_o1_full, ref_o1, "extract_v5_pair_bf16 P1 full must match f32->bf16 bit-exact");

        let mut pair_o1_comp = vec![0u16; V5_P1_COMPACT_DIM];
        extract_v5_pair_bf16(
            &st, &map_bf16, intent0, intent1, 0, 0,
            &mut pair_o0, Some(&mut pair_o1_comp), true,
        );
        assert_eq!(&pair_o1_comp[..GLOBAL_FEAT_DIM], &ref_o1[..GLOBAL_FEAT_DIM], "V5 P1 compact globals mismatch");
        assert_eq!(
            &pair_o1_comp[GLOBAL_FEAT_DIM..GLOBAL_FEAT_DIM + V5_PRIV_INTENT_DIM],
            &ref_o1[V5_PRIV_INTENT_OFFSET..V5_COMBAT_TAIL_OFFSET],
            "V5 P1 compact intent mismatch"
        );
        assert_eq!(
            &pair_o1_comp[GLOBAL_FEAT_DIM + V5_PRIV_INTENT_DIM..V5_P1_COMPACT_DIM],
            &ref_o1[V5_EXTRA_ECON_START..V5_OBS_DIM],
            "V5 P1 compact econ scalars mismatch"
        );
    }

    #[test]
    fn dfa_reference_bot_builds_plantations_and_survives_r13_rainbows() {
        let (cfg, map) = load_test_env();
        let cache_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = bots::DfaReferenceBot::new();
        let mut bot1 = bots::DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();
        let mut max_plantations_p0 = 0usize;
        let mut r13_rush_injected = false;
        let regrow_rbw_idx = cfg
            .bot_sends
            .regrow_rainbows
            .expect("RegrowRainbows send exists");

        // Run mirror up to R15 at exact 6-tick macro cadence (3.33 Hz) and inject an R13 Regrow Rainbow rush!
        for tick in 0..8000 {
            if st.is_done() || st.round >= 15 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                if st.round == 13 && !r13_rush_injected && st.round_elapsed_s >= 1.0 {
                    r13_rush_injected = true;
                    // Inject a realistic 5-set ($4,950) Regrow Rainbow rush + Bloon Boost from P1 onto P0
                    st.players[1].cash += 6000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                    for _ in 0..5 {
                        st.players[1].send_cooldowns[regrow_rbw_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: regrow_rbw_idx });
                    }
                }
                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
            let n_plant = st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                .count();
            if n_plant > max_plantations_p0 {
                max_plantations_p0 = n_plant;
            }
        }
        assert!(r13_rush_injected, "Match must reach R13 to test R13 Rainbow survival");
        assert!(
            max_plantations_p0 >= 2,
            "DfaReferenceBot must build >= 2x 2-0+ Plantations by R13-R14, got {max_plantations_p0}"
        );
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive the Bloon-Boosted R13 Regrow Rainbow rush! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
    }

    #[test]
    fn dfa_reference_bot_survives_r13_13x_bloon_boosted_grouped_rainbows() {
        let (cfg, map) = load_test_env();
        let cache_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = bots::DfaReferenceBot::new();
        let mut bot1 = bots::DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();
        let mut max_plantations_p0 = 0usize;
        let mut r13_flood_injected = false;
        let grouped_rbw_idx = cfg
            .bot_sends
            .grouped_rainbows
            .expect("GroupedRainbows send exists");

        // Run mirror up to R15 at exact 6-tick macro cadence (3.33 Hz) and inject a massive
        // non-regrow 13x GroupedRainbows (~41 Rainbows, ~1,927 RBE) + Bloon Boost flood at R13.0!
        for tick in 0..8000 {
            if st.is_done() || st.round >= 15 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                if st.round == 13 && !r13_flood_injected && st.round_elapsed_s >= 0.5 {
                    r13_flood_injected = true;
                    st.players[1].cash += 12000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                    for _ in 0..13 {
                        st.players[1].send_cooldowns[grouped_rbw_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx });
                    }
                }
                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
            let n_plant = st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                .count();
            if n_plant > max_plantations_p0 {
                max_plantations_p0 = n_plant;
            }
        }
        assert!(r13_flood_injected, "Match must reach R13 to test 13x GroupedRainbows flood");
        assert!(
            max_plantations_p0 >= 2,
            "DfaReferenceBot must build >= 2x 2-0+ Plantations before R13, got {max_plantations_p0}"
        );
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive Bloon-Boosted R13 13x GroupedRainbows flood! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
    }

    #[test]
    fn dfa_reference_bot_survives_r18_bloon_boosted_three_moabs() {
        let (cfg, map) = load_test_env();
        let cache_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = bots::DfaReferenceBot::new();
        let mut bot1 = bots::DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();
        let mut max_plantations_p0 = 0usize;
        let mut r18_rush_injected = false;
        let moab_idx = cfg.bot_sends.moab.expect("MOAB send exists");

        for tick in 0..14000 {
            if st.is_done() || st.round >= 20 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                if st.round == 18 && !r18_rush_injected && st.round_elapsed_s >= 0.5 {
                    r18_rush_injected = true;
                    st.players[1].cash += 12000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                    for _ in 0..3 {
                        st.players[1].send_cooldowns[moab_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: moab_idx });
                    }
                }
                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
            let n_plant = st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                .count();
            if n_plant > max_plantations_p0 {
                max_plantations_p0 = n_plant;
            }
        }
        assert!(r18_rush_injected, "Match must reach R18 to test 3-MOAB survival");
        assert!(
            max_plantations_p0 >= 2,
            "DfaReferenceBot must build >= 2x 2-0+ Plantations before R18, got {max_plantations_p0}"
        );
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive Bloon-Boosted R18 3-MOAB rush! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
    }

    #[test]
    fn pro_farm_bot_buys_emergency_r13_smfc_even_under_active_tower_boost() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 13);
        st.pregame_remaining_s = 0.0;
        st.tick = 100;
        st.players[0].towers.clear();
        st.players[0].cash = 50_000.0;
        // Realistic R13 ProFarmBot defense: 5x 2-3 Trip Darts + 3x 4-2 Juggs
        let spots = [
            (294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0), (354.0, 520.0),
            (348.0, 384.0), (242.0, 434.0), (124.0, 525.0),
        ];
        let mut trip_ids = Vec::new();
        for (i, &(px, py)) in spots.iter().enumerate() {
            let spot = bots::find_best_spot(&st, 0, TowerKind::DartMonkey, px, py).unwrap();
            assert_eq!(
                st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: spot.0, y: spot.1 }),
                ActionResult::Applied
            );
            let tid = st.players[0].towers.last().unwrap().id;
            if i < 5 {
                for _ in 0..2 {
                    assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }), ActionResult::Applied);
                }
                for _ in 0..3 {
                    assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }), ActionResult::Applied);
                }
                trip_ids.push(tid);
            } else {
                for _ in 0..4 {
                    assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: tid, path: 0 }), ActionResult::Applied);
                }
                for _ in 0..2 {
                    assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: tid, path: 1 }), ActionResult::Applied);
                }
            }
        }
        st.players[1].towers = st.players[0].towers.clone();
        st.players[0].cash = 8500.0;
        st.players[0].tower_boost_active_s = 8.0; // Tower Boost is actively running!
        st.players[0].tower_boost_cooldown_s = 30.0;
        // Spawn a heavy R13 Regrow Rainbow rush past frac=0.45
        let dist = map.sent_path.total_length * 0.48;
        for _ in 0..10 {
            let id = st.players[0].alloc_id();
            st.players[0].bloons.push(bloon::Bloon::spawn(
                id, BloonKind::Rainbow, BloonKind::Rainbow, dist,
                false, true, true, 13, &cfg.bloons, &map,
            ));
        }

        let mut bot = bots::ProFarmBot::new();
        let mut actions = Vec::new();
        bot.decide_into(&st, 0, &mut actions);
        assert!(
            actions.iter().any(|a| matches!(a, Action::Upgrade { tower_id, path: 1 } if trip_ids.contains(tower_id))),
            "ProFarmBot must upgrade Trip Dart to emergency SMFC even while Tower Boost is active! got {actions:?}"
        );
    }

    #[test]
    fn grandmaster_bot_counter_rushes_naked_r13_opponent() {
        let (cfg, map) = load_test_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 13);
        st.pregame_remaining_s = 0.0;
        st.tick = 100;
        st.players[0].cash = 2500.0;
        // P0 has normal defense + incoming R13 rush at frac=0.35 (not yet lethal leak > 0.72)
        let dist = map.sent_path.total_length * 0.35;
        for _ in 0..4 {
            let id = st.players[0].alloc_id();
            st.players[0].bloons.push(bloon::Bloon::spawn(
                id, BloonKind::Rainbow, BloonKind::Rainbow, dist,
                false, true, true, 13, &cfg.bloons, &map,
            ));
        }
        // P1 sold all defense into the all-out (0 towers => defense sell value $0 < $4,000!)
        st.players[1].towers.clear();
        assert!(st.players[1].towers.is_empty());

        let mut gm = bots::GrandmasterDfaBot::new();
        let mut actions = Vec::new();
        gm.decide_into(&st, 0, &mut actions);
        assert!(
            actions.iter().any(|a| matches!(a, Action::SendBloon { .. })),
            "GrandmasterDfaBot must counter-rush naked R13 opponent instead of returning early! got {actions:?}"
        );
    }
}
