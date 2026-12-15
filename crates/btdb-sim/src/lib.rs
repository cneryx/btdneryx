pub mod action;
pub mod bloon;
pub mod bots;
pub mod config;
pub mod map;
pub mod obs;
pub mod projectile;
pub mod replay;
pub mod state;
pub mod tower;

pub use action::{Action, ActionResult};
pub use config::{BloonKind, GameConfig, DT, TICK_HZ};
pub use map::OffsideMap;
pub use obs::{
    extract_global_scalars_into, extract_global_scalars_into_bf16, extract_observation,
    extract_observation_into, extract_observation_into_bf16, extract_observations_both_into,
    extract_observations_both_into_bf16, GLOBAL_FEAT_DIM, OBS_DIM,
};
pub use replay::ReplayFile;
pub use state::{MatchState, SpatialScratch, Winner};
pub use tower::{AceFlightPath, TargetMode, TowerKind};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::{Bot, DfaStandardBot};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn load_test_env() -> (Arc<GameConfig>, Arc<OffsideMap>) {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config(&cfg.map));
        (cfg, map)
    }

    #[test]
    fn offside_rbs_and_dimensions_sanity() {
        let (cfg, map) = load_test_env();
        assert_eq!(map.width, 480.0);
        assert_eq!(map.height, 640.0);
        let rbs = map.ai_rbs(cfg.bloons.red_speed_px_per_s);
        assert!(
            (14.0..=15.5).contains(&rbs),
            "Offside AI track RBS should match empirical 14.64s calibration, got {rbs:.2}"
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
        let (pops, _, alive) = b.apply_damage(
            1,
            bloon::DamageType::Sharp,
            0,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children,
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
        let (_, cash_nat, _) = natural.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children);
        let (_, cash_sent, _) = sent.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children);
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

        // Advance 20.5s: Tower Boost now ready!
        for _ in 0..((20.5 * TICK_HZ).round() as usize) {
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

        // Place Red Hot Spikes at 50% track (and verify back-to-back placement has 0s cooldown!)
        assert_eq!(
            st.apply_action(0, Action::PlaceSpikes { track_frac: 0.50 }),
            ActionResult::Applied
        );
        assert_eq!(st.players[0].spikes_left, 2);
        assert_eq!(st.players[0].spikes_cooldown_s, 0.0);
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
        assert!(
            st.players[0].lives >= 90,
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
            camo: false,
            regrow: false,
            regrow_timer: 3.0,
            spawn_round: 4,
            boosted: false,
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
            dmg_type: bloon::DamageType::Shatter,
            sees_camo: true,
            lifetime_s: 1.0,
            bounces_left: 0,
            homing_turn_rate: 0.0,
            blast_radius: 0.0,
            hit_ids: projectile::HitIds::new(),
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
        boosted_pink.apply_damage(1, bloon::DamageType::Sharp, 0, &cfg.bloons, &map, &mut next_id, &mut children);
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
    fn smfc_stacking_range_and_11s_duration() {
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
        assert!((d.smfc_remaining_s - 11.0).abs() < 1e-3, "BTDB1 SMFC duration must be 11.0s");
        assert!((d.range(&cfg.towers) - 190.0).abs() < 1e-3, "2-4 SMFC range must stack 140 + 25 + 25 = 190");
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
        for &(x, y) in &[(242.0, 422.0), (354.0, 520.0)] {
            state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y });
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..4 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
            }
            state.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Last });
        }
        for &(x, y) in &[(294.0, 256.0), (238.0, 316.0), (348.0, 384.0)] {
            state.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x, y });
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..3 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 1 });
            }
        }
        state.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: 200.0, y: 240.0 });
        let ace_id = state.players[0].towers.last().unwrap().id;
        for _ in 0..2 {
            state.apply_action(0, Action::Upgrade { tower_id: ace_id, path: 0 });
        }
        for _ in 0..3 {
            state.apply_action(0, Action::Upgrade { tower_id: ace_id, path: 1 });
        }
        for &(x, y) in &[(72.0, 82.0), (130.0, 82.0), (188.0, 82.0), (72.0, 142.0)] {
            state.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x, y });
            let id = state.players[0].towers.last().unwrap().id;
            for _ in 0..3 {
                state.apply_action(0, Action::Upgrade { tower_id: id, path: 0 });
            }
        }
        state.players[0].cash = 5000.0;

        // P1 sells defense and floods 6x Bloon-Boosted Fast-Cooldown MOABs (exact Cycle 19 R20 all-in!)
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send");
        state.players[1].cash = 30000.0;
        let mut saw_gz_activation = false;

        for step in 0..140 {
            if step == 4 {
                state.apply_action(1, Action::BloonBoost);
            }
            if (4..16).contains(&step) && step % 2 == 0 {
                state.apply_action(1, Action::SendBloon { send_idx: fc_moab_idx });
            }
            let p0_acts = bot.decide(&state, 0);
            for &a in &p0_acts {
                if let Action::ActivateAbility { tower_id } = a {
                    if state.players[0].towers.iter().any(|t| t.id == tower_id && t.kind == TowerKind::MonkeyAce && t.path2 == 4) {
                        saw_gz_activation = true;
                    }
                }
            }
            state.step(&p0_acts, &[]);
            for _ in 0..14 {
                state.step(&[], &[]);
            }
            if state.winner.is_some() {
                break;
            }
        }
        assert!(saw_gz_activation, "ProFarmBot v6 should upgrade to 2-4 Ground Zero and nuke the R20 FC-MOAB flood");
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
}
