use crate::action::Action;
use crate::config::BloonKind;
use crate::state::MatchState;
use crate::tower::{AceFlightPath, TargetMode, TowerKind};

pub trait Bot {
    fn name(&self) -> &str;
    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action>;
}

/// Scripted Offside DFA macro + defense baseline (good curriculum opponent & replay demo).
pub struct DfaStandardBot {
    pub aggressive_sends: bool,
    last_decision_tick: u64,
}

impl DfaStandardBot {
    pub fn new(aggressive_sends: bool) -> Self {
        Self {
            aggressive_sends,
            last_decision_tick: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.last_decision_tick = 0;
    }

    /// Zero-allocation decision helper that writes into a caller-provided buffer.
    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();
        // Decide at ~6 Hz (every 5 ticks at 32 Hz)
        let cadence = ((crate::TICK_HZ / 6.0).round() as u64).max(1);
        if state.tick.saturating_sub(self.last_decision_tick) < cadence {
            return;
        }
        self.last_decision_tick = state.tick;

        let p = &state.players[player_idx];
        let cfg = &state.config;
        let map = &state.map;

        let mut dart_idxs = [0usize; 32];
        let mut n_darts = 0usize;
        let mut farm_idxs = [0usize; 32];
        let mut n_farms = 0usize;
        let mut ace_idxs = [0usize; 32];
        let mut n_aces = 0usize;

        for (i, t) in p.towers.iter().enumerate() {
            match t.kind {
                TowerKind::DartMonkey => {
                    if n_darts < 32 {
                        dart_idxs[n_darts] = i;
                        n_darts += 1;
                    }
                }
                TowerKind::BananaFarm => {
                    if n_farms < 32 {
                        farm_idxs[n_farms] = i;
                        n_farms += 1;
                    }
                }
                TowerKind::MonkeyAce => {
                    if n_aces < 32 {
                        ace_idxs[n_aces] = i;
                        n_aces += 1;
                    }
                }
            }
        }
        let darts = &dart_idxs[..n_darts];
        let farms = &farm_idxs[..n_farms];
        let aces = &ace_idxs[..n_aces];

        // 1. Emergency defense checks in a single pass over bloons
        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let same_paths = map.same_paths;
        let rbe_lut = &cfg.bloons.rbe;
        let is_moab_lut = &cfg.bloons.is_moab;
        let mut max_frac = 0.0_f32;
        let mut threat_rbe = 0i32;
        let mut has_moab = false;
        for b in &p.bloons {
            let inv_len = if same_paths || !b.is_sent { inv_ai_len } else { inv_sent_len };
            let frac = b.dist * inv_len;
            if frac > max_frac {
                max_frac = frac;
            }
            let k = b.kind as usize;
            if frac > 0.45 {
                threat_rbe += rbe_lut[k];
            }
            if is_moab_lut[k] {
                has_moab = true;
            }
        }

        // Activate Ground Zero or SMFC under heavy pressure
        if threat_rbe >= 250 || (has_moab && max_frac > 0.55) {
            for &ai in aces {
                let a = &p.towers[ai];
                if a.path2 == 4 && a.ability_cooldown <= 0.0 {
                    actions.push(Action::ActivateAbility { tower_id: a.id });
                    return;
                }
            }
            for &di in darts {
                let d = &p.towers[di];
                if d.path2 == 4 && d.ability_cooldown <= 0.0 {
                    actions.push(Action::ActivateAbility { tower_id: d.id });
                    return;
                }
            }
        }

        // Emergency Red Hot Spikes near goal if bloons are about to leak (and no spikes already sitting near goal)
        let has_goal_spikes = p.spike_piles.iter().any(|s| s.dist > map.ai_path.total_length * 0.75);
        if state.pregame_remaining_s <= 0.0
            && max_frac > 0.76
            && threat_rbe >= 12
            && !has_goal_spikes
            && p.spikes_left > 0
            && p.spikes_cooldown_s <= 0.0
        {
            actions.push(Action::PlaceSpikes { track_frac: 0.94 });
        }

        // Tower boost early enough to actually save lives under real pressure
        if state.pregame_remaining_s <= 0.0
            && max_frac > 0.52
            && (threat_rbe >= 45 || (has_moab && max_frac > 0.40))
            && p.tower_boosts_left > 0
            && p.tower_boost_cooldown_s <= 0.0
        {
            actions.push(Action::TowerBoost);
        }

        // Collect mature banks / BIAs
        for &fi in farms {
            let f = &p.towers[fi];
            if f.is_bank() && f.bank_balance >= f.bank_capacity(&cfg.towers) * 0.92 {
                actions.push(Action::CollectBank { tower_id: f.id });
            }
        }

        // 2. Opening Dart Monkey on Offside's prime main diagonal straightaway (verified track-legal)
        if darts.is_empty() && p.cash >= cfg.towers.dart_monkey.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, 294.0, 256.0) {
                actions.push(Action::Place {
                    kind: TowerKind::DartMonkey,
                    x,
                    y,
                });
                return;
            }
        }

        // 3. Upgrade opening Dart to 0-3 Triple Darts immediately if opponent sends bloons or by R2
        if let Some(&di0) = darts.first() {
            let d0 = &p.towers[di0];
            let under_early_pressure = p.bloons.len() >= 4 || state.round >= 2;
            if d0.path2 < 3 && under_early_pressure {
                if let Some(cost) = d0.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: d0.id,
                            path: 1,
                        });
                        return;
                    }
                }
            }
        }

        // 3b. Anti-rush 2nd Dart Monkey immediately if opponent is pressuring early (R2..R5)
        let early_rush = p.bloons.iter().filter(|b| b.is_sent).count() >= 4 || p.lives < 140;
        let has_trip_dart = darts.iter().any(|&di| p.towers[di].path2 >= 3);
        if has_trip_dart && early_rush && darts.len() < 2 && p.cash >= cfg.towers.dart_monkey.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, 238.0, 316.0) {
                actions.push(Action::Place {
                    kind: TowerKind::DartMonkey,
                    x,
                    y,
                });
                return;
            }
        }
        // Upgrade 2nd Dart to 0-3 Triple Darts if under sustained R4..R8 rush
        if let Some(&di1) = darts.get(1) {
            let d1 = &p.towers[di1];
            if d1.path2 < 3 && d1.path1 <= 2 && (threat_rbe >= 35 || (state.round >= 5 && early_rush)) {
                if let Some(cost) = d1.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: d1.id,
                            path: 1,
                        });
                        return;
                    }
                }
            }
        }

        // 4. Early Farm once opening Triple Dart is online
        if farms.is_empty() && has_trip_dart && p.cash >= cfg.towers.banana_farm.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, 72.0, 82.0) {
                actions.push(Action::Place {
                    kind: TowerKind::BananaFarm,
                    x,
                    y,
                });
                return;
            }
        }

        // 4b. Second Trip Dart by R5 if under pressure so bot cleanly reaches mid/late game!
        if state.round >= 5 && darts.len() < 2 && p.cash >= cfg.towers.dart_monkey.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, 238.0, 316.0) {
                actions.push(Action::Place {
                    kind: TowerKind::DartMonkey,
                    x,
                    y,
                });
                return;
            }
        }

        // 5. Juggernaut (4-x) on straightaway BEFORE R10 Leads / R12 Camo / R13 Rainbows!
        // Defend R8-R9 Grouped Yellow rushes first (if threatened, buy 2nd 0-3 Trip Dart / 3-0 Spike-o-pult);
        // otherwise save strictly on R8+ until Juggernaut is online!
        let has_jugg = darts.iter().any(|&di| p.towers[di].path1 >= 4);
        let has_pineapple_ace = aces.iter().any(|&ai| p.towers[ai].path2 >= 1);
        let saving_for_jugg = state.round >= 8 && !has_jugg;
        if saving_for_jugg {
            // If hammered by R8-R9 Bloon-Boosted Grouped Yellows, sell a farm to afford immediate defense/Jugg!
            let heavy_r8_rush = threat_rbe >= 90 && max_frac > 0.48;
            let leads_on_track = p.bloons.iter().any(|b| b.kind == BloonKind::Lead);
            let jugg_cand = darts.iter().map(|&di| &p.towers[di]).find(|d| d.path2 <= 2);
            if let Some(d) = jugg_cand {
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: d.id,
                            path: 0,
                        });
                        if d.target_mode != TargetMode::Last {
                            actions.push(Action::SetTarget {
                                tower_id: d.id,
                                mode: TargetMode::Last,
                            });
                        }
                        return;
                    } else if (leads_on_track || heavy_r8_rush) && !has_pineapple_ace {
                        if let Some(&fi) = farms.first() {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                }
            } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                if let Some((x, y)) =
                    find_best_spot(state, player_idx, TowerKind::DartMonkey, 238.0, 316.0)
                {
                    actions.push(Action::Place {
                        kind: TowerKind::DartMonkey,
                        x,
                        y,
                    });
                    return;
                }
            }
            // Also ensure 2nd Trip Dart is upgraded if getting Yellow-rushed on R8-R9!
            if heavy_r8_rush {
                for &di in darts {
                    let d = &p.towers[di];
                    if d.path2 < 3 && d.path1 <= 2 {
                        if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                                return;
                            }
                        }
                    }
                }
            }
            // Don't spend cash on farms or eco sends while saving for Juggernaut on R8..R10!
            return;
        }

        // 6. Second 2-3 Trip Dart for R12 Camo + R13 Rainbows
        if state.round >= 11 && darts.len() < 3 && p.cash >= cfg.towers.dart_monkey.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, 265.0, 462.0) {
                actions.push(Action::Place {
                    kind: TowerKind::DartMonkey,
                    x,
                    y,
                });
                return;
            }
        }
        for &di in darts {
            let d = &p.towers[di];
            if state.round >= 11 && d.path1 < 2 && d.path2 >= 3 {
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: d.id,
                            path: 0,
                        });
                        return;
                    }
                }
            }
            if state.round >= 12 && d.path2 < 3 && d.path1 <= 2 {
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: d.id,
                            path: 1,
                        });
                        return;
                    }
                }
            }
        }

        // 7. Monkey Ace (2-3 ODS by R17 -> 2-4 Ground Zero for R18+ MOABs/BFBs!)
        let has_ods = aces.iter().any(|&ai| p.towers[ai].path2 >= 3);
        let saving_for_ods = state.round >= 15 && !has_ods;
        if state.round >= 14 && aces.is_empty() && p.cash >= cfg.towers.monkey_ace.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, 200.0, 240.0) {
                actions.push(Action::Place {
                    kind: TowerKind::MonkeyAce,
                    x,
                    y,
                });
                return;
            }
        }
        if let Some(&ai0) = aces.first() {
            let a0 = &p.towers[ai0];
            if a0.flight_path != AceFlightPath::FigureInfinite && a0.ace_path_cd_s <= 0.0 && p.ace_path_toggle_cd_s <= 0.0 {
                actions.push(Action::SetAcePath {
                    tower_id: a0.id,
                    path: AceFlightPath::FigureInfinite,
                });
            }
            // Real BTDB1 2-3 ODS -> 2-4 Ground Zero!
            if a0.path1 < 2 {
                if let Some(cost) = a0.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: a0.id,
                            path: 0,
                        });
                        return;
                    }
                }
            } else if a0.path2 < 3 {
                if let Some(cost) = a0.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: a0.id,
                            path: 1,
                        });
                        return;
                    } else if has_moab && !farms.is_empty() {
                        // Emergency sell a farm to finish 2-3 ODS against an R18 MOAB rush!
                        actions.push(Action::Sell { tower_id: p.towers[farms[0]].id });
                        return;
                    }
                }
            } else if (state.round >= 19 || has_moab) && a0.path2 < 4 {
                if let Some(cost) = a0.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: a0.id,
                            path: 1,
                        });
                        return;
                    }
                }
            }
        }
        // Strictly save cash on R15..R17 until 2-3 ODS is online so R18 MOABs don't free-kill bots!
        if saving_for_ods {
            return;
        }
        // Emergency SMFC (2-4 Dart) against R18+ MOAB/BFB rushes!
        let has_smfc = darts.iter().any(|&di| p.towers[di].path2 >= 4);
        if has_moab && !has_smfc {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 3) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                        return;
                    } else if farms.len() >= 2 && p.cash + p.towers[farms[0]].sell_value(&cfg.towers) >= cost * 0.65 {
                        actions.push(Action::Sell { tower_id: p.towers[farms[0]].id });
                        return;
                    }
                }
            }
        }

        // Second Ace for 4-2 Spectre on R20+
        if state.round >= 19 && aces.len() < 2 && p.cash >= cfg.towers.monkey_ace.base_cost {
            if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, 420.0, 320.0) {
                actions.push(Action::Place {
                    kind: TowerKind::MonkeyAce,
                    x,
                    y,
                });
                return;
            }
        }
        if let Some(&ai1) = aces.get(1) {
            let a1 = &p.towers[ai1];
            if a1.path1 < 4 {
                if let Some(cost) = a1.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: a1.id,
                            path: 0,
                        });
                        return;
                    }
                }
            }
        }

        // 8. Scale Banana Farms up to 5 Plantations -> Republics -> Factories (always finish 2-0 Plantation before buying next farm!)
        for &fi in farms {
            let f = &p.towers[fi];
            if f.path1 < 2 {
                if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: f.id,
                            path: 0,
                        });
                    }
                    return;
                }
            }
        }
        if farms.len() < 5 && p.cash >= cfg.towers.banana_farm.base_cost + 200.0 {
            let preferred = [
                (64.0, 72.0),
                (64.0, 165.0),
                (64.0, 480.0),
                (64.0, 565.0),
                (425.0, 62.0),
            ];
            for &(px, py) in &preferred {
                if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, px, py) {
                    actions.push(Action::Place {
                        kind: TowerKind::BananaFarm,
                        x,
                        y,
                    });
                    return;
                }
            }
        }
        for &fi in farms {
            let f = &p.towers[fi];
            if state.round >= 14 && f.path1 < 3 {
                if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: f.id,
                            path: 0,
                        });
                        return;
                    }
                }
            } else if state.round >= 18 && f.path1 < 4 {
                if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade {
                            tower_id: f.id,
                            path: 0,
                        });
                        return;
                    }
                }
            }
        }

        // 9. Eco & strategic rushes (NO sends on Round 1 in BTDB1 Assault Mode!)
        let bs = &cfg.bot_sends;
        let send_idx_opt: Option<usize> = if state.round < 2 {
            None
        } else if self.aggressive_sends {
            match state.round {
                2..=3 => bs.grouped_reds,
                4..=5 => bs.grouped_blues,
                6..=7 => bs.grouped_greens,
                8..=9 => bs.grouped_yellows,
                10 => bs.spaced_leads,
                11 => bs.grouped_whites,
                12 => bs.camo_leads,
                13..=17 => bs.camo_regrow_rainbows,
                18..=19 => bs.moab,
                20..=21 => bs.bfb,
                22..=23 => bs.zomg,
                _ => bs.fc_zomg,
            }
        } else {
            match state.round {
                2..=3 => bs.grouped_reds,
                4..=5 => bs.spaced_pinks,
                6..=7 => bs.grouped_greens,
                8..=9 => bs.grouped_yellows,
                10 => bs.grouped_pinks,
                11 => bs.grouped_whites,
                12 => bs.grouped_blacks,
                13..=17 => bs.grouped_zebras,
                18..=19 => bs.moab,
                20..=21 => bs.bfb,
                _ => bs.zomg,
            }
        };

        if let Some(send_idx) = send_idx_opt {
            let spec = &cfg.sends[send_idx];
            let reserve = if !self.aggressive_sends && farms.len() < 2 && state.round <= 8 {
                1100.0
            } else if state.round >= 18 {
                2200.0
            } else {
                450.0
            };
            if state.pregame_remaining_s <= 0.0
                && state.players[1 - player_idx].incoming_sends.len()
                    < crate::state::MAX_SEND_QUEUE
                && spec.is_available(state.round)
                && p.send_cooldowns[send_idx] <= 0.0
                && p.cash >= spec.cost + reserve
            {
                actions.push(Action::SendBloon { send_idx });
                if self.aggressive_sends
                    && matches!(spec.bloon, BloonKind::Rainbow | BloonKind::Moab | BloonKind::Bfb)
                    && p.bloon_boosts_left > 0
                    && p.bloon_boost_cooldown_s <= 0.0
                {
                    actions.push(Action::BloonBoost);
                }
            }
        }
    }
}

impl Bot for DfaStandardBot {
    fn name(&self) -> &str {
        if self.aggressive_sends {
            "DFA-AgroBot"
        } else {
            "DFA-MacroBot"
        }
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

/// High-level competitive Offside DFA Banana-Farm macro + reactive pro defense bot.
/// Defends R4-R9 Bloon-Boosted rushes, R10 Leads, R13 Camo Regrow Rainbows, and R18 Multi-MOABs
/// (via 2-3 ODS + 2-4 SMFC fan club + GZ micro) while scaling 5+ Plantations -> Republics -> 4-2 BRFs
/// into overwhelming R20 BFB / R22 ZOMG / R24 FC-ZOMG late-game rushes.
pub struct ProFarmBot {
    last_decision_tick: u64,
}

impl ProFarmBot {
    pub fn new() -> Self {
        Self {
            last_decision_tick: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.last_decision_tick = 0;
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();
        // Decide at ~10 Hz (every 3 ticks at 32 Hz) for crisp pro-level reactive micro
        let cadence = ((crate::TICK_HZ / 10.0).round() as u64).max(1);
        if state.tick.saturating_sub(self.last_decision_tick) < cadence {
            return;
        }
        self.last_decision_tick = state.tick;

        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let cfg = &state.config;
        let map = &state.map;

        let mut dart_idxs = [0usize; 32];
        let mut n_darts = 0usize;
        let mut farm_idxs = [0usize; 32];
        let mut n_farms = 0usize;
        let mut ace_idxs = [0usize; 32];
        let mut n_aces = 0usize;

        for (i, t) in p.towers.iter().enumerate() {
            match t.kind {
                TowerKind::DartMonkey => {
                    if n_darts < 32 {
                        dart_idxs[n_darts] = i;
                        n_darts += 1;
                    }
                }
                TowerKind::BananaFarm => {
                    if n_farms < 32 {
                        farm_idxs[n_farms] = i;
                        n_farms += 1;
                    }
                }
                TowerKind::MonkeyAce => {
                    if n_aces < 32 {
                        ace_idxs[n_aces] = i;
                        n_aces += 1;
                    }
                }
            }
        }
        let darts = &dart_idxs[..n_darts];
        let farms = &farm_idxs[..n_farms];
        let aces = &ace_idxs[..n_aces];

        // Scan threats on our track
        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let same_paths = map.same_paths;
        let rbe_lut = &cfg.bloons.rbe;
        let is_moab_lut = &cfg.bloons.is_moab;
        let mut max_frac = 0.0_f32;
        let mut max_sent_frac = 0.0_f32;
        let mut threat_rbe = 0i32;
        let mut sent_rbe = 0i32;
        let mut has_moab = false;
        let mut has_bfb_or_zomg = false;
        let mut n_moabs = 0usize;
        let mut moab_rbe = 0i32;
        let mut has_lead = false;
        let mut has_camo = false;
        let mut moab_max_frac = 0.0_f32;

        for b in &p.bloons {
            let inv_len = if same_paths || !b.is_sent { inv_ai_len } else { inv_sent_len };
            let frac = b.dist * inv_len;
            if frac > max_frac {
                max_frac = frac;
            }
            let k = b.kind as usize;
            let rbe = rbe_lut[k];
            if frac > 0.35 {
                threat_rbe += rbe;
            }
            if b.is_sent {
                sent_rbe += rbe;
                if frac > max_sent_frac {
                    max_sent_frac = frac;
                }
            }
            if b.kind == BloonKind::Lead {
                has_lead = true;
            }
            if b.camo {
                has_camo = true;
            }
            if is_moab_lut[k] {
                has_moab = true;
                n_moabs += 1;
                moab_rbe += rbe;
                if frac > moab_max_frac {
                    moab_max_frac = frac;
                }
                if matches!(b.kind, BloonKind::Bfb | BloonKind::Zomg) {
                    has_bfb_or_zomg = true;
                }
            }
        }

        let heavy_moab_wave = n_moabs >= 2 || has_bfb_or_zomg || moab_rbe >= 1000;
        let opp_bb = opp.bloon_boost_active_s > 0.0;
        let under_rush = sent_rbe >= 35 || (opp_bb && sent_rbe >= 12) || (max_frac > 0.45 && threat_rbe >= 55);
        // Only treat as heavy/emergency rush when actual bloon pressure is high (NOT just because lives < 85 from earlier!)
        let heavy_rush = sent_rbe >= 95
            || (opp_bb && sent_rbe >= 45)
            || (max_frac > 0.55 && threat_rbe >= 110);
        // v6: Tightened lethal-leak trigger so we NEVER panic-sell Plantations at 90+ HP on R11!
        let imminent_leak = max_frac > 0.76
            && ((threat_rbe >= 95 && p.lives <= 105)
                || (p.lives <= 55 && threat_rbe >= 25)
                || (p.lives <= 25 && threat_rbe >= 8));

        let smfc_active = darts.iter().any(|&di| p.towers[di].smfc_remaining_s > 0.0);

        // 1. Instant activated abilities (Ground Zero & SMFC) + Pro Buy-Sell-Rebuy Micro!
        if has_moab || threat_rbe >= 160 || (p.lives <= 60 && threat_rbe >= 60) {
            for &ai in aces {
                let a = &p.towers[ai];
                if a.path2 == 4
                    && a.ability_cooldown <= 0.0
                    && ((heavy_moab_wave && moab_max_frac > 0.16)
                        || (has_moab && moab_max_frac > 0.25)
                        || threat_rbe >= 200
                        || p.lives <= 50)
                {
                    actions.push(Action::ActivateAbility { tower_id: a.id });
                    return;
                }
            }
            if !smfc_active {
                for &di in darts {
                    let d = &p.towers[di];
                    if d.path2 == 4 && d.ability_cooldown <= 0.0 && (moab_max_frac > 0.10 || threat_rbe >= 140 || p.lives <= 60) {
                        actions.push(Action::ActivateAbility { tower_id: d.id });
                        return;
                    }
                }
            }
        }
        // Real BTDB1 Ground Zero buy-nuke-sell micro on R20+ if multi-MOAB/BFB/ZOMG wave hits while GZ is on cooldown!
        if (heavy_moab_wave && moab_max_frac > 0.38)
            || (has_bfb_or_zomg && moab_max_frac > 0.34)
            || (threat_rbe >= 450 && max_frac > 0.50)
        {
            if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 == 4 && p.towers[ai].ability_cooldown > 5.0) {
                let gz_sell = p.towers[ai].total_invested * cfg.towers.sell_ratio;
                let gz_rebuy = cfg.towers.monkey_ace.base_cost
                    + cfg.towers.monkey_ace.path2_costs.iter().sum::<f32>();
                if p.cash + gz_sell >= gz_rebuy {
                    actions.push(Action::Sell { tower_id: p.towers[ai].id });
                    return;
                } else if !farms.is_empty() && (moab_max_frac > 0.42 || has_bfb_or_zomg) {
                    if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                        actions.push(Action::Sell { tower_id: p.towers[fi].id });
                        return;
                    }
                }
            }
        }
        // Signature Pro BTDB1 DFA SMFC Sell-and-Rebuy Micro (0s initial cd -> ~$612 net cost to instantly reset SMFC!)
        if has_moab && !smfc_active && (moab_max_frac > 0.18 || has_bfb_or_zomg) {
            if let Some(&smfc_idx) = darts.iter().find(|&&di| p.towers[di].path2 == 4 && p.towers[di].ability_cooldown > 3.0) {
                let smfc_tower = &p.towers[smfc_idx];
                let has_spare_trip = darts.iter().any(|&di| di != smfc_idx && p.towers[di].path2 == 3);
                let sell_val = smfc_tower.total_invested * cfg.towers.sell_ratio;
                let smfc_upgrade_cost = cfg.towers.dart_monkey.path2_costs[3];
                if has_spare_trip {
                    if p.cash + sell_val >= smfc_upgrade_cost {
                        actions.push(Action::Sell { tower_id: smfc_tower.id });
                        return;
                    } else if !farms.is_empty() && !heavy_moab_wave {
                        // Sell cheapest farm first so cash + SMFC sellback immediately covers rebuy
                        if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                }
            }
        }

        // 2. Reactive Red Hot Spikes & Tower Boost (v8: conserve Spikes R1-R9; NEVER die holding unused TB!)
        let has_goal_spikes = p.spike_piles.iter().any(|s| s.dist > map.ai_path.total_length * 0.78);
        let need_spikes = if state.round <= 9 {
            max_frac > 0.72 && ((p.lives <= 80 && threat_rbe >= 15) || threat_rbe >= 55)
        } else {
            max_frac > 0.68 && (threat_rbe >= 25 || (has_lead && max_frac > 0.74) || (p.lives <= 50 && threat_rbe >= 8))
        };
        if state.pregame_remaining_s <= 0.0
            && need_spikes
            && !has_goal_spikes
            && p.spikes_left > 0
            && p.spikes_cooldown_s <= 0.0
        {
            actions.push(Action::PlaceSpikes { track_frac: 0.94 });
        }

        let need_tb = (opp_bb && sent_rbe >= 20 && max_sent_frac > 0.22)
            || (max_frac > 0.48 && threat_rbe >= 40)
            || (max_frac > 0.35 && (threat_rbe >= 75 || p.bloons.len() >= 45))
            || (p.lives <= 55 && max_frac > 0.42 && threat_rbe >= 15)
            || (has_moab && moab_max_frac > 0.28);
        if state.pregame_remaining_s <= 0.0
            && need_tb
            && p.tower_boosts_left > 0
            && p.tower_boost_cooldown_s <= 0.0
        {
            actions.push(Action::TowerBoost);
        }

        // Collect mature banks / BIAs
        for &fi in farms {
            let f = &p.towers[fi];
            if f.is_bank() && f.bank_balance >= f.bank_capacity(&cfg.towers) * 0.90 {
                actions.push(Action::CollectBank { tower_id: f.id });
            }
        }

        // 3. Opening 0-3 Triple Dart on prime W-peak inner (Z12: hits both W legs!)
        if darts.is_empty() {
            if p.cash >= cfg.towers.dart_monkey.base_cost {
                if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, 242.0, 434.0) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
            }
            return;
        }
        let n_trip_darts = darts.iter().filter(|&&di| p.towers[di].path2 >= 3).count();
        let n_camo_trips = darts.iter().filter(|&&di| p.towers[di].path2 >= 3 && p.towers[di].path1 >= 2).count();
        let n_juggs = darts.iter().filter(|&&di| p.towers[di].path1 >= 4).count();
        let has_jugg = n_juggs > 0;
        let has_smfc = darts.iter().any(|&di| p.towers[di].path2 >= 4);
        let has_ods = aces.iter().any(|&ai| p.towers[ai].path2 >= 3);
        let has_spectre = aces.iter().any(|&ai| p.towers[ai].path1 >= 4);

        // Upgrade opening Dart to 0-3 Triple Darts immediately on R1/R2
        if n_trip_darts == 0 {
            let d0 = &p.towers[darts[0]];
            if let Some(cost) = d0.upgrade_cost(1, &cfg.towers) {
                if p.cash >= cost {
                    actions.push(Action::Upgrade { tower_id: d0.id, path: 1 });
                }
            }
            return;
        }

        // Helper: emergency sell cheapest Banana Farm when threatened & short on cash
        let sell_cheapest_farm = |actions: &mut Vec<Action>| -> bool {
            if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                true
            } else {
                false
            }
        };

        // 4. Reactive early/mid rush defense (v8: crisp R4-R10 Triple Dart scaling without panic-selling Plantations at 100+ HP!)
        let is_oldschool = cfg.towers.boosts.starting_tower_boosts == 0;
        let panic_sell = p.lives <= 65 && max_frac > 0.65 && threat_rbe >= 35;
        let desired_trips = if state.round >= 10 && (sent_rbe >= 100 || heavy_rush || p.lives <= 90) {
            5
        } else if state.round >= 6 && (sent_rbe >= 35 || heavy_rush || p.lives < 128) {
            4
        } else if state.round >= 8 || (state.round >= 5 && (sent_rbe >= 15 || under_rush || p.lives < 142)) {
            3
        } else if state.round >= 4 || sent_rbe >= 8 || under_rush || p.lives < 146 {
            2
        } else {
            1
        };

        if n_trip_darts < desired_trips {
            // Upgrade an existing non-jugg dart to 0-3 first, or place a new one
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 < 3 && p.towers[di].path1 <= 2) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                        return;
                    } else if (imminent_leak || panic_sell) && n_trip_darts < desired_trips && sell_cheapest_farm(actions) {
                        return;
                    }
                }
                if under_rush || heavy_rush || is_oldschool || sent_rbe >= 4 || state.round >= 4 || p.lives < 146 {
                    return;
                }
            } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                let spots = [
                    (124.0, 525.0), (102.0, 432.0), (268.0, 474.0),
                    (136.0, 286.0), (238.0, 316.0), (348.0, 384.0),
                ];
                let start = n_trip_darts.saturating_sub(1) % spots.len();
                for k in 0..spots.len() {
                    let (px, py) = spots[(start + k) % spots.len()];
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, px, py) {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
            } else if (imminent_leak || panic_sell) && n_trip_darts < desired_trips && sell_cheapest_farm(actions) {
                return;
            }
            if heavy_rush || under_rush || sent_rbe >= 15 || (is_oldschool && sent_rbe >= 8) {
                return;
            }
        }

        // 5. Juggernaut (4-0) by R9-R10 for Leads + 2nd Juggernaut on R13+ (v6: Strong vs Leads so Leads NEVER slip past!)
        // Dynamically toggle Juggernaut targeting: Strong whenever Leads are present, else Last down the straightaway!
        for &di in darts {
            let d = &p.towers[di];
            if d.path1 >= 3 {
                let want_mode = if has_lead { TargetMode::Strong } else { TargetMode::Last };
                if d.target_mode != want_mode {
                    actions.push(Action::SetTarget { tower_id: d.id, mode: want_mode });
                }
            }
        }
        let desired_juggs = if !has_moab && state.round >= 13 && (heavy_rush || threat_rbe >= 120 || p.bloons.len() >= 35) {
            3
        } else if !has_moab
            && ((state.round >= 11 && (has_lead || sent_rbe >= 55 || heavy_rush))
                || (state.round >= 12 && (farms.len() >= 2 || p.cash >= 2400.0)))
        {
            2
        } else if state.round >= 9 || has_lead {
            1
        } else {
            0
        };
        if !has_moab && n_juggs < desired_juggs {
            let jugg_cand = darts.iter().map(|&di| &p.towers[di]).find(|d| d.path2 <= 2 && d.path1 < 4);
            if let Some(d) = jugg_cand {
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 0 });
                        let want_mode = if has_lead { TargetMode::Strong } else { TargetMode::Last };
                        if d.target_mode != want_mode {
                            actions.push(Action::SetTarget { tower_id: d.id, mode: want_mode });
                        }
                        return;
                    } else if !has_jugg && ((has_lead && max_frac > 0.62 && p.lives <= 75) || imminent_leak || panic_sell) {
                        if sell_cheapest_farm(actions) {
                            return;
                        }
                    }
                }
                // Strictly save for required 1st Juggernaut (or 2nd/3rd under heavy rush / Lead spam)
                if !has_jugg || (n_juggs < 2 && (has_lead || heavy_rush)) || (heavy_rush && p.lives <= 85) {
                    return;
                }
            } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                let j_spots = [(124.0, 525.0), (242.0, 434.0), (348.0, 384.0), (340.0, 112.0)];
                let j_start = n_juggs % j_spots.len();
                for k in 0..j_spots.len() {
                    let (jx, jy) = j_spots[(j_start + k) % j_spots.len()];
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, jx, jy) {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
            } else if !has_jugg && ((has_lead && max_frac > 0.68 && p.lives <= 70) || imminent_leak) && sell_cheapest_farm(actions) {
                return;
            }
        }

        // 6. R11+ Camo Detection (upgrade 1 Trip Dart on R11, 2 on R12+ so R12 Camo Leads/Whites never leak!)
        let desired_camo = if state.round >= 12 || has_camo {
            2
        } else if state.round >= 11 {
            1
        } else {
            0
        };
        if n_camo_trips < desired_camo {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 >= 3 && p.towers[di].path1 < 2) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 0 });
                        return;
                    } else if has_camo && n_camo_trips == 0 && sell_cheapest_farm(actions) {
                        return;
                    }
                }
                if has_camo || state.round >= 12 || n_camo_trips == 0 {
                    return;
                }
            }
        }

        // 7. v6 Authentic Pro R18-R24 MOAB/BFB/ZOMG Defense:
        //    - Multi-MOAB wave (n_moabs >= 2 or BFB/ZOMG): PRIORITY #1 is 2-4 / 0-4 Ground Zero nuke (400 dmg wipes ALL MOABs!)
        //    - Single R18 MOAB (or when too poor for GZ): 2-4 SMFC (0s cd) + 7 Fan Club Darts
        let has_gz = aces.iter().any(|&ai| p.towers[ai].path2 == 4);
        let farm_sell_total: f32 = farms
            .iter()
            .map(|&fi| p.towers[fi].total_invested * cfg.towers.sell_ratio)
            .sum();

        if heavy_moab_wave && !has_gz {
            // Compute exact remaining cost to reach x-4 Ground Zero on our best eligible Ace (or fresh 0-4 Ace)
            let best_ace = aces
                .iter()
                .copied()
                .filter(|&ai| p.towers[ai].path2 < 4 && p.towers[ai].path1 <= 2)
                .max_by_key(|&ai| p.towers[ai].path2);
            let remaining_gz_cost: f32 = if let Some(ai) = best_ace {
                let a = &p.towers[ai];
                (a.path2 as usize..4)
                    .map(|t| cfg.towers.monkey_ace.path2_costs[t])
                    .sum()
            } else {
                cfg.towers.monkey_ace.base_cost
                    + cfg.towers.monkey_ace.path2_costs.iter().sum::<f32>()
            };
            if p.cash + farm_sell_total >= remaining_gz_cost {
                if let Some(ai) = best_ace {
                    let a = &p.towers[ai];
                    if let Some(cost) = a.upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: a.id, path: 1 });
                            return;
                        } else if sell_cheapest_farm(actions) {
                            return;
                        }
                    }
                } else if p.cash >= cfg.towers.monkey_ace.base_cost {
                    let ace_spots = [(200.0, 240.0), (435.0, 465.0), (135.0, 145.0), (430.0, 120.0)];
                    for &(ax, ay) in &ace_spots {
                        if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, ax, ay) {
                            actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                            return;
                        }
                    }
                } else if sell_cheapest_farm(actions) {
                    return;
                }
                return;
            }
        }

        if has_moab && !has_smfc {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 3) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                        return;
                    } else if !farms.is_empty() {
                        // Sell cheapest farm to IMMEDIATELY afford 2-4 SMFC (0s cd -> wipes R18 MOAB rush!)
                        if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                }
            } else if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 < 3 && p.towers[di].path1 <= 2) {
                // Upgrade a base dart toward 0-3 so we always have a Trip Dart ready to become SMFC!
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                        return;
                    } else if !farms.is_empty() && sell_cheapest_farm(actions) {
                        return;
                    }
                }
            }
            // Never spend cash on ODS/farms while a MOAB is alive and we don't have SMFC/GZ online!
            return;
        }

        // Pre-place full 7 Fan Club Dart Monkeys (exact BTDB1 v6.23 smfc_max_targets = 7!) on R16+ on high-coverage spots
        let fan_darts = darts.iter().filter(|&&di| p.towers[di].path1 < 3).count();
        if state.round >= 16 && fan_darts < 7 && p.cash >= cfg.towers.dart_monkey.base_cost + 400.0 {
            let fan_spots = [
                (294.0, 256.0), (238.0, 316.0), (348.0, 384.0), (358.0, 260.0),
                (268.0, 474.0), (344.0, 190.0), (170.0, 454.0), (354.0, 520.0),
            ];
            let f_start = fan_darts % fan_spots.len();
            for k in 0..fan_spots.len() {
                let (px, py) = fan_spots[(f_start + k) % fan_spots.len()];
                if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, px, py) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
        }

        // On R17+, always maintain at least 2 spare x-3 Trip Darts (besides SMFC) so SMFC sell-and-rebuy never runs dry!
        let n_spare_trips = darts.iter().filter(|&&di| p.towers[di].path2 == 3).count();
        if state.round >= 17 && n_spare_trips < 2 && p.cash >= 600.0 {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 < 3 && p.towers[di].path1 <= 2) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 1 });
                        return;
                    }
                }
            }
        }

        // R17+ Pre-buy 2-4 SMFC if rich so R18 MOABs never force farm selling
        if state.round >= 17 && !has_smfc && p.cash >= 8000.0 {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 3) {
                actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                return;
            }
        }

        // R13+ reactive 2-3 Operation: Dart Storm Ace under midgame rush, or R17+ standard scaling
        let n_republics_plus = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 3).count();
        let want_ods = !has_ods
            && ((state.round >= 13 && (heavy_rush || threat_rbe >= 110 || p.bloons.len() >= 35))
                || (state.round >= 17 && (has_smfc || n_republics_plus >= 2 || p.cash >= 4500.0)));
        if want_ods {
            if aces.is_empty() {
                if p.cash >= cfg.towers.monkey_ace.base_cost {
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, 200.0, 240.0) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            } else {
                let a0 = &p.towers[aces[0]];
                if a0.flight_path != AceFlightPath::FigureInfinite && a0.ace_path_cd_s <= 0.0 && p.ace_path_toggle_cd_s <= 0.0 {
                    actions.push(Action::SetAcePath { tower_id: a0.id, path: AceFlightPath::FigureInfinite });
                }
                let path = if a0.path1 < 2 { 0 } else { 1 };
                if let Some(cost) = a0.upgrade_cost(path, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: a0.id, path });
                        return;
                    }
                }
            }
        }

        // R19+ Ground Zero (2-4 Ace) + 4-2 Spectre
        if state.round >= 19 {
            if !has_gz && (heavy_moab_wave || p.cash >= 17500.0 || n_republics_plus >= 3) {
                if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 < 4 && p.towers[ai].path1 <= 2) {
                    let a = &p.towers[ai];
                    if let Some(cost) = a.upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: a.id, path: 1 });
                            return;
                        } else if heavy_moab_wave && !farms.is_empty() {
                            if let Some(&fi) = farms.iter().min_by(|&&x, &&y| p.towers[x].total_invested.total_cmp(&p.towers[y].total_invested)) {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                return;
                            }
                        }
                    }
                } else if p.cash >= cfg.towers.monkey_ace.base_cost {
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, 435.0, 465.0) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            }
            if !has_spectre && farms.len() >= 3 && has_gz {
                if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 <= 2 && p.towers[ai].path1 < 4) {
                    let a = &p.towers[ai];
                    if let Some(cost) = a.upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: a.id, path: 0 });
                            return;
                        }
                    }
                } else if aces.len() < 2 && p.cash >= cfg.towers.monkey_ace.base_cost + 2000.0 {
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, 135.0, 145.0) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            }
        }

        // Compute opp R20+ all-in sellout status BEFORE Section 8 so we immediately counter-kill instead of hoarding farms!
        let opp_aces = opp.towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce).count();
        let opp_def_value: f32 = opp
            .towers
            .iter()
            .filter(|t| t.kind != TowerKind::BananaFarm)
            .map(|t| t.total_invested)
            .sum();
        let opp_sold_out_r20 = state.round >= 20
            && !heavy_moab_wave
            && (opp_aces == 0 || opp_def_value < 7500.0);

        // 8. PRO BANANA FARM MACRO:
        //    Phase A: Strictly finish each 2-0 Plantation ($420/rnd) before buying the next farm up to 4 Plantations!
        //    Phase B: Starting R11+, upgrade 2-0 Plantations -> 3-0 Republics ($900/rnd) BEFORE buying 5th/6th farms!
        //    Phase C: R16+, scale into 4-0 / 4-2 BRFs ($3,600-$5,400/rnd) while keeping R19-R20 GZ money liquid!
        if !under_rush && !heavy_rush && !has_moab && !opp_sold_out_r20 {
            let farm_slots = [
                (74.0, 82.0), (144.0, 82.0), (214.0, 82.0),
                (74.0, 148.0), (144.0, 148.0), (214.0, 148.0),
            ];
            // Keep liquid GZ/SMFC buffer on R17+ so R18-R20 rushes never catch us broke!
            let r17_reserve = if state.round >= 19 && !has_gz {
                if has_ods { 6000.0 } else { 9000.0 }
            } else if state.round >= 17 && !has_smfc {
                2800.0
            } else {
                0.0
            };

            // Step 8a: Strictly upgrade any 0-0 / 1-0 Farm to 2-0 Plantation first!
            for &fi in farms {
                let f = &p.towers[fi];
                if f.path1 < 2 {
                    if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost + r17_reserve {
                            actions.push(Action::Upgrade { tower_id: f.id, path: 0 });
                        }
                        // Return even if cash < cost so we NEVER place another 0-0 farm before finishing 2-0 Plantation!
                        return;
                    }
                }
            }
            // Step 8b: Build up to 4 Plantations first (3 before R8)
            let core_farms = if state.round >= 8 { 4 } else { 3 };
            if farms.len() < core_farms && p.cash >= cfg.towers.banana_farm.base_cost + r17_reserve {
                for &(fx, fy) in &farm_slots {
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, fx, fy) {
                        actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                        return;
                    }
                }
            }
            // Step 8c: Upgrade core 2-0 Plantations -> 3-0 Republics ($900/rnd) starting R11+!
            if state.round >= 11 {
                for &fi in farms {
                    let f = &p.towers[fi];
                    if f.path1 == 2 {
                        if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                            if p.cash >= cost + r17_reserve {
                                actions.push(Action::Upgrade { tower_id: f.id, path: 0 });
                                return;
                            }
                            // Wait for Republic upgrade on R12+ once we have 4 Plantations rather than buying a 5th 0-0
                            if farms.len() >= 4 && n_republics_plus < 3 {
                                return;
                            }
                        }
                    }
                }
            }
            // Step 8d: Expand to 5-6 farms once we have 3+ Republics
            let max_farms = if state.round >= 14 { 6 } else { 5 };
            if farms.len() < max_farms && n_republics_plus >= 3 && p.cash >= cfg.towers.banana_farm.base_cost + r17_reserve {
                for &(fx, fy) in &farm_slots {
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, fx, fy) {
                        actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                        return;
                    }
                }
            }
            // Step 8e: Upgrade 3-0 Republics -> 4-0 BRF ($3,600/rnd) -> 4-2 BRF ($5,400/rnd) on R16+
            // (On R19-R20 without GZ yet, keep GZ cash liquid unless cash >= $26,000!)
            if state.round >= 16 && (state.round <= 18 || has_gz || p.cash >= 26000.0) {
                for &fi in farms {
                    let f = &p.towers[fi];
                    if f.path1 == 3 {
                        if let Some(cost) = f.upgrade_cost(0, &cfg.towers) {
                            if p.cash >= cost + r17_reserve {
                                actions.push(Action::Upgrade { tower_id: f.id, path: 0 });
                                return;
                            }
                        }
                    } else if f.path1 == 4 && f.path2 < 2 {
                        if let Some(cost) = f.upgrade_cost(1, &cfg.towers) {
                            if p.cash >= cost + r17_reserve {
                                actions.push(Action::Upgrade { tower_id: f.id, path: 1 });
                                return;
                            }
                        }
                    }
                }
            }
        }

        // 9. Pro Farm-Backed Punish Rushes + Instant All-In Counter-Kill (R20+ when opp sells Aces!)
        if state.pregame_remaining_s <= 0.0
            && state.round >= 12
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_has_camo = opp.towers.iter().any(|t| t.detects_camo());
            let opp_farms = opp.towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
            let bs = &cfg.bot_sends;
            let send_opt: Option<(Option<usize>, f32, bool)> = if !opp_has_camo {
                if state.round >= 13 && p.cash >= 2400.0 {
                    Some((bs.camo_regrow_rainbows, 0.0, true))
                } else if p.cash >= 400.0 {
                    Some((bs.camo_leads, 0.0, true))
                } else {
                    None
                }
            } else if opp_sold_out_r20 {
                // Opponent sold their defense for an R20 all-in and we survived it -> INSTANT COUNTER-KILL!
                if state.round >= 22 && p.cash >= 8000.0 {
                    Some((bs.zomg, 0.0, true))
                } else if state.round >= 21 && p.cash >= 6000.0 {
                    Some((bs.fc_bfb.or(bs.bfb), 0.0, true))
                } else if p.cash >= 4500.0 {
                    Some((bs.bfb, 0.0, true))
                } else if p.cash >= 2400.0 {
                    Some((bs.fc_moab.or(bs.moab), 0.0, true))
                } else {
                    None
                }
            } else {
                match state.round {
                    // v8: Real BTDB1 Farm-backed R13-R17 Bloon-Boosted Camo Regrow Rainbow punish vs farmless opponents!
                    13..=17 if (opp_farms == 0 && (p.cash >= 2200.0 || (farms.len() >= 2 && p.cash >= 1800.0))) || p.cash >= 4500.0 => {
                        Some((bs.camo_regrow_rainbows, if opp_farms == 0 && p.lives >= 85 && !heavy_rush { 500.0 } else { 1600.0 }, true))
                    }
                    // R18-R19: Punish farm-less opponents with Bloon-Boosted MOAB / FC-MOAB pressure once defense is set!
                    18 if (opp_farms == 0 && (has_smfc || farms.len() >= 3) && p.cash >= 3600.0) || p.cash >= 5200.0 => {
                        Some((bs.moab, 2000.0, true))
                    }
                    19 if (opp_farms == 0 && (has_smfc || farms.len() >= 3) && p.cash >= 4200.0) || p.cash >= 5500.0 => {
                        Some((bs.fc_moab.or(bs.moab), 2000.0, true))
                    }
                    // R20-R21: Farm-backed Bloon-Boosted BFB / FC-BFB punish!
                    20 if (opp_farms == 0 && p.cash >= 5500.0) || p.cash >= 7000.0 => {
                        Some((bs.bfb, 1200.0, true))
                    }
                    21 if (opp_farms == 0 && p.cash >= 6500.0) || p.cash >= 8000.0 => {
                        Some((bs.fc_bfb.or(bs.bfb), 1200.0, true))
                    }
                    22..=23 if p.cash >= 9500.0 => Some((bs.zomg, 1500.0, true)),
                    24.. if p.cash >= 11500.0 => Some((bs.fc_zomg, 1500.0, true)),
                    _ => None,
                }
            };
            if let Some((Some(send_idx), reserve, want_bb)) = send_opt {
                let spec = &cfg.sends[send_idx];
                if spec.is_available(state.round)
                    && p.send_cooldowns[send_idx] <= 0.0
                    && p.cash >= spec.cost + reserve
                {
                    if want_bb && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0 {
                        actions.push(Action::BloonBoost);
                    }
                    actions.push(Action::SendBloon { send_idx });
                }
            } else if opp_sold_out_r20 && (has_gz || has_smfc) && !farms.is_empty() && p.cash < 4500.0 {
                // Sell 1 farm to fund immediate lethal BFB / FC-MOAB counter-kill into opp's sold-out defense!
                if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                    actions.push(Action::Sell { tower_id: p.towers[fi].id });
                }
            }
        }
    }
}

impl Bot for ProFarmBot {
    fn name(&self) -> &str {
        "DFA-ProFarmBot"
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

/// Finds the nearest valid Offside placement spot to `(pref_x, pref_y)` for `kind`.
/// Uses an exact expanding-ring search on the 2D `rl_grid`, preserving identical tie-breaking
/// to a full row-major scan while checking ~50x fewer points when `(pref_x, pref_y)` is occupied.
pub fn find_best_spot(
    state: &MatchState,
    player_idx: usize,
    kind: TowerKind,
    pref_x: f32,
    pref_y: f32,
) -> Option<(f32, f32)> {
    let p = &state.players[player_idx];
    let map = &state.map;
    let cfg = &state.config;
    if p.can_place_tower(kind, pref_x, pref_y, map, cfg) {
        return Some((pref_x, pref_y));
    }
    let r = crate::tower::Tower::footprint_radius(kind, &cfg.towers);
    let gw = map.rl_grid_w;
    let gh = map.rl_grid_h;
    if gw == 0 || gh == 0 || gw * gh != map.rl_grid_points.len() {
        return None;
    }

    let step = map.rl_grid_step;
    let cx = (((pref_x - map.min_x) * map.inv_rl_grid_step).round() as isize)
        .clamp(0, gw as isize - 1);
    let cy = (((pref_y - map.min_y) * map.inv_rl_grid_step).round() as isize)
        .clamp(0, gh as isize - 1);
    let max_ring = cx
        .max(gw as isize - 1 - cx)
        .max(cy)
        .max(gh as isize - 1 - cy);

    let mut best: Option<(f32, f32, f32, usize)> = None;

    let check_cell = |gx: isize, gy: isize, best: &mut Option<(f32, f32, f32, usize)>| {
        let idx = (gy as usize) * gw + (gx as usize);
        let [x, y] = map.rl_grid_points[idx];
        let dx = x - pref_x;
        let dy = y - pref_y;
        let d2 = dx * dx + dy * dy;
        if let Some((_, _, best_d2, best_idx)) = *best {
            if d2 > best_d2 || (d2 == best_d2 && idx >= best_idx) {
                return;
            }
        }
        if !map.can_place_grid_point_static(idx, r) {
            return;
        }
        for other in &p.towers {
            let min_dist = r + other.my_footprint(&cfg.towers);
            let tdx = x - other.x;
            let tdy = y - other.y;
            if tdx * tdx + tdy * tdy < min_dist * min_dist {
                return;
            }
        }
        *best = Some((x, y, d2, idx));
    };

    for ring in 0..=max_ring {
        if let Some((_, _, best_d2, _)) = best {
            // Conservative lower bound on distance from (pref_x, pref_y) to any cell on `ring`
            let min_d = ((ring as f32 - 1.0).max(0.0)) * step;
            if min_d * min_d > best_d2 {
                break;
            }
        }
        if ring == 0 {
            check_cell(cx, cy, &mut best);
            continue;
        }
        let x0 = (cx - ring).max(0);
        let x1 = (cx + ring).min(gw as isize - 1);

        if cy - ring >= 0 {
            let gy = cy - ring;
            for gx in x0..=x1 {
                check_cell(gx, gy, &mut best);
            }
        }
        if cy + ring < gh as isize {
            let gy = cy + ring;
            for gx in x0..=x1 {
                check_cell(gx, gy, &mut best);
            }
        }
        let inner_y0 = (cy - ring + 1).max(0);
        let inner_y1 = (cy + ring - 1).min(gh as isize - 1);
        if cx - ring >= 0 {
            let gx = cx - ring;
            for gy in inner_y0..=inner_y1 {
                check_cell(gx, gy, &mut best);
            }
        }
        if cx + ring < gw as isize {
            let gx = cx + ring;
            for gy in inner_y0..=inner_y1 {
                check_cell(gx, gy, &mut best);
            }
        }
    }

    best.map(|(x, y, _, _)| (x, y))
}
