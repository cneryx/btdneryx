use crate::action::Action;
use crate::config::BloonKind;
use crate::placement_oracle::V5OracleCandidates;
use crate::state::MatchState;
use crate::tower::{AceFlightPath, TargetMode, TowerKind};

pub trait Bot {
    fn name(&self) -> &str;
    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action>;
}

/// Chooses `PlaceSpikes` (sent_path) vs `PlaceSpikesAi` (ai_path) based on whether the furthest
/// threat on `player_idx`'s side is opponent-sent (`is_sent`) or natural AI (`!is_sent`).
#[inline]
fn place_spikes_for_furthest_threat(state: &MatchState, player_idx: usize, track_frac: f32) -> Action {
    if state.map.same_paths {
        return Action::PlaceSpikes { track_frac };
    }
    let p = &state.players[player_idx];
    let mut best_frac = -1.0_f32;
    let mut best_is_sent = true;
    for b in &p.bloons {
        let len = state.map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0);
        let frac = b.dist / len;
        if frac > best_frac {
            best_frac = frac;
            best_is_sent = b.is_sent;
        }
    }
    if best_is_sent {
        Action::PlaceSpikes { track_frac }
    } else {
        Action::PlaceSpikesAi { track_frac }
    }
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
                _ => {}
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
        let has_goal_spikes = p.spike_piles.iter().any(|s| s.dist > map.sent_path.total_length * 0.75);
        if state.pregame_remaining_s <= 0.0
            && max_frac > 0.76
            && threat_rbe >= 12
            && !has_goal_spikes
            && p.spikes_left > 0
            && p.spikes_cooldown_s <= 0.0
        {
            actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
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
            if a0.flight_path != AceFlightPath::FigureInfinite && a0.ace_path_cd_s <= 0.0 {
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
                _ => {}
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
        let mut has_regrow = false;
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
            if b.regrow {
                has_regrow = true;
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
        if has_moab || threat_rbe >= 140 || (has_regrow && sent_rbe >= 140 && max_frac > 0.25) || (p.lives <= 60 && threat_rbe >= 60) {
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
                    if d.path2 == 4
                        && d.ability_cooldown <= 0.0
                        && (moab_max_frac > 0.10
                            || threat_rbe >= 140
                            || (has_regrow && sent_rbe >= 140 && max_frac > 0.25)
                            || p.lives <= 60)
                    {
                        actions.push(Action::ActivateAbility { tower_id: d.id });
                        return;
                    }
                }
            }
        }
        // Real BTDB1 Ground Zero buy-nuke-sell micro on R20+ if multi-MOAB/BFB/ZOMG or post-MOAB Ceramic flood hits while GZ is on cooldown!
        if (heavy_moab_wave && moab_max_frac > 0.38)
            || (has_bfb_or_zomg && moab_max_frac > 0.34)
            || (threat_rbe >= 450 && max_frac > 0.22)
        {
            if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 == 4 && p.towers[ai].ability_cooldown > 5.0) {
                let gz_sell = p.towers[ai].total_invested * cfg.towers.sell_ratio;
                let gz_rebuy = cfg.towers.monkey_ace.base_cost
                    + cfg.towers.monkey_ace.path2_costs.iter().sum::<f32>();
                if p.cash + gz_sell >= gz_rebuy {
                    actions.push(Action::Sell { tower_id: p.towers[ai].id });
                    return;
                } else if !farms.is_empty()
                    && (moab_max_frac > 0.42 || has_bfb_or_zomg || (threat_rbe >= 450 && max_frac > 0.22))
                {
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
        let has_goal_spikes = p.spike_piles.iter().any(|s| s.dist > map.sent_path.total_length * 0.78);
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
            actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
        }

        // v9: Preserve TowerBoosts on R1-R9 against light SpacedPinks/Blacks at high HP so we ALWAYS bring 2-3 TBs to R10-R13,
        // while NEVER dying at R5-R9 holding unused TowerBoosts!
        let need_tb = if state.round <= 9 {
            (opp_bb && sent_rbe >= 30 && max_sent_frac > 0.30)
                || (max_frac > 0.58 && threat_rbe >= 60 && p.lives <= 115)
                || (p.lives <= 105 && max_frac > 0.55 && sent_rbe >= 20)
                || (p.lives <= 75 && max_frac > 0.45 && threat_rbe >= 8)
        } else {
            // v10: Don't get TB-baited at frac=0.25 on R10-R12 Spaced Leads/CamoLeads when Juggernaut can hold!
            // Save Tower Boost for genuine late-track leaks (frac > 0.64) or R13+ Bloon-Boosted Zebra/Rainbow all-outs!
            (opp_bb && state.round >= 13 && sent_rbe >= 60 && max_sent_frac > 0.32 && (!has_lead || p.towers.iter().any(|t| t.pops_lead())))
                || (opp_bb && state.round < 13 && sent_rbe >= 40 && max_sent_frac > 0.62 && (!has_lead || p.towers.iter().any(|t| t.pops_lead())))
                || (has_lead && max_frac > 0.68 && p.towers.iter().any(|t| t.pops_lead()))
                || (max_frac > 0.56 && threat_rbe >= 95 && (!has_lead || p.towers.iter().any(|t| t.pops_lead())))
                || (state.round >= 13 && max_frac > 0.42 && (threat_rbe >= 130 || p.bloons.len() >= 55))
                || (p.lives <= 65 && max_frac > 0.52 && threat_rbe >= 20)
                || (has_moab && moab_max_frac > 0.28)
        };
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

        // 2.5. Authentic Pro BTDB1 Mid-Game Counter-Rush:
        // If the opponent sells down their defense on R11-R19 (e.g., sell-all R11-R13 all-in) or lacks R12+ camo,
        // IMMEDIATELY counter-rush with Bloon Boost so they die before their rush reaches our exit!
        if state.pregame_remaining_s <= 0.0
            && state.round >= 11
            && state.round <= 19
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_def_val: f32 = opp
                .towers
                .iter()
                .filter(|t| t.kind != TowerKind::BananaFarm)
                .map(|t| t.total_invested)
                .sum();
            let opp_has_camo_now = opp.towers.iter().any(|t| t.detects_camo());
            let opp_thin_def = opp_def_val < if state.round >= 13 { 4500.0 } else { 3600.0 };
            let opp_no_camo_r12 = state.round >= 12 && !opp_has_camo_now;
            if opp_thin_def || opp_no_camo_r12 {
                let bs = &cfg.bot_sends;
                let avail = |opt: Option<usize>| -> Option<usize> {
                    let idx = opt?;
                    let spec = &cfg.sends[idx];
                    if spec.is_available(state.round) && p.send_cooldowns[idx] <= 0.0 {
                        Some(idx)
                    } else {
                        None
                    }
                };
                let pick = if opp_no_camo_r12 {
                    avail(bs.camo_regrow_rainbows)
                        .or_else(|| avail(bs.camo_leads))
                        .or_else(|| avail(bs.regrow_rainbows))
                } else if state.round >= 13 {
                    avail(bs.regrow_rainbows)
                        .or_else(|| avail(bs.grouped_zebras))
                        .or_else(|| avail(bs.grouped_blacks))
                } else if state.round == 12 {
                    avail(bs.grouped_blacks).or_else(|| avail(bs.grouped_whites))
                } else {
                    avail(bs.grouped_whites).or_else(|| avail(bs.grouped_pinks))
                };
                if let Some(send_idx) = pick {
                    let cost = cfg.sends[send_idx].cost;
                    if p.cash >= cost {
                        if p.bloon_boosts_left > 0
                            && p.bloon_boost_cooldown_s <= 0.0
                            && p.bloon_boost_active_s <= 0.0
                        {
                            actions.push(Action::BloonBoost);
                        }
                        actions.push(Action::SendBloon { send_idx });
                        return;
                    } else if opp_thin_def && !farms.is_empty() && p.lives >= 60 {
                        if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                }
            }
        }

        // 3. Opening 0-3 Triple Dart on prime W-peak inner (Offside) or best dual-path coverage zone (all other maps!)
        if darts.is_empty() {
            if p.cash >= cfg.towers.dart_monkey.base_cost {
                let spot = if map.slug == "offside" && p.can_place_tower(TowerKind::DartMonkey, 242.0, 434.0, map, cfg) {
                    Some((242.0, 434.0))
                } else {
                    pick_best_coverage_zone(state, player_idx, TowerKind::DartMonkey, 0)
                };
                if let Some((x, y)) = spot {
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

        let is_multilane = !map.same_paths || map.num_ai_lanes() > 1;
        // On split-path / 2-lane maps (A-Game, Indoor Pools, Ink Blot, Zen Garden, Hydro Dam),
        // cover BOTH lanes immediately (Dart #1 -> 0-1 -> Dart #2 on uncovered lane) BEFORE finishing 0-3 or Farm #1!
        if is_multilane && darts.len() < 2 && p.towers[darts[0]].path2 >= 1 {
            if p.cash >= cfg.towers.dart_monkey.base_cost {
                if let Some((x, y)) = pick_best_coverage_zone(state, player_idx, TowerKind::DartMonkey, 0) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
            }
            return;
        }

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

        // 3.5. v9 Immediate R10..R17 Lethal Punish BEFORE Defense/Farm `return;` branches!
        // Never let saving $1,900 for Juggernaut #2 or Farms block spending $160/$198 to kill a 0-Lead/0-Camo opponent!
        // (Only fires once we have our 1st Juggernaut OR no Leads on our own side yet; never starves Juggernaut #1.)
        if state.pregame_remaining_s <= 0.0
            && state.round >= 10
            && state.round <= 17
            && !imminent_leak
            && !has_moab
            && (has_jugg || (!has_lead && state.round >= 10 && p.cash >= 360.0))
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_lead_cnt = opp.towers.iter().filter(|t| t.pops_lead()).count();
            let opp_has_camo = opp.towers.iter().any(|t| t.detects_camo());
            let bs = &cfg.bot_sends;
            let lethal_opt: Option<(Option<usize>, bool)> = if state.round >= 12 && !opp_has_camo {
                if state.round >= 13 && has_jugg && p.cash >= 2600.0 {
                    Some((bs.camo_regrow_rainbows, true))
                } else if p.cash >= 198.0 {
                    Some((bs.camo_leads, true))
                } else {
                    None
                }
            } else if opp_lead_cnt == 0 && p.cash >= 160.0 {
                // Opponent has ZERO Lead popping on R10+ -> immediately punish with SpacedLeads (+ BloonBoost)!
                let want_bb = opp.incoming_sends.len() >= 1;
                Some((bs.spaced_leads, want_bb))
            } else {
                None
            };
            if let Some((Some(send_idx), want_bb)) = lethal_opt {
                let spec = &cfg.sends[send_idx];
                if spec.is_available(state.round)
                    && p.send_cooldowns[send_idx] <= 0.0
                    && p.cash >= spec.cost
                {
                    if want_bb && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0 {
                        actions.push(Action::BloonBoost);
                    }
                    actions.push(Action::SendBloon { send_idx });
                }
            }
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

        // 4. Reactive early/mid rush defense (v9: crisp R4-R10 Triple Dart scaling + short/multilane map safety!)
        let is_oldschool = cfg.towers.boosts.starting_tower_boosts == 0;
        let short_or_split = is_multilane || map.ai_rbs(map.effective_red_speed(cfg.bloons.red_speed_px_per_s)) < 13.5;
        let panic_sell = p.lives <= 65 && max_frac > 0.65 && threat_rbe >= 35;
        let desired_trips = if state.round >= 10 && (sent_rbe >= 95 || heavy_rush || p.lives <= 80) {
            // v10: Cap at 4 Trip Darts until 2nd Juggernaut is online so we never dump $2,500 into 6 Trip Darts
            // (which causes Regrow Farms & starves Juggernaut #2 / SMFC on R11-R13!).
            if n_juggs >= 2 && p.cash >= 1400.0 { 5 } else { 4 }
        } else if state.round >= 8 && (heavy_rush || sent_rbe >= 85 || p.lives < 85 || (short_or_split && sent_rbe >= 35)) {
            4
        } else if state.round >= 8
            || (state.round >= 6 && (heavy_rush || sent_rbe >= 55 || (opp_bb && sent_rbe >= 25) || p.lives < 100 || short_or_split))
            || (state.round >= 4 && short_or_split && (sent_rbe >= 15 || under_rush || p.lives < 130))
        {
            3
        } else if (state.round >= 4 && (farms.len() >= 1 || sent_rbe >= 25 || opp_bb || p.lives < 118))
            || is_multilane
            || (opp_bb && sent_rbe >= 15)
            || sent_rbe >= 35
            || p.lives < 115
        {
            2
        } else {
            1
        };

        let need_emergency_gz = (heavy_moab_wave || (state.round >= 18 && threat_rbe >= 450))
            && !aces.iter().any(|&ai| p.towers[ai].path2 == 4);

        if !has_moab && !need_emergency_gz && n_trip_darts < desired_trips {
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
                if map.slug == "offside" {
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
                } else if let Some((x, y)) = pick_best_coverage_zone(state, player_idx, TowerKind::DartMonkey, 0) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            } else if (imminent_leak || panic_sell) && n_trip_darts < desired_trips && sell_cheapest_farm(actions) {
                return;
            }
            if heavy_rush || under_rush || sent_rbe >= 15 || (is_oldschool && sent_rbe >= 8) {
                return;
            }
        }

        // 4.5. R11+ Camo Detection (v10: only upgrade ALL Trip Darts when Camo is actually present or Jugg #2 is online;
        // otherwise cap preemptive Camo at 2 Trip Darts so Jugg #2 finishes BEFORE R11-R13 rushes!)
        let desired_camo = if has_camo {
            n_trip_darts.max(3)
        } else if state.round >= 12 {
            if n_juggs >= 2 { n_trip_darts.max(3) } else { 2 }
        } else if state.round >= 11 && (!has_lead || n_juggs >= 2) {
            2
        } else {
            0
        };
        if !need_emergency_gz && (has_jugg || has_camo) && n_camo_trips < desired_camo {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 >= 3 && p.towers[di].path1 < 2) {
                let d = &p.towers[di];
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 0 });
                        return;
                    } else if has_camo && (n_camo_trips < 2 || imminent_leak) && sell_cheapest_farm(actions) {
                        return;
                    }
                }
                if has_camo || state.round >= 12 || n_camo_trips == 0 {
                    return;
                }
            }
        }

        // 5. Juggernaut (4-0) by R9-R10 for Leads + 2nd/3rd Juggernaut on R10-R13 rushes!
        // v11: When Leads are on track, put ALL 4-0 Juggernauts (and 3-0 Spults if no 4-0 exists)
        // on Strong so swap_remove slot order can NEVER leave a 4-0 Juggernaut stuck on Last shooting AI Reds!
        let mut jugg_seen = 0usize;
        for &di in darts {
            let d = &p.towers[di];
            if d.path1 >= 3 {
                let want_mode = if has_lead && (d.path1 >= 4 || n_juggs == 0 || jugg_seen == 0) {
                    TargetMode::Strong
                } else {
                    TargetMode::Last
                };
                jugg_seen += 1;
                if d.target_mode != want_mode {
                    actions.push(Action::SetTarget { tower_id: d.id, mode: want_mode });
                }
            }
        }
        let desired_juggs = if !has_moab
            && state.round >= 12
            && (heavy_rush || threat_rbe >= 130 || (has_regrow && sent_rbe >= 120) || p.bloons.len() >= 35)
        {
            3
        } else if !has_moab
            && ((state.round >= 10 && (heavy_rush || threat_rbe >= 75 || (has_lead && sent_rbe >= 45)))
                || (state.round >= 11 && (has_lead || sent_rbe >= 55))
                || (state.round >= 12 && (has_camo || farms.len() >= 2 || p.cash >= 2400.0)))
        {
            2
        } else if state.round >= 9 || has_lead {
            1
        } else {
            0
        };
        if !has_moab && !need_emergency_gz && n_juggs < desired_juggs {
            let jugg_cand = darts.iter().map(|&di| &p.towers[di]).find(|d| d.path2 <= 2 && d.path1 < 4);
            if let Some(d) = jugg_cand {
                if let Some(cost) = d.upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d.id, path: 0 });
                        let want_mode = if has_lead && n_juggs == 0 { TargetMode::Strong } else { TargetMode::Last };
                        if d.target_mode != want_mode {
                            actions.push(Action::SetTarget { tower_id: d.id, mode: want_mode });
                        }
                        return;
                    } else if (!has_jugg && (has_lead || imminent_leak || panic_sell))
                        || (n_juggs < 2 && ((has_lead && max_frac > 0.42) || (heavy_rush && max_frac > 0.40) || imminent_leak || panic_sell))
                        || (n_juggs < 3 && state.round >= 12 && (heavy_rush || (has_regrow && sent_rbe >= 120) || threat_rbe >= 130) && max_frac > 0.42)
                    {
                        // v10: IMMEDIATELY sell cheapest Farm when Leads or R11-R13 Zebra/Rainbow rushes
                        // threaten before Jugg #1/#2/#3 finishes — never die holding unsold Farms + half-built Spult!
                        if sell_cheapest_farm(actions) {
                            return;
                        }
                    }
                }
                // Strictly save for required 1st/2nd/3rd Juggernaut under rush
                if !has_jugg || (n_juggs < 2 && (has_lead || heavy_rush)) || (n_juggs < 3 && state.round >= 12 && (heavy_rush || has_regrow)) {
                    return;
                }
            } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                // v9: Place Juggernaut #1 at an earlier straightaway (frac ~0.45-0.65) generalized across all maps!
                let map_pts: [(f32, f32); 4] = if map.slug == "offside" {
                    [(348.0, 384.0), (242.0, 434.0), (268.0, 474.0), (124.0, 525.0)]
                } else {
                    let len = map.ai_path.total_length.max(1.0);
                    let p0 = map.ai_path.sample_pos(len * 0.45);
                    let p1 = map.ai_path.sample_pos(len * 0.58);
                    let p2 = map.ai_path.sample_pos(len * 0.35);
                    let p3 = map.ai_path.sample_pos(len * 0.68);
                    [p0, p1, p2, p3]
                };
                let j_start = n_juggs % map_pts.len();
                for k in 0..map_pts.len() {
                    let (jx, jy) = map_pts[(j_start + k) % map_pts.len()];
                    if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::DartMonkey, jx, jy) {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
            } else if !has_jugg && (has_lead || imminent_leak) && sell_cheapest_farm(actions) {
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
        if !need_emergency_gz && n_camo_trips < desired_camo {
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

        if (heavy_moab_wave || (state.round >= 18 && threat_rbe >= 450)) && !has_gz {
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
                    const OFFSIDE_ACE_SPOTS: [(f32, f32); 4] = [
                        (200.0, 240.0), (435.0, 465.0), (135.0, 145.0), (430.0, 120.0),
                    ];
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &OFFSIDE_ACE_SPOTS) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                } else if sell_cheapest_farm(actions) {
                    return;
                }
                return;
            }
        }

        // v10: Also allow authentic Pro BTDB1 emergency 2-4 SMFC on R13+ massive All-Out Regrow Rainbow / Ceramic rushes
        // when Tower Boost is not active (or threat is critical even under active TB!) and selling Farms + cash covers the $8,000 SMFC upgrade (0s initial cooldown)!
        let emergency_r13_smfc = state.round >= 13
            && (p.tower_boost_active_s <= 0.0 || max_frac > 0.42 || threat_rbe >= 300 || p.lives <= 80)
            && (threat_rbe >= 220 || (has_regrow && sent_rbe >= 180))
            && max_frac > 0.28
            && (p.cash + farm_sell_total >= cfg.towers.dart_monkey.path2_costs[3]);
        if (has_moab || emergency_r13_smfc) && !has_smfc {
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
            const OFFSIDE_FAN_SPOTS: [(f32, f32); 8] = [
                (294.0, 256.0), (238.0, 316.0), (348.0, 384.0), (358.0, 260.0),
                (268.0, 474.0), (344.0, 190.0), (170.0, 454.0), (354.0, 520.0),
            ];
            if let Some((x, y)) = pick_offside_or_spatial_dart_spot(
                state,
                player_idx,
                &OFFSIDE_FAN_SPOTS,
                fan_darts,
                false,
                24.0,
            ) {
                actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                return;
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
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &[(200.0, 240.0)]) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            } else {
                let a0 = &p.towers[aces[0]];
                if a0.flight_path != AceFlightPath::FigureInfinite && a0.ace_path_cd_s <= 0.0 {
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
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &[(435.0, 465.0)]) {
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
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &[(135.0, 145.0)]) {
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
        //    v10: Keep greed-farming through harmless R4-R9 eco sends (`under_rush`) when HP is healthy (>= 105)
        //    and bloons aren't deep on the track (`max_frac <= 0.62`) — just like real pro BTDB1 DFA!
        if !heavy_rush && !has_moab && !opp_sold_out_r20 && !(under_rush && (p.lives < 105 || max_frac > 0.62)) {
            let place_farm = |actions: &mut Vec<Action>| -> bool {
                if map.slug == "offside" {
                    let farm_slots = [
                        (74.0, 82.0), (144.0, 82.0), (214.0, 82.0),
                        (74.0, 148.0), (144.0, 148.0), (214.0, 148.0),
                    ];
                    for &(fx, fy) in &farm_slots {
                        if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, fx, fy) {
                            actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                            return true;
                        }
                    }
                } else {
                    for (si, &[fx, fy]) in map.tactical_zones.farm_slots.iter().enumerate() {
                        if !map.tactical_zones.farm_valid[si] {
                            continue;
                        }
                        if let Some((x, y)) = find_best_spot(state, player_idx, TowerKind::BananaFarm, fx, fy) {
                            actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                            return true;
                        }
                    }
                }
                false
            };
            // v9: Reserve $1,000 on R8 if we don't have Juggernaut yet so 4-0 Juggernaut ($1,900) is ALWAYS ready BEFORE R10 Leads!
            let r17_reserve = if state.round >= 19 && !has_gz {
                if has_ods { 6000.0 } else { 9000.0 }
            } else if state.round >= 17 && !has_smfc {
                2800.0
            } else if state.round >= 8 && !has_jugg && farms.len() >= 1 {
                1000.0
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
                if place_farm(actions) {
                    return;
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
                if place_farm(actions) {
                    return;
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

/// Authentic BTDB1 "Farm, Defend Tight, Sell Farms & All-Out" DFA opponent.
///
/// Plays rock-solid `ProFarmBot` defense + Banana Farm macro until its trigger round
/// (rotating across R13 Regrow Rainbows, R15 Deeper-Farmed Rainbows/Camo, and R18 MOAB/Ceram All-Outs),
/// then keeps its defensive towers alive while selling all Banana Farms to fund a massive,
/// Bloon-Boosted kill wave. Once the war chest is spent, it hands control back to `ProFarmBot`
/// defense so an opponent who survives the All-Out cleanly punishes the farm sacrifice.
pub struct FarmAllOutBot {
    inner: ProFarmBot,
    seed: u64,
    match_counter: u64,
    pub trigger_round: u32,
    allout_started: bool,
    allout_done: bool,
    last_decision_tick: u64,
}

impl FarmAllOutBot {
    pub fn new() -> Self {
        Self::new_with_seed(0)
    }

    pub fn new_with_seed(seed: u64) -> Self {
        let mut s = Self {
            inner: ProFarmBot::new(),
            seed,
            match_counter: 0,
            trigger_round: 13,
            allout_started: false,
            allout_done: false,
            last_decision_tick: 0,
        };
        s.pick_trigger_round();
        s
    }

    #[inline]
    fn pick_trigger_round(&mut self) {
        let h = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(self.match_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        self.trigger_round = match (h ^ (h >> 17)) & 3 {
            0 | 1 => 13, // 50%: classic BTDB1 R13 Regrow Rainbow / Camo Regrow Rainbow All-Out!
            2 => 15,     // 25%: greedier R15 deeper-farmed Regrow Rainbow / Camo All-Out!
            _ => 18,     // 25%: R18 Sell-Farms MOAB + Fast-Cooldown Ceramic + Rainbow All-Out!
        };
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.match_counter = self.match_counter.wrapping_add(1);
        self.allout_started = false;
        self.allout_done = false;
        self.last_decision_tick = 0;
        self.pick_trigger_round();
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();

        // Phase 1 (before trigger) or Phase 3 (post-allout): standard ProFarmBot defense & macro
        if self.allout_done || state.pregame_remaining_s > 0.0 || state.round < self.trigger_round {
            self.inner.decide_into(state, player_idx, actions);
            return;
        }

        // Wait briefly into the trigger round so round-start bunches drop before selling farms
        if !self.allout_started && state.round_elapsed_s < 1.2 {
            self.inner.decide_into(state, player_idx, actions);
            return;
        }

        let cadence = ((crate::TICK_HZ / 10.0).round() as u64).max(1);
        if state.tick.saturating_sub(self.last_decision_tick) < cadence {
            return;
        }
        self.last_decision_tick = state.tick;

        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let cfg = &state.config;
        let map = &state.map;

        // Collect farms & check emergency defensive threats (keep ALL defensive towers alive!)
        let mut farm_ids = [0u32; 16];
        let mut n_farms = 0usize;
        let mut ready_gz = None;
        let mut ready_smfc = None;
        for t in &p.towers {
            match t.kind {
                TowerKind::BananaFarm => {
                    if n_farms < 16 {
                        farm_ids[n_farms] = t.id;
                        n_farms += 1;
                    }
                }
                TowerKind::MonkeyAce if t.path2 == 4 && t.ability_cooldown <= 0.0 => {
                    ready_gz = Some(t.id);
                }
                TowerKind::DartMonkey if t.path2 == 4 && t.ability_cooldown <= 0.0 => {
                    ready_smfc = Some(t.id);
                }
                _ => {}
            }
        }

        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let mut max_frac = 0.0_f32;
        let mut threat_rbe = 0i32;
        let mut has_moab = false;
        for b in &p.bloons {
            let inv_len = if map.same_paths || !b.is_sent { inv_ai_len } else { inv_sent_len };
            let frac = b.dist * inv_len;
            if frac > max_frac {
                max_frac = frac;
            }
            let k = b.kind as usize;
            if frac > 0.35 {
                threat_rbe += cfg.bloons.rbe[k];
            }
            if cfg.bloons.is_moab[k] {
                has_moab = true;
            }
        }

        // Defend against opponent counter-rushes without sacrificing our all-out
        if let Some(id) = ready_gz {
            if (has_moab && max_frac > 0.45) || (threat_rbe >= 220 && max_frac > 0.45) {
                actions.push(Action::ActivateAbility { tower_id: id });
            }
        } else if let Some(id) = ready_smfc {
            if (has_moab && max_frac > 0.35) || (threat_rbe >= 180 && max_frac > 0.45) {
                actions.push(Action::ActivateAbility { tower_id: id });
            }
        }
        if p.tower_boosts_left > 0
            && p.tower_boost_cooldown_s <= 0.0
            && p.tower_boost_active_s <= 0.0
            && ((max_frac > 0.55 && threat_rbe >= 75) || (has_moab && max_frac > 0.40))
        {
            actions.push(Action::TowerBoost);
        }
        if p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0 && max_frac > 0.80 && threat_rbe >= 15 {
            actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
        }

        // Only launch the all-out if we actually have Farms to sell (or substantial cash in drills)
        if !self.allout_started {
            if n_farms == 0 && p.cash < 2400.0 {
                self.inner.decide_into(state, player_idx, actions);
                return;
            }
            self.allout_started = true;
        }

        // Sell ALL Banana Farms to build a full instant war chest (keeping all Darts & Aces!)
        let mut eff_cash = p.cash;
        if n_farms > 0 {
            let fid = farm_ids[n_farms - 1];
            if let Some(ft) = p.towers.iter().find(|t| t.id == fid) {
                eff_cash += ft.sell_value(&cfg.towers);
            }
            actions.push(Action::Sell { tower_id: fid });
        }

        // Unleash Bloon-Boosted kill wave!
        let bs = &cfg.bot_sends;
        let opp_camo_count = opp
            .towers
            .iter()
            .filter(|t| t.kind != TowerKind::BananaFarm && t.detects_camo())
            .count();

        let pick_send = |round: u32, cash: f32| -> Option<usize> {
            let avail = |opt: Option<usize>| -> Option<usize> {
                let idx = opt?;
                let spec = &cfg.sends[idx];
                if spec.is_available(round) && p.send_cooldowns[idx] <= 0.0 && cash >= spec.cost {
                    Some(idx)
                } else {
                    None
                }
            };
            if round >= 20 {
                avail(bs.fc_bfb)
                    .or_else(|| avail(bs.bfb))
                    .or_else(|| avail(bs.fc_moab))
                    .or_else(|| avail(bs.fc_ceramic))
                    .or_else(|| avail(bs.regrow_rainbows))
            } else if round >= 18 {
                avail(bs.moab)
                    .or_else(|| avail(bs.fc_ceramic))
                    .or_else(|| if opp_camo_count <= 1 { avail(bs.camo_regrow_rainbows) } else { None })
                    .or_else(|| avail(bs.regrow_rainbows))
                    .or_else(|| avail(bs.grouped_zebras))
            } else {
                // R13-R17 iconic BTDB1 Sell-Farms All-Out:
                // Camo Regrow Rainbows if opponent has <=1 camo tower; otherwise pure Regrow Rainbows
                // (2.2x more Rainbows per dollar!) + Grouped Zebras tail to overwhelm pierce!
                if opp_camo_count <= 1 {
                    avail(bs.camo_regrow_rainbows)
                        .or_else(|| avail(bs.regrow_rainbows))
                        .or_else(|| avail(bs.grouped_zebras))
                } else {
                    avail(bs.regrow_rainbows).or_else(|| avail(bs.grouped_zebras))
                }
            }
        };

        if opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE {
            if let Some(send_idx) = pick_send(state.round, eff_cash) {
                if p.bloon_boosts_left > 0
                    && p.bloon_boost_cooldown_s <= 0.0
                    && p.bloon_boost_active_s <= 0.0
                {
                    actions.push(Action::BloonBoost);
                }
                actions.push(Action::SendBloon { send_idx });
            }
        }

        // Once all farms are sold and war chest is spent, return to defensive ProFarmBot play
        if n_farms == 0 && p.cash < 500.0 {
            self.allout_done = true;
        }
    }
}

impl Default for FarmAllOutBot {
    fn default() -> Self {
        Self::new()
    }
}

impl Bot for FarmAllOutBot {
    fn name(&self) -> &str {
        "DFA-FarmAllOutBot"
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

/// Picks the best unrestricted `SpatialGrid` placement cell for `GreedyExploiterBot`:
///   - `prefer_straight == false`: maximizes close-range track coverage + base range coverage (`cov55 + 0.6*cov132`),
///     naturally finding tight U-turn pinch spots like Offside `(339, 459)` & `(175, 455)` on ANY map!
///   - `prefer_straight == true`: maximizes Juggernaut straightaway alignment (`straight + 0.4*cov132`).
///   - Enforces `min_sep_px` from existing friendly Dart Monkeys so darts cover complementary track legs.
fn pick_spatial_dart_spot(
    state: &MatchState,
    player_idx: usize,
    prefer_straight: bool,
    min_sep_px: f32,
) -> Option<(f32, f32)> {
    let map = &state.map;
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let sg = &map.spatial_grid;
    let live = sg.compute_coarse_masks(&p.towers, &cfg.towers);
    let dmask = &live.coarse[0];
    let sep2 = min_sep_px * min_sep_px;

    let mut best_pos: Option<(f32, f32)> = None;
    let mut best_score = f32::NEG_INFINITY;
    for w in 0..crate::map::SPATIAL_WORDS {
        let mut bits = dmask[w];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let idx = (w << 6) + tz;
            bits &= bits - 1;
            if idx >= crate::map::SPATIAL_CELLS {
                break;
            }
            let f = sg.cell_feats[idx];
            let mut score = if prefer_straight {
                f[6] * 1.4 + f[5] * 0.45 + f[4] * 0.15
            } else {
                f[4] * 1.35 + f[5] * 0.70 + f[7] * 0.20
            };
            if f[8] > 0.12 && f[8] < 0.85 {
                score += 0.12;
            }
            // Fast upper-bound prune before computing fine mask!
            if score <= best_score {
                continue;
            }
            let fbits = sg.fine_mask_for_cell(0, idx, &p.towers, &cfg.towers);
            if fbits == 0 {
                continue;
            }
            let sub = fbits.trailing_zeros() as usize;
            let [ax, ay] = sg.cell_sub_to_xy(idx, sub);
            if min_sep_px > 0.0 {
                let too_close = p.towers.iter().any(|t| {
                    t.kind == TowerKind::DartMonkey && {
                        let dx = ax - t.x;
                        let dy = ay - t.y;
                        dx * dx + dy * dy < sep2
                    }
                });
                if too_close {
                    score -= 1.5;
                }
            }
            if score > best_score {
                best_score = score;
                best_pos = Some((ax, ay));
            }
        }
    }
    best_pos
}

/// Picks the tightest open corner legal `SpatialGrid` Banana Farm pixel (exact 2px packing!).
fn pick_spatial_farm_spot(state: &MatchState, player_idx: usize) -> Option<(f32, f32)> {
    let map = &state.map;
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let sg = &map.spatial_grid;
    let live = sg.compute_coarse_masks(&p.towers, &cfg.towers);
    let cmask = &live.coarse[1];

    let mut best_pos: Option<(f32, f32)> = None;
    let mut best_score = f32::NEG_INFINITY;
    for w in 0..crate::map::SPATIAL_WORDS {
        let mut bits = cmask[w];
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let idx = (w << 6) + tz;
            bits &= bits - 1;
            if idx >= crate::map::SPATIAL_CELLS {
                break;
            }
            let f = sg.cell_feats[idx];
            // Upper-bound prune (edge_bonus <= 0.4) before computing fine mask!
            let base_score = f[3] * 1.2 + f[9] * 0.6 - f[5] * 0.5;
            if base_score + 0.41 <= best_score {
                continue;
            }
            let fbits = sg.fine_mask_for_cell(1, idx, &p.towers, &cfg.towers);
            if fbits == 0 {
                continue;
            }
            // Pick closest corner sub-pixel for ultra-tight Farm packing!
            let sub = fbits.trailing_zeros() as usize;
            let [ax, ay] = sg.cell_sub_to_xy(idx, sub);
            let edge_bonus = ((ax / map.width - 0.5).abs() + (ay / map.height - 0.5).abs()) * 0.4;
            let score = base_score + edge_bonus;
            if score > best_score {
                best_score = score;
                best_pos = Some((ax, ay));
            }
        }
    }
    best_pos
}

/// Picks a high-coverage map-agnostic Monkey Ace spot from `tactical_zones` / `SpatialGrid`.
fn pick_spatial_ace_spot(state: &MatchState, player_idx: usize) -> Option<(f32, f32)> {
    let map = &state.map;
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let tz = &map.tactical_zones;
    for i in 0..crate::map::NUM_ACE_ZONES {
        if tz.ace_valid[i] {
            let [x, y] = tz.ace_zones[i];
            if p.can_place_tower(TowerKind::MonkeyAce, x, y, map, cfg) {
                return Some((x, y));
            }
        }
    }
    let sg = &map.spatial_grid;
    let live = sg.compute_coarse_masks(&p.towers, &cfg.towers);
    let amask = &live.coarse[2];
    let mut best_pos: Option<(f32, f32)> = None;
    let mut best_score = f32::NEG_INFINITY;
    for w in 0..crate::map::SPATIAL_WORDS {
        let mut bits = amask[w];
        while bits != 0 {
            let tz_i = bits.trailing_zeros() as usize;
            let idx = (w << 6) + tz_i;
            bits &= bits - 1;
            if idx >= crate::map::SPATIAL_CELLS {
                break;
            }
            let f = sg.cell_feats[idx];
            let score = f[5] + 0.5 * f[4] - 0.3 * f[3];
            if score <= best_score {
                continue;
            }
            let fbits = sg.fine_mask_for_cell(2, idx, &p.towers, &cfg.towers);
            if fbits == 0 {
                continue;
            }
            let sub = fbits.trailing_zeros() as usize;
            let [ax, ay] = sg.cell_sub_to_xy(idx, sub);
            best_score = score;
            best_pos = Some((ax, ay));
        }
    }
    best_pos.or_else(|| {
        find_best_spot(
            state,
            player_idx,
            TowerKind::MonkeyAce,
            0.5 * map.width,
            0.5 * map.height,
        )
    })
}

/// Guards hardcoded Offside Monkey Ace coordinates with `map.slug == "offside"` and falls back
/// to map-agnostic `pick_spatial_ace_spot` on all non-Offside maps.
fn pick_offside_or_spatial_ace_spot(
    state: &MatchState,
    player_idx: usize,
    offside_pts: &[(f32, f32)],
) -> Option<(f32, f32)> {
    if state.map.slug == "offside" {
        for &(ax, ay) in offside_pts {
            if let Some(pos) = find_best_spot(state, player_idx, TowerKind::MonkeyAce, ax, ay) {
                return Some(pos);
            }
        }
    }
    pick_spatial_ace_spot(state, player_idx)
}

/// Guards hardcoded Offside Dart Monkey coordinates with `map.slug == "offside"` and falls back
/// to map-agnostic `pick_spatial_dart_spot` on all non-Offside maps.
fn pick_offside_or_spatial_dart_spot(
    state: &MatchState,
    player_idx: usize,
    offside_pts: &[(f32, f32)],
    start_idx: usize,
    prefer_straight: bool,
    min_sep_px: f32,
) -> Option<(f32, f32)> {
    if state.map.slug == "offside" && !offside_pts.is_empty() {
        let s = start_idx % offside_pts.len();
        for k in 0..offside_pts.len() {
            let (dx, dy) = offside_pts[(s + k) % offside_pts.len()];
            if let Some(pos) = find_best_spot(state, player_idx, TowerKind::DartMonkey, dx, dy) {
                return Some(pos);
            }
        }
    }
    pick_spatial_dart_spot(state, player_idx, prefer_straight, min_sep_px)
}

/// Ultra-Greedy Minimum-Cost Exploiter Bot (Mode 19, calibrated for authentic BTDB1 v6.24 hitboxes):
///   - R1-R2: 1x Dart (0-1) on tightest U-turn -> IMMEDIATE Banana Farm #1 ($1,100) before 0-3!
///   - R3-R6: Defends strictly with <= 2x 0-3 Triple Darts (1 First + 1 Strong) while snowballing
///     2-4x 2-0 Plantations (accepting minor harmless leaks to maximize farm compound growth).
///   - R7-R10: Transitions cleanly into straightaway 4-0 Juggernaut + Republics WITHOUT selling Farms.
///   - R11-R20+: Sells ONLY Banana Farms (preserving full defense + SMFC/GZ backup!) to unleash
///     seed-varied Bloon-Boosted kill waves (R11 Leads/Whites, R13/R15 Regrow Rainbows, R18 MOAB+Ceram, R20 BFB).
pub struct GreedyExploiterBot {
    inner: FarmAllOutBot,
    last_decision_tick: u64,
}

impl GreedyExploiterBot {
    pub fn new() -> Self {
        Self::new_with_seed(0)
    }

    pub fn new_with_seed(seed: u64) -> Self {
        Self {
            inner: FarmAllOutBot::new_with_seed(seed.wrapping_add(0x517C_C1B7)),
            last_decision_tick: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.last_decision_tick = 0;
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();

        // From R9 onward (or once we already have 3+ Plantations / Juggernaut), hand off to FarmAllOutBot
        // which builds Juggernauts, Camo, Republics/Factory, defends R13-R25+ with SMFC/GZ, and sells ONLY Farms to rush!
        if state.round >= 9 {
            self.inner.decide_into(state, player_idx, actions);
            return;
        }

        let cadence = ((crate::TICK_HZ / 10.0).round() as u64).max(1);
        if state.tick.saturating_sub(self.last_decision_tick) < cadence {
            return;
        }
        self.last_decision_tick = state.tick;

        let p = &state.players[player_idx];
        let cfg = &state.config;
        let map = &state.map;

        let mut darts = [0usize; 16];
        let mut n_darts = 0usize;
        let mut farms = [0usize; 16];
        let mut n_farms = 0usize;
        for (i, t) in p.towers.iter().enumerate() {
            match t.kind {
                TowerKind::DartMonkey if n_darts < 16 => {
                    darts[n_darts] = i;
                    n_darts += 1;
                }
                TowerKind::BananaFarm if n_farms < 16 => {
                    farms[n_farms] = i;
                    n_farms += 1;
                }
                _ => {}
            }
        }
        let darts = &darts[..n_darts];
        let farms = &farms[..n_farms];

        // Scan incoming pressure
        let inv_ai = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent = if map.same_paths { inv_ai } else { 1.0 / map.sent_path.total_length.max(1.0) };
        let mut max_frac = 0.0_f32;
        let mut sent_rbe = 0i32;
        let mut threat_rbe = 0i32;
        for b in &p.bloons {
            let inv_l = if map.same_paths || !b.is_sent { inv_ai } else { inv_sent };
            let fr = b.dist * inv_l;
            if fr > max_frac { max_frac = fr; }
            let rbe = cfg.bloons.rbe[b.kind as usize];
            if b.is_sent { sent_rbe += rbe; }
            if fr > 0.45 { threat_rbe += rbe; }
        }

        // Emergency spikes / TB only if genuinely threatened (never waste boosts on harmless leaks!)
        if state.pregame_remaining_s <= 0.0 {
            if p.spikes_left > 0
                && p.spikes_cooldown_s <= 0.0
                && max_frac > 0.82
                && ((threat_rbe >= 20 && p.lives <= 105) || threat_rbe >= 50)
            {
                actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
            }
            if p.tower_boosts_left > 0
                && p.tower_boost_cooldown_s <= 0.0
                && p.tower_boost_active_s <= 0.0
                && ((max_frac > 0.55 && threat_rbe >= 60)
                    || (max_frac > 0.48 && sent_rbe >= 85)
                    || (p.lives <= 65 && max_frac > 0.55 && threat_rbe >= 25))
            {
                actions.push(Action::TowerBoost);
            }
        }

        let n_trip = darts.iter().filter(|&&di| p.towers[di].path2 >= 3).count();
        let n_plant = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 2).count();
        let emergency_low_lives = p.lives < 60 && max_frac > 0.55 && threat_rbe >= 30;
        let under_heavy_rush = (state.round >= 7 && (sent_rbe >= 55 || threat_rbe >= 65 || p.lives < 95))
            || (state.round >= 5 && (sent_rbe >= 65 || threat_rbe >= 75 || p.lives < 85));

        // 1. Opening Dart #1 on tightest spatial U-turn/coverage spot!
        if darts.is_empty() {
            if p.cash >= cfg.towers.dart_monkey.base_cost {
                if let Some((x, y)) = pick_spatial_dart_spot(state, player_idx, false, 0.0) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
            }
            return;
        }
        // Upgrade Dart #1 -> 0-1 Sharp Shots on R1/R2 (cheap $140, doubles pierce for clean R1-R2!)
        if p.towers[darts[0]].path2 == 0 && (state.round >= 2 || sent_rbe >= 10) {
            if let Some(cost) = p.towers[darts[0]].upgrade_cost(1, &cfg.towers) {
                if p.cash >= cost {
                    actions.push(Action::Upgrade { tower_id: p.towers[darts[0]].id, path: 1 });
                }
            }
            return;
        }

        // 2. IMMEDIATE R1/R2 Banana Farm #1 ($1,100) BEFORE finishing 0-3 Triple Darts!
        // (Unless opponent is already blasting heavy R2-R3 Grouped Reds / R4 Pinks before Farm #1 drops.)
        if farms.is_empty() && state.round <= 3 && sent_rbe < 35 && p.lives >= 95 {
            if p.cash >= cfg.towers.banana_farm.base_cost {
                if let Some((x, y)) = pick_spatial_farm_spot(state, player_idx) {
                    actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                }
            }
            return;
        }

        // 3. Finish Dart #1 -> 0-3 Triple Darts (handles R2-R4 cleanly on calibrated sim!)
        if n_trip == 0 {
            let d0 = &p.towers[darts[0]];
            if let Some(cost) = d0.upgrade_cost(1, &cfg.towers) {
                if p.cash >= cost {
                    actions.push(Action::Upgrade { tower_id: d0.id, path: 1 });
                }
            }
            return;
        }

        // 4. If Farm #1 exists and is 0-0, upgrade to 1-0 ($400) right away for +50% banana output!
        if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 0) {
            if state.round <= 4 && !emergency_low_lives {
                if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                        return;
                    }
                }
            }
        }

        // 5. Minimal-cost Dart #2 (0-3 Triple Dart toggled to Strong!) ONLY when R4+ Pinks / R5 Greens arrive!
        let need_dart2 = state.round >= 5 || (state.round >= 4 && (sent_rbe >= 15 || p.lives < 125)) || emergency_low_lives;
        if need_dart2 && n_trip < 2 {
            if darts.len() < 2 {
                if p.cash >= cfg.towers.dart_monkey.base_cost {
                    if let Some((x, y)) = pick_spatial_dart_spot(state, player_idx, false, 100.0) {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                }
                return;
            }
            let d1 = &p.towers[darts[1]];
            if d1.path2 < 3 {
                if let Some(cost) = d1.upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: d1.id, path: 1 });
                    }
                }
                if d1.target_mode != TargetMode::Strong && p.target_toggle_cd_s <= 0.0 {
                    actions.push(Action::SetTarget { tower_id: d1.id, mode: TargetMode::Strong });
                }
                return;
            }
        }
        // Keep Dart #2 on Strong so Dart #1 (First) + Dart #2 (Strong) shred R4-R6 Pinks & Blacks!
        if darts.len() >= 2 && p.towers[darts[1]].target_mode != TargetMode::Strong && p.target_toggle_cd_s <= 0.0 {
            actions.push(Action::SetTarget { tower_id: p.towers[darts[1]].id, mode: TargetMode::Strong });
        }

        // 6. R6-R8 transition & anti-rush hardening:
        //    - Normally builds straightaway 3-0 Spike-o-pult once >=2 Plantations or R8.
        //    - If heavily rushed on R6-R8 (e.g., Yellows/Blacks/Bloon-Boost cheese), pauses Farm greed to
        //      upgrade existing Triple Darts -> 1-3/2-3, build 3-0 -> 4-0 Juggernaut, and add a 3rd Triple Dart!
        let has_spult = darts.iter().any(|&di| p.towers[di].path1 >= 3);
        let has_jugg = darts.iter().any(|&di| p.towers[di].path1 >= 4);
        let need_r7_def = (state.round >= 7 && (n_plant >= 2 || sent_rbe >= 45 || p.lives < 105))
            || (state.round >= 8 && !has_spult)
            || emergency_low_lives;
        if need_r7_def && !has_spult {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 <= 2 && p.towers[di].path1 < 3) {
                if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                    }
                }
                return;
            } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                if let Some((x, y)) = pick_spatial_dart_spot(state, player_idx, true, 60.0) {
                    actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
                return;
            }
        }
        if under_heavy_rush {
            // R6-R8 rush response: upgrade Triple Darts -> 1-3/2-3 first (keeps <=2 Darts on R6!)
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 >= 3 && p.towers[di].path1 < 2) {
                if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                    }
                    return;
                }
            }
            if state.round >= 7 {
                // Escalate 3-0 Spike-o-pult -> 4-0 Juggernaut under heavy R7-R8 pressure
                if !has_jugg && (sent_rbe >= 75 || threat_rbe >= 85 || p.lives < 80) {
                    if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 == 3) {
                        if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                            } else if p.lives < 55 && threat_rbe >= 60 {
                                // Sell 1 Farm in a genuine R7-R8 kill attempt to afford Juggernaut immediately
                                if let Some(&fi) = farms.last() {
                                    actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                }
                            }
                            return;
                        }
                    }
                }
                // Otherwise add a 3rd 0-3 Triple Dart on R7-R8 before resuming Farm greed
                if n_trip < 3 && !has_jugg {
                    if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 < 3 && p.towers[di].path2 < 3) {
                        if let Some(cost) = p.towers[di].upgrade_cost(1, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                            }
                        }
                        return;
                    } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                        if let Some((x, y)) = pick_spatial_dart_spot(state, player_idx, false, 80.0) {
                            actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        }
                        return;
                    }
                }
            }
        }

        // 7. GREED FARM SNOWBALL: Upgrade every Farm -> 1-0 -> 2-0 Plantation BEFORE placing the next Farm!
        if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 < 2) {
            if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                if p.cash >= cost {
                    actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                }
            }
            return;
        }
        if farms.len() < 4 {
            if p.cash >= cfg.towers.banana_farm.base_cost {
                if let Some((x, y)) = pick_spatial_farm_spot(state, player_idx) {
                    actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                }
            }
            return;
        }
        // If we already have 4x 2-0 Plantations before R9, upgrade Farm #1 -> 3-0 Republic!
        if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 2) {
            if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                if p.cash >= cost {
                    actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                }
            }
        }
    }
}

impl Default for GreedyExploiterBot {
    fn default() -> Self {
        Self::new()
    }
}

impl Bot for GreedyExploiterBot {
    fn name(&self) -> &str {
        "DFA-GreedyExploiterBot"
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

/// Hall-of-Masters BTDB1 v6.24 DFA Boss (`mode = 21`):
///   - Opens on the true Offside pro middle-arch spot `(252, 332)` + `(268, 338)` (`934px` 2-3 cov!)
///     with fast R1/R2 Farm #1 -> 2-0 Plantations -> 3-0 Republics -> 4-2 BRF Factories.
///   - Immune to fake `0-0` Farm tricks: evaluates opponent's REAL upgraded Farm value (`path1 >= 2`)
///     and actual SMFC / Ground Zero readiness.
///   - Rotates 4 authentic BTDB1 punish profiles per match seed:
///       0: R13-R15 Bloon-Boosted Camo/Regrow Rainbow punish
///       1: R18-R19 Bloon-Boosted MOAB + Fast-Cooldown Ceramic punish
///       2: R20-R21 Bloon-Boosted BFB / FC-BFB punish (crushes `GZ = 0` & `0-0` Farms!)
///       3: R22-R25+ BRF-funded ZOMG + FC-ZOMG flood
///   - Bulletproof R20-R32 defense: 2x Ground Zero Aces + aggressive Ceramic/MOAB GZ sell-and-rebuy!
pub struct GrandmasterDfaBot {
    inner: ProFarmBot,
    seed: u64,
    match_counter: u64,
    style: u8, // 0=R13-15 pressure + BRF, 1=R18-19 MOAB + BRF, 2=R20-21 BFB + BRF, 3=Bank->BIA + ZOMG flood
    last_decision_tick: u64,
    r12_camo_bait_sent: bool,
}

impl GrandmasterDfaBot {
    pub fn new() -> Self {
        Self::new_with_seed(0)
    }

    pub fn new_with_seed(seed: u64) -> Self {
        let mut s = Self {
            inner: ProFarmBot::new(),
            seed,
            match_counter: 0,
            style: 0,
            last_decision_tick: 0,
            r12_camo_bait_sent: false,
        };
        s.pick_style();
        s
    }

    #[inline]
    fn pick_style(&mut self) {
        let h = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(self.match_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        self.style = ((h ^ (h >> 19)) & 3) as u8;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.match_counter = self.match_counter.wrapping_add(1);
        self.last_decision_tick = 0;
        self.r12_camo_bait_sent = false;
        self.pick_style();
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();

        let cadence = ((crate::TICK_HZ / 10.0).round() as u64).max(1);
        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let cfg = &state.config;
        let map = &state.map;

        // Collect towers
        let mut darts = [0usize; 24];
        let mut n_darts = 0usize;
        let mut farms = [0usize; 16];
        let mut n_farms = 0usize;
        let mut aces = [0usize; 16];
        let mut n_aces = 0usize;
        for (i, t) in p.towers.iter().enumerate() {
            match t.kind {
                TowerKind::DartMonkey if n_darts < 24 => { darts[n_darts] = i; n_darts += 1; }
                TowerKind::BananaFarm if n_farms < 16 => { farms[n_farms] = i; n_farms += 1; }
                TowerKind::MonkeyAce if n_aces < 16 => { aces[n_aces] = i; n_aces += 1; }
                _ => {}
            }
        }
        let darts = &darts[..n_darts];
        let farms = &farms[..n_farms];
        let aces = &aces[..n_aces];

        // Scan threats
        let inv_ai = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent = if map.same_paths { inv_ai } else { 1.0 / map.sent_path.total_length.max(1.0) };
        let mut max_frac = 0.0_f32;
        let mut moab_max_frac = 0.0_f32;
        let mut sent_rbe = 0i32;
        let mut threat_rbe = 0i32;
        let mut n_moabs = 0usize;
        let mut has_bfb_or_zomg = false;
        let mut has_lead = false;
        let mut has_camo = false;
        for b in &p.bloons {
            let inv_l = if map.same_paths || !b.is_sent { inv_ai } else { inv_sent };
            let fr = b.dist * inv_l;
            if fr > max_frac { max_frac = fr; }
            let rbe = cfg.bloons.rbe[b.kind as usize];
            if b.is_sent { sent_rbe += rbe; }
            if fr > 0.42 { threat_rbe += rbe; }
            if b.camo { has_camo = true; }
            if matches!(b.kind, BloonKind::Lead) {
                has_lead = true;
            }
            if cfg.bloons.is_moab[b.kind as usize] {
                n_moabs += 1;
                if fr > moab_max_frac { moab_max_frac = fr; }
                if matches!(b.kind, BloonKind::Bfb | BloonKind::Zomg) {
                    has_bfb_or_zomg = true;
                }
            }
        }
        let has_moab = n_moabs > 0;
        let heavy_moab_wave = n_moabs >= 2 || has_bfb_or_zomg;

        // ==================== PHASE 1: R1-R8 PRO MIDDLE-ARCH OPENING & PLANTATION SNOWBALL ====================
        if state.round <= 8 {
            if state.tick.saturating_sub(self.last_decision_tick) < cadence {
                return;
            }
            self.last_decision_tick = state.tick;

            if state.pregame_remaining_s <= 0.0 {
                if p.spikes_left > 0
                    && p.spikes_cooldown_s <= 0.0
                    && max_frac > 0.78
                    && ((threat_rbe >= 15 && p.lives <= 115) || threat_rbe >= 35)
                {
                    actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
                }
                if p.tower_boosts_left > 0
                    && p.tower_boost_cooldown_s <= 0.0
                    && p.tower_boost_active_s <= 0.0
                    && ((max_frac > 0.48 && threat_rbe >= 45)
                        || (max_frac > 0.42 && sent_rbe >= 55)
                        || (p.lives <= 85 && max_frac > 0.48 && threat_rbe >= 20))
                {
                    actions.push(Action::TowerBoost);
                }
            }

            let n_trip = darts.iter().filter(|&&di| p.towers[di].path2 >= 3).count();
            let n_plant = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 2).count();
            let under_heavy_rush = (state.round >= 6 && (sent_rbe >= 35 || threat_rbe >= 45 || p.lives < 115))
                || (state.round >= 4 && (sent_rbe >= 45 || threat_rbe >= 55 || p.lives < 110));

            // 1. Opening Dart #1 on true Offside pro middle-W arch (252, 332) (934px 2-3 cov!)
            if darts.is_empty() {
                if p.cash >= cfg.towers.dart_monkey.base_cost {
                    let spot = if map.slug == "offside" {
                        find_best_spot(state, player_idx, TowerKind::DartMonkey, 252.0, 332.0)
                    } else {
                        pick_spatial_dart_spot(state, player_idx, false, 0.0)
                    };
                    if let Some((x, y)) = spot {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                }
                return;
            }
            if p.towers[darts[0]].path2 == 0 && (state.round >= 2 || sent_rbe >= 10) {
                if let Some(cost) = p.towers[darts[0]].upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[darts[0]].id, path: 1 });
                    }
                }
                return;
            }
            // 2. Immediate R1/R2 Farm #1 ($1,100)
            if farms.is_empty() && state.round <= 3 && sent_rbe < 35 && p.lives >= 95 {
                if p.cash >= cfg.towers.banana_farm.base_cost {
                    if let Some((x, y)) = pick_spatial_farm_spot(state, player_idx) {
                        actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                    }
                }
                return;
            }
            // 3. Finish Dart #1 -> 0-3 Triple Darts -> immediate 2-3 ($210 unlocks full 934px dual-loop W-arch!)
            if n_trip == 0 {
                if let Some(cost) = p.towers[darts[0]].upgrade_cost(1, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[darts[0]].id, path: 1 });
                    }
                }
                return;
            }
            if p.towers[darts[0]].path1 < 2 {
                if let Some(cost) = p.towers[darts[0]].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[darts[0]].id, path: 0 });
                    }
                }
                return;
            }
            // 4. Upgrade Farm #1 -> 1-0 immediately
            if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 0) {
                if state.round <= 4 && !under_heavy_rush {
                    if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                            return;
                        }
                    }
                }
            }
            // 5. Dart #2 separated >=100px from Dart #1 at (313, 406) -> 0-3 (Strong) BEFORE R4 Pinks/Blues arrive!
            // Keep Dart #2 at 0-3 until R11 camo so we don't burn $210/dart during R4-R8 Farm snowball!
            let need_dart2 = state.round >= 3 || sent_rbe >= 12 || p.lives < 140 || under_heavy_rush;
            if need_dart2 && n_trip < 2 {
                if darts.len() < 2 {
                    if p.cash >= cfg.towers.dart_monkey.base_cost {
                        let spot = if map.slug == "offside" {
                            find_best_spot(state, player_idx, TowerKind::DartMonkey, 313.0, 406.0)
                                .or_else(|| pick_spatial_dart_spot(state, player_idx, false, 100.0))
                        } else {
                            pick_spatial_dart_spot(state, player_idx, false, 100.0)
                        };
                        if let Some((x, y)) = spot {
                            actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        }
                    }
                    return;
                }
                let d1 = &p.towers[darts[1]];
                if d1.path2 < 3 {
                    if let Some(cost) = d1.upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: d1.id, path: 1 });
                        }
                    }
                    if d1.target_mode != TargetMode::Strong && p.target_toggle_cd_s <= 0.0 {
                        actions.push(Action::SetTarget { tower_id: d1.id, mode: TargetMode::Strong });
                    }
                    return;
                }
            }
            if darts.len() >= 2 && p.towers[darts[1]].target_mode != TargetMode::Strong && p.target_toggle_cd_s <= 0.0 {
                actions.push(Action::SetTarget { tower_id: p.towers[darts[1]].id, mode: TargetMode::Strong });
            }
            // Dynamic Dart #1 targeting (guide 01:50-02:35): Strong vs early layered sends when safe, snap to First if leaking!
            if !darts.is_empty() && p.towers[darts[0]].path2 >= 3 && p.target_toggle_cd_s <= 0.0 {
                let want_mode = if sent_rbe >= 12 && max_frac < 0.62 && p.lives >= 125 {
                    TargetMode::Strong
                } else {
                    TargetMode::First
                };
                if p.towers[darts[0]].target_mode != want_mode {
                    actions.push(Action::SetTarget { tower_id: p.towers[darts[0]].id, mode: want_mode });
                }
            }
            // 5b. Lock in 2-0 Plantation #1 BEFORE Dart #3 unless actively rushed on R4-R5!
            if n_plant == 0 && !under_heavy_rush && sent_rbe < 20 && p.lives >= 125 {
                if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 < 2) {
                    if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                        }
                        return;
                    }
                }
            }
            // 5c. Dart #3 (Exit Cleanup at (102, 432) -> 0-3): built when rushed on R4-R5 or automatically on R6!
            let need_dart3 = (state.round >= 4 && (sent_rbe >= 16 || threat_rbe >= 24 || p.lives < 130))
                || state.round >= 6;
            if need_dart3 && n_trip < 3 {
                if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 <= 2 && p.towers[di].path2 < 3) {
                    if let Some(cost) = p.towers[di].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                        }
                    }
                    return;
                } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                    let spot = if map.slug == "offside" {
                        find_best_spot(state, player_idx, TowerKind::DartMonkey, 102.0, 432.0)
                            .or_else(|| pick_spatial_dart_spot(state, player_idx, false, 80.0))
                    } else {
                        pick_spatial_dart_spot(state, player_idx, false, 80.0)
                    };
                    if let Some((x, y)) = spot {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                    return;
                }
            }
            // 6. R8 (or R7 if rushed) straightaway Spike-o-pult at (348, 384) -> Juggernaut
            let has_spult = darts.iter().any(|&di| p.towers[di].path1 >= 3);
            let has_jugg = darts.iter().any(|&di| p.towers[di].path1 >= 4);
            let need_spult = (state.round >= 7 && under_heavy_rush) || (state.round >= 8 && n_plant >= 1);
            if need_spult && !has_spult {
                if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 <= 2 && p.towers[di].path1 < 3) {
                    if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                            if p.towers[di].path1 == 2 && p.towers[di].target_mode != TargetMode::Last && p.target_toggle_cd_s <= 0.0 {
                                actions.push(Action::SetTarget { tower_id: p.towers[di].id, mode: TargetMode::Last });
                            }
                        }
                    }
                    return;
                } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                    let spot = if map.slug == "offside" {
                        find_best_spot(state, player_idx, TowerKind::DartMonkey, 348.0, 384.0)
                            .or_else(|| pick_spatial_dart_spot(state, player_idx, true, 60.0))
                    } else {
                        pick_spatial_dart_spot(state, player_idx, true, 60.0)
                    };
                    if let Some((x, y)) = spot {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                    return;
                }
            }
            // Always lock Spike-o-pult / Juggernaut onto Last for maximum straightaway pierce
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 >= 3 && p.towers[di].target_mode != TargetMode::Last) {
                if p.target_toggle_cd_s <= 0.0 {
                    actions.push(Action::SetTarget { tower_id: p.towers[di].id, mode: TargetMode::Last });
                }
            }
            if under_heavy_rush && state.round >= 7 && !has_jugg {
                if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 == 3) {
                    if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                        } else if p.lives < 45 && threat_rbe >= 60 {
                            if let Some(&fi) = farms.last() {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            }
                        }
                        return;
                    }
                }
            }
            // 7. Relentless 2-0 Plantation Snowball (up to 4 Plantations before R9!)
            if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 < 2) {
                if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                    }
                }
                return;
            }
            if farms.len() < 4 && (sent_rbe < 45 && threat_rbe < 55) {
                if p.cash >= cfg.towers.banana_farm.base_cost {
                    if let Some((x, y)) = pick_spatial_farm_spot(state, player_idx) {
                        actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                    }
                }
                return;
            }
            if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 2) {
                if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                    if p.cash >= cost {
                        actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                    }
                }
            }
            return;
        }

        // ==================== PHASE 2: R9-R32+ HYBRID GRANDMASTER (ProFarm Defense + True BRF/BIA Macro + 2x GZ + Punisher) ====================
        let n_gzs = aces.iter().filter(|&&ai| p.towers[ai].path2 == 4).count();
        let n_smfc = darts.iter().filter(|&&di| p.towers[di].path2 == 4).count();
        let n_juggs = darts.iter().filter(|&&di| p.towers[di].path1 >= 4).count();
        let n_trips = darts.iter().filter(|&&di| p.towers[di].path2 >= 3).count();
        let n_plants = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 2).count();
        let n_reps = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 3).count();
        let n_brfs = farms.iter().filter(|&&fi| p.towers[fi].path1 >= 4).count();
        let n_banks = farms.iter().filter(|&&fi| p.towers[fi].path2 >= 3).count();

        // A. Zero-cadence R20+ Ground Zero nuke & instant sell-and-rebuy (fixes ProFarmBot's R25 Ceramic leaks!)
        let ready_gz = aces
            .iter()
            .copied()
            .find(|&ai| p.towers[ai].path2 == 4 && p.towers[ai].ability_cooldown <= 0.0);
        let need_gz_nuke = (has_moab && moab_max_frac > 0.36)
            || (threat_rbe >= 175 && max_frac > 0.48)
            || (p.lives <= 90 && threat_rbe >= 75 && max_frac > 0.56);
        if need_gz_nuke {
            if let Some(ai) = ready_gz {
                actions.push(Action::ActivateAbility { tower_id: p.towers[ai].id });
                return;
            }
            let urgent_gz_rebuy = state.round >= 20
                && ((heavy_moab_wave && moab_max_frac > 0.34)
                    || (has_bfb_or_zomg && moab_max_frac > 0.30)
                    || (threat_rbe >= 210 && max_frac > 0.52 && p.lives <= 135));
            if urgent_gz_rebuy {
                let gz_full_cost = cfg.towers.monkey_ace.base_cost
                    + cfg.towers.monkey_ace.path2_costs.iter().sum::<f32>();
                let farm_sell_total: f32 = farms
                    .iter()
                    .map(|&fi| p.towers[fi].total_invested * cfg.towers.sell_ratio)
                    .sum();
                if let Some(&ai) = aces
                    .iter()
                    .filter(|&&ai| p.towers[ai].path2 < 4 && p.towers[ai].path1 <= 2)
                    .max_by_key(|&&ai| p.towers[ai].path2)
                {
                    let rem_cost: f32 = cfg.towers.monkey_ace.path2_costs[p.towers[ai].path2 as usize..].iter().sum();
                    if let Some(cost) = p.towers[ai].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[ai].id, path: 1 });
                            return;
                        } else if !farms.is_empty() && p.cash + farm_sell_total >= rem_cost {
                            if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                return;
                            }
                        }
                    }
                } else if p.cash >= gz_full_cost {
                    const OFFSIDE_GM_ACES: [(f32, f32); 4] = [
                        (252.0, 472.0), (252.0, 496.0), (240.0, 320.0), (200.0, 240.0),
                    ];
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &OFFSIDE_GM_ACES) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                } else if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 == 4 && p.towers[ai].ability_cooldown > 3.0) {
                    let gz_sell = p.towers[ai].total_invested * cfg.towers.sell_ratio;
                    if p.cash + gz_sell >= gz_full_cost {
                        actions.push(Action::Sell { tower_id: p.towers[ai].id });
                        return;
                    } else if !farms.is_empty() && p.cash + gz_sell + farm_sell_total >= gz_full_cost {
                        if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                } else if !farms.is_empty() && p.cash + farm_sell_total >= gz_full_cost {
                    if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                        actions.push(Action::Sell { tower_id: p.towers[fi].id });
                        return;
                    }
                }
            }
        }

        let n_ods = aces.iter().filter(|&&ai| p.towers[ai].path2 >= 3).count();
        let n_ods_23 = aces.iter().filter(|&&ai| p.towers[ai].path2 >= 3 && p.towers[ai].path1 >= 2).count();

        // Ready SMFC zero-cadence activation vs R18-R20 MOABs/BFBs (shreds counter-BFBs!)
        if has_moab && moab_max_frac > 0.12 {
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 4 && p.towers[di].ability_cooldown <= 0.0) {
                actions.push(Action::ActivateAbility { tower_id: p.towers[di].id });
                return;
            }
        }

        // Explicit R11-R19 naked-opponent counter-rush check BEFORE defensive `return;` short-circuits:
        // Punishes opponents who sell 7-9 Darts into an all-out rush (dropping defense sell-value below $3.6k-$4.5k)
        // whenever we can afford a counter-rush and have no immediate lethal leak (`max_frac <= 0.72`).
        if state.pregame_remaining_s <= 0.0
            && state.round >= 11
            && state.round <= 19
            && max_frac <= 0.72
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_def_sell_val: f32 = opp
                .towers
                .iter()
                .filter(|t| t.kind != TowerKind::BananaFarm)
                .map(|t| t.total_invested * cfg.towers.sell_ratio)
                .sum();
            let naked_thresh = if state.round >= 18 {
                4500.0
            } else if state.round >= 13 {
                4000.0
            } else {
                3600.0
            };
            let under_rush_or_bare = sent_rbe >= 85 || has_moab || opp_def_sell_val < 2000.0;
            if under_rush_or_bare && opp_def_sell_val < naked_thresh {
                let opp_has_camo = opp
                    .towers
                    .iter()
                    .any(|t| t.kind != TowerKind::BananaFarm && t.detects_camo());
                let opp_has_lead = opp
                    .towers
                    .iter()
                    .any(|t| t.kind != TowerKind::BananaFarm && t.pops_lead());
                let bs = &cfg.bot_sends;
                let can_send = |opt: Option<usize>| -> Option<usize> {
                    let idx = opt?;
                    let spec = &cfg.sends[idx];
                    if spec.is_available(state.round)
                        && p.send_cooldowns[idx] <= 0.0
                        && p.cash + 1e-4 >= spec.cost
                    {
                        Some(idx)
                    } else {
                        None
                    }
                };
                let counter_send = if state.round >= 18 {
                    can_send(bs.fc_moab)
                        .or_else(|| can_send(bs.moab))
                        .or_else(|| can_send(bs.fc_ceramic))
                        .or_else(|| can_send(bs.regrow_rainbows))
                        .or_else(|| can_send(bs.grouped_rainbows))
                        .or_else(|| can_send(bs.grouped_zebras))
                } else if state.round >= 13 {
                    let camo_opt = if !opp_has_camo {
                        can_send(bs.camo_regrow_rainbows)
                    } else {
                        None
                    };
                    camo_opt
                        .or_else(|| can_send(bs.regrow_rainbows))
                        .or_else(|| can_send(bs.grouped_rainbows))
                        .or_else(|| can_send(bs.grouped_zebras))
                } else {
                    let lead_opt = if state.round == 12 && !opp_has_camo {
                        can_send(bs.camo_leads)
                    } else if !opp_has_lead {
                        can_send(bs.spaced_leads)
                    } else {
                        None
                    };
                    lead_opt
                        .or_else(|| can_send(bs.grouped_zebras))
                        .or_else(|| can_send(bs.grouped_whites))
                };
                if let Some(send_idx) = counter_send {
                    if p.bloon_boosts_left > 0
                        && p.bloon_boost_cooldown_s <= 0.0
                        && p.bloon_boost_active_s <= 0.0
                    {
                        actions.push(Action::BloonBoost);
                    }
                    actions.push(Action::SendBloon { send_idx });
                    return;
                }
            }
        }

        // Authentic Pro R18-R19 Single-MOAB Defense (zero-cadence):
        //   - If Tower Boost is ready/active: 2-3 ODS Ace + Tower-Boosted Strong Trip Darts + Road Spikes!
        //     (Cheaper than $8k SMFC, keeping Plantations/Republics alive into R20+!)
        //   - If NO Tower Boost is available (on cooldown or 0 left): immediately buy & activate 1x single SMFC + Spikes!
        let can_tb_defend = p.tower_boost_active_s > 0.0
            || (p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0);
        if has_moab && !heavy_moab_wave && n_smfc == 0 && n_gzs == 0 {
            if !can_tb_defend {
                // No Tower Boost available -> 1x single SMFC (0s cd) + Road Spikes shreds the MOAB cleanly!
                if p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0 && (moab_max_frac > 0.25 || max_frac > 0.48) {
                    actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
                    return;
                }
                if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 3) {
                    if let Some(cost) = p.towers[di].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                            return;
                        } else if !farms.is_empty() {
                            if let Some(&fi) = farms.iter().min_by(|&&x, &&y| p.towers[x].total_invested.total_cmp(&p.towers[y].total_invested)) {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                return;
                            }
                        } else if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 < 3) {
                            actions.push(Action::Sell { tower_id: p.towers[ai].id });
                            return;
                        }
                    }
                }
            } else {
                // Tower Boost ready/active -> Boosted Trip Darts + 2-3 ODS + Road Spikes!
                if p.tower_boosts_left > 0
                    && p.tower_boost_cooldown_s <= 0.0
                    && p.tower_boost_active_s <= 0.0
                    && moab_max_frac > 0.04
                    && (n_ods >= 1 || n_trips >= 3)
                {
                    actions.push(Action::TowerBoost);
                    return;
                }
                // Switch Trip Darts to Strong so Darts focus-fire the MOAB instead of AI bloons!
                if p.target_toggle_cd_s <= 0.0 {
                    if let Some(&di) = darts
                        .iter()
                        .find(|&&di| p.towers[di].path2 >= 3 && p.towers[di].target_mode != TargetMode::Strong)
                    {
                        actions.push(Action::SetTarget { tower_id: p.towers[di].id, mode: TargetMode::Strong });
                        return;
                    }
                }
                // Drop Road Spikes near exit to catch MOAB Ceramic/Rainbow children cleanly!
                if p.spikes_left > 0
                    && p.spikes_cooldown_s <= 0.0
                    && (moab_max_frac > 0.25 || max_frac > 0.48)
                {
                    actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
                    return;
                }
                // Finish 2-3 ODS Ace (path2 -> 3 ODS, then path1 -> 2 Rapid Fire + Sharper Darts)
                if n_ods_23 == 0 {
                    if let Some(&ai) = aces
                        .iter()
                        .filter(|&&ai| p.towers[ai].path1 <= 2 && (p.towers[ai].path2 < 3 || p.towers[ai].path1 < 2))
                        .max_by_key(|&&ai| (p.towers[ai].path2, p.towers[ai].path1))
                    {
                        let a = &p.towers[ai];
                        let next_path = if a.path2 < 3 { 1u8 } else { 0u8 };
                        if let Some(cost) = a.upgrade_cost(next_path, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: a.id, path: next_path });
                                return;
                            } else if !farms.is_empty() {
                                if let Some(&fi) = farms.iter().min_by(|&&x, &&y| p.towers[x].total_invested.total_cmp(&p.towers[y].total_invested)) {
                                    actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                    return;
                                }
                            }
                        }
                    } else if p.cash >= cfg.towers.monkey_ace.base_cost {
                        const OFFSIDE_GM_ACES: [(f32, f32); 4] = [
                            (252.0, 472.0), (252.0, 496.0), (240.0, 320.0), (200.0, 240.0),
                        ];
                        if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &OFFSIDE_GM_ACES) {
                            actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                            return;
                        }
                    } else if !farms.is_empty() {
                        if let Some(&fi) = farms.iter().min_by(|&&x, &&y| p.towers[x].total_invested.total_cmp(&p.towers[y].total_invested)) {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                } else if n_trips < 6 {
                    // Add 4th-6th 0-3/2-3 Trip Dart under Tower Boost to guarantee MOAB + Ceramic wipe!
                    if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path1 <= 2 && p.towers[di].path2 < 3) {
                        if let Some(cost) = p.towers[di].upgrade_cost(1, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                                return;
                            }
                        }
                    } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                        const OFFSIDE_GM_DARTS: [(f32, f32); 5] = [
                            (294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0), (354.0, 520.0),
                        ];
                        if let Some((x, y)) = pick_offside_or_spatial_dart_spot(
                            state,
                            player_idx,
                            &OFFSIDE_GM_DARTS,
                            0,
                            false,
                            24.0,
                        ) {
                            actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                            return;
                        }
                    }
                }
                // Bypass ProFarmBot's $8,000 SMFC all-farm sell panic unless MOAB is actually past 52% track!
                if moab_max_frac < 0.52 && p.lives >= 50 {
                    return;
                }
            }
        }

        // Zero-cadence R11-R17 Anti-All-Out Defense (beats anti-stalled R13 Bloon-Boosted Regrow Rainbows!):
        //   - Instant Tower Boost + Road Spikes + immediate 2nd 4-0 Juggernaut / camo 2-3 Trip Darts,
        //     selling Farms as needed so an early R13 rush cannot kill our greedy Mid-W Plantation opening!
        if state.round >= 11 && state.round <= 17 && !has_moab && (sent_rbe >= 95 || threat_rbe >= 95) {
            // 1. Instant Tower Boost when a real R12-R17 rush hits the track
            if state.pregame_remaining_s <= 0.0
                && p.tower_boosts_left > 0
                && p.tower_boost_cooldown_s <= 0.0
                && p.tower_boost_active_s <= 0.0
                && ((sent_rbe >= 110 && max_frac > 0.22)
                    || (threat_rbe >= 110 && max_frac > 0.42)
                    || (p.lives <= 95 && sent_rbe >= 60 && max_frac > 0.40))
            {
                actions.push(Action::TowerBoost);
                return;
            }
            // 2. Road Spikes catch any leaks near exit
            if state.pregame_remaining_s <= 0.0
                && p.spikes_left > 0
                && p.spikes_cooldown_s <= 0.0
                && max_frac > 0.64
                && (threat_rbe >= 45 || p.lives <= 105)
            {
                actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.94));
                return;
            }
            // 3. Guarantee camo detection on Trip Darts when Camo bloons arrive (e.g., R12-R13 Camo Regrow Rainbows!)
            if has_camo {
                let n_camo_dps = darts.iter().filter(|&&di| p.towers[di].path1 >= 2 && (p.towers[di].path2 >= 3 || p.towers[di].path1 >= 3)).count();
                if n_camo_dps < 2 {
                    if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 >= 3 && p.towers[di].path1 < 2) {
                        if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                                return;
                            } else if !farms.is_empty() && sent_rbe >= 110 {
                                if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                                    actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            // 4. Immediately finish up to 2x 4-0 Juggernauts (selling cheapest Farm on massive R13+ All-Out!)
            let want_juggs = if sent_rbe >= 200 || state.round >= 13 { 2 } else { 1 };
            if n_juggs < want_juggs {
                if let Some(&di) = darts
                    .iter()
                    .filter(|&&di| p.towers[di].path2 <= 2 && p.towers[di].path1 < 4)
                    .max_by_key(|&&di| p.towers[di].path1)
                {
                    if let Some(cost) = p.towers[di].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 0 });
                            return;
                        } else if !farms.is_empty() && (sent_rbe >= 130 || threat_rbe >= 115 || p.lives <= 105) {
                            if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                return;
                            }
                        }
                    }
                } else if p.cash >= cfg.towers.dart_monkey.base_cost {
                    let spot = if map.slug == "offside" {
                        find_best_spot(state, player_idx, TowerKind::DartMonkey, 348.0, 384.0)
                            .or_else(|| find_best_spot(state, player_idx, TowerKind::DartMonkey, 294.0, 256.0))
                            .or_else(|| pick_spatial_dart_spot(state, player_idx, true, 50.0))
                    } else {
                        pick_spatial_dart_spot(state, player_idx, true, 50.0)
                    };
                    if let Some((x, y)) = spot {
                        actions.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                } else if !farms.is_empty() && (sent_rbe >= 150 || threat_rbe >= 130) {
                    if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                        actions.push(Action::Sell { tower_id: p.towers[fi].id });
                        return;
                    }
                }
            }
            // 5. Emergency SMFC (0s cooldown!) if facing a massive Bloon-Boosted R13+ All-Out Rainbow flood!
            if state.round >= 13 && n_smfc == 0 && (sent_rbe >= 260 || (threat_rbe >= 180 && max_frac > 0.45)) {
                if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 3) {
                    if let Some(cost) = p.towers[di].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[di].id, path: 1 });
                            return;
                        } else if !farms.is_empty() {
                            if let Some(&fi) = farms.iter().min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested)) {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                return;
                            }
                        }
                    }
                }
            }
            // 6. Activate ready SMFC immediately against heavy R13-R17 rushes too!
            if let Some(&di) = darts.iter().find(|&&di| p.towers[di].path2 == 4 && p.towers[di].ability_cooldown <= 0.0) {
                actions.push(Action::ActivateAbility { tower_id: p.towers[di].id });
                return;
            }
        }

        // Always keep 4-0 Juggernauts (and 3-0 Spults if n_juggs == 0) on Strong whenever Leads are on track,
        // even during safe_for_macro ticks (prevents Phase-1 Last targeting from ignoring R10-R11 Spaced Leads!).
        if has_lead && p.target_toggle_cd_s <= 0.0 {
            if let Some(&di) = darts
                .iter()
                .find(|&&di| (p.towers[di].path1 >= 4 || (n_juggs == 0 && p.towers[di].path1 >= 3)) && p.towers[di].target_mode != TargetMode::Strong)
            {
                actions.push(Action::SetTarget { tower_id: p.towers[di].id, mode: TargetMode::Strong });
                return;
            }
        }

        // B. Safe-state True BRF / BIA Macro + Milestone Defense + Real-Farm-Value Punisher
        // v7: 2-3 ODS + Boosted Trip Darts + Spikes covers R18-R19 MOABs cleanly without forcing early SMFC/GZ!
        let defense_ready = n_juggs >= if state.round >= 12 { 2 } else { 1 }
            && n_trips >= 3
            && (state.round < 18 || n_ods_23 >= 1 || n_smfc >= 1 || n_gzs >= 1);
        let safe_for_macro = !has_moab
            && (!has_lead || n_juggs >= 2 || (n_juggs >= 1 && state.round <= 11 && max_frac < 0.58))
            && threat_rbe < 95
            && sent_rbe < 85
            && max_frac < 0.62;

        // Zero-cadence fast path on R18/R20/R22 kill-round opening so our Bloon-Boosted BFB/MOAB hits FIRST!
        let fast_kill_window = state.round >= 18
            && state.round_elapsed_s < 4.5
            && !opp.towers.iter().any(|t| t.kind == TowerKind::MonkeyAce && t.path2 == 4);
        if fast_kill_window || state.tick.saturating_sub(self.last_decision_tick) >= cadence {
            self.last_decision_tick = state.tick;

            // Collect mature Bank / BIA (guide 16:33 & 18:05)
            for &fi in farms {
                let f = &p.towers[fi];
                if f.is_bank() {
                    let cap = f.bank_capacity(&cfg.towers);
                    let bia_cost = cfg.towers.banana_farm.path2_costs[3];
                    let ready_for_bia = f.path2 == 3 && state.round <= 17 && (p.cash + f.bank_balance >= bia_cost);
                    if f.bank_balance >= cap * 0.92 || ready_for_bia || (p.lives < 70 && f.bank_balance >= 2500.0) {
                        actions.push(Action::CollectBank { tower_id: f.id });
                        return;
                    }
                }
            }

            // Proactive R16-R17 2-3 ODS Ace (Rapid Fire + Sharper Darts + ODS) BEFORE R18 Bloon-Boosted MOABs arrive!
            if state.round >= 16 && n_ods_23 == 0 && n_gzs == 0 && (farms.len() >= 2 || state.round >= 17) && !has_moab {
                if let Some(&ai) = aces
                    .iter()
                    .filter(|&&ai| p.towers[ai].path1 <= 2 && (p.towers[ai].path2 < 3 || p.towers[ai].path1 < 2))
                    .max_by_key(|&&ai| (p.towers[ai].path2, p.towers[ai].path1))
                {
                    let a = &p.towers[ai];
                    let next_path = if a.path2 < 3 { 1u8 } else { 0u8 };
                    if let Some(cost) = a.upgrade_cost(next_path, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: a.id, path: next_path });
                            return;
                        }
                    }
                } else if p.cash >= cfg.towers.monkey_ace.base_cost {
                    const OFFSIDE_GM_ACES: [(f32, f32); 4] = [
                        (252.0, 472.0), (252.0, 496.0), (240.0, 320.0), (200.0, 240.0),
                    ];
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &OFFSIDE_GM_ACES) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            }
            let want_gz_build = (state.round >= 19 && n_gzs < 1 && (p.cash >= 14500.0 || n_ods >= 1))
                || (state.round >= 21 && n_gzs < 2 && (n_brfs >= 1 || p.cash >= 16500.0));
            if want_gz_build && safe_for_macro {
                if let Some(&ai) = aces.iter().find(|&&ai| p.towers[ai].path2 < 4 && p.towers[ai].path1 <= 2) {
                    if let Some(cost) = p.towers[ai].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[ai].id, path: 1 });
                            return;
                        }
                    }
                } else if p.cash >= cfg.towers.monkey_ace.base_cost {
                    const OFFSIDE_GM_ACES: [(f32, f32); 4] = [
                        (252.0, 472.0), (252.0, 496.0), (240.0, 320.0), (200.0, 240.0),
                    ];
                    if let Some((x, y)) = pick_offside_or_spatial_ace_spot(state, player_idx, &OFFSIDE_GM_ACES) {
                        actions.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            }

            // C. Real-Farm-Value & No-GZ Punisher (completely immune to fake 0-0 Farm tricks!)
            // Allow finishing our R20 BFB wave even while a counter-BFB is still early on track (moab_max_frac < 0.35)!
            if state.pregame_remaining_s <= 0.0
                && state.round >= 12
                && (!heavy_moab_wave || (state.round >= 20 && moab_max_frac < 0.35))
                && threat_rbe < 140
                && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
            {
                let opp_upgraded_farm_val: f32 = opp
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && (t.path1 >= 2 || t.path2 >= 2))
                    .map(|t| t.total_invested)
                    .sum();
                let opp_has_gz = opp.towers.iter().any(|t| t.kind == TowerKind::MonkeyAce && t.path2 == 4);
                let opp_has_smfc = opp.towers.iter().any(|t| t.kind == TowerKind::DartMonkey && t.path2 == 4);
                let opp_camo_cnt = opp.towers.iter().filter(|t| t.kind != TowerKind::BananaFarm && t.detects_camo()).count();
                let bs = &cfg.bot_sends;
                let avail = |opt: Option<usize>| -> Option<usize> {
                    let idx = opt?;
                    let spec = &cfg.sends[idx];
                    if spec.is_available(state.round) && p.send_cooldowns[idx] <= 0.0 {
                        Some(idx)
                    } else {
                        None
                    }
                };

                let mut want_send: Option<usize> = None;
                let mut allow_sell_farm_for_kill = false;
                let mut use_bb = true;
                let mut min_keep_farms = 2usize;

                if state.round >= 22 && (n_gzs >= 1 || !opp_has_gz) {
                    // R22+ BRF/BIA-funded ZOMG + FC-ZOMG + FC-BFB flood (sells all farms to kill GZ=0 opponent!)
                    want_send = avail(bs.fc_zomg).or_else(|| avail(bs.zomg)).or_else(|| avail(bs.fc_bfb));
                    if !opp_has_gz {
                        allow_sell_farm_for_kill = true;
                        min_keep_farms = 0;
                    } else if opp_upgraded_farm_val < 12000.0 || n_brfs >= 2 {
                        allow_sell_farm_for_kill = true;
                        min_keep_farms = 2;
                    }
                } else if state.round >= 20 && (!opp_has_gz || (n_gzs >= 1 && (opp_upgraded_farm_val < 10000.0 || self.style == 2))) {
                    // R20-R21 Instant Tick-1 Bloon-Boosted FC-BFB / BFB kill wave (instantly punishes GZ=0 on ALL styles!)
                    want_send = avail(bs.fc_bfb).or_else(|| avail(bs.bfb)).or_else(|| avail(bs.fc_moab));
                    allow_sell_farm_for_kill = !opp_has_gz || opp_upgraded_farm_val < 10000.0;
                    min_keep_farms = if !opp_has_gz { 0 } else { 2 };
                } else if state.round >= 18 && state.round <= 19 && (n_smfc >= 1 || n_gzs >= 1 || (!opp_has_smfc && self.style == 1)) && (!opp_has_smfc || opp_upgraded_farm_val < 5500.0 || self.style == 1) {
                    want_send = avail(bs.fc_moab).or_else(|| avail(bs.moab)).or_else(|| avail(bs.fc_ceramic));
                    allow_sell_farm_for_kill = self.style == 1 && farms.len() >= 2;
                    min_keep_farms = 1;
                } else if state.round >= 15 && state.round <= 16 && self.style == 0 && n_plants >= 2 && opp_upgraded_farm_val < 3000.0 {
                    want_send = avail(bs.fc_ceramic).or_else(|| avail(bs.regrow_rainbows));
                } else if state.round >= 13 && state.round <= 14 && (self.style == 0 || opp_upgraded_farm_val < 2000.0) && n_plants >= 2 {
                    want_send = if opp_camo_cnt <= 1 {
                        avail(bs.camo_regrow_rainbows).or_else(|| avail(bs.regrow_rainbows))
                    } else {
                        avail(bs.regrow_rainbows)
                    };
                    allow_sell_farm_for_kill = self.style == 0 && n_plants >= 3 && state.round_elapsed_s >= 1.2;
                    min_keep_farms = 2;
                } else if state.round == 12 && !self.r12_camo_bait_sent && opp_camo_cnt <= 1 && p.cash >= 1600.0 {
                    want_send = avail(bs.camo_leads);
                    use_bb = false;
                    if want_send.is_some() {
                        self.r12_camo_bait_sent = true;
                    }
                }

                // Don't delay our R13-R17 Republic/BRF snowball on styles 1-3 unless opponent is actually vulnerable on R20+
                if state.round >= 13 && state.round <= 16 && self.style != 0 && n_reps < 3 {
                    want_send = None;
                }

                if let Some(send_idx) = want_send {
                    let cost = cfg.sends[send_idx].cost;
                    let reserve = if allow_sell_farm_for_kill { 0.0 } else { 1500.0 };
                    if p.cash >= cost + reserve {
                        if use_bb
                            && p.bloon_boosts_left > 0
                            && p.bloon_boost_cooldown_s <= 0.0
                            && p.bloon_boost_active_s <= 0.0
                        {
                            actions.push(Action::BloonBoost);
                        }
                        actions.push(Action::SendBloon { send_idx });
                        return;
                    } else if allow_sell_farm_for_kill && farms.len() > min_keep_farms {
                        // When opponent has GZ=0 on R20+, sell ANY farm (even Republic/BRF) for lethal BFB/ZOMG kill!
                        let cand = if min_keep_farms == 0 {
                            farms
                                .iter()
                                .min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested))
                        } else {
                            farms
                                .iter()
                                .filter(|&&fi| p.towers[fi].path1 < 4 && p.towers[fi].path2 < 3)
                                .min_by(|&&a, &&b| p.towers[a].total_invested.total_cmp(&p.towers[b].total_invested))
                        };
                        if let Some(&fi) = cand {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            return;
                        }
                    }
                }
            }

            // D. True Compounding Farm Macro Booster BEFORE ProFarmBot can bloat Darts or hoard cash!
            if safe_for_macro && defense_ready {
                // D1. Immediately finish 4-0/4-1 BRF -> 4-2 ($5,400/rd = 2.2rd payback!)
                if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 4 && p.towers[fi].path2 < 2) {
                    if let Some(cost) = p.towers[fi].upgrade_cost(1, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 1 });
                            return;
                        }
                    }
                }
                // D2. Style 3 Bank -> BIA before R17 (YouTube guide 05:24-05:37)
                if self.style == 3 && state.round >= 12 && state.round <= 16 {
                    if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 2 && p.towers[fi].path2 == 3) {
                        if let Some(cost) = p.towers[fi].upgrade_cost(1, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 1 });
                                return;
                            }
                        }
                    } else if n_banks == 0 && n_plants >= 2 && state.round <= 15 {
                        if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 2 && p.towers[fi].path2 < 3) {
                            if let Some(cost) = p.towers[fi].upgrade_cost(1, &cfg.towers) {
                                if p.cash >= cost {
                                    actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 1 });
                                    return;
                                }
                            }
                        }
                    }
                }
                // D3. Finish 0-0/1-0 -> 2-0 Plantation, grow to 4 Farms, upgrade 2-0 -> 3-0 Republic ($900/rd), 3-0 -> 4-0 BRF ($3,600/rd)!
                if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 < 2) {
                    if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                            return;
                        }
                    }
                } else if farms.len() < 4 {
                    if p.cash >= cfg.towers.banana_farm.base_cost {
                        if let Some((x, y)) = pick_spatial_farm_spot(state, player_idx) {
                            actions.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                            return;
                        }
                    }
                } else if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 2 && p.towers[fi].path2 < 3) {
                    if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                        if p.cash >= cost {
                            actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                            return;
                        }
                    }
                } else if n_reps >= 2 {
                    if let Some(&fi) = farms.iter().find(|&&fi| p.towers[fi].path1 == 3) {
                        if let Some(cost) = p.towers[fi].upgrade_cost(0, &cfg.towers) {
                            if p.cash >= cost {
                                actions.push(Action::Upgrade { tower_id: p.towers[fi].id, path: 0 });
                                return;
                            }
                        }
                    }
                }
            }
        }

        // E. Battle-tested ProFarmBot R9-R25 defense fallback (anti-Lead, Camo, Jugg, SMFC sell-rebuy, ODS, GZ, TB, Spikes!)
        //    v7: Protect Plantations/Republics from panic-selling on R10-R17 Grouped Zebra eco-pressure,
        //    ALWAYS reserve at least 1 Tower Boost for R18 MOAB defense (unless lives < 45!),
        //    and cap pre-R18 Dart bloat at 6 Darts so cash builds 2-3 ODS + Republics/BRFs!
        self.inner.decide_into(state, player_idx, actions);
        if state.round <= 17 {
            actions.retain(|act| match act {
                Action::TowerBoost if p.tower_boosts_left <= 1 && p.lives >= 90 && max_frac < 0.62 => false,
                Action::Place { kind: TowerKind::DartMonkey, .. }
                    if darts.len() >= 6 || (state.round <= 11 && n_trips >= 3 && n_juggs >= 1 && farms.len() < 3) =>
                {
                    false
                }
                Action::Sell { tower_id } if !has_moab && n_juggs >= 2 && n_trips >= 3 && p.lives >= 85 && max_frac < 0.62 => {
                    !farms.iter().any(|&fi| p.towers[fi].id == *tower_id)
                }
                _ => true,
            });
        }
    }
}

impl Default for GrandmasterDfaBot {
    fn default() -> Self {
        Self::new()
    }
}

impl Bot for GrandmasterDfaBot {
    fn name(&self) -> &str {
        "DFA-GrandmasterDfaBot"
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
/// Picks the highest track-coverage valid tactical zone for `kind`, strongly prioritizing ANY uncovered
/// AI or Sent lane on split-path / multi-lane maps (`!map.same_paths || map.num_ai_lanes() > 1`)!
pub fn pick_best_coverage_zone(
    state: &MatchState,
    player_idx: usize,
    kind: TowerKind,
    rank_skip: usize,
) -> Option<(f32, f32)> {
    let map = &state.map;
    let tz = &map.tactical_zones;
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let mut scored: [(f32, usize); crate::map::NUM_DART_ZONES] = [(f32::NEG_INFINITY, 0); crate::map::NUM_DART_ZONES];
    let mut n = 0usize;
    let range_check_sq = 92.0_f32 * 92.0_f32;

    // Detect which AI / Sent lanes currently have ZERO local combat towers within 92px
    let is_local_combat = |t: &crate::tower::Tower| -> bool {
        !matches!(
            t.kind,
            TowerKind::BananaFarm | TowerKind::MonkeyVillage | TowerKind::MonkeyAce | TowerKind::MortarTower | TowerKind::HeliPilot
        )
    };
    let mut uncov_ai_mask = 0u8;
    let n_ai = map.ai_paths.len().min(4);
    for li in 0..n_ai {
        let covered = p.towers.iter().any(|t| {
            is_local_combat(t) && map.ai_paths[li].min_dist_to_point_sq(t.x, t.y) <= range_check_sq
        });
        if !covered {
            uncov_ai_mask |= 1u8 << li;
        }
    }
    let mut uncov_sent_mask = 0u8;
    let n_sent = if map.same_paths { 0 } else { map.sent_paths.len().min(4) };
    for li in 0..n_sent {
        let covered = p.towers.iter().any(|t| {
            is_local_combat(t) && map.sent_paths[li].min_dist_to_point_sq(t.x, t.y) <= range_check_sq
        });
        if !covered {
            uncov_sent_mask |= 1u8 << li;
        }
    }
    let any_uncov_ai = uncov_ai_mask != 0;
    let any_uncov_sent = uncov_sent_mask != 0;

    let mut best_covers_uncov = false;
    for i in 0..crate::map::NUM_DART_ZONES {
        if !tz.dart_valid[i] {
            continue;
        }
        let [x, y] = tz.dart_zones[i];
        if !p.can_place_tower(kind, x, y, map, cfg) {
            continue;
        }
        let cov = tz.zone_feats[i][3]; // cov_r1_norm
        let bend = tz.zone_feats[i][6]; // bend_score
        let mut score = cov + 0.25 * bend;
        let ai_m = tz.dart_zone_ai_lane_mask[i];
        let sent_m = tz.dart_zone_sent_lane_mask[i];
        let hits_ai = ai_m != 0;
        let hits_sent = sent_m != 0;
        let uncov_hits = (ai_m & uncov_ai_mask).count_ones() + (sent_m & uncov_sent_mask).count_ones();
        if uncov_hits > 0 {
            best_covers_uncov = true;
            score += 2.2 * (uncov_hits as f32);
        }
        if hits_ai && hits_sent {
            score += 0.90;
        } else if !hits_ai && !hits_sent {
            score -= 1.0;
        }
        scored[n] = (score, i);
        n += 1;
    }

    // If an AI/Sent lane is uncovered and NO tactical zone reached it, snap directly to that lane's midpoint!
    if (any_uncov_ai || any_uncov_sent) && !best_covers_uncov {
        if any_uncov_sent {
            for li in 0..n_sent {
                if (uncov_sent_mask & (1u8 << li)) != 0 {
                    let pt = map.sent_paths[li].sample_pos(map.sent_paths[li].total_length * 0.45);
                    if let Some(pos) = find_best_spot(state, player_idx, kind, pt.0, pt.1) {
                        return Some(pos);
                    }
                }
            }
        }
        if any_uncov_ai {
            for li in 0..n_ai {
                if (uncov_ai_mask & (1u8 << li)) != 0 {
                    let pt = map.ai_paths[li].sample_pos(map.ai_paths[li].total_length * 0.45);
                    if let Some(pos) = find_best_spot(state, player_idx, kind, pt.0, pt.1) {
                        return Some(pos);
                    }
                }
            }
        }
    }

    if n > 0 {
        scored[..n].sort_by(|a, b| b.0.total_cmp(&a.0));
        let pick_idx = scored[rank_skip.min(n - 1)].1;
        let [x, y] = tz.dart_zones[pick_idx];
        return Some((x, y));
    }
    let anchor = if any_uncov_sent {
        map.sent_path.sample_pos(map.sent_path.total_length * 0.42)
    } else {
        map.ai_path.sample_pos(map.ai_path.total_length * 0.42)
    };
    find_best_spot(state, player_idx, kind, anchor.0, anchor.1)
}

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

    let is_water = kind.is_water_tower();
    let static_bits = map.static_valid_bitset(r, is_water);

    // Hoist placed tower footprints `(x, y, min_dist_sq)` onto stack once before the ring scan.
    let n_towers = p.towers.len();
    let mut placed = [(0.0_f32, 0.0_f32, 0.0_f32); 32];
    let use_stack_placed = n_towers <= placed.len();
    if use_stack_placed {
        for (i, other) in p.towers.iter().enumerate() {
            let min_dist = r + other.my_footprint(&cfg.towers);
            placed[i] = (other.x, other.y, min_dist * min_dist);
        }
    }

    let mut best: Option<(f32, f32, f32, usize)> = None;

    let check_cell = |gx: isize, gy: isize, best: &mut Option<(f32, f32, f32, usize)>| {
        let idx = (gy as usize) * gw + (gx as usize);
        let [x, y] = unsafe { *map.rl_grid_points.get_unchecked(idx) };
        let dx = x - pref_x;
        let dy = y - pref_y;
        let d2 = dx * dx + dy * dy;
        if let Some((_, _, best_d2, best_idx)) = *best {
            if d2 > best_d2 || (d2 == best_d2 && idx >= best_idx) {
                return;
            }
        }
        if let Some(bits) = static_bits {
            if ((unsafe { *bits.get_unchecked(idx >> 6) } >> (idx & 63)) & 1) == 0 {
                return;
            }
        } else if is_water {
            if !map.can_place_water_static(x, y, r) {
                return;
            }
        } else if !map.can_place_grid_point_static(idx, r) {
            return;
        }
        if use_stack_placed {
            for &(ox, oy, min_d2) in &placed[..n_towers] {
                let tdx = x - ox;
                let tdy = y - oy;
                if tdx * tdx + tdy * tdy < min_d2 {
                    return;
                }
            }
        } else {
            for other in &p.towers {
                let min_dist = r + other.my_footprint(&cfg.towers);
                let tdx = x - other.x;
                let tdy = y - other.y;
                if tdx * tdx + tdy * tdy < min_dist * min_dist {
                    return;
                }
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

/// Phase-2 Multi-Loadout BTDB1 Meta Opponent Archetypes (map-agnostic via `tactical_zones` + water search).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaLoadout {
    NinjaFarmIce,
    TackFarmWiz,
    BoatFarmWiz,
    NinjaFarmMortar,
    CobraBombMortar,
    HeliFarmIce,
    BoomerFarmSub,
    NinjaIceVillage,
    HeliIceVillage,
}

pub struct MetaLoadoutBot {
    pub loadout: MetaLoadout,
    pub aggressive_sends: bool,
    last_decision_tick: u64,
}

#[derive(Clone, Copy)]
struct SmallIdxBuf {
    data: [usize; 32],
    len: usize,
}

impl SmallIdxBuf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            data: [0; 32],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, idx: usize) {
        if self.len < 32 {
            self.data[self.len] = idx;
            self.len += 1;
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[usize] {
        &self.data[..self.len]
    }
}

impl std::ops::Deref for SmallIdxBuf {
    type Target = [usize];
    #[inline(always)]
    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

impl MetaLoadoutBot {
    pub fn new(loadout: MetaLoadout, aggressive_sends: bool) -> Self {
        Self {
            loadout,
            aggressive_sends,
            last_decision_tick: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.last_decision_tick = 0;
    }

    fn pick_combat_spot(state: &MatchState, player_idx: usize, kind: TowerKind, slot_pref: usize) -> Option<(f32, f32)> {
        let map = &state.map;
        if kind.is_water_tower() {
            // Find water spot closest to track midpoint
            let mid = map.ai_path.sample_pos(map.ai_path.total_length * 0.45);
            return find_best_spot(state, player_idx, kind, mid.0, mid.1);
        }
        // Always rank tactical zones by actual track coverage + dual AI/Sent lane overlap!
        let rank_skip = if slot_pref >= 6 { 2 } else { 0 };
        pick_best_coverage_zone(state, player_idx, kind, rank_skip)
    }

    fn pick_farm_spot(state: &MatchState, player_idx: usize) -> Option<(f32, f32)> {
        let map = &state.map;
        let tz = &map.tactical_zones;
        for i in 0..crate::map::NUM_FARM_SLOTS {
            if tz.farm_valid[i] {
                let [x, y] = tz.farm_slots[i];
                if state.players[player_idx].can_place_tower(TowerKind::BananaFarm, x, y, map, &state.config) {
                    return Some((x, y));
                }
            }
        }
        find_best_spot(state, player_idx, TowerKind::BananaFarm, 60.0, 60.0)
    }

    fn pick_village_spot(state: &MatchState, player_idx: usize, anchor: (f32, f32)) -> Option<(f32, f32)> {
        if let Some(pos) = find_best_spot(state, player_idx, TowerKind::MonkeyVillage, anchor.0, anchor.1) {
            return Some(pos);
        }
        Self::pick_combat_spot(state, player_idx, TowerKind::MonkeyVillage, 3)
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, actions: &mut Vec<Action>) {
        actions.clear();
        let cadence = ((crate::TICK_HZ / 5.0).round() as u64).max(1);
        if state.tick.saturating_sub(self.last_decision_tick) < cadence {
            return;
        }
        self.last_decision_tick = state.tick;

        let p = &state.players[player_idx];
        let cfg = &state.config;
        let map = &state.map;
        let round = state.round;
        let mut cash = p.cash;

        // Threat scan (precomputed inverse track length avoids division per bloon on single-lane maps!)
        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let same_paths = map.same_paths;
        let single_lane = map.single_lane;
        let rbe_lut = &cfg.bloons.rbe;
        let is_moab_lut = &cfg.bloons.is_moab;

        let mut max_frac = 0.0_f32;
        let mut threat_rbe = 0i32;
        let mut sent_rbe = 0i32;
        let mut sent_cnt = 0usize;
        let mut has_moab = false;
        let mut has_bfb = false;
        let mut has_camo = false;
        let mut has_lead = false;
        let bloon_cnt = p.bloons.len();
        for b in &p.bloons {
            let inv_len = if single_lane {
                if same_paths || !b.is_sent {
                    inv_ai_len
                } else {
                    inv_sent_len
                }
            } else {
                let li = b.lane_idx as usize;
                let lens = if map.same_paths || !b.is_sent {
                    &map.inv_ai_lane_len
                } else {
                    &map.inv_sent_lane_len
                };
                if li < lens.len() {
                    unsafe { *lens.get_unchecked(li) }
                } else {
                    unsafe { *lens.get_unchecked(li % lens.len()) }
                }
            };
            let frac = (b.dist * inv_len).clamp(0.0, 1.0);
            if frac > max_frac {
                max_frac = frac;
            }
            let k = b.kind as usize;
            let brbe = rbe_lut[k];
            threat_rbe += brbe;
            if b.is_sent {
                sent_cnt += 1;
                sent_rbe += brbe;
            }
            if is_moab_lut[k] {
                has_moab = true;
                if matches!(b.kind, BloonKind::Bfb | BloonKind::Zomg) {
                    has_bfb = true;
                }
            }
            if b.camo {
                has_camo = true;
            }
            if b.kind == BloonKind::Lead {
                has_lead = true;
            }
        }
        // R2-R7 early pressure detector: reacts to opponent grouped rushes BEFORE greedy Farm #1/#2!
        let is_multilane = !map.same_paths || map.num_ai_lanes() > 1;
        let early_rush = round <= 7
            && (sent_cnt >= 5
                || sent_rbe >= 10
                || (p.lives < 130 && (threat_rbe >= 12 || max_frac > 0.50)));
        let heavy_early_rush = round <= 7
            && (sent_cnt >= 12
                || sent_rbe >= 24
                || (p.lives < 100 && (threat_rbe >= 16 || max_frac > 0.45)));

        // 1. Activate defensive abilities when threatened!
        for t in &p.towers {
            if !t.has_activated_ability() || t.ability_cooldown > 0.0 {
                continue;
            }
            let trigger = match t.kind {
                TowerKind::TackShooter => (threat_rbe >= 120 && max_frac > 0.35) || bloon_cnt >= 18,
                TowerKind::WizardMonkey => has_moab || threat_rbe >= 160,
                TowerKind::NinjaMonkey => (has_moab && p.sabo_remaining_s <= 0.5) || (threat_rbe >= 250 && max_frac > 0.45),
                TowerKind::IceTower => has_moab || (threat_rbe >= 160 && max_frac > 0.45),
                TowerKind::MonkeyBuccaneer => has_bfb || (has_moab && max_frac > 0.35),
                TowerKind::MortarTower => threat_rbe >= 140 && max_frac > 0.45,
                TowerKind::MonkeySub => has_moab && max_frac > 0.25,
                TowerKind::BombTower => has_moab,
                TowerKind::Cobra => has_bfb || (has_moab && max_frac > 0.20),
                TowerKind::HeliPilot => true, // Vital Supplies crate whenever off CD!
                TowerKind::BoomerangThrower => has_moab || (threat_rbe >= 90 && max_frac > 0.35),
                TowerKind::SuperMonkey => has_moab || (threat_rbe >= 160 && max_frac > 0.40),
                TowerKind::SpikeFactory => has_moab || (threat_rbe >= 180 && max_frac > 0.50),
                TowerKind::MonkeyVillage => has_moab || (threat_rbe >= 140 && max_frac > 0.35),
                _ => false,
            };
            if trigger {
                actions.push(Action::ActivateAbility { tower_id: t.id });
            }
        }

        // Emergency Tower Boost
        if state.pregame_remaining_s <= 0.0
            && p.tower_boosts_left > 0
            && p.tower_boost_cooldown_s <= 0.0
            && p.tower_boost_active_s <= 0.0
            && ((max_frac > 0.62 && threat_rbe >= 35)
                || (max_frac > 0.48 && threat_rbe >= 75)
                || (early_rush && max_frac > 0.60 && (sent_rbe >= 20 || p.lives < 105))
                || (p.lives <= 85 && max_frac > 0.45 && threat_rbe >= 10)
                || (has_moab && max_frac > 0.42))
        {
            actions.push(Action::TowerBoost);
        }

        // Emergency Red Hot Spikes for early leaks (e.g. R2-R7 heavy rushes or R10 Leads before Flash Bomb finishes)
        if state.pregame_remaining_s <= 0.0
            && p.spikes_left > 0
            && p.spikes_cooldown_s <= 0.0
            && max_frac > 0.78
            && (has_lead || threat_rbe >= 15 || (early_rush && p.lives < 115))
        {
            actions.push(place_spikes_for_furthest_threat(state, player_idx, 0.92));
        }

        // Helper closures for placing & upgrading
        let try_place = |kind: TowerKind, slot: usize, cash: &mut f32, actions: &mut Vec<Action>| -> bool {
            let cost = crate::tower::Tower::base_cost(kind, &cfg.towers);
            if *cash + 1e-4 < cost {
                return false;
            }
            let spot = if kind == TowerKind::BananaFarm {
                Self::pick_farm_spot(state, player_idx)
            } else {
                Self::pick_combat_spot(state, player_idx, kind, slot)
            };
            if let Some((x, y)) = spot {
                *cash -= cost;
                actions.push(Action::Place { kind, x, y });
                return true;
            }
            false
        };

        let try_upgrade = |t_idx: usize, path: u8, cash: &mut f32, actions: &mut Vec<Action>| -> bool {
            let t = &p.towers[t_idx];
            if let Some(cost) = t.upgrade_cost(path, &cfg.towers) {
                if *cash + 1e-4 >= cost {
                    *cash -= cost;
                    actions.push(Action::Upgrade { tower_id: t.id, path });
                    return true;
                }
            }
            false
        };

        let mut farms = SmallIdxBuf::new();
        for (i, t) in p.towers.iter().enumerate() {
            if t.kind == TowerKind::BananaFarm {
                farms.push(i);
            }
        }

        // Helper for zero-alloc stack tower index gathering
        let collect_kind = |k: TowerKind| -> SmallIdxBuf {
            let mut buf = SmallIdxBuf::new();
            for (i, t) in p.towers.iter().enumerate() {
                if t.kind == k {
                    buf.push(i);
                }
            }
            buf
        };

        // 2. Loadout-specific defense milestones
        let mut need_defense = false;
        match self.loadout {
            MetaLoadout::NinjaFarmIce => {
                let ninjas = collect_kind(TowerKind::NinjaMonkey);
                let ices = collect_kind(TowerKind::IceTower);
                if ninjas.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::NinjaMonkey, 0, &mut cash, actions);
                } else {
                    let n0 = ninjas[0];
                    if p.towers[n0].path1 < 1 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 3 || early_rush) && p.towers[n0].path1 < 2 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 5 || early_rush) && p.towers[n0].path1 < 3 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 6 || early_rush) && p.towers[n0].path2 < 1 {
                        need_defense = true;
                        try_upgrade(n0, 1, &mut cash, actions);
                    } else if heavy_early_rush && ninjas.len() < 2 {
                        need_defense = true;
                        try_place(TowerKind::NinjaMonkey, 1, &mut cash, actions);
                    } else if heavy_early_rush && ninjas.len() >= 2 && p.towers[ninjas[1]].path1 < 2 {
                        need_defense = true;
                        try_upgrade(ninjas[1], 0, &mut cash, actions);
                    } else if (round >= 8 || has_lead)
                        && !ices.iter().any(|&i| p.towers[i].path1 >= 2)
                        && !ninjas.iter().any(|&i| p.towers[i].path2 >= 3)
                    {
                        // Authentic BTDB1 NFI: cheap $950 2-0 Snap Freeze Ice pops R10 Leads and builds straight into 2-3 Ice Shards!
                        need_defense = true;
                        let acted = if ices.is_empty() {
                            try_place(TowerKind::IceTower, 2, &mut cash, actions)
                        } else {
                            try_upgrade(ices[0], 0, &mut cash, actions)
                        };
                        if !acted && has_lead && max_frac > 0.45 {
                            if let Some(&fi) = farms.last() {
                                actions.push(Action::Sell { tower_id: p.towers[fi].id });
                            }
                        }
                    } else if (round >= 10 || (has_lead && round >= 11)) && !ninjas.iter().any(|&i| p.towers[i].path2 >= 3) {
                        need_defense = true;
                        if ninjas.len() < 2 {
                            try_place(TowerKind::NinjaMonkey, 1, &mut cash, actions);
                        } else {
                            let n1 = ninjas[1];
                            if p.towers[n1].path2 < 3 {
                                if !try_upgrade(n1, 1, &mut cash, actions) && has_lead && max_frac > 0.45 {
                                    if let Some(&fi) = farms.last() {
                                        actions.push(Action::Sell { tower_id: p.towers[fi].id });
                                    }
                                }
                            }
                        }
                    } else if ninjas.len() >= 2 && p.towers[ninjas[1]].path1 < 1 {
                        need_defense = true;
                        try_upgrade(ninjas[1], 0, &mut cash, actions);
                    } else if round >= 11 && p.towers[n0].path1 < 4 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if round >= 12 && ices.is_empty() {
                        need_defense = true;
                        try_place(TowerKind::IceTower, 2, &mut cash, actions);
                    } else if round >= 12 && !ices.is_empty() && p.towers[ices[0]].path2 < 3 {
                        need_defense = true;
                        try_upgrade(ices[0], 1, &mut cash, actions);
                    } else if round >= 16 && ninjas.len() >= 2 && p.towers[ninjas[1]].path2 < 4 {
                        need_defense = true;
                        try_upgrade(ninjas[1], 1, &mut cash, actions);
                    } else if round >= 17 && !ices.is_empty() && p.towers[ices[0]].path2 < 4 {
                        need_defense = true;
                        try_upgrade(ices[0], 1, &mut cash, actions);
                    } else if round >= 17 && ninjas.len() < 4 && (has_moab || cash > 5000.0) {
                        // Stack extra 4-0 Bloonjitsus for MOAB/BFB DPS
                        if let Some(&ni) = ninjas.iter().find(|&&i| p.towers[i].path2 < 3 && p.towers[i].path1 < 4) {
                            try_upgrade(ni, 0, &mut cash, actions);
                        } else {
                            try_place(TowerKind::NinjaMonkey, ninjas.len() + 2, &mut cash, actions);
                        }
                    }
                }
            }
            MetaLoadout::TackFarmWiz => {
                let tacks = collect_kind(TowerKind::TackShooter);
                let wizs = collect_kind(TowerKind::WizardMonkey);
                if tacks.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::TackShooter, 0, &mut cash, actions);
                } else if (round >= 2 || early_rush) && p.towers[tacks[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(tacks[0], 0, &mut cash, actions);
                } else if (round >= 3 || early_rush || is_multilane) && wizs.is_empty() {
                    // Long-range Wizard covers 2nd lane / fast Pinks that slip past 70px Tack!
                    need_defense = true;
                    try_place(TowerKind::WizardMonkey, 1, &mut cash, actions);
                } else if !wizs.is_empty() && (round >= 4 || early_rush) && p.towers[wizs[0]].path2 < 1 {
                    // 0-1 Fireball shreds grouped R4-R6 Pinks/Greens/Blacks!
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                } else if (round >= 5 || early_rush) && p.towers[tacks[0]].path2 < 3 {
                    need_defense = true;
                    try_upgrade(tacks[0], 1, &mut cash, actions);
                } else if (round >= 6 || has_lead || heavy_early_rush) && !wizs.is_empty() && p.towers[wizs[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(wizs[0], 0, &mut cash, actions);
                } else if (round >= 10 || has_camo) && !wizs.is_empty() && p.towers[wizs[0]].path2 < 3 {
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                } else if round >= 11 && p.towers[tacks[0]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(tacks[0], 1, &mut cash, actions);
                } else if round >= 13 && wizs.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::WizardMonkey, 2, &mut cash, actions);
                } else if round >= 14 && wizs.len() >= 2 && p.towers[wizs[1]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(wizs[1], 1, &mut cash, actions);
                } else if round >= 17 && wizs.len() < 4 && (has_moab || cash > 5000.0) {
                    if let Some(&wi) = wizs.iter().find(|&&i| p.towers[i].path1 == 0 && p.towers[i].path2 < 3) {
                        try_upgrade(wi, 1, &mut cash, actions);
                    } else {
                        try_place(TowerKind::WizardMonkey, wizs.len() + 2, &mut cash, actions);
                    }
                }
            }
            MetaLoadout::BoatFarmWiz => {
                let boats = collect_kind(TowerKind::MonkeyBuccaneer);
                let wizs = collect_kind(TowerKind::WizardMonkey);
                let has_water = map.water_frac > 0.01;
                if has_water && boats.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::MonkeyBuccaneer, 0, &mut cash, actions);
                } else if !boats.is_empty() && p.towers[boats[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(boats[0], 0, &mut cash, actions);
                } else if !boats.is_empty() && (round >= 4 || early_rush) && p.towers[boats[0]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(boats[0], 1, &mut cash, actions);
                } else if !boats.is_empty() && heavy_early_rush && p.towers[boats[0]].path1 < 3 {
                    need_defense = true;
                    try_upgrade(boats[0], 0, &mut cash, actions);
                } else if wizs.is_empty() && (!has_water || round >= 6 || has_lead || has_camo || heavy_early_rush) {
                    need_defense = true;
                    try_place(TowerKind::WizardMonkey, 0, &mut cash, actions);
                } else if !has_water && !wizs.is_empty() && (round >= 3 || early_rush) && p.towers[wizs[0]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                } else if !wizs.is_empty() && ((!has_water && (round >= 5 || early_rush)) || round >= 7 || has_lead || early_rush) && p.towers[wizs[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(wizs[0], 0, &mut cash, actions);
                } else if !has_water && heavy_early_rush && wizs.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::WizardMonkey, 1, &mut cash, actions);
                } else if !wizs.is_empty() && (round >= 9 || has_camo) && p.towers[wizs[0]].path2 < 2 {
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                } else if !boats.is_empty() && round >= 10 && p.towers[boats[0]].path1 < 3 {
                    need_defense = true;
                    try_upgrade(boats[0], 0, &mut cash, actions);
                } else if !wizs.is_empty() && round >= 12 && p.towers[wizs[0]].path2 < 3 {
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                } else if has_water && round >= 16 && boats.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::MonkeyBuccaneer, 1, &mut cash, actions);
                } else if boats.len() >= 2 && round >= 17 && p.towers[boats[1]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(boats[1], 1, &mut cash, actions);
                } else if !wizs.is_empty() && round >= 18 && p.towers[wizs[0]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(wizs[0], 1, &mut cash, actions);
                }
            }
            MetaLoadout::NinjaFarmMortar => {
                let ninjas = collect_kind(TowerKind::NinjaMonkey);
                let mortars = collect_kind(TowerKind::MortarTower);
                if ninjas.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::NinjaMonkey, 0, &mut cash, actions);
                } else if p.towers[ninjas[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(ninjas[0], 0, &mut cash, actions);
                } else if (round >= 5 || early_rush) && p.towers[ninjas[0]].path1 < 3 {
                    need_defense = true;
                    try_upgrade(ninjas[0], 0, &mut cash, actions);
                } else if (round >= 6 || early_rush) && p.towers[ninjas[0]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(ninjas[0], 1, &mut cash, actions);
                } else if (round >= 8 || has_lead || heavy_early_rush) && mortars.is_empty() {
                    need_defense = true;
                    if !try_place(TowerKind::MortarTower, 6, &mut cash, actions) && has_lead && max_frac > 0.45 {
                        if let Some(&fi) = farms.last() {
                            actions.push(Action::Sell { tower_id: p.towers[fi].id });
                        }
                    }
                } else if !mortars.is_empty() && (round >= 8 || has_lead || heavy_early_rush) && p.towers[mortars[0]].path1 < 1 {
                    // 1-0 Increased Accuracy ($200) shrinks scatter 25u -> 8u immediately for R10 Leads!
                    need_defense = true;
                    try_upgrade(mortars[0], 0, &mut cash, actions);
                } else if !mortars.is_empty() && (round >= 8 || has_lead || heavy_early_rush) && p.towers[mortars[0]].path2 < 1 {
                    // 1-1 Rapid Reload ($250) gives 1.45x fire rate!
                    need_defense = true;
                    try_upgrade(mortars[0], 1, &mut cash, actions);
                } else if !mortars.is_empty() && (round >= 9 || has_lead) && p.towers[mortars[0]].path1 < 2 {
                    // 2-1 Bigger Blast ($400) gives 150u radius + 55 pierce vs grouped R10 Leads!
                    need_defense = true;
                    try_upgrade(mortars[0], 0, &mut cash, actions);
                } else if !mortars.is_empty() && (round >= 10 || has_camo) && p.towers[mortars[0]].path2 < 3 {
                    // 2-2 Burny Stuff -> 2-3 Signal Flare decamo for R12!
                    need_defense = true;
                    try_upgrade(mortars[0], 1, &mut cash, actions);
                } else if round >= 10 && p.towers[ninjas[0]].path1 < 4 {
                    need_defense = true;
                    try_upgrade(ninjas[0], 0, &mut cash, actions);
                } else if round >= 13 && mortars.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::MortarTower, 7, &mut cash, actions);
                } else if mortars.len() >= 2 && round >= 14 && p.towers[mortars[1]].path1 < 4 {
                    need_defense = true;
                    try_upgrade(mortars[1], 0, &mut cash, actions);
                } else if round >= 16 && ninjas.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::NinjaMonkey, 1, &mut cash, actions);
                } else if ninjas.len() >= 2 && round >= 17 && p.towers[ninjas[1]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(ninjas[1], 1, &mut cash, actions);
                }
            }
            MetaLoadout::CobraBombMortar => {
                let cobras = collect_kind(TowerKind::Cobra);
                let bombs = collect_kind(TowerKind::BombTower);
                let mortars = collect_kind(TowerKind::MortarTower);
                if cobras.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::Cobra, 0, &mut cash, actions);
                } else if bombs.is_empty() && (round >= 2 || early_rush || is_multilane) {
                    // Get Bomb #1 online on R2 (before 1-0 Wired Funds if rushed/split-path!) so R3-R5 rushes never leak
                    need_defense = true;
                    try_place(TowerKind::BombTower, 1, &mut cash, actions);
                } else if !bombs.is_empty() && (round >= 3 || early_rush) && p.towers[bombs[0]].path1 < 2 {
                    // 2-0 Frag Bombs spawns Sharp frags -> pops Black & Zebra bloons!
                    need_defense = true;
                    try_upgrade(bombs[0], 0, &mut cash, actions);
                } else if !bombs.is_empty() && (round >= 4 || early_rush) && p.towers[bombs[0]].path2 < 2 {
                    need_defense = true;
                    try_upgrade(bombs[0], 1, &mut cash, actions);
                } else if mortars.is_empty() && (round >= 4 || early_rush) {
                    // Global-range Mortar covers ALL lanes against R4-R6 SpacedPinks/GroupedGreens!
                    need_defense = true;
                    try_place(TowerKind::MortarTower, 6, &mut cash, actions);
                } else if !mortars.is_empty() && (round >= 4 || early_rush) && p.towers[mortars[0]].path2 < 1 {
                    // 0-1 Rapid Reload Mortar + 1-1 Double Tap COBRA shreds R4-R6 SpacedPinks/Blacks!
                    need_defense = true;
                    try_upgrade(mortars[0], 1, &mut cash, actions);
                } else if (round >= 4 || early_rush) && p.towers[cobras[0]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(cobras[0], 1, &mut cash, actions);
                } else if p.towers[cobras[0]].path1 < 1 {
                    need_defense = true;
                    try_upgrade(cobras[0], 0, &mut cash, actions);
                } else if (round >= 5 || heavy_early_rush) && cobras.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::Cobra, 2, &mut cash, actions);
                } else if cobras.len() >= 2 && (round >= 5 || heavy_early_rush) && p.towers[cobras[1]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(cobras[1], 1, &mut cash, actions);
                } else if !mortars.is_empty() && round >= 6 && p.towers[mortars[0]].path2 < 3 {
                    need_defense = true;
                    try_upgrade(mortars[0], 1, &mut cash, actions);
                } else if !mortars.is_empty() && round >= 8 && p.towers[mortars[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(mortars[0], 0, &mut cash, actions);
                } else if round >= 8 && cobras.len() < 3 {
                    need_defense = true;
                    if let Some(&ci) = cobras.iter().find(|&&i| p.towers[i].path1 < 1) {
                        // 1-0 Wired Funds first on every COBRA
                        try_upgrade(ci, 0, &mut cash, actions);
                    } else if let Some(&ci) = cobras.iter().find(|&&i| p.towers[i].path2 < 1) {
                        // 1-1 Double Tap COBRAs pop Black bloons & generate Wired Funds!
                        try_upgrade(ci, 1, &mut cash, actions);
                    } else if let Some(&ci) = cobras.iter().find(|&&i| p.towers[i].path1 < 2) {
                        // 2-1 Bloon Adjustment pressures opponent with Camo/Regrow upgrades!
                        try_upgrade(ci, 0, &mut cash, actions);
                    } else {
                        try_place(TowerKind::Cobra, 2 + cobras.len(), &mut cash, actions);
                    }
                } else if !bombs.is_empty() && round >= 9 && p.towers[bombs[0]].path1 < 3 {
                    // 3-2 Cluster Bombs ($800) shreds R10-R16 grouped rushes!
                    need_defense = true;
                    try_upgrade(bombs[0], 0, &mut cash, actions);
                } else if round >= 10 && bombs.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::BombTower, 2, &mut cash, actions);
                } else if bombs.len() >= 2 && round >= 10 && p.towers[bombs[1]].path1 < 4 {
                    need_defense = true;
                    try_upgrade(bombs[1], 0, &mut cash, actions);
                } else if round >= 13 && mortars.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::MortarTower, 7, &mut cash, actions);
                } else if mortars.len() >= 2 && round >= 13 && p.towers[mortars[1]].path1 < 3 {
                    need_defense = true;
                    try_upgrade(mortars[1], 0, &mut cash, actions);
                } else if mortars.len() >= 2 && round >= 13 && p.towers[mortars[1]].path2 < 2 {
                    // 3-2 Rapid Reload + Burny Stuff Mortar before saving $7500 for 4-2 Big One!
                    need_defense = true;
                    try_upgrade(mortars[1], 1, &mut cash, actions);
                } else if mortars.len() >= 2 && round >= 14 && p.towers[mortars[1]].path1 < 4 {
                    need_defense = true;
                    try_upgrade(mortars[1], 0, &mut cash, actions);
                } else if round >= 15 && cobras.iter().any(|&i| p.towers[i].path1 < 2 || p.towers[i].path2 < 1) {
                    if let Some(&ci) = cobras.iter().find(|&&i| p.towers[i].path1 < 2) {
                        try_upgrade(ci, 0, &mut cash, actions);
                    } else if let Some(&ci) = cobras.iter().find(|&&i| p.towers[i].path2 < 1) {
                        try_upgrade(ci, 1, &mut cash, actions);
                    }
                } else if round >= 15 && p.towers[cobras[0]].path2 < 2 {
                    // 2-2 Attrition life drain!
                    try_upgrade(cobras[0], 1, &mut cash, actions);
                } else if round >= 16 && p.towers[cobras[0]].path1 < 4 {
                    // 4-2 Offensive Push unlocks early R17 MOABs / R19 BFBs!
                    try_upgrade(cobras[0], 0, &mut cash, actions);
                } else if round >= 17 && cobras.len() >= 2 && p.towers[cobras[1]].path2 < 4 {
                    // 2-4 Misdirection bounces MOABs/BFBs back!
                    try_upgrade(cobras[1], 1, &mut cash, actions);
                }
            }
            MetaLoadout::HeliFarmIce => {
                let helis = collect_kind(TowerKind::HeliPilot);
                let ices = collect_kind(TowerKind::IceTower);
                if ices.is_empty() {
                    // Cheap $350 Ice opener holds R1-R3 cleanly instead of sitting undefended waiting for $1,600 Heli!
                    need_defense = true;
                    try_place(TowerKind::IceTower, 0, &mut cash, actions);
                } else if p.towers[ices[0]].path1 < 2 && (round <= 3 || early_rush) {
                    need_defense = true;
                    try_upgrade(ices[0], 0, &mut cash, actions);
                } else if is_multilane && helis.is_empty() && ices.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::IceTower, 1, &mut cash, actions);
                } else if helis.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::HeliPilot, 4, &mut cash, actions);
                } else if (round >= 4 || early_rush) && p.towers[helis[0]].path1 < 2 {
                    // 1-0 Quad Darts -> 2-0 Pursuit tracks ALL lanes globally!
                    need_defense = true;
                    try_upgrade(helis[0], 0, &mut cash, actions);
                } else if (round >= 6 || heavy_early_rush) && p.towers[helis[0]].path1 < 3 {
                    // 3-0 Razor Rotors shreds Leads & grouped R6-R12 rushes!
                    need_defense = true;
                    try_upgrade(helis[0], 0, &mut cash, actions);
                } else if (round >= 10 || has_camo) && p.towers[helis[0]].path2 < 2 {
                    need_defense = true;
                    try_upgrade(helis[0], 1, &mut cash, actions);
                } else if round >= 12 && !ices.is_empty() && p.towers[ices[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(ices[0], 0, &mut cash, actions);
                } else if round >= 12 && !ices.is_empty() && p.towers[ices[0]].path2 < 3 {
                    need_defense = true;
                    try_upgrade(ices[0], 1, &mut cash, actions);
                } else if round >= 15 && helis.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::HeliPilot, 5, &mut cash, actions);
                } else if round >= 16 && helis.len() >= 2 && p.towers[helis[1]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(helis[1], 0, &mut cash, actions);
                } else if round >= 16 && helis.len() >= 2 && p.towers[helis[1]].path2 < 4 {
                    // 2-4 Support Chinook crates ($1,500 + 10 lives) + Downdraft stall
                    try_upgrade(helis[1], 1, &mut cash, actions);
                } else if round >= 17 && !ices.is_empty() && p.towers[ices[0]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(ices[0], 1, &mut cash, actions);
                } else if round >= 18 && p.towers[helis[0]].path1 < 4 {
                    try_upgrade(helis[0], 0, &mut cash, actions);
                }
            }
            MetaLoadout::BoomerFarmSub => {
                let boomers = collect_kind(TowerKind::BoomerangThrower);
                let subs = collect_kind(TowerKind::MonkeySub);
                let has_water = map.water_frac > 0.01;
                if boomers.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::BoomerangThrower, 0, &mut cash, actions);
                } else if (round >= 2 || early_rush) && p.towers[boomers[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(boomers[0], 0, &mut cash, actions);
                } else if has_water && (round >= 3 || early_rush) && subs.is_empty() {
                    // Cheap $350 homing Monkey Sub catches fast R4-R6 Pinks that Boomerangs whiff!
                    need_defense = true;
                    try_place(TowerKind::MonkeySub, 0, &mut cash, actions);
                } else if !subs.is_empty() && (round >= 4 || early_rush) && p.towers[subs[0]].path2 < 1 {
                    need_defense = true;
                    try_upgrade(subs[0], 1, &mut cash, actions);
                } else if (is_multilane || early_rush || round >= 4) && boomers.len() < 2 {
                    // 2nd Boomer covers split-path / 2nd lane & stops R4-R6 Pink/Black rushes!
                    need_defense = true;
                    try_place(TowerKind::BoomerangThrower, 1, &mut cash, actions);
                } else if (round >= 4 || early_rush) && p.towers[boomers[0]].path1 < 3 {
                    // 3-0 Glaive Ricochet shreds R4-R9 grouped rushes!
                    need_defense = true;
                    try_upgrade(boomers[0], 0, &mut cash, actions);
                } else if (round >= 4 || early_rush) && boomers.len() >= 2 && p.towers[boomers[1]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(boomers[1], 0, &mut cash, actions);
                } else if (round >= 6 || heavy_early_rush) && boomers.len() >= 2 && p.towers[boomers[1]].path1 < 3 {
                    need_defense = true;
                    try_upgrade(boomers[1], 0, &mut cash, actions);
                } else if (round >= 8 || has_lead) && p.towers[boomers[0]].path2 < 2 {
                    need_defense = true;
                    try_upgrade(boomers[0], 1, &mut cash, actions);
                } else if has_water && (round >= 10 || has_camo) && subs.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::MonkeySub, 0, &mut cash, actions);
                } else if !subs.is_empty() && round >= 10 && p.towers[subs[0]].path1 < 4 {
                    need_defense = true;
                    try_upgrade(subs[0], 0, &mut cash, actions);
                } else if round >= 12 && boomers.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::BoomerangThrower, 1, &mut cash, actions);
                } else if boomers.len() >= 2 && round >= 12 && p.towers[boomers[1]].path2 < 4 {
                    need_defense = true;
                    try_upgrade(boomers[1], 1, &mut cash, actions);
                } else if has_water && round >= 18 && subs.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::MonkeySub, 1, &mut cash, actions);
                } else if subs.len() >= 2 && round >= 19 && p.towers[subs[1]].path2 < 4 {
                    try_upgrade(subs[1], 1, &mut cash, actions);
                }
            }
            MetaLoadout::NinjaIceVillage => {
                // Authentic BTDB1 Pure-Eco Ninja-Ice-Village (Eco NIV):
                // Bloonjitsu (4-2) + Sabo (1-4) + Ice Shards/AZ (2-4) + Arctic Wind/Viral Frost (4-2) + MIB/CTA Village (2-4)
                let ninjas = collect_kind(TowerKind::NinjaMonkey);
                let ices = collect_kind(TowerKind::IceTower);
                let villages = collect_kind(TowerKind::MonkeyVillage);
                let try_place_village = |anchor: (f32, f32), cash: &mut f32, actions: &mut Vec<Action>| -> bool {
                    let cost = crate::tower::Tower::base_cost(TowerKind::MonkeyVillage, &cfg.towers);
                    if *cash + 1e-4 < cost {
                        return false;
                    }
                    if let Some((x, y)) = Self::pick_village_spot(state, player_idx, anchor) {
                        *cash -= cost;
                        actions.push(Action::Place { kind: TowerKind::MonkeyVillage, x, y });
                        return true;
                    }
                    false
                };
                if ninjas.is_empty() {
                    need_defense = true;
                    try_place(TowerKind::NinjaMonkey, 0, &mut cash, actions);
                } else {
                    let n0 = ninjas[0];
                    if p.towers[n0].path1 < 1 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 3 || early_rush) && p.towers[n0].path1 < 2 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 5 || early_rush) && p.towers[n0].path1 < 3 {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if (round >= 6 || early_rush) && p.towers[n0].path2 < 1 {
                        need_defense = true;
                        try_upgrade(n0, 1, &mut cash, actions);
                    } else if heavy_early_rush && ninjas.len() < 2 {
                        need_defense = true;
                        try_place(TowerKind::NinjaMonkey, 1, &mut cash, actions);
                    } else if heavy_early_rush && ninjas.len() >= 2 && p.towers[ninjas[1]].path1 < 2 {
                        need_defense = true;
                        try_upgrade(ninjas[1], 0, &mut cash, actions);
                    } else if (round >= 8 || has_lead)
                        && !ices.iter().any(|&i| p.towers[i].path1 >= 2)
                        && !ninjas.iter().any(|&i| p.towers[i].path2 >= 3)
                    {
                        // Authentic Eco-NIV: cheap $950 2-0 Snap Freeze Ice pops R10-R11 Leads before 1-3 Flash Bomb & 2-3 Shards!
                        need_defense = true;
                        if ices.is_empty() {
                            try_place(TowerKind::IceTower, 2, &mut cash, actions);
                        } else {
                            try_upgrade(ices[0], 0, &mut cash, actions);
                        }
                    } else if (round >= 10 || (has_lead && round >= 11)) && !ninjas.iter().any(|&i| p.towers[i].path2 >= 3) {
                        need_defense = true;
                        if ninjas.len() < 2 {
                            try_place(TowerKind::NinjaMonkey, 1, &mut cash, actions);
                        } else {
                            let n1 = ninjas[1];
                            if p.towers[n1].path2 < 3 {
                                try_upgrade(n1, 1, &mut cash, actions);
                            }
                        }
                    } else if ninjas.len() >= 2 && p.towers[ninjas[1]].path1 < 1 {
                        need_defense = true;
                        try_upgrade(ninjas[1], 0, &mut cash, actions);
                    } else if round >= 10 && p.towers[n0].path1 < 4 && (p.eco >= 560.0 || threat_rbe >= 60 || round >= 12) {
                        need_defense = true;
                        try_upgrade(n0, 0, &mut cash, actions);
                    } else if round >= 11 && villages.is_empty() && (p.eco >= 680.0 || round >= 13) {
                        // Early Village buffs 4-1 Bloonjitsu + 1-3 Flash Bomb + Ice with Jungle Drums & MIB!
                        need_defense = true;
                        let anchor = (p.towers[n0].x, p.towers[n0].y);
                        try_place_village(anchor, &mut cash, actions);
                    } else if !villages.is_empty() && round >= 12 && p.towers[villages[0]].path1 < 2 && (p.eco >= 780.0 || threat_rbe >= 70) {
                        // 2-0 Jungle Drums (+18% attack speed +25% range)
                        need_defense = true;
                        try_upgrade(villages[0], 0, &mut cash, actions);
                    } else if round >= 12 && ices.is_empty() && (p.eco >= 820.0 || threat_rbe >= 70) {
                        need_defense = true;
                        try_place(TowerKind::IceTower, 2, &mut cash, actions);
                    } else if round >= 12 && !ices.is_empty() && p.towers[ices[0]].path1 < 2 && (p.eco >= 850.0 || threat_rbe >= 70) {
                        need_defense = true;
                        try_upgrade(ices[0], 0, &mut cash, actions);
                    } else if round >= 13 && !ices.is_empty() && p.towers[ices[0]].path2 < 3 && (p.eco >= 950.0 || threat_rbe >= 80) {
                        // 2-3 Ice Shards shreds grouped R13+ bloons!
                        need_defense = true;
                        try_upgrade(ices[0], 1, &mut cash, actions);
                    } else if !villages.is_empty() && round >= 14 && p.towers[villages[0]].path2 < 1 && (p.eco >= 1050.0 || threat_rbe >= 80) {
                        // 2-1 Monkey Fort (+1 pierce to all Ninjas/Ices in range)
                        need_defense = true;
                        try_upgrade(villages[0], 1, &mut cash, actions);
                    } else if !villages.is_empty() && round >= 15 && p.towers[villages[0]].path2 < 3 && (p.eco >= 1250.0 || has_moab) {
                        // 2-2 Radar -> 2-3 MIB (Normal damage type + Camo to Ice & Ninjas!)
                        need_defense = true;
                        try_upgrade(villages[0], 1, &mut cash, actions);
                    } else if round >= 15 && p.towers[n0].path2 < 2 && p.eco >= 1350.0 {
                        need_defense = true;
                        try_upgrade(n0, 1, &mut cash, actions);
                    } else if round >= 16 && ninjas.len() >= 2 && p.towers[ninjas[1]].path2 < 4 && (p.eco >= 1450.0 || has_moab) {
                        // 1-4 Sabotage Supply Lines
                        need_defense = true;
                        try_upgrade(ninjas[1], 1, &mut cash, actions);
                    } else if round >= 17 && !ices.is_empty() && p.towers[ices[0]].path2 < 4 && (p.eco >= 1650.0 || has_moab) {
                        // 2-4 Absolute Zero
                        need_defense = true;
                        try_upgrade(ices[0], 1, &mut cash, actions);
                    } else if round >= 18 && ices.len() < 2 {
                        // 2nd Ice for 3-2 Arctic Wind -> 4-2 Viral Frost stall!
                        need_defense = true;
                        try_place(TowerKind::IceTower, 3, &mut cash, actions);
                    } else if ices.len() >= 2 && round >= 18 && p.towers[ices[1]].path1 < 3 {
                        need_defense = true;
                        try_upgrade(ices[1], 0, &mut cash, actions);
                    } else if ices.len() >= 2 && round >= 18 && p.towers[ices[1]].path2 < 2 {
                        need_defense = true;
                        try_upgrade(ices[1], 1, &mut cash, actions);
                    } else if !villages.is_empty() && round >= 19 && p.towers[villages[0]].path2 < 4 {
                        // 2-4 Call to Arms (+50% attack speed & +3 pierce burst!)
                        try_upgrade(villages[0], 1, &mut cash, actions);
                    } else if ices.len() >= 2 && round >= 20 && p.towers[ices[1]].path1 < 4 {
                        // 4-2 Viral Frost
                        try_upgrade(ices[1], 0, &mut cash, actions);
                    } else if round >= 18 && (has_moab || cash > 5500.0) && ninjas.len() < 5 {
                        // Stack extra 4-2 Bloonjitsus under MIB/CTA Village for late-game MOAB/BFB/ZOMG DPS
                        if let Some(&ni) = ninjas.iter().find(|&&i| p.towers[i].path2 < 3 && p.towers[i].path1 < 4) {
                            try_upgrade(ni, 0, &mut cash, actions);
                        } else if let Some(&ni) = ninjas.iter().find(|&&i| p.towers[i].path1 == 4 && p.towers[i].path2 < 2) {
                            try_upgrade(ni, 1, &mut cash, actions);
                        } else {
                            try_place(TowerKind::NinjaMonkey, ninjas.len() + 2, &mut cash, actions);
                        }
                    }
                }
            }
            MetaLoadout::HeliIceVillage => {
                // Authentic BTDB1 Pure-Eco Heli-Ice-Village (Eco HIV):
                // Snap Freeze opener -> 3-2 Razor Rotors -> 4-2 Apache + 2-4 Chinook + 2-4 AZ + 4-2 Viral Frost + 2-4 MIB/CTA Village
                let helis = collect_kind(TowerKind::HeliPilot);
                let ices = collect_kind(TowerKind::IceTower);
                let villages = collect_kind(TowerKind::MonkeyVillage);
                let try_place_village = |anchor: (f32, f32), cash: &mut f32, actions: &mut Vec<Action>| -> bool {
                    let cost = crate::tower::Tower::base_cost(TowerKind::MonkeyVillage, &cfg.towers);
                    if *cash + 1e-4 < cost {
                        return false;
                    }
                    if let Some((x, y)) = Self::pick_village_spot(state, player_idx, anchor) {
                        *cash -= cost;
                        actions.push(Action::Place { kind: TowerKind::MonkeyVillage, x, y });
                        return true;
                    }
                    false
                };
                if ices.is_empty() {
                    // Cheap $350 Ice opener holds R1-R2 while rushing $1,600 Heli by R3!
                    need_defense = true;
                    try_place(TowerKind::IceTower, 0, &mut cash, actions);
                } else if p.towers[ices[0]].path1 < 2 {
                    // 2-0 Snap Freeze actually pops 1 layer per freeze (1-0 does 0 dmg!) + pops Leads!
                    need_defense = true;
                    try_upgrade(ices[0], 0, &mut cash, actions);
                } else if is_multilane && helis.is_empty() && ices.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::IceTower, 1, &mut cash, actions);
                } else if helis.is_empty() && (round >= 2 || early_rush || cash >= 1600.0) {
                    need_defense = true;
                    try_place(TowerKind::HeliPilot, 4, &mut cash, actions);
                } else if !helis.is_empty() && (round >= 3 || early_rush) && p.towers[helis[0]].path1 < 2 {
                    need_defense = true;
                    try_upgrade(helis[0], 0, &mut cash, actions);
                } else if !helis.is_empty() && (round >= 5 || early_rush) && p.towers[helis[0]].path1 < 3 {
                    // 3-0 Razor Rotors shreds Leads & grouped mid-game sends
                    need_defense = true;
                    try_upgrade(helis[0], 0, &mut cash, actions);
                } else if !helis.is_empty() && (round >= 10 || has_camo) && p.towers[helis[0]].path2 < 2 {
                    // 3-2 IFR Camo detection
                    need_defense = true;
                    try_upgrade(helis[0], 1, &mut cash, actions);
                } else if round >= 11 && villages.is_empty() && (p.eco >= 680.0 || round >= 13) {
                    need_defense = true;
                    let anchor = (p.towers[ices[0]].x, p.towers[ices[0]].y);
                    try_place_village(anchor, &mut cash, actions);
                } else if !villages.is_empty() && round >= 12 && p.towers[villages[0]].path1 < 2 && (p.eco >= 780.0 || threat_rbe >= 70) {
                    // 2-0 Jungle Drums
                    need_defense = true;
                    try_upgrade(villages[0], 0, &mut cash, actions);
                } else if round >= 12 && p.towers[ices[0]].path1 < 2 && (p.eco >= 820.0 || threat_rbe >= 70) {
                    need_defense = true;
                    try_upgrade(ices[0], 0, &mut cash, actions);
                } else if round >= 13 && p.towers[ices[0]].path2 < 3 && (p.eco >= 920.0 || threat_rbe >= 80) {
                    // 2-3 Ice Shards
                    need_defense = true;
                    try_upgrade(ices[0], 1, &mut cash, actions);
                } else if !villages.is_empty() && round >= 14 && p.towers[villages[0]].path2 < 3 && (p.eco >= 1150.0 || has_moab) {
                    // 2-1 Monkey Fort -> 2-2 Radar -> 2-3 MIB
                    need_defense = true;
                    try_upgrade(villages[0], 1, &mut cash, actions);
                } else if round >= 15 && helis.len() < 2 && (p.eco >= 1300.0 || has_moab) {
                    need_defense = true;
                    try_place(TowerKind::HeliPilot, 5, &mut cash, actions);
                } else if helis.len() >= 2 && round >= 15 && p.towers[helis[1]].path1 < 2 && (p.eco >= 1350.0 || has_moab) {
                    need_defense = true;
                    try_upgrade(helis[1], 0, &mut cash, actions);
                } else if helis.len() >= 2 && round >= 16 && p.towers[helis[1]].path2 < 4 && (p.eco >= 1450.0 || has_moab) {
                    // 2-3 Downdraft -> 2-4 Support Chinook ($1,500 + 10 lives crates!)
                    need_defense = true;
                    try_upgrade(helis[1], 1, &mut cash, actions);
                } else if round >= 17 && p.towers[ices[0]].path2 < 4 && (p.eco >= 1650.0 || has_moab) {
                    // 2-4 Absolute Zero
                    need_defense = true;
                    try_upgrade(ices[0], 1, &mut cash, actions);
                } else if !helis.is_empty() && round >= 18 && p.towers[helis[0]].path1 < 4 {
                    // 4-2 Apache Dartship
                    try_upgrade(helis[0], 0, &mut cash, actions);
                } else if round >= 18 && ices.len() < 2 {
                    need_defense = true;
                    try_place(TowerKind::IceTower, 1, &mut cash, actions);
                } else if ices.len() >= 2 && round >= 18 && p.towers[ices[1]].path1 < 4 {
                    // 3-2 Arctic Wind -> 4-2 Viral Frost
                    if p.towers[ices[1]].path1 < 3 {
                        try_upgrade(ices[1], 0, &mut cash, actions);
                    } else if p.towers[ices[1]].path2 < 2 {
                        try_upgrade(ices[1], 1, &mut cash, actions);
                    } else {
                        try_upgrade(ices[1], 0, &mut cash, actions);
                    }
                } else if !villages.is_empty() && round >= 19 && p.towers[villages[0]].path2 < 4 {
                    // 2-4 Call to Arms
                    try_upgrade(villages[0], 1, &mut cash, actions);
                } else if round >= 20 && (has_moab || cash > 7000.0) && helis.len() < 4 {
                    // Stack additional 4-2 Apache Dartships late-game
                    if let Some(&hi) = helis.iter().find(|&&i| p.towers[i].path2 < 3 && p.towers[i].path1 < 4) {
                        try_upgrade(hi, 0, &mut cash, actions);
                    } else if let Some(&hi) = helis.iter().find(|&&i| p.towers[i].path1 == 4 && p.towers[i].path2 < 2) {
                        try_upgrade(hi, 1, &mut cash, actions);
                    } else {
                        try_place(TowerKind::HeliPilot, 6 + helis.len(), &mut cash, actions);
                    }
                }
            }
        }

        // 3. Aggressive Farming (authentic BTDB1 2-0 -> 3-0 Plantation scaling; COBRA uses Wired Funds; NIV/HIV use pure Eco!)
        let is_pure_eco = matches!(self.loadout, MetaLoadout::NinjaIceVillage | MetaLoadout::HeliIceVillage);
        let uses_farms = !is_pure_eco && self.loadout != MetaLoadout::CobraBombMortar;
        if need_defense
            && actions.is_empty()
            && max_frac > 0.55
            && (threat_rbe >= 25 || (early_rush && p.lives < 110))
        {
            if let Some(&fi) = farms.last() {
                actions.push(Action::Sell { tower_id: p.towers[fi].id });
            }
        }
        if uses_farms && !need_defense && !early_rush && round <= 21 {
            if let Some(&fi) = farms.iter().find(|&&i| p.towers[i].path1 < 2) {
                try_upgrade(fi, 0, &mut cash, actions);
            } else if farms.len() < 3 && round <= 14 {
                try_place(TowerKind::BananaFarm, 0, &mut cash, actions);
            } else if let Some(&fi) = farms.iter().find(|&&i| p.towers[i].path1 == 2) {
                try_upgrade(fi, 0, &mut cash, actions);
            } else if farms.len() < 5 && cash >= 1200.0 {
                try_place(TowerKind::BananaFarm, 0, &mut cash, actions);
            }
        }

        // 4. Authentic BTDB1 eco engine (Pure-Eco NIV/HIV) + pressure/counter-rush sends via `cfg.bot_sends`
        let opp = &state.players[1 - player_idx];
        if state.pregame_remaining_s <= 0.0
            && round >= 2
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let bs = &cfg.bot_sends;
            if is_pure_eco {
                // Constant grouped eco scaling R2..R20 (stopping at R21+ or >=3000 eco) + R18/R20/R22/R24 counter-rushes!
                let urgent_threat = has_moab || early_rush || (threat_rbe >= 55 && max_frac > 0.35) || p.lives < 90;
                let eco_target = match round {
                    2..=3 => 310.0,
                    4..=5 => 390.0,
                    6..=7 => 510.0,
                    8..=9 => 660.0,
                    10..=11 => 880.0,
                    12..=14 => 1350.0,
                    15..=17 => 1950.0,
                    18..=20 => 2700.0,
                    _ => 3000.0,
                };
                // 4a. Authentic R10+ 0-Lead/0-Camo punishes + R18/R20/R22/R24 counter-rushes!
                let mut sent_rush = false;
                if self.aggressive_sends && !urgent_threat {
                    let opp_has_camo = opp.towers.iter().any(|t| t.detects_camo());
                    let opp_has_lead = opp.towers.iter().any(|t| t.pops_lead());
                    let rush_opt: Option<(Option<usize>, f32, bool)> = if round >= 12 && !opp_has_camo {
                        if round >= 13 && cash >= 2600.0 {
                            Some((bs.camo_regrow_rainbows, 400.0, true))
                        } else if cash >= 250.0 {
                            Some((bs.camo_leads, 50.0, true))
                        } else {
                            None
                        }
                    } else if round >= 10 && !opp_has_lead && cash >= 140.0 {
                        Some((bs.spaced_leads, 50.0, opp.incoming_sends.len() >= 1))
                    } else if need_defense {
                        None
                    } else if round >= 24 && cash >= 13000.0 {
                        Some((bs.fc_zomg.or(bs.zomg), 2500.0, true))
                    } else if round >= 22 && cash >= 11500.0 {
                        Some((bs.zomg, 2200.0, true))
                    } else if round >= 20 && (p.eco >= 1600.0 || cash >= 8500.0) {
                        Some((if round >= 22 { bs.fc_bfb.or(bs.bfb) } else { bs.bfb }, 2500.0, true))
                    } else if round >= 18 && (p.eco >= 1400.0 || cash >= 6500.0) {
                        Some((if round >= 20 { bs.fc_moab.or(bs.moab) } else { bs.moab }, 2200.0, true))
                    } else {
                        None
                    };
                    if let Some((Some(send_idx), reserve, want_bb)) = rush_opt {
                        let spec = &cfg.sends[send_idx];
                        if spec.is_available(round)
                            && p.send_cooldowns[send_idx] <= 0.0
                            && cash >= spec.cost + reserve
                        {
                            if want_bb && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0 {
                                actions.push(Action::BloonBoost);
                            }
                            actions.push(Action::SendBloon { send_idx });
                            sent_rush = true;
                        }
                    }
                }
                // 4b. Continuous grouped eco sends R2..R20 while keeping safe defense cash reserve!
                // On R2..R7 (cheap upgrades <= $850), eco smoothly even while saving; on R8+, pause eco briefly
                // during `need_defense` so expensive milestones (Flash Bomb / Bloonjitsu / Village / MIB / AZ / Apache) never starve!
                // Pause eco on HeliIceVillage until Heli #1 is online (round >= 2) so $1,600 Heli lands by R3!
                let hiv_saving_heli = self.loadout == MetaLoadout::HeliIceVillage
                    && round >= 2
                    && !p.towers.iter().any(|t| t.kind == TowerKind::HeliPilot);
                let allow_eco_while_saving = round <= 7 && p.eco < eco_target * 0.85 && !hiv_saving_heli;
                if !sent_rush
                    && round <= 20
                    && p.eco < 3000.0
                    && !urgent_threat
                    && (!need_defense || allow_eco_while_saving)
                {
                    let eco_send = match round {
                        2..=3 => bs.grouped_reds,
                        4..=5 => bs.grouped_blues,
                        6..=7 => bs.grouped_greens,
                        8..=9 => bs.grouped_yellows,
                        10 => bs.grouped_pinks,
                        11 => bs.grouped_whites,
                        12..=15 => bs.grouped_blacks,
                        16..=20 => {
                            if cash >= 1800.0 {
                                bs.grouped_zebras
                            } else {
                                bs.grouped_pinks
                            }
                        }
                        _ => None,
                    };
                    let safe_reserve = if !need_defense {
                        match round {
                            2..=7 => 120.0,
                            8..=12 => 260.0,
                            13..=17 => 500.0,
                            _ => 1000.0,
                        }
                    } else {
                        match round {
                            2..=5 => 220.0,
                            6..=9 => 400.0,
                            10..=14 => 750.0,
                            _ => 1400.0,
                        }
                    };
                    if let Some(send_idx) = eco_send {
                        let spec = &cfg.sends[send_idx];
                        if spec.is_available(round)
                            && p.send_cooldowns[send_idx] <= 0.0
                            && cash >= spec.cost + safe_reserve
                        {
                            actions.push(Action::SendBloon { send_idx });
                        }
                    }
                }
            } else if self.aggressive_sends && (!need_defense || (round >= 10 && !opp.towers.iter().any(|t| t.pops_lead())) || (round >= 12 && !opp.towers.iter().any(|t| t.detects_camo()))) {
                let opp_has_lead = opp.towers.iter().any(|t| t.pops_lead());
                let opp_has_camo = opp.towers.iter().any(|t| t.detects_camo());
                let offensive_push_bonus = p
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::Cobra && t.path1 >= 4)
                    .count()
                    .min(3) as u32;
                let eff_round = round + offensive_push_bonus;
                let send_opt = if round >= 12 && !opp_has_camo {
                    if round >= 13 && cash >= 2200.0 { bs.camo_regrow_rainbows } else { bs.camo_leads }
                } else if round >= 10 && !opp_has_lead {
                    bs.spaced_leads
                } else if need_defense {
                    None
                } else {
                    match eff_round {
                        2..=3 => bs.grouped_reds,
                        4..=5 => bs.spaced_pinks,
                        6..=7 => bs.grouped_greens,
                        8..=9 => bs.grouped_yellows,
                        10 => bs.spaced_leads,
                        11 => bs.grouped_whites,
                        12 => bs.camo_leads,
                        13..=17 => bs.camo_regrow_rainbows,
                        18..=19 => bs.moab,
                        20..=21 => bs.bfb,
                        22..=23 => bs.zomg,
                        _ => bs.fc_zomg.or(bs.zomg),
                    }
                };
                if let Some(send_idx) = send_opt {
                    let spec = &cfg.sends[send_idx];
                    let lethal_punish = (round >= 10 && !opp_has_lead) || (round >= 12 && !opp_has_camo);
                    let reserve = if lethal_punish { 50.0 } else if eff_round >= 18 { 600.0 } else { 200.0 };
                    if spec.is_available(eff_round)
                        && cash >= spec.cost + reserve
                        && p.send_cooldowns[send_idx] <= 0.0
                    {
                        if (lethal_punish || matches!(
                            spec.bloon,
                            BloonKind::Rainbow | BloonKind::Moab | BloonKind::Bfb | BloonKind::Zomg
                        )) && p.bloon_boosts_left > 0
                            && p.bloon_boost_cooldown_s <= 0.0
                        {
                            actions.push(Action::BloonBoost);
                        }
                        actions.push(Action::SendBloon { send_idx });
                    }
                }
            }
        }
    }
}

impl Bot for MetaLoadoutBot {
    fn name(&self) -> &str {
        match self.loadout {
            MetaLoadout::NinjaFarmIce => "Meta-NinjaFarmIce",
            MetaLoadout::TackFarmWiz => "Meta-TackFarmWiz",
            MetaLoadout::BoatFarmWiz => "Meta-BoatFarmWiz",
            MetaLoadout::NinjaFarmMortar => "Meta-NinjaFarmMortar",
            MetaLoadout::CobraBombMortar => "Meta-CobraBombMortar",
            MetaLoadout::HeliFarmIce => "Meta-HeliFarmIce",
            MetaLoadout::BoomerFarmSub => "Meta-BoomerFarmSub",
            MetaLoadout::NinjaIceVillage => "Meta-NinjaIceVillage",
            MetaLoadout::HeliIceVillage => "Meta-HeliIceVillage",
        }
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

/// Authentic BTDB1 High-Elo Upgraded-Farm Defensive DFA Reference Bot (`bot_id = 22`).
/// 100% map-agnostic native Rust port of `DFAReferenceController` (`outscale` mode, `close_round = 20`):
///   - Uses `V5OracleCandidates` directly when provided (zero extra oracle cost!), falling back cleanly
///     to `SpatialGrid` / `TacticalZones` when `oracle` is `None`.
///   - Authentic `2-0 -> 3-0 -> 4-2` Plantation/Republic/BRF farming, `0-3`/`2-3` Trip Darts,
///     `4-2` Juggs (primary + exit-zone), `1-3` ODS Ace, emergency `SMFC` & `GZ` buy-nuke-sell,
///     liquidity-checked farm liquidation on R11-R16 / MOAB / BFB emergencies, conserved TBs/Spikes,
///     and R20+ Bloon-Boosted FC-MOAB / BFB / ZOMG closing.
pub struct DfaReferenceBot {
    pub close_round: u32,
    cached_map_slug: String,
    order_dart_trip: Vec<usize>,
    order_dart_jugg: Vec<usize>,
    order_dart_smfc: Vec<usize>,
    order_dart_jugg_exit: Vec<usize>,
    order_dart_trip_exit: Vec<usize>,
    order_farm_pack: Vec<usize>,
    order_ace_ods: Vec<usize>,
}

#[derive(Clone, Copy)]
enum DfaRefRole {
    DartTrip,
    DartJugg,
    DartSmfc,
    DartJuggExit,
    DartTripExit,
    FarmPack,
    AceOds,
}

#[derive(Clone, Copy, Default)]
struct DfaRefBloonStats {
    rbe: f32,
    rbe_40: f32,
    rbe_45: f32,
    rbe_55: f32,
    rbe_65: f32,
    rbe_75: f32,
    non_moab_rbe: f32,
    non_moab_rbe_40: f32,
    non_moab_rbe_45: f32,
    non_moab_rbe_55: f32,
    non_moab_rbe_65: f32,
    max_non_moab_frac: f32,
    max_frac: f32,
    max_layer: i32,
    max_layer_35: i32,
    has_camo: bool,
    has_regrow: bool,
    has_lead: bool,
    moab_hp: f32,
    max_moab_frac: f32,
    non_zomg_moab_hp: f32,
    max_non_zomg_moab_frac: f32,
    damaged_zomg_hp: f32,
    max_damaged_zomg_frac: f32,
    zomg_max_frac: f32,
}

impl DfaRefBloonStats {
    #[inline]
    fn empty() -> Self {
        Self {
            max_layer: -1,
            max_layer_35: -1,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy)]
struct DfaRefTowerInfo {
    idx: usize,
    id: u32,
    slot_key: u32,
    p1: u8,
    p2: u8,
    ab_ready: bool,
    smfc_on: bool,
    sell_val: f32,
    sent_frac: f32,
    is_exit: bool,
}

impl DfaReferenceBot {
    pub fn new() -> Self {
        Self::with_close_round(20)
    }

    pub fn with_close_round(close_round: u32) -> Self {
        Self {
            close_round,
            cached_map_slug: String::new(),
            order_dart_trip: Vec::new(),
            order_dart_jugg: Vec::new(),
            order_dart_smfc: Vec::new(),
            order_dart_jugg_exit: Vec::new(),
            order_dart_trip_exit: Vec::new(),
            order_farm_pack: Vec::new(),
            order_ace_ods: Vec::new(),
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        // Stateless per-match strategic logic; preserve cached map oracle orders across episodes!
    }

    fn ensure_oracle_cache(&mut self, orc: &V5OracleCandidates) {
        if self.cached_map_slug == orc.map_slug && !self.order_dart_trip.is_empty() {
            return;
        }
        self.cached_map_slug.clear();
        self.cached_map_slug.push_str(&orc.map_slug);

        let build_sorted = |feats: &[[f32; crate::placement_oracle::V5_ORACLE_FEAT_DIM]], col: usize, tie_col: usize| -> Vec<usize> {
            let mut idxs: Vec<usize> = feats
                .iter()
                .enumerate()
                .filter(|(_, f)| f[0] > 0.5)
                .map(|(i, _)| i)
                .collect();
            idxs.sort_by(|&a, &b| {
                feats[b][col]
                    .total_cmp(&feats[a][col])
                    .then_with(|| feats[b][tie_col].total_cmp(&feats[a][tie_col]))
                    .then_with(|| a.cmp(&b))
            });
            idxs
        };

        let df = &orc.cand_feats[0];
        let ff = &orc.cand_feats[1];
        let af = &orc.cand_feats[2];

        self.order_dart_trip = build_sorted(df, 3, 7);
        self.order_dart_jugg = build_sorted(df, 4, 7);
        self.order_dart_smfc = build_sorted(df, 5, 7);
        self.order_farm_pack = build_sorted(ff, 3, 8);
        self.order_ace_ods = build_sorted(af, 3, 7);

        // Map-agnostic exit-zone Juggernaut list: preserve dart_jugg ranking for sent_frac >= 0.65, then fallback.
        let mut jugg_exit = Vec::with_capacity(self.order_dart_jugg.len());
        for &idx in &self.order_dart_jugg {
            if df[idx][15] >= 0.65 {
                jugg_exit.push(idx);
            }
        }
        for &idx in &self.order_dart_jugg {
            if df[idx][15] < 0.65 {
                jugg_exit.push(idx);
            }
        }
        self.order_dart_jugg_exit = jugg_exit;

        // Map-agnostic exit-zone Trip Dart cleanup list: highest score_sent with sent_frac >= 0.78, then dart_trip fallback.
        let mut trip_exit: Vec<usize> = df
            .iter()
            .enumerate()
            .filter(|(_, f)| f[0] > 0.5 && f[15] >= 0.78)
            .map(|(i, _)| i)
            .collect();
        trip_exit.sort_by(|&a, &b| {
            df[b][7]
                .total_cmp(&df[a][7])
                .then_with(|| df[b][3].total_cmp(&df[a][3]))
                .then_with(|| a.cmp(&b))
        });
        for &idx in &self.order_dart_trip {
            if df[idx][15] < 0.78 {
                trip_exit.push(idx);
            }
        }
        self.order_dart_trip_exit = trip_exit;
    }

    #[inline]
    fn dart_sent_frac_lookup(
        state: &MatchState,
        oracle: Option<&V5OracleCandidates>,
        tx: f32,
        ty: f32,
    ) -> f32 {
        let map = &state.map;
        if let Some(orc) = oracle {
            let x_norm = (tx / map.width.max(1.0)).clamp(0.0, 1.0);
            let y_norm = (ty / map.height.max(1.0)).clamp(0.0, 1.0);
            let mut best_d2 = f32::INFINITY;
            let mut best_sf = 0.5_f32;
            for f in &orc.cand_feats[0] {
                if f[0] <= 0.5 {
                    continue;
                }
                let dx = f[1] - x_norm;
                let dy = f[2] - y_norm;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_sf = f[15];
                }
            }
            return best_sf;
        }
        let sg = &map.spatial_grid;
        let gx = ((tx * sg.inv_cell_w) as isize).clamp(0, crate::map::SPATIAL_W as isize - 1) as usize;
        let gy = ((ty * sg.inv_cell_h) as isize).clamp(0, crate::map::SPATIAL_H as isize - 1) as usize;
        sg.cell_feats[gy * crate::map::SPATIAL_W + gx][10]
    }

    fn pick_spatial_dart_exit(
        state: &MatchState,
        player_idx: usize,
        min_sent_frac: f32,
        prefer_straight: bool,
    ) -> Option<(f32, f32)> {
        let map = &state.map;
        let p = &state.players[player_idx];
        let cfg = &state.config;
        let sg = &map.spatial_grid;
        let live = sg.compute_coarse_masks(&p.towers, &cfg.towers);
        let dmask = &live.coarse[0];

        let mut best_pos: Option<(f32, f32)> = None;
        let mut best_score = f32::NEG_INFINITY;
        for w in 0..crate::map::SPATIAL_WORDS {
            let mut bits = dmask[w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let idx = (w << 6) + tz;
                bits &= bits - 1;
                if idx >= crate::map::SPATIAL_CELLS {
                    break;
                }
                let f = sg.cell_feats[idx];
                if f[10] < min_sent_frac {
                    continue;
                }
                let score = if prefer_straight {
                    f[6] * 1.4 + f[5] * 0.45 + f[4] * 0.15
                } else {
                    f[4] * 1.35 + f[5] * 0.70 + f[7] * 0.20
                };
                if score <= best_score {
                    continue;
                }
                let fbits = sg.fine_mask_for_cell(0, idx, &p.towers, &cfg.towers);
                if fbits == 0 {
                    continue;
                }
                let sub = fbits.trailing_zeros() as usize;
                let [ax, ay] = sg.cell_sub_to_xy(idx, sub);
                best_score = score;
                best_pos = Some((ax, ay));
            }
        }
        best_pos.or_else(|| pick_spatial_dart_spot(state, player_idx, prefer_straight, 0.0))
    }

    fn pick_spatial_ace_spot(state: &MatchState, player_idx: usize) -> Option<(f32, f32)> {
        pick_spatial_ace_spot(state, player_idx)
    }

    fn pick_spot(
        &self,
        state: &MatchState,
        player_idx: usize,
        oracle: Option<&V5OracleCandidates>,
        role: DfaRefRole,
    ) -> Option<(f32, f32)> {
        let p = &state.players[player_idx];
        let map = &state.map;
        let cfg = &state.config;
        let kind = match role {
            DfaRefRole::FarmPack => TowerKind::BananaFarm,
            DfaRefRole::AceOds => TowerKind::MonkeyAce,
            _ => TowerKind::DartMonkey,
        };
        if let Some(orc) = oracle {
            let (kind_idx, order): (usize, &[usize]) = match role {
                DfaRefRole::DartTrip => (0, &self.order_dart_trip),
                DfaRefRole::DartJugg => (0, &self.order_dart_jugg),
                DfaRefRole::DartSmfc => (0, &self.order_dart_smfc),
                DfaRefRole::DartJuggExit => (0, &self.order_dart_jugg_exit),
                DfaRefRole::DartTripExit => (0, &self.order_dart_trip_exit),
                DfaRefRole::FarmPack => (1, &self.order_farm_pack),
                DfaRefRole::AceOds => (2, &self.order_ace_ods),
            };
            let xy = &orc.cand_xy[kind_idx];
            for &idx in order {
                let [x, y] = xy[idx];
                if p.can_place_tower(kind, x, y, map, cfg) {
                    return Some((x, y));
                }
            }
            return None;
        }
        match role {
            DfaRefRole::DartTrip => pick_spatial_dart_spot(state, player_idx, false, 0.0),
            DfaRefRole::DartJugg => pick_spatial_dart_spot(state, player_idx, true, 0.0),
            DfaRefRole::DartSmfc => pick_spatial_dart_spot(state, player_idx, false, 24.0),
            DfaRefRole::DartJuggExit => Self::pick_spatial_dart_exit(state, player_idx, 0.65, true),
            DfaRefRole::DartTripExit => Self::pick_spatial_dart_exit(state, player_idx, 0.78, false),
            DfaRefRole::FarmPack => pick_spatial_farm_spot(state, player_idx),
            DfaRefRole::AceOds => Self::pick_spatial_ace_spot(state, player_idx),
        }
    }

    fn pick_extra_smfc_spots(
        &self,
        state: &MatchState,
        player_idx: usize,
        oracle: Option<&V5OracleCandidates>,
        max_count: usize,
    ) -> Vec<(f32, f32)> {
        let mut spots = Vec::with_capacity(max_count);
        if max_count == 0 {
            return spots;
        }
        let p = &state.players[player_idx];
        let map = &state.map;
        let cfg = &state.config;
        let min_dist_sq = (2.0 * cfg.towers.dart_monkey.footprint_radius + 2.0).powi(2);
        if let Some(orc) = oracle {
            let xy = &orc.cand_xy[0];
            for &idx in &self.order_dart_smfc {
                let [x, y] = xy[idx];
                if !p.can_place_tower(TowerKind::DartMonkey, x, y, map, cfg) {
                    continue;
                }
                if spots.iter().any(|&(px, py): &(f32, f32)| (x - px) * (x - px) + (y - py) * (y - py) < min_dist_sq) {
                    continue;
                }
                spots.push((x, y));
                if spots.len() >= max_count {
                    break;
                }
            }
        } else if let Some(sp) = pick_spatial_dart_spot(state, player_idx, false, 24.0) {
            spots.push(sp);
        }
        spots
    }

    pub fn decide_into(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        out: &mut Vec<Action>,
    ) {
        self.decide_into_with_oracle(state, player_idx, None, out);
    }

    pub fn decide_into_with_oracle(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        oracle: Option<&V5OracleCandidates>,
        out: &mut Vec<Action>,
    ) {
        out.clear();
        if let Some(orc) = oracle {
            self.ensure_oracle_cache(orc);
        }

        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let cfg = &state.config;
        let map = &state.map;
        let tcfg = &cfg.towers;

        let rnd = state.round;
        let cash = p.cash.max(0.0);
        let cash_eps = cash + 1e-4;
        let lives = p.lives as f32;
        let in_pregame = state.pregame_remaining_s > 0.0;
        let tb_active = p.tower_boost_active_s > 0.0;
        let bb_active = p.bloon_boost_active_s > 0.0;
        let opp_bb = opp.bloon_boost_active_s > 0.0;
        let can_tb = !in_pregame && p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0;
        let can_bb = !in_pregame && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0;
        let can_spikes = !in_pregame && p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0;
        let active_spike_pierce: f32 = p.spike_piles.iter().map(|s| s.pierce_left as f32).sum();
        let active_spike_norm = (active_spike_pierce * (1.0 / 60.0)).clamp(0.0, 1.0);

        let dart_base = tcfg.dart_monkey.base_cost;
        let farm_base = tcfg.banana_farm.base_cost;
        let ace_base = tcfg.monkey_ace.base_cost;
        let max_slots = crate::obs::MAX_OBS_TOWERS; // 24
        let total_towers = p.towers.len();

        // 1. Categorize own towers sorted by stable obs_slot (exact tie-break parity with Python!)
        let mut darts = Vec::with_capacity(16);
        let mut farms = Vec::with_capacity(12);
        let mut aces = Vec::with_capacity(8);
        for (i, t) in p.towers.iter().enumerate() {
            let slot_key = if (t.obs_slot as usize) < max_slots {
                t.obs_slot as u32
            } else {
                1000 + t.id
            };
            let sell_val = tcfg.sell_ratio * t.total_invested;
            let ab_ready = t.has_activated_ability() && t.ability_cooldown <= 0.0;
            let smfc_on = t.smfc_remaining_s > 0.0;
            match t.kind {
                TowerKind::DartMonkey => {
                    let sf = Self::dart_sent_frac_lookup(state, oracle, t.x, t.y);
                    darts.push(DfaRefTowerInfo {
                        idx: i,
                        id: t.id,
                        slot_key,
                        p1: t.path1,
                        p2: t.path2,
                        ab_ready,
                        smfc_on,
                        sell_val,
                        sent_frac: sf,
                        is_exit: sf >= 0.62,
                    });
                }
                TowerKind::BananaFarm => {
                    farms.push(DfaRefTowerInfo {
                        idx: i,
                        id: t.id,
                        slot_key,
                        p1: t.path1,
                        p2: t.path2,
                        ab_ready: false,
                        smfc_on: false,
                        sell_val,
                        sent_frac: 0.0,
                        is_exit: false,
                    });
                }
                TowerKind::MonkeyAce => {
                    aces.push(DfaRefTowerInfo {
                        idx: i,
                        id: t.id,
                        slot_key,
                        p1: t.path1,
                        p2: t.path2,
                        ab_ready,
                        smfc_on: false,
                        sell_val,
                        sent_frac: 0.0,
                        is_exit: false,
                    });
                }
                _ => {}
            }
        }
        darts.sort_unstable_by_key(|d| d.slot_key);
        farms.sort_unstable_by_key(|f| f.slot_key);
        aces.sort_unstable_by_key(|a| a.slot_key);

        let n_juggs_t4 = darts.iter().filter(|d| d.p1 >= 4).count();
        let n_lead_aces = aces.iter().filter(|a| a.p2 >= 1).count();
        let n_non_jugg_darts = darts.iter().filter(|d| d.p1 < 3).count();
        let n_smfcs = darts.iter().filter(|d| d.p2 >= 4).count();
        let n_trips = darts.iter().filter(|d| d.p2 == 3).count();
        let n_ods_aces = aces.iter().filter(|a| a.p2 == 3).count();
        let n_gz_aces = aces.iter().filter(|a| a.p2 >= 4).count();
        let ready_gz = aces.iter().find(|a| a.p2 >= 4 && a.ab_ready).copied();
        let cd_gz_cnt = aces.iter().filter(|a| a.p2 >= 4 && !a.ab_ready).count();
        let first_cd_gz = aces.iter().find(|a| a.p2 >= 4 && !a.ab_ready).copied();
        let ready_smfc = darts.iter().find(|d| d.p2 >= 4 && d.ab_ready).copied();
        let first_cd_smfc = darts.iter().find(|d| d.p2 >= 4 && !d.ab_ready).copied();
        let smfc_active_now = darts.iter().any(|d| d.smfc_on);

        let first_farm_00 = farms.iter().find(|f| f.p1 == 0 && f.p2 == 0).copied();
        let first_farm_10 = farms.iter().find(|f| f.p1 == 1 && f.p2 < 3).copied();
        let first_farm_20 = farms.iter().find(|f| f.p1 == 2 && f.p2 < 3).copied();
        let first_farm_30 = farms.iter().find(|f| f.p1 == 3).copied();
        let best_farm_40 = farms
            .iter()
            .filter(|f| f.p1 == 4 && f.p2 < 2)
            .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            .copied();
        let n_plant_plus = farms
            .iter()
            .filter(|f| (f.p1 == 2 && f.p2 < 3) || f.p1 >= 3)
            .count();
        let n_rep = farms.iter().filter(|f| f.p1 == 3).count();
        let n_brf = farms.iter().filter(|f| f.p1 == 4).count();
        let farm_sell_val: f32 = farms.iter().map(|f| f.sell_val).sum();

        // 2. Scan live AI & Sent threats (single pass matching decode_bloon_hist!)
        let mut ai = DfaRefBloonStats::empty();
        let mut sent = DfaRefBloonStats::empty();
        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let same_paths = map.same_paths;
        let single_lane = map.single_lane;
        for b in &p.bloons {
            let inv_len = if single_lane {
                if same_paths || !b.is_sent {
                    inv_ai_len
                } else {
                    inv_sent_len
                }
            } else {
                1.0 / map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0)
            };
            let frac = (b.dist * inv_len).clamp(0.0, 1.0);
            let k = b.kind as usize;
            let layer = k as i32;
            let rbe = cfg.bloons.rbe[k] as f32;
            let is_moab = cfg.bloons.is_moab[k];
            let st_ref = if b.is_sent { &mut sent } else { &mut ai };
            st_ref.rbe += rbe;
            if frac > st_ref.max_frac {
                st_ref.max_frac = frac;
            }
            if layer > st_ref.max_layer {
                st_ref.max_layer = layer;
            }
            if frac >= 0.35 && layer > st_ref.max_layer_35 {
                st_ref.max_layer_35 = layer;
            }
            if frac >= 0.40 {
                st_ref.rbe_40 += rbe;
            }
            if frac >= 0.45 {
                st_ref.rbe_45 += rbe;
            }
            if frac >= 0.55 {
                st_ref.rbe_55 += rbe;
            }
            if frac >= 0.65 {
                st_ref.rbe_65 += rbe;
            }
            if frac >= 0.75 {
                st_ref.rbe_75 += rbe;
            }
            if b.camo {
                st_ref.has_camo = true;
            }
            if b.regrow {
                st_ref.has_regrow = true;
            }
            if matches!(b.kind, BloonKind::Lead) {
                st_ref.has_lead = true;
            }
            if is_moab {
                st_ref.moab_hp += b.hp as f32;
                if frac > st_ref.max_moab_frac {
                    st_ref.max_moab_frac = frac;
                }
                if matches!(b.kind, BloonKind::Zomg) {
                    if frac > st_ref.zomg_max_frac {
                        st_ref.zomg_max_frac = frac;
                    }
                    if b.hp <= 400 {
                        st_ref.damaged_zomg_hp += b.hp as f32;
                        if frac > st_ref.max_damaged_zomg_frac {
                            st_ref.max_damaged_zomg_frac = frac;
                        }
                    }
                } else {
                    st_ref.non_zomg_moab_hp += b.hp as f32;
                    if frac > st_ref.max_non_zomg_moab_frac {
                        st_ref.max_non_zomg_moab_frac = frac;
                    }
                }
            } else {
                st_ref.non_moab_rbe += rbe;
                if frac > st_ref.max_non_moab_frac {
                    st_ref.max_non_moab_frac = frac;
                }
                if frac >= 0.40 {
                    st_ref.non_moab_rbe_40 += rbe;
                }
                if frac >= 0.45 {
                    st_ref.non_moab_rbe_45 += rbe;
                }
                if frac >= 0.55 {
                    st_ref.non_moab_rbe_55 += rbe;
                }
                if frac >= 0.65 {
                    st_ref.non_moab_rbe_65 += rbe;
                }
            }
        }

        let total_moab_hp = ai.moab_hp + sent.moab_hp;
        let max_moab_frac = ai.max_moab_frac.max(sent.max_moab_frac);
        let total_non_zomg_moab_hp = ai.non_zomg_moab_hp + sent.non_zomg_moab_hp;
        let max_non_zomg_moab_frac = ai.max_non_zomg_moab_frac.max(sent.max_non_zomg_moab_frac);
        let total_zomg_max_frac = ai.zomg_max_frac.max(sent.zomg_max_frac);
        let camo_upg_cost_20 = tcfg.dart_monkey.path1_costs[0] + tcfg.dart_monkey.path1_costs[1];
        let camo_cost_for = |p1: u8| -> f32 {
            match p1 {
                0 => tcfg.dart_monkey.path1_costs[0] + tcfg.dart_monkey.path1_costs[1],
                1 => tcfg.dart_monkey.path1_costs[1],
                _ => 0.0,
            }
        };
        let early_pink_pressure = rnd <= 9 && (sent.max_layer >= 4 || sent.rbe >= 18.0);
        let lead_pressure = sent.has_lead || (rnd >= 11 && sent.max_layer >= 7 && sent.rbe >= 35.0);
        let r11_12_core_online = (n_juggs_t4 >= 2 && (n_trips + n_smfcs) >= 2)
            || (n_juggs_t4 >= 1 && (n_trips + n_smfcs) >= 2);
        let sent_rbs = map.sent_rbs(map.effective_red_speed(cfg.bloons.red_speed_px_per_s));
        let short_map = sent_rbs < 19.0;
        let multi_lane = !map.single_lane;
        let ultra_short_map = sent_rbs < 11.5 || multi_lane;
        let rbs_scale = if sent_rbs >= 22.0 { 1.35 } else { 1.0 };
        let opp_has_farms = opp.towers.iter().any(|t| t.kind == TowerKind::BananaFarm);
        let r13_zebra_rush = if rnd >= 11 && rnd <= 12 {
            // R11-R12 Zebra poke preservation: 1-2x 4-2 Jugg + 2-3x 0-3 Trip + Tower Boost holds
            // moderate R11-R12 Zebra pokes cleanly without panic-selling Plantations!
            // Only liquidate a Plantation on R11-R12 if bloons are genuinely threatening lethal!
            if r11_12_core_online {
                sent.rbe_55 >= 180.0
                    || sent.rbe_65 >= 110.0
                    || (opp_bb && sent.rbe_45 >= 160.0)
                    || (sent.has_regrow && sent.rbe >= 240.0 && sent.max_frac >= 0.45)
                    || (lives <= 55.0 && sent.rbe >= 110.0)
            } else {
                (sent.max_layer >= 8 && sent.rbe >= 240.0 && sent.max_frac >= 0.40)
                    || (opp_bb && sent.rbe >= 160.0 && sent.max_frac >= 0.35)
                    || (sent.has_regrow && sent.rbe >= 180.0 && sent.max_frac >= 0.35)
                    || sent.rbe_55 >= 120.0
            }
        } else if r11_12_core_online {
            // R13-R16 with core defense online: rely on TowerBoost first — never panic-sell
            // Plantations for Trip #3/#4 or Jugg #2 on a light R13 poke!
            rnd >= 13
                && rnd <= 16
                && (sent.rbe >= 380.0 * rbs_scale
                    || sent.rbe_55 >= 180.0 * rbs_scale
                    || (lives <= 75.0 && sent.rbe_45 >= 120.0 * rbs_scale))
        } else {
            rnd >= 13
                && rnd <= 16
                && ((sent.max_layer >= 8 && sent.rbe >= 100.0)
                    || (opp_bb && sent.rbe >= 75.0)
                    || sent.rbe >= 200.0)
        };
        let heavy_rush = (sent.rbe >= 240.0 && rnd >= 11)
            || (sent.has_regrow && sent.rbe >= 100.0 && rnd >= 11)
            || (sent.max_layer >= 8 && sent.rbe >= 120.0 && rnd >= 11)
            || (opp_bb && sent.rbe >= 70.0 && rnd >= 11)
            || (sent.max_layer >= 9 && sent.rbe >= 130.0)
            || (sent.max_layer >= 10 && sent.rbe >= 90.0)
            || (sent.moab_hp > 50.0);
        // R11-R17 massive non-MOAB flood (farm-liquidation SMFC gate):
        // - R13-R17: When core defense (n_juggs_t4 >= 1 && n_trips >= 2) is online, rely on TowerBoost first
        //   and gate farm liquidation on genuine all-outs (scaled 1.35x on long maps >= 22s RBS) so
        //   4-5 Rainbow pokes NEVER panic-liquidate 2-0 Plantations!
        // - R11-R12: Allow emergency farm-liquidation SMFC specifically for massive Zebra all-outs
        //   (e.g., 30x Bloon-Boosted GroupedZebras) so DfaRef never dies on R12 holding unsold Plantations!
        let r13_core_online = n_juggs_t4 >= 1 && n_trips >= 2;
        let short_h6_online = short_map && n_ods_aces >= 1 && n_trips >= 3 && n_juggs_t4 >= 1;
        // On short_map R13-R14, when 1x 4-2 Jugg + >=3x Trips + >=2 Farms are online with TB ready/active,
        // trust TB + 1-farm ODS transition instead of panic-selling BOTH farms for SMFC on tick 0!
        let short_h6_tb_ods_transition = short_map
            && rnd >= 13
            && rnd <= 14
            && n_ods_aces == 0
            && n_trips >= 3
            && n_juggs_t4 >= 1
            && farms.len() >= 2
            && (tb_active || can_tb);
        let massive_r11_12_zebra = rnd >= 11
            && rnd <= 12
            && sent.moab_hp < 50.0
            && ((sent.max_layer >= 8 && sent.rbe >= 750.0 * rbs_scale && sent.max_frac >= 0.35)
                || sent.rbe_55 >= 280.0 * rbs_scale);
        let massive_r13_17_flood = rnd >= 13
            && sent.moab_hp < 50.0
            && if short_h6_online || short_h6_tb_ods_transition {
                // Short-map H6 (1x 4-2 Jugg + >=3x 2-3 Trips + 1-3 ODS + TB) holds standard 7-10x
                // BB Rainbows + SpacedLeads with >=1 2-0 Plantation intact (exit Trips sit at frac>=0.78!);
                // only liquidate the remaining Plantation on genuine mega-all-out / exit breakthrough!
                if tb_active {
                    sent.rbe_65 >= 260.0
                        || (sent.has_regrow && sent.rbe_55 >= 240.0)
                        || (lives <= 35.0 && sent.rbe_65 >= 90.0)
                } else {
                    sent.rbe_55 >= 280.0
                        || sent.rbe_65 >= 180.0
                        || (sent.has_regrow && sent.rbe_45 >= 240.0)
                        || (lives <= 45.0 && sent.rbe_65 >= 80.0)
                }
            } else if r13_core_online {
                if short_map && n_juggs_t4 < 2 {
                    // On short maps (< 19s RBS) with only 1 Juggernaut, trigger SMFC early enough
                    // to catch Bloon-Boosted R13 Rainbow waves before bloons reach the exit!
                    sent.rbe >= 420.0
                        || (sent.has_regrow && sent.rbe >= 300.0)
                        || (opp_bb && sent.max_layer >= 9 && sent.rbe >= 340.0 && sent.max_frac >= 0.28)
                        || sent.rbe_45 >= 210.0
                        || sent.rbe_55 >= 160.0
                        || (p.lives <= 65 && sent.rbe_45 >= 150.0)
                } else {
                    sent.rbe >= 650.0 * rbs_scale
                        || (sent.has_regrow && sent.rbe >= 420.0 * rbs_scale)
                        || sent.rbe_55 >= 240.0
                        || (p.lives <= 65 && sent.rbe_45 >= 180.0)
                }
            } else {
                (sent.max_layer >= 9
                    && (sent.rbe >= 400.0 * rbs_scale
                        || (sent.has_regrow && sent.rbe >= 260.0 * rbs_scale)
                        || (opp_bb && sent.rbe >= 280.0 * rbs_scale && sent.max_frac >= 0.25)))
                    || sent.rbe >= 600.0 * rbs_scale
            };
        let massive_r13_flood = massive_r11_12_zebra || massive_r13_17_flood;
        let moab_lethal = (sent.non_zomg_moab_hp >= 350.0 && sent.max_non_zomg_moab_frac >= 0.35)
            || (sent.non_zomg_moab_hp >= 120.0 && sent.max_non_zomg_moab_frac >= 0.55)
            || (sent.non_zomg_moab_hp >= 120.0
                && sent.max_non_zomg_moab_frac >= 0.40
                && !smfc_active_now
                && ready_smfc.is_none())
            || (total_non_zomg_moab_hp >= 550.0 && max_non_zomg_moab_frac >= 0.42)
            || (sent.damaged_zomg_hp > 0.0 && sent.max_damaged_zomg_frac >= 0.40)
            || total_zomg_max_frac >= 0.65;
        let bloon_lethal = (sent.max_layer_35 >= 10 && sent.non_moab_rbe_40 >= 180.0)
            || (sent.max_layer_35 >= 8 && sent.non_moab_rbe_40 >= 260.0 && !smfc_active_now)
            || (sent.has_regrow
                && sent.max_layer >= 8
                && sent.non_moab_rbe >= 280.0
                && sent.max_non_moab_frac >= 0.40
                && !smfc_active_now)
            || (sent.non_moab_rbe_45 >= 260.0 && rnd >= 18)
            || (sent.non_moab_rbe_45 >= 320.0 && rnd >= 13 && !smfc_active_now)
            || (sent.non_moab_rbe_55 >= 140.0 && rnd >= 18)
            || (sent.non_moab_rbe_55 >= 180.0 && rnd >= 13)
            || (sent.non_moab_rbe_65 >= 110.0 && rnd >= 13)
            || (ai.non_moab_rbe_40 >= 180.0 && rnd >= 25)
            || (ai.non_moab_rbe_55 >= 260.0 && !smfc_active_now && ready_smfc.is_none())
            || (ai.max_non_moab_frac >= 0.78 && ai.non_moab_rbe >= 160.0 && !smfc_active_now && ready_smfc.is_none());
        let extreme_rush = moab_lethal || bloon_lethal;

        // =====================================================================
        // PRIORITY 1: FREE INSTANT MICRO (GZ / SMFC / Spikes / Boost / Target)
        // =====================================================================

        // 1a. Trigger ready Ground Zero immediately on real threat
        // Do NOT waste a $4,340 GZ nuke (400 dmg) on an intact 4,000 HP ZOMG shell at frac=0.25..0.55;
        // let SMFC/ODS crack the ZOMG shell first, then nuke the BFB/MOAB/Ceramic insides (or damaged ZOMG <= 400 HP)!
        if let Some(gz) = ready_gz {
            let gz_trigger = (sent.non_moab_rbe >= 300.0 && sent.max_non_moab_frac >= 0.30)
                || sent.non_moab_rbe_45 >= 150.0
                || (sent.non_moab_rbe_65 >= 80.0 && rnd >= 13)
                || (sent.non_zomg_moab_hp >= 350.0 && sent.max_non_zomg_moab_frac >= 0.25)
                || (sent.non_zomg_moab_hp >= 120.0 && sent.max_non_zomg_moab_frac >= 0.30 && !smfc_active_now)
                || (total_non_zomg_moab_hp >= 350.0 && max_non_zomg_moab_frac >= 0.35)
                || (sent.damaged_zomg_hp > 0.0 && sent.max_damaged_zomg_frac >= 0.35)
                || total_zomg_max_frac >= 0.65
                || ai.non_moab_rbe_55 >= 180.0
                || (ai.max_non_moab_frac >= 0.72 && ai.non_moab_rbe >= 90.0);
            if gz_trigger {
                out.push(Action::ActivateAbility { tower_id: gz.id });
                return;
            }
        }

        // 1b. Trigger ready SMFC on MOABs / heavy rushes / late AI
        if let Some(smfc) = ready_smfc {
            if !smfc_active_now {
                let smfc_trigger = total_moab_hp >= 50.0
                    || (sent.max_layer >= 10 && sent.rbe >= 80.0 && sent.max_frac >= 0.18)
                    || (sent.max_layer >= 8 && sent.rbe >= 160.0 && sent.max_frac >= 0.20)
                    || (sent.rbe >= 260.0 && sent.max_frac >= 0.25)
                    || (sent.rbe_55 >= 90.0 && rnd >= 13)
                    || (sent.rbe_65 >= 55.0 && rnd >= 13)
                    || ai.rbe_45 >= 160.0
                    || ai.rbe >= 350.0
                    || (rnd >= 18 && ai.rbe_75 >= 35.0 && lives <= 70.0);
                if smfc_trigger {
                    let mut sim_cash_1b = cash;
                    // When Camo bloons are on track, upgrade non-Camo fan darts (including SMFC itself!)
                    // to 2-x Enhanced Eyesight in the same tick so SMFC never fires blind 0-0 darts!
                    if sent.has_camo {
                        let mut non_camo_fans: Vec<DfaRefTowerInfo> = darts
                            .iter()
                            .copied()
                            .filter(|d| d.p1 < 2)
                            .collect();
                        non_camo_fans.sort_by(|a, b| {
                            b.p2.cmp(&a.p2)
                                .then_with(|| b.p1.cmp(&a.p1))
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        });
                        for d in non_camo_fans {
                            let need = camo_cost_for(d.p1);
                            if sim_cash_1b + 1e-4 >= need {
                                for _ in d.p1..2 {
                                    out.push(Action::Upgrade { tower_id: d.id, path: 0 });
                                }
                                sim_cash_1b -= need;
                            }
                        }
                    }
                    let pad_unit_cost = if sent.has_camo {
                        dart_base + camo_upg_cost_20
                    } else {
                        dart_base
                    };
                    let can_pad_darts = (n_non_jugg_darts < 6 && max_moab_frac < 0.32 && sent.max_frac < 0.48)
                        || (n_non_jugg_darts < 4 && max_moab_frac < 0.42 && sent.max_frac < 0.58)
                        || (n_non_jugg_darts <= 2 && max_moab_frac < 0.50 && sent.max_frac < 0.68);
                    if can_pad_darts && total_towers < 21 {
                        if sim_cash_1b + 1e-4 >= pad_unit_cost {
                            if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartSmfc) {
                                out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                                return;
                            }
                        } else if n_non_jugg_darts <= 2
                            && sent.max_frac < 0.65
                            && max_moab_frac < 0.45
                            && !(short_map && sent.rbe_55 >= 140.0)
                            && !(rnd >= 18 && ai.rbe_75 >= 35.0 && lives <= 70.0)
                        {
                            // Never waste $8,000 SMFC activation on a 1-2 dart fan club while bloons are still far!
                            return;
                        } else if total_moab_hp >= 100.0 && n_non_jugg_darts < 4 && max_moab_frac < 0.35 {
                            if let Some(oa) = aces.iter().find(|a| {
                                a.p2 < 4 && !(rnd >= 10 && a.p2 >= 1 && n_juggs_t4 == 0 && n_lead_aces <= 1)
                            }) {
                                out.push(Action::Sell { tower_id: oa.id });
                                return;
                            }
                            if let Some(cf) = farms
                                .iter()
                                .min_by(|a, b| {
                                    a.p1.cmp(&b.p1)
                                        .then_with(|| a.p2.cmp(&b.p2))
                                        .then_with(|| a.slot_key.cmp(&b.slot_key))
                                })
                            {
                                out.push(Action::Sell { tower_id: cf.id });
                                return;
                            }
                        }
                    }
                    out.push(Action::ActivateAbility { tower_id: smfc.id });
                    return;
                }
            }
        }

        // 1c. Emergency Red Hot Spikes before leaking
        if can_spikes && rnd >= 18 && ai.rbe_75 >= 35.0 && lives <= 70.0 {
            let ai_exit_pos = map.ai_path.sample_pos(0.94 * map.ai_path.total_length);
            let ai_exit_spike_pierce: f32 = p
                .spike_piles
                .iter()
                .filter(|s| {
                    let dx = s.x - ai_exit_pos.0;
                    let dy = s.y - ai_exit_pos.1;
                    dx * dx + dy * dy <= 40.0 * 40.0
                })
                .map(|s| s.pierce_left as f32)
                .sum();
            if ai_exit_spike_pierce < 12.0 {
                out.push(if map.same_paths {
                    Action::PlaceSpikes { track_frac: 0.94 }
                } else {
                    Action::PlaceSpikesAi { track_frac: 0.94 }
                });
                return;
            }
        }
        if can_spikes && active_spike_norm < 0.20 {
            if (rnd >= 12 && (sent.rbe_75 >= 25.0 || (sent.max_frac >= 0.82 && sent.rbe >= 40.0)))
                || (sent.has_lead && sent.rbe_75 >= 20.0 && rnd >= 10)
                || (sent.has_lead && n_juggs_t4 == 0 && n_lead_aces == 0 && sent.max_frac >= 0.72)
                || (ultra_short_map
                    && rnd >= 5
                    && lives <= 75.0
                    && (sent.rbe_75 >= 15.0 || (sent.max_frac >= 0.78 && sent.rbe >= 20.0)))
                || (lives <= 35.0
                    && (sent.rbe_75 >= 10.0 || (sent.max_frac >= 0.80 && sent.rbe >= 12.0)))
            {
                out.push(Action::PlaceSpikes { track_frac: 0.94 });
                return;
            }
            if (rnd >= 12 && ai.rbe_75 >= 45.0)
                || (ai.rbe_75 >= 35.0 && lives <= 70.0)
                || (ultra_short_map
                    && rnd >= 5
                    && lives <= 75.0
                    && (ai.rbe_75 >= 15.0 || (ai.max_frac >= 0.78 && ai.rbe >= 20.0)))
                || (lives <= 35.0
                    && (ai.rbe_75 >= 15.0 || (ai.max_frac >= 0.85 && ai.rbe >= 12.0)))
            {
                out.push(if map.same_paths {
                    Action::PlaceSpikes { track_frac: 0.94 }
                } else {
                    Action::PlaceSpikesAi { track_frac: 0.94 }
                });
                return;
            }
        }

        // 1d. Emergency Tower Boost
        if can_tb && !tb_active {
            let tb_trigger = if short_map && rnd >= 11 && rnd <= 12 {
                // Short-map R11-R12 anti-TB-bait: never burn TB #1 on unboosted R11 Zebra pokes
                // at full lives (exit Trips at frac>=0.78 clean up); gate strictly on genuine leak danger!
                sent.rbe_65 >= 140.0
                    || sent.rbe_55 >= 260.0
                    || (opp_bb && sent.rbe_45 >= 120.0)
                    || (lives <= 65.0 && (sent.rbe_45 >= 40.0 || sent.rbe >= 60.0 || ai.rbe_65 >= 40.0))
                    || (lives <= 40.0 && (sent.rbe_65 >= 15.0 || sent.rbe_75 >= 8.0))
                    || (ultra_short_map
                        && ((lives <= 85.0 && (sent.rbe_55 >= 25.0 || ai.rbe_65 >= 25.0))
                            || sent.rbe_65 >= 55.0
                            || (lives <= 50.0 && (sent.rbe_75 >= 8.0 || ai.rbe_75 >= 8.0))))
            } else {
                (sent.rbe_55 >= 160.0 && rnd >= 10)
                    || (sent.has_lead && n_juggs_t4 <= 1 && sent.rbe_55 >= 45.0 && rnd >= 10)
                    || (lives <= 45.0 && (sent.rbe_55 >= 20.0 || sent.rbe_75 >= 8.0 || ai.rbe_65 >= 35.0))
                    || (ultra_short_map
                        && lives <= 75.0
                        && (sent.rbe_55 >= 25.0
                            || ai.rbe_55 >= 25.0
                            || sent.rbe_75 >= 8.0
                            || ai.rbe_75 >= 8.0))
                    || (ultra_short_map
                        && rnd >= 5
                        && rnd <= 10
                        && ((sent.max_frac >= 0.72
                            && (sent.rbe_65 >= 24.0
                                || (lives <= 105.0 && sent.rbe_65 >= 12.0)))
                            || (ai.max_frac >= 0.72
                                && (ai.rbe_65 >= 24.0
                                    || (lives <= 105.0 && ai.rbe_65 >= 12.0)))
                            || (lives <= 85.0
                                && (sent.rbe_55 >= 12.0
                                    || ai.rbe_65 >= 14.0
                                    || sent.rbe >= 25.0))
                            || (opp_bb && sent.rbe_45 >= 25.0)))
                    || (short_map
                        && rnd >= 8
                        && rnd <= 10
                        && lives <= 80.0
                        && (sent.rbe_55 >= 35.0 || (opp_bb && sent.rbe_45 >= 40.0)))
                    || (sent.max_layer >= 8
                        && sent.rbe >= 110.0
                        && sent.max_frac >= 0.22
                        && rnd >= 11)
                    || (opp_bb && sent.rbe >= 70.0 && sent.max_frac >= 0.18 && rnd >= 11)
                    || (sent.rbe_45 >= 160.0 && rnd >= 11)
                    || (sent.moab_hp >= 300.0
                        && sent.max_moab_frac >= 0.14
                        && ready_gz.is_none())
                    || (sent.moab_hp >= 150.0
                        && sent.max_moab_frac >= 0.22
                        && ready_gz.is_none()
                        && (!smfc_active_now
                            || opp_bb
                            || sent.max_moab_frac >= if ultra_short_map { 0.28 } else { 0.42 }))
                    || (ai.rbe_65 >= 180.0 && ready_gz.is_none())
                    || (rnd >= 18
                        && ready_gz.is_none()
                        && (ai.rbe_65 >= 50.0
                            || (ai.rbe_75 >= 20.0 && lives <= 90.0)
                            || (ai.rbe_55 >= 90.0
                                && !smfc_active_now
                                && n_ods_aces == 0
                                && n_gz_aces == 0)))
            };
            if tb_trigger {
                out.push(Action::TowerBoost);
                return;
            }
        }

        // 1e. Smart Juggernaut targeting
        for j in darts.iter().filter(|d| d.p1 >= 3) {
            let want_first = if j.is_exit {
                (sent.has_lead && sent.max_frac >= 0.50)
                    || (ultra_short_map && ai.has_lead && ai.max_frac >= 0.55)
                    || (rnd >= 10 && sent.max_layer >= 8 && sent.max_frac >= 0.50)
                    || sent.rbe_55 >= 45.0
            } else {
                (sent.has_lead && sent.max_layer >= 8 && sent.max_frac >= 0.45)
                    || (ultra_short_map && ai.has_lead && ai.max_frac >= 0.65)
            };
            let desired_mode = if want_first {
                TargetMode::First
            } else {
                TargetMode::Strong
            };
            let tw = &p.towers[j.idx];
            if tw.target_mode != desired_mode && tw.target_cd_s <= 0.0 {
                out.push(Action::SetTarget {
                    tower_id: j.id,
                    mode: desired_mode,
                });
                return;
            }
        }

        // 1f. Set Ace flight path to Figure-8 (even at 0-1 Pineapple Ace)
        for a in &aces {
            if a.p2 >= 1 {
                let tw = &p.towers[a.idx];
                if tw.flight_path != AceFlightPath::FigureEight && tw.ace_path_cd_s <= 0.0 {
                    out.push(Action::SetAcePath {
                        tower_id: a.id,
                        path: AceFlightPath::FigureEight,
                    });
                    return;
                }
            }
        }

        // 1g. Collect full Bank/BIA if any
        for f in &farms {
            if f.p2 >= 3 {
                let tw = &p.towers[f.idx];
                if tw.is_bank() && tw.bank_balance > 0.0 {
                    let cap = tw.bank_capacity(tcfg).max(1.0);
                    if tw.bank_balance / cap >= 0.90 {
                        out.push(Action::CollectBank { tower_id: f.id });
                        return;
                    }
                }
            }
        }

        let cheapest_farm = |farms_slice: &[DfaRefTowerInfo]| -> Option<DfaRefTowerInfo> {
            farms_slice
                .iter()
                .min_by(|a, b| {
                    a.p1.cmp(&b.p1)
                        .then_with(|| a.p2.cmp(&b.p2))
                        .then_with(|| a.slot_key.cmp(&b.slot_key))
                })
                .copied()
        };

        let try_upgrade = |tw_idx: usize, path: u8| -> Option<Action> {
            let tw = &p.towers[tw_idx];
            let cost = tw.upgrade_cost(path, tcfg)?;
            if cash_eps >= cost {
                Some(Action::Upgrade {
                    tower_id: tw.id,
                    path,
                })
            } else {
                None
            }
        };

        let try_sell_farm_for_cost = |needed_cost: Option<f32>| -> Option<Action> {
            let need = needed_cost?;
            if farms.is_empty() || cash >= need - 1.0 {
                return None;
            }
            let total_farm_sell: f32 = farms.iter().map(|f| f.sell_val).sum();
            if cash + total_farm_sell < need - 1.0 {
                return None;
            }
            cheapest_farm(&farms).map(|f| Action::Sell { tower_id: f.id })
        };

        // =====================================================================
        // PRIORITY 2: EMERGENCY GZ ($17k SCREEN-WIPE) & BUY/RESELL-SMFC
        // =====================================================================

        let smfc_cost = tcfg.dart_monkey.path2_costs[3];
        let smfc_exact_buf = first_cd_smfc
            .map(|cs| (smfc_cost - cs.sell_val + 80.0).max(700.0))
            .unwrap_or(0.0);
        let r20_25_smfc_manageable_wave = rnd >= self.close_round
            && (rnd <= 26 || (rnd == 27 && (n_brf >= 1 || n_rep >= 2)))
            && (n_brf >= 1 || n_rep >= 1)
            && ready_gz.is_none()
            && n_non_jugg_darts >= 4
            && sent.non_zomg_moab_hp < 700.0
            && total_non_zomg_moab_hp < if sent.non_zomg_moab_hp < 50.0 && n_non_jugg_darts >= 6 {
                2800.0
            } else {
                1400.0
            }
            && total_zomg_max_frac < 0.50
            && sent.non_moab_rbe_55 < 220.0
            && !(ai.max_non_moab_frac >= 0.88 && ai.rbe_75 >= 160.0)
            && max_non_zomg_moab_frac < 0.72;
        let defer_gz_to_smfc = r20_25_smfc_manageable_wave
            && !smfc_active_now
            && ready_smfc.is_none()
            && n_trips >= 1
            && first_cd_smfc
                .map(|cs| cash + cs.sell_val >= smfc_cost - 1.0)
                .unwrap_or(false);
        let defer_gz_while_smfc_active = r20_25_smfc_manageable_wave && smfc_active_now;

        // 2a. Emergency Buy-Nuke-Sell Ground Zero FIRST when threat is screen-wipe lethal — ATOMIC!
        // Mirrors 2b's atomic multi-action sequence:
        //   - Existing eligible Ace: Sell needed assets + UpgradeP2×(4-p2) + ActivateAbility in 1 tick (0.00s)!
        //   - Fresh Ace: Sell needed assets + PlaceAce in tick T, then 4×UpgradeP2 + ActivateAbility in tick T+1 (0.30s)!
        if extreme_rush && ready_gz.is_none() && !defer_gz_to_smfc && !defer_gz_while_smfc_active {
            let tgt_ace = aces
                .iter()
                .filter(|a| a.p2 < 4 && a.p1 <= 2)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
                .copied();
            let gz_rem_cost: f32 = if let Some(ta) = tgt_ace {
                (ta.p2 as usize..4).map(|t| tcfg.monkey_ace.path2_costs[t]).sum()
            } else {
                ace_base + tcfg.monkey_ace.path2_costs.iter().sum::<f32>()
            };

            let cd_gz_sell: f32 = aces.iter().filter(|a| a.p2 >= 4 && !a.ab_ready).map(|a| a.sell_val).sum();
            let farm_sell: f32 = farms.iter().map(|f| f.sell_val).sum();
            let cd_smfc_sell: f32 = darts.iter().filter(|d| d.p2 >= 4 && !d.ab_ready).map(|d| d.sell_val).sum();
            let spare_dart_sell: f32 = darts
                .iter()
                .filter(|d| d.p2 < 4 && d.p1 < 4)
                .map(|d| d.sell_val)
                .sum();
            let desperate = sent.max_non_moab_frac >= 0.55
                || max_non_zomg_moab_frac >= 0.50
                || total_zomg_max_frac >= 0.65
                || sent.non_moab_rbe_55 >= 160.0
                || (ai.max_non_moab_frac >= 0.75 && ai.non_moab_rbe >= 160.0)
                || (ai.non_moab_rbe_40 >= 180.0 && rnd >= 25);

            // R20+ liquidation order preserves Republics & BRFs until last resort (100% bit-identical on R1-R19!).
            let (liquid, desperate_total) = if rnd >= self.close_round {
                let mut extra_non_desperate = 0.0_f32;
                if n_brf >= 1 || n_rep >= 1 {
                    extra_non_desperate += darts
                        .iter()
                        .filter(|d| d.p1 < 3 && d.p2 < 3)
                        .map(|d| d.sell_val)
                        .sum::<f32>();
                    if n_trips > 2 {
                        let mut non_exit_trips: Vec<DfaRefTowerInfo> = darts
                            .iter()
                            .copied()
                            .filter(|d| d.p2 == 3 && !d.is_exit)
                            .collect();
                        non_exit_trips.sort_by(|a, b| {
                            a.sell_val
                                .total_cmp(&b.sell_val)
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        });
                        extra_non_desperate += non_exit_trips
                            .into_iter()
                            .take(n_trips.saturating_sub(2))
                            .map(|d| d.sell_val)
                            .sum::<f32>();
                    }
                }
                if n_brf >= 1 {
                    extra_non_desperate += cd_smfc_sell;
                }
                (
                    cash + cd_gz_sell + farm_sell + extra_non_desperate,
                    cash + cd_gz_sell + farm_sell + cd_smfc_sell + spare_dart_sell,
                )
            } else {
                let base_liq = cash + cd_gz_sell + farm_sell;
                (base_liq, base_liq + cd_smfc_sell + spare_dart_sell)
            };

            if liquid >= gz_rem_cost - 1.0 || (desperate && desperate_total >= gz_rem_cost - 1.0) {
                let mut sell_candidates: Vec<(DfaRefTowerInfo, bool)> = Vec::new();
                if rnd >= self.close_round {
                    // (1) CD GZs
                    for a in aces.iter().copied().filter(|a| a.p2 >= 4 && !a.ab_ready) {
                        sell_candidates.push((a, true));
                    }
                    // (2) Low-tier farms (p1 <= 2)
                    let mut low_farms: Vec<DfaRefTowerInfo> =
                        farms.iter().copied().filter(|f| f.p1 <= 2).collect();
                    low_farms.sort_by(|a, b| {
                        a.p1.cmp(&b.p1)
                            .then_with(|| a.p2.cmp(&b.p2))
                            .then_with(|| a.slot_key.cmp(&b.slot_key))
                    });
                    for f in low_farms {
                        sell_candidates.push((f, false));
                    }
                    // (3) When n_brf >= 1 || n_rep >= 1: spare fan darts + excess non-exit Trips beyond 2
                    if n_brf >= 1 || n_rep >= 1 {
                        let mut fan_darts: Vec<DfaRefTowerInfo> = darts
                            .iter()
                            .copied()
                            .filter(|d| d.p1 < 3 && d.p2 < 3)
                            .collect();
                        fan_darts.sort_by(|a, b| {
                            a.sell_val
                                .total_cmp(&b.sell_val)
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        });
                        for d in fan_darts {
                            sell_candidates.push((d, false));
                        }
                        if n_trips > 2 {
                            let mut non_exit_trips: Vec<DfaRefTowerInfo> = darts
                                .iter()
                                .copied()
                                .filter(|d| d.p2 == 3 && !d.is_exit)
                                .collect();
                            non_exit_trips.sort_by(|a, b| {
                                a.sell_val
                                    .total_cmp(&b.sell_val)
                                    .then_with(|| a.slot_key.cmp(&b.slot_key))
                            });
                            for d in non_exit_trips.into_iter().take(n_trips.saturating_sub(2)) {
                                sell_candidates.push((d, false));
                            }
                        }
                    }
                    // (4) When n_brf >= 1: CD SMFC ($7,388 — saves $22,450 BRF!)
                    if n_brf >= 1 {
                        for cs in darts.iter().copied().filter(|d| d.p2 >= 4 && !d.ab_ready) {
                            sell_candidates.push((cs, false));
                        }
                    }
                    // (5) Republics (p1 == 3) then BRFs (p1 == 4) LAST (lowest p2 first so 4-2 BRF is absolute last!)
                    let mut high_farms: Vec<DfaRefTowerInfo> =
                        farms.iter().copied().filter(|f| f.p1 >= 3).collect();
                    high_farms.sort_by(|a, b| {
                        a.p1.cmp(&b.p1)
                            .then_with(|| a.p2.cmp(&b.p2))
                            .then_with(|| a.slot_key.cmp(&b.slot_key))
                    });
                    for f in high_farms {
                        sell_candidates.push((f, false));
                    }
                    // (6) Remaining desperate assets
                    if desperate {
                        if n_brf == 0 {
                            for cs in darts.iter().copied().filter(|d| d.p2 >= 4 && !d.ab_ready) {
                                sell_candidates.push((cs, false));
                            }
                        }
                        let mut rem_darts: Vec<DfaRefTowerInfo> = darts
                            .iter()
                            .copied()
                            .filter(|d| {
                                d.p2 < 4
                                    && d.p1 < 4
                                    && !sell_candidates.iter().any(|(sc, _)| sc.id == d.id)
                            })
                            .collect();
                        rem_darts.sort_by(|a, b| {
                            a.sell_val
                                .total_cmp(&b.sell_val)
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        });
                        for d in rem_darts {
                            sell_candidates.push((d, false));
                        }
                    }
                } else {
                    for a in aces.iter().copied().filter(|a| a.p2 >= 4 && !a.ab_ready) {
                        sell_candidates.push((a, true));
                    }
                    let mut sorted_farms = farms.clone();
                    sorted_farms.sort_by(|a, b| {
                        a.p1.cmp(&b.p1)
                            .then_with(|| a.p2.cmp(&b.p2))
                            .then_with(|| a.slot_key.cmp(&b.slot_key))
                    });
                    for f in sorted_farms {
                        sell_candidates.push((f, false));
                    }
                    if desperate {
                        for cs in darts.iter().copied().filter(|d| d.p2 >= 4 && !d.ab_ready) {
                            sell_candidates.push((cs, false));
                        }
                        let mut spare_darts: Vec<DfaRefTowerInfo> = darts
                            .iter()
                            .copied()
                            .filter(|d| d.p2 < 4 && d.p1 < 4)
                            .collect();
                        spare_darts.sort_by(|a, b| {
                            a.sell_val
                                .total_cmp(&b.sell_val)
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        });
                        for d in spare_darts {
                            sell_candidates.push((d, false));
                        }
                    }
                }

                let need_slot = tgt_ace.is_none();
                let mut sim_cash = cash;
                let mut rem_towers = total_towers;
                let mut planned_sells: Vec<u32> = Vec::new();
                let mut sold_cd_gz_xy: Option<(f32, f32)> = None;
                for (tw_s, is_cd_gz) in sell_candidates {
                    let cash_ok = sim_cash >= gz_rem_cost - 1.0;
                    let slot_ok = !need_slot || rem_towers < max_slots;
                    if cash_ok && slot_ok {
                        break;
                    }
                    planned_sells.push(tw_s.id);
                    if is_cd_gz && sold_cd_gz_xy.is_none() {
                        let tw = &p.towers[tw_s.idx];
                        sold_cd_gz_xy = Some((tw.x, tw.y));
                    }
                    sim_cash += tw_s.sell_val;
                    rem_towers = rem_towers.saturating_sub(1);
                }

                if let Some(ta) = tgt_ace {
                    if sim_cash >= gz_rem_cost - 1.0 {
                        for tid in planned_sells {
                            out.push(Action::Sell { tower_id: tid });
                        }
                        for _ in ta.p2..4 {
                            out.push(Action::Upgrade { tower_id: ta.id, path: 1 });
                        }
                        out.push(Action::ActivateAbility { tower_id: ta.id });
                        return;
                    }
                } else if sim_cash >= gz_rem_cost - 1.0 && rem_towers < max_slots {
                    let ace_spot = self
                        .pick_spot(state, player_idx, oracle, DfaRefRole::AceOds)
                        .or(sold_cd_gz_xy);
                    if let Some((x, y)) = ace_spot {
                        for tid in planned_sells {
                            out.push(Action::Sell { tower_id: tid });
                        }
                        out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
            }
        }

        // Trigger SMFC resell ONLY on real threats (MOABs, Ceramics, heavy Rainbows, or late-track surges),
        // NEVER ordinary R14-R18 Grouped Zebra eco trickles on solid boards!
        // On short maps with a thin post-SMFC passive board (< 2 Juggs or < 2 Trips), re-trigger SMFC
        // cleanly when cash + cs.sell_val covers rebuy (never cannibalizing fan darts down to 1-2 darts!),
        // while keeping Zebra thresholds high enough to avoid burning $612 before surplus upgrades Trip #2/#3 & Jugg #2.
        let thin_post_smfc_short = short_map
            && first_cd_smfc
                .map(|cs| cash + cs.sell_val >= tcfg.dart_monkey.path2_costs[3] - 1.0)
                .unwrap_or(false)
            && (n_juggs_t4 < 2 || n_trips < 2)
            && ((sent.max_layer >= 9 && sent.rbe >= 170.0 && sent.max_frac >= 0.28)
                || (sent.max_layer >= 8 && sent.rbe >= 320.0 && sent.max_frac >= 0.42)
                || sent.rbe_45 >= 165.0
                || sent.rbe_55 >= 125.0);
        let r14_17_wave2_smfc_resell = rnd >= 14
            && rnd <= 17
            && first_cd_smfc.is_some()
            && !smfc_active_now
            && ready_smfc.is_none()
            && (sent.rbe_45 >= 180.0 * rbs_scale
                || sent.rbe_55 >= 140.0 * rbs_scale
                || (short_map && sent.max_layer >= 9 && sent.rbe >= 220.0 && sent.max_frac >= 0.30));
        let r18_ai_leak_smfc_resell = rnd >= 18
            && ((ai.rbe_75 >= 35.0 && lives <= 70.0)
                || (ultra_short_map
                    && (ai.rbe_65 >= 45.0 || (ai.rbe_55 >= 80.0 && lives <= 100.0))));
        let smfc_sent_threat = sent.moab_hp >= 50.0
            || (sent.max_layer >= 10 && sent.rbe >= 150.0 && sent.max_frac >= 0.22)
            || (sent.max_layer >= 9 && sent.rbe >= 350.0 * rbs_scale && sent.max_frac >= 0.25)
            || sent.rbe_55 >= 240.0 * rbs_scale
            || thin_post_smfc_short
            || (ai.moab_hp >= 250.0 && ai.max_moab_frac >= 0.45)
            || (ultra_short_map && ai.moab_hp >= 150.0 && ai.max_moab_frac >= 0.30)
            || (ai.rbe_45 >= 220.0 && rnd >= 19)
            || r18_ai_leak_smfc_resell;

        // 2b. Buy-and-Resell SMFC micro ($612-$768 net cost to reset cooldown) — strictly ATOMIC!
        if (smfc_sent_threat
            || r14_17_wave2_smfc_resell
            || massive_r13_flood
            || (extreme_rush && defer_gz_to_smfc))
            && ready_smfc.is_none()
            && !smfc_active_now
            && n_trips > 0
        {
            if let Some(cs) = first_cd_smfc {
                if let Some(best_t) = darts
                    .iter()
                    .filter(|d| d.p2 == 3)
                    .max_by(|a, b| {
                        (!a.is_exit)
                            .cmp(&(!b.is_exit))
                            .then_with(|| a.p1.cmp(&b.p1))
                            .then_with(|| b.slot_key.cmp(&a.slot_key))
                    })
                    .copied()
                {
                    let mut sim_cash = cash + cs.sell_val;
                    let mut rem_fan = n_non_jugg_darts.saturating_sub(1);
                    let mut planned: Vec<u32> = Vec::with_capacity(8);
                    planned.push(cs.id);

                    if sim_cash < smfc_cost - 1.0 {
                        if !(rnd >= 10 && n_juggs_t4 == 0 && n_lead_aces <= 1) {
                            if let Some(cg) = first_cd_gz {
                                planned.push(cg.id);
                                sim_cash += cg.sell_val;
                            }
                        }
                        if sim_cash < smfc_cost - 1.0 {
                            let mut sorted_farms = farms.clone();
                            sorted_farms.sort_by(|a, b| a.p1.cmp(&b.p1).then_with(|| a.p2.cmp(&b.p2)).then_with(|| a.slot_key.cmp(&b.slot_key)));
                            for f in sorted_farms {
                                if sim_cash >= smfc_cost - 1.0 { break; }
                                planned.push(f.id);
                                sim_cash += f.sell_val;
                            }
                        }
                        if sim_cash < smfc_cost - 1.0 && (sent.moab_hp >= 50.0 || massive_r13_flood || r14_17_wave2_smfc_resell) {
                            let mut sell_aces: Vec<DfaRefTowerInfo> = aces
                                .iter()
                                .copied()
                                .filter(|a| a.p2 < 4 && !(rnd >= 10 && a.p2 >= 1 && n_juggs_t4 == 0 && n_lead_aces <= 1))
                                .collect();
                            sell_aces.sort_by(|a, b| b.sell_val.total_cmp(&a.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                            for a in sell_aces {
                                if sim_cash >= smfc_cost - 1.0 { break; }
                                planned.push(a.id);
                                sim_cash += a.sell_val;
                            }
                        }
                        if sim_cash < smfc_cost - 1.0 && (sent.moab_hp >= 50.0 || rem_fan > 3) {
                            let mut ex_d: Vec<DfaRefTowerInfo> = darts
                                .iter()
                                .copied()
                                .filter(|d| d.p1 < 3 && d.p2 < 3)
                                .collect();
                            ex_d.sort_by(|a, b| a.sell_val.total_cmp(&b.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                            for d in ex_d {
                                if sim_cash >= smfc_cost - 1.0 { break; }
                                if sent.moab_hp < 50.0 && rem_fan <= 3 { break; }
                                planned.push(d.id);
                                sim_cash += d.sell_val;
                                rem_fan = rem_fan.saturating_sub(1);
                            }
                        }
                        if sim_cash < smfc_cost - 1.0 && (sent.moab_hp >= 50.0 || (massive_r13_flood && sent.max_layer >= 9 && rem_fan > 3)) {
                            let mut ex_t: Vec<DfaRefTowerInfo> = darts
                                .iter()
                                .copied()
                                .filter(|d| d.p2 == 3 && d.id != best_t.id)
                                .collect();
                            ex_t.sort_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.sell_val.total_cmp(&b.sell_val)).then_with(|| a.slot_key.cmp(&b.slot_key)));
                            for d in ex_t {
                                if sim_cash >= smfc_cost - 1.0 { break; }
                                if sent.moab_hp < 50.0 && rem_fan <= 3 { break; }
                                planned.push(d.id);
                                sim_cash += d.sell_val;
                                rem_fan = rem_fan.saturating_sub(1);
                            }
                        }
                    }

                    if sim_cash >= smfc_cost - 1.0 {
                        for tid in planned {
                            out.push(Action::Sell { tower_id: tid });
                        }
                        out.push(Action::Upgrade { tower_id: best_t.id, path: 1 });
                        if sent.has_camo && best_t.p1 < 2 && sim_cash - smfc_cost + 1e-4 >= camo_cost_for(best_t.p1) {
                            for _ in best_t.p1..2 {
                                out.push(Action::Upgrade { tower_id: best_t.id, path: 0 });
                            }
                        }
                        if can_tb && !tb_active && (massive_r13_flood || sent.max_frac >= 0.40 || r14_17_wave2_smfc_resell) {
                            out.push(Action::TowerBoost);
                        }
                        if rem_fan >= 3 || sent.max_frac >= 0.50 || r14_17_wave2_smfc_resell || r18_ai_leak_smfc_resell {
                            out.push(Action::ActivateAbility { tower_id: best_t.id });
                        }
                        return;
                    }
                }
            }
        }

        // 2c. Emergency Buy-SMFC on live MOAB / heavy Ceramic / massive R13+ flood if SMFC isn't built yet
        // For non-MOAB R13-R17 rushes (< Ceramic), ONLY liquidate farms via the atomic `massive_r13_flood` path
        // (unless we already have >= $8,000 cash on hand, e.g. right after 2b sold cooldown SMFC!)
        let buy_new_smfc_threat = sent.moab_hp >= 50.0
            || (sent.max_layer >= 10 && sent.rbe >= 110.0 && sent.max_frac >= 0.22)
            || massive_r13_flood
            || (smfc_sent_threat && cash >= 5500.0)
            || (ai.moab_hp >= 250.0 && ai.max_moab_frac >= 0.45)
            || (ultra_short_map && ai.moab_hp >= 150.0 && ai.max_moab_frac >= 0.30)
            || (ultra_short_map
                && rnd >= 18
                && lives <= 70.0
                && (ai.rbe_45 >= 60.0 || sent.rbe_45 >= 60.0 || total_moab_hp >= 50.0))
            || (ai.rbe_45 >= 220.0 && rnd >= 19);
        if buy_new_smfc_threat && n_smfcs == 0 && n_trips >= 1 {
            if let Some(best_t) = darts
                .iter()
                .filter(|d| d.p2 == 3)
                .max_by(|a, b| {
                    (!a.is_exit)
                        .cmp(&(!b.is_exit))
                        .then_with(|| a.p1.cmp(&b.p1))
                        .then_with(|| b.slot_key.cmp(&a.slot_key))
                })
                .copied()
            {
                if let Some(act) = try_upgrade(best_t.idx, 1) {
                    out.push(act);
                    if massive_r13_flood {
                        let mut rem_cash = cash - smfc_cost;
                        let mut cur_fan = n_non_jugg_darts;
                        let mut camo_fans = darts.iter().filter(|d| d.p1 < 3 && d.p1 >= 2).count();
                        if sent.has_camo {
                            let mut non_camo_fans: Vec<DfaRefTowerInfo> = darts
                                .iter()
                                .copied()
                                .filter(|d| d.p1 < 2)
                                .collect();
                            non_camo_fans.sort_by(|a, b| {
                                (b.id == best_t.id)
                                    .cmp(&(a.id == best_t.id))
                                    .then_with(|| b.p2.cmp(&a.p2))
                                    .then_with(|| b.p1.cmp(&a.p1))
                                    .then_with(|| a.slot_key.cmp(&b.slot_key))
                            });
                            for d in non_camo_fans {
                                let need = camo_cost_for(d.p1);
                                if rem_cash + 1e-4 >= need {
                                    for _ in d.p1..2 {
                                        out.push(Action::Upgrade { tower_id: d.id, path: 0 });
                                    }
                                    rem_cash -= need;
                                    camo_fans += 1;
                                }
                            }
                        }
                        let per_dart_cost = if sent.has_camo {
                            dart_base + camo_upg_cost_20
                        } else {
                            dart_base
                        };
                        let can_buy = ((rem_cash / per_dart_cost).floor().max(0.0) as usize)
                            .min(7usize.saturating_sub(cur_fan))
                            .min(max_slots.saturating_sub(total_towers + 1));
                        let mut placed_new = 0usize;
                        for (dx, dy) in self.pick_extra_smfc_spots(state, player_idx, oracle, can_buy) {
                            out.push(Action::Place { kind: TowerKind::DartMonkey, x: dx, y: dy });
                            cur_fan += 1;
                            placed_new += 1;
                        }
                        // If Camo bloons are active and we just dropped fresh 0-0 fan darts while bloons are still
                        // early (< 0.45), defer SMFC activation by 1 tick (0.30s) so 1b upgrades them to 2-0 Camo FIRST!
                        let defer_for_camo_upg = sent.has_camo
                            && placed_new > 0
                            && sent.max_frac < 0.45
                            && max_moab_frac < 0.35;
                        let ready_fans = if sent.has_camo { camo_fans } else { cur_fan };
                        if !defer_for_camo_upg && (ready_fans >= 4 || sent.max_frac >= 0.45) {
                            out.push(Action::ActivateAbility { tower_id: best_t.id });
                        }
                    }
                    return;
                }
                let live_moab = sent.moab_hp >= 50.0;
                let urgent_smfc = live_moab || massive_r13_flood;
                // Hard invariant on R10+: NEVER sell the last 4-2 Juggernaut, and NEVER liquidate
                // all Lead poppers (must ALWAYS preserve n_juggs_t4 >= 1 || n_lead_aces >= 1)!
                let keep_one_jugg = rnd >= 10;
                let can_sell_cd_gz = !(rnd >= 10 && n_juggs_t4 == 0 && n_lead_aces <= 1);
                let farm_sell: f32 = farms.iter().map(|f| f.sell_val).sum();
                let cd_gz_sell: f32 = if can_sell_cd_gz {
                    aces.iter().filter(|a| a.p2 >= 4 && !a.ab_ready).map(|a| a.sell_val).sum()
                } else {
                    0.0
                };
                let ods_ace_sell: f32 = if urgent_smfc {
                    if rnd >= 10 && n_juggs_t4 == 0 && n_gz_aces == 0 {
                        // Reserve at least 1 Lead-popping (p2 >= 1) Ace when we have 0 Juggs and 0 GZs!
                        let non_lead_sum: f32 = aces
                            .iter()
                            .filter(|a| a.p2 == 0)
                            .map(|a| a.sell_val)
                            .sum();
                        let mut lead_non_gz: Vec<f32> = aces
                            .iter()
                            .filter(|a| a.p2 >= 1 && a.p2 < 4)
                            .map(|a| a.sell_val)
                            .collect();
                        lead_non_gz.sort_by(|a, b| b.total_cmp(a));
                        let spare_lead_sum: f32 = lead_non_gz.iter().take(lead_non_gz.len().saturating_sub(1)).sum();
                        non_lead_sum + spare_lead_sum
                    } else {
                        aces.iter().filter(|a| a.p2 < 4).map(|a| a.sell_val).sum()
                    }
                } else {
                    0.0
                };
                let inc_jugg_sell: f32 = if urgent_smfc {
                    darts.iter().filter(|d| d.p1 >= 1 && d.p1 < 4 && d.p2 <= 2).map(|d| d.sell_val).sum()
                } else {
                    0.0
                };
                let spare_jugg_sell: f32 = if urgent_smfc {
                    let mut jt4: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p1 >= 4).collect();
                    jt4.sort_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.slot_key.cmp(&b.slot_key)));
                    if keep_one_jugg {
                        jt4.iter().take(jt4.len().saturating_sub(1)).map(|d| d.sell_val).sum()
                    } else {
                        jt4.iter().map(|d| d.sell_val).sum()
                    }
                } else {
                    0.0
                };
                let extra_dart_sell: f32 = darts
                    .iter()
                    .filter(|d| d.p1 < 3 && d.p2 < 3)
                    .map(|d| d.sell_val)
                    .sum();
                let extra_trips_sell: f32 = darts
                    .iter()
                    .filter(|d| d.p2 == 3 && d.id != best_t.id)
                    .map(|d| d.sell_val)
                    .sum();
                if (cash + farm_sell + cd_gz_sell + ods_ace_sell + inc_jugg_sell + spare_jugg_sell + extra_dart_sell + extra_trips_sell)
                    >= smfc_cost - 1.0
                {
                    if massive_r13_flood || live_moab {
                        let mut sim_cash = cash;
                        let mut rem_fan_darts = n_non_jugg_darts;
                        let mut rem_towers = total_towers;
                        let mut rem_juggs_t4 = n_juggs_t4;
                        let mut rem_lead_aces = n_lead_aces;
                        // Tuple: (tower_info, is_fan_dart, is_jugg_t4, is_lead_ace)
                        let mut sell_seq: Vec<(DfaRefTowerInfo, bool, bool, bool)> = Vec::new();
                        if can_sell_cd_gz {
                            if let Some(cg) = first_cd_gz {
                                sell_seq.push((cg, false, false, true));
                            }
                        }
                        // Non-lead (0-0) Aces & high-tier ODS/Spy Aces (p2 >= 2) can sell before farms ONLY
                        // when n_juggs_t4 >= 1 (or spare lead aces exist). Never put the last Lead-popping Ace
                        // ahead of Farms/spare darts when n_juggs_t4 == 0!
                        let mut non_lead_aces: Vec<DfaRefTowerInfo> = aces.iter().copied().filter(|a| a.p2 == 0).collect();
                        non_lead_aces.sort_by(|a, b| b.sell_val.total_cmp(&a.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in non_lead_aces {
                            sell_seq.push((tw, false, false, false));
                        }
                        if n_juggs_t4 >= 1 {
                            let mut ods_aces: Vec<DfaRefTowerInfo> = aces.iter().copied().filter(|a| a.p2 >= 2 && a.p2 < 4).collect();
                            ods_aces.sort_by(|a, b| b.sell_val.total_cmp(&a.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                            for tw in ods_aces {
                                sell_seq.push((tw, false, false, true));
                            }
                        }
                        let mut sorted_farms = farms.clone();
                        sorted_farms.sort_by(|a, b| a.p1.cmp(&b.p1).then_with(|| a.p2.cmp(&b.p2)).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in sorted_farms {
                            sell_seq.push((tw, false, false, false));
                        }
                        let mut inc_juggs: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p1 >= 1 && d.p1 < 4 && d.p2 <= 2).collect();
                        inc_juggs.sort_by(|a, b| b.sell_val.total_cmp(&a.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in inc_juggs {
                            sell_seq.push((tw, false, false, false));
                        }
                        let mut juggs_t4: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p1 >= 4).collect();
                        juggs_t4.sort_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        // Sell spare Juggs before fan darts; NEVER sell the last Jugg on R10+ (`keep_one_jugg = rnd >= 10`)!
                        for (ji, tw) in juggs_t4.iter().copied().enumerate() {
                            if ji + 1 < juggs_t4.len() {
                                sell_seq.push((tw, false, true, false));
                            }
                        }
                        // Sell 0-1 Pineapple Aces (or remaining non-GZ lead aces when n_juggs_t4 == 0) AFTER Farms & spare Juggs,
                        // strictly subject to the hard invariant below (`rem_juggs_t4 >= 1 || rem_lead_aces >= 2`)!
                        let mut rem_non_gz_lead_aces: Vec<DfaRefTowerInfo> = if n_juggs_t4 >= 1 {
                            aces.iter().copied().filter(|a| a.p2 == 1).collect()
                        } else {
                            aces.iter().copied().filter(|a| a.p2 >= 1 && a.p2 < 4).collect()
                        };
                        rem_non_gz_lead_aces.sort_by(|a, b| b.sell_val.total_cmp(&a.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in rem_non_gz_lead_aces {
                            sell_seq.push((tw, false, false, true));
                        }
                        let mut ex_darts: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p1 < 3 && d.p2 < 3).collect();
                        ex_darts.sort_by(|a, b| a.sell_val.total_cmp(&b.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in ex_darts {
                            sell_seq.push((tw, true, false, false));
                        }
                        let mut ex_trips: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p2 == 3 && d.id != best_t.id).collect();
                        ex_trips.sort_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.sell_val.total_cmp(&b.sell_val)).then_with(|| a.slot_key.cmp(&b.slot_key)));
                        for tw in ex_trips {
                            sell_seq.push((tw, true, false, false));
                        }
                        if !keep_one_jugg {
                            if let Some(&last_j) = juggs_t4.last() {
                                sell_seq.push((last_j, false, true, false));
                            }
                        }
                        let mut planned_sells: Vec<u32> = Vec::with_capacity(sell_seq.len());
                        let per_pad_dart_cost = if sent.has_camo {
                            dart_base + camo_upg_cost_20
                        } else {
                            dart_base
                        };
                        let existing_camo_need: f32 = if sent.has_camo {
                            darts
                                .iter()
                                .filter(|d| d.p1 < 2)
                                .map(|d| camo_cost_for(d.p1))
                                .sum()
                        } else {
                            0.0
                        };
                        for (tw_s, is_fan_dart, is_jugg_t4, is_lead_ace) in sell_seq {
                            let desired_pad = 6usize.saturating_sub(rem_fan_darts);
                            let target_cash =
                                smfc_cost + existing_camo_need + per_pad_dart_cost * (desired_pad as f32);
                            if sim_cash >= target_cash - 1.0 {
                                break;
                            }
                            if rnd >= 10 {
                                let next_juggs = if is_jugg_t4 { rem_juggs_t4.saturating_sub(1) } else { rem_juggs_t4 };
                                let next_lead_aces = if is_lead_ace { rem_lead_aces.saturating_sub(1) } else { rem_lead_aces };
                                // Hard invariant: NEVER sell the last Jugg on R10+ AND NEVER drop to 0 Lead poppers!
                                if keep_one_jugg && is_jugg_t4 && next_juggs == 0 {
                                    continue;
                                }
                                if (rem_juggs_t4 >= 1 || rem_lead_aces >= 1) && next_juggs == 0 && next_lead_aces == 0 {
                                    continue;
                                }
                            }
                            if is_lead_ace && tw_s.p2 == 1 && sim_cash >= smfc_cost - 1.0 && rem_fan_darts >= 4 {
                                continue;
                            }
                            if is_fan_dart && sim_cash >= smfc_cost - 1.0 && (tw_s.p2 == 3 || sent.has_camo || rem_fan_darts >= 5) {
                                break;
                            }
                            planned_sells.push(tw_s.id);
                            sim_cash += tw_s.sell_val;
                            rem_towers = rem_towers.saturating_sub(1);
                            if is_fan_dart {
                                rem_fan_darts = rem_fan_darts.saturating_sub(1);
                            }
                            if is_jugg_t4 {
                                rem_juggs_t4 = rem_juggs_t4.saturating_sub(1);
                            }
                            if is_lead_ace {
                                rem_lead_aces = rem_lead_aces.saturating_sub(1);
                            }
                        }
                        if sim_cash >= smfc_cost - 1.0 {
                            let mut rem_cash_after = sim_cash - smfc_cost;
                            let mut camo_upgs_planned: Vec<(u32, u8)> = Vec::new();
                            let mut camo_fan_darts = darts
                                .iter()
                                .filter(|d| d.p1 < 3 && d.p1 >= 2 && !planned_sells.contains(&d.id))
                                .count();
                            if sent.has_camo {
                                let mut surv_non_camo: Vec<DfaRefTowerInfo> = darts
                                    .iter()
                                    .copied()
                                    .filter(|d| d.p1 < 2 && !planned_sells.contains(&d.id))
                                    .collect();
                                surv_non_camo.sort_by(|a, b| {
                                    (b.id == best_t.id)
                                        .cmp(&(a.id == best_t.id))
                                        .then_with(|| b.p2.cmp(&a.p2))
                                        .then_with(|| b.p1.cmp(&a.p1))
                                        .then_with(|| a.slot_key.cmp(&b.slot_key))
                                });
                                for d in surv_non_camo {
                                    let need = camo_cost_for(d.p1);
                                    if rem_cash_after + 1e-4 >= need {
                                        camo_upgs_planned.push((d.id, 2 - d.p1));
                                        rem_cash_after -= need;
                                        camo_fan_darts += 1;
                                    }
                                }
                            }
                            let can_buy_darts = ((rem_cash_after / per_pad_dart_cost).floor().max(0.0) as usize)
                                .min(7usize.saturating_sub(rem_fan_darts))
                                .min(max_slots.saturating_sub(rem_towers + 1));
                            let final_fan_darts = rem_fan_darts + can_buy_darts;
                            // Guard: NEVER cannibalize the board into a 1-2 dart fan club (`[D24*, D42]`)
                            // while TowerBoost > 0 is unused!
                            if !live_moab && final_fan_darts <= 2 && p.tower_boosts_left > 0 && !tb_active {
                                if can_tb {
                                    out.push(Action::TowerBoost);
                                }
                                return;
                            }
                            for tid in planned_sells {
                                out.push(Action::Sell { tower_id: tid });
                            }
                            out.push(Action::Upgrade { tower_id: best_t.id, path: 1 });
                            for (tid, steps) in camo_upgs_planned {
                                for _ in 0..steps {
                                    out.push(Action::Upgrade { tower_id: tid, path: 0 });
                                }
                            }
                            let mut placed_new = 0usize;
                            for (dx, dy) in self.pick_extra_smfc_spots(state, player_idx, oracle, can_buy_darts) {
                                out.push(Action::Place { kind: TowerKind::DartMonkey, x: dx, y: dy });
                                rem_fan_darts += 1;
                                placed_new += 1;
                            }
                            if can_tb && !tb_active {
                                out.push(Action::TowerBoost);
                            }
                            let defer_for_camo_upg = sent.has_camo
                                && placed_new > 0
                                && sent.max_frac < 0.45
                                && max_moab_frac < 0.35;
                            let ready_fans = if sent.has_camo { camo_fan_darts } else { rem_fan_darts };
                            if !defer_for_camo_upg
                                && (ready_fans >= 3 || sent.max_frac >= 0.60 || max_moab_frac >= 0.35)
                            {
                                out.push(Action::ActivateAbility { tower_id: best_t.id });
                            }
                        }
                        return;
                    }
                    if can_sell_cd_gz {
                        if let Some(cg) = first_cd_gz {
                            out.push(Action::Sell { tower_id: cg.id });
                            return;
                        }
                    }
                    if live_moab {
                        if let Some(oa) = aces
                            .iter()
                            .filter(|a| a.p2 < 4 && !(rnd >= 10 && a.p2 >= 1 && n_juggs_t4 == 0 && n_lead_aces <= 1))
                            .max_by(|a, b| a.sell_val.total_cmp(&b.sell_val).then_with(|| b.slot_key.cmp(&a.slot_key)))
                        {
                            out.push(Action::Sell { tower_id: oa.id });
                            return;
                        }
                    }
                    if let Some(cf) = cheapest_farm(&farms) {
                        out.push(Action::Sell { tower_id: cf.id });
                        return;
                    }
                    if live_moab && n_juggs_t4 >= 2 {
                        if let Some(sj) = darts
                            .iter()
                            .filter(|d| d.p1 >= 4)
                            .min_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.slot_key.cmp(&b.slot_key)))
                        {
                            out.push(Action::Sell { tower_id: sj.id });
                            return;
                        }
                    }
                    if let Some(ed) = darts
                        .iter()
                        .filter(|d| d.p1 < 3 && d.p2 < 3)
                        .min_by(|a, b| {
                            a.sell_val
                                .total_cmp(&b.sell_val)
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        })
                    {
                        out.push(Action::Sell { tower_id: ed.id });
                        return;
                    }
                    if let Some(et) = darts
                        .iter()
                        .filter(|d| d.p2 == 3 && d.id != best_t.id)
                        .min_by(|a, b| {
                            a.is_exit
                                .cmp(&b.is_exit)
                                .then_with(|| a.sell_val.total_cmp(&b.sell_val))
                                .then_with(|| a.slot_key.cmp(&b.slot_key))
                        })
                    {
                        out.push(Action::Sell { tower_id: et.id });
                        return;
                    }
                }
            }
        }

        // 2c-zebra. Emergency R11-R12 Massive Zebra All-Out Defense when $8,000 SMFC isn't affordable:
        // Never die holding an unsold 2-0 Plantation while waiting on $850 Ace or $3,300 ODS!
        // Liquidate farms to finish Jugg #2, upgrade existing Ace to 0-3 ODS (if affordable), or spam up to 6x 0-3 Triple Darts!
        let r11_12_zebra_allout = rnd >= 11
            && rnd <= 12
            && n_smfcs == 0
            && sent.moab_hp < 50.0
            && sent.max_layer >= 8
            && ((opp_bb && sent.rbe >= 180.0 * rbs_scale && sent.max_frac >= 0.20)
                || sent.rbe >= 340.0 * rbs_scale
                || sent.rbe_45 >= 150.0 * rbs_scale);
        if r11_12_zebra_allout {
            // (a) Finish an existing 2-0/3-0 Jugg #2 first
            if n_juggs_t4 < 2 {
                if let Some(j) = darts
                    .iter()
                    .filter(|d| d.p2 == 0 && d.p1 >= 2 && d.p1 < 4)
                    .max_by(|a, b| a.p1.cmp(&b.p1).then_with(|| b.slot_key.cmp(&a.slot_key)))
                {
                    if let Some(act) = try_upgrade(j.idx, 0) {
                        out.push(act);
                        return;
                    }
                    if let Some(act) = try_sell_farm_for_cost(p.towers[j.idx].upgrade_cost(0, tcfg)) {
                        out.push(act);
                        return;
                    }
                }
            }
            // (b) If we already have an Ace and cash + farms covers 0-3 ODS, immediately sell farm & buy ODS!
            if let Some(a) = aces
                .iter()
                .filter(|a| a.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                let full_ods_cost: f32 = (a.p2 as usize..3).map(|t| tcfg.monkey_ace.path2_costs[t]).sum();
                let farm_sell: f32 = farms.iter().map(|f| f.sell_val).sum();
                if cash + farm_sell >= full_ods_cost - 1.0 {
                    if let Some(act) = try_upgrade(a.idx, 1) {
                        out.push(act);
                        return;
                    }
                    if let Some(act) = try_sell_farm_for_cost(Some(full_ods_cost)) {
                        out.push(act);
                        return;
                    }
                }
            }
            // (c) Otherwise liquidate farms to spam up to 6x 0-3 Triple Darts (instant +67-100% dart DPS!)
            if n_trips < 6 {
                if let Some(d) = darts
                    .iter()
                    .filter(|d| d.p1 < 3 && d.p2 < 3)
                    .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
                {
                    if let Some(act) = try_upgrade(d.idx, 1) {
                        out.push(act);
                        return;
                    }
                    if let Some(act) = try_sell_farm_for_cost(p.towers[d.idx].upgrade_cost(1, tcfg)) {
                        out.push(act);
                        return;
                    }
                } else if total_towers < max_slots {
                    if cash_eps >= dart_base {
                        if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartTripExit) {
                            out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                            return;
                        }
                    } else if let Some(act) = try_sell_farm_for_cost(Some(dart_base)) {
                        out.push(act);
                        return;
                    }
                }
            }
        }

        // 2c-lead. Emergency Lead Popper Guard:
        // Whenever live Leads are on track with ZERO Lead poppers (0 Juggs and 0 0-1+ Aces),
        // IMMEDIATELY buy a $1,050 0-1 Pineapple Ace (or finish an existing 3-0 -> 4-0 Jugg if cheaper/affordable),
        // allowing liquidation of farms, 0-0 fan darts, spare 0-3 Trip Darts, OR cooldown SMFC
        // even when sent.rbe >= 140.0!
        if (sent.has_lead || ai.has_lead) && n_juggs_t4 == 0 && n_lead_aces == 0 {
            let liquidate_for_lead = |need_cost: f32, need_slot: bool, out_buf: &mut Vec<Action>| -> (f32, usize) {
                let mut sim_cash = cash;
                let mut rem_towers = total_towers;
                let mut sell_list: Vec<DfaRefTowerInfo> = Vec::new();
                if let Some(cg) = first_cd_gz {
                    sell_list.push(cg);
                }
                let mut ex_darts: Vec<DfaRefTowerInfo> = darts
                    .iter()
                    .copied()
                    .filter(|d| d.p1 < 3 && d.p2 < 3)
                    .collect();
                ex_darts.sort_by(|a, b| a.sell_val.total_cmp(&b.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)));
                let mut sorted_farms = farms.clone();
                sorted_farms.sort_by(|a, b| a.p1.cmp(&b.p1).then_with(|| a.p2.cmp(&b.p2)).then_with(|| a.slot_key.cmp(&b.slot_key)));
                let mut ex_trips: Vec<DfaRefTowerInfo> = darts.iter().copied().filter(|d| d.p2 == 3).collect();
                ex_trips.sort_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.sell_val.total_cmp(&b.sell_val)).then_with(|| a.slot_key.cmp(&b.slot_key)));

                if need_slot {
                    // Prefer freeing a cheap 0-0 fan dart slot first
                    for tw in &ex_darts { sell_list.push(*tw); }
                    for tw in &sorted_farms { sell_list.push(*tw); }
                } else {
                    for tw in &sorted_farms { sell_list.push(*tw); }
                    for tw in &ex_darts { sell_list.push(*tw); }
                }
                // Spare Trip Darts (keep 1 if no SMFC unless desperate)
                let keep_trips = if n_smfcs >= 1 { 0 } else { 1 };
                for tw in ex_trips.iter().take(ex_trips.len().saturating_sub(keep_trips)) {
                    sell_list.push(*tw);
                }
                // Cooldown SMFC ($7,388+ instant cash!) — allowed EVEN when sent.rbe >= 140.0!
                if let Some(cs) = first_cd_smfc {
                    sell_list.push(cs);
                }
                // Last-resort if still short: remaining trips / incomplete low juggs
                for tw in ex_trips.iter().skip(ex_trips.len().saturating_sub(keep_trips)) {
                    sell_list.push(*tw);
                }
                for tw in sell_list {
                    let cash_ok = sim_cash >= need_cost - 1.0;
                    let slot_ok = !need_slot || rem_towers < max_slots;
                    if cash_ok && slot_ok {
                        break;
                    }
                    out_buf.push(Action::Sell { tower_id: tw.id });
                    sim_cash += tw.sell_val;
                    rem_towers = rem_towers.saturating_sub(1);
                }
                (sim_cash, rem_towers)
            };

            // (a) Upgrade any existing 0-0 Ace -> 0-1 Pineapple Present ($200!)
            if let Some(a0) = aces.iter().find(|a| a.p2 == 0).copied() {
                if let Some(act) = try_upgrade(a0.idx, 1) {
                    out.push(act);
                    return;
                }
                let cost = p.towers[a0.idx].upgrade_cost(1, tcfg).unwrap_or(200.0);
                let (sc, _) = liquidate_for_lead(cost, false, out);
                if sc >= cost - 1.0 {
                    out.push(Action::Upgrade { tower_id: a0.id, path: 1 });
                }
                return;
            }

            // (b) Compare finishing an existing 3-0 Spike-o-pult ($1,900) vs buying a $1,050 0-1 Pineapple Ace
            let ace_01_cost = ace_base + tcfg.monkey_ace.path2_costs[0];
            let existing_j3 = darts
                .iter()
                .filter(|d| d.p1 == 3 && d.p2 <= 2)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
                .copied();
            let j3_cost = existing_j3.and_then(|j| p.towers[j.idx].upgrade_cost(0, tcfg));
            let prefer_j3 = match (existing_j3, j3_cost) {
                (Some(_), Some(c)) => {
                    cash_eps >= c
                        || c <= ace_01_cost
                        || (ultra_short_map && cash + farm_sell_val >= c - 1.0)
                }
                _ => false,
            };

            if prefer_j3 {
                if let (Some(j3), Some(c)) = (existing_j3, j3_cost) {
                    if let Some(act) = try_upgrade(j3.idx, 0) {
                        out.push(act);
                        return;
                    }
                    let (sc, _) = liquidate_for_lead(c, false, out);
                    if sc >= c - 1.0 {
                        out.push(Action::Upgrade { tower_id: j3.id, path: 0 });
                    }
                    return;
                }
            }

            // (c) Prioritize $1,050 0-1 Pineapple Ace (place $850 now, upgrade $200 next tick!)
            let ace_spot = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds);
            if total_towers < max_slots && ace_spot.is_some() {
                if cash_eps >= ace_base {
                    if let Some((x, y)) = ace_spot {
                        out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
                let (sc, _) = liquidate_for_lead(ace_01_cost, false, out);
                if sc >= ace_base - 1.0 {
                    if let Some((x, y)) = ace_spot {
                        out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                    }
                }
                return;
            } else if total_towers >= max_slots {
                let _ = liquidate_for_lead(ace_01_cost, true, out);
                return;
            }

            // Fallback: finish existing 3-0 Spike-o-pult if no Ace spot available
            if let (Some(j3), Some(c)) = (existing_j3, j3_cost) {
                let (sc, _) = liquidate_for_lead(c, false, out);
                if sc >= c - 1.0 {
                    out.push(Action::Upgrade { tower_id: j3.id, path: 0 });
                }
                return;
            }
            return;
        }

        // 2c-bis. Authentic BTDB1 Post-R13 Cooldown SMFC Sell-Back (R13-R16 ONLY — hard R17+ hold guard!):
        // - Always sell cooldown SMFC immediately if live Leads are present with 0 Juggs, even when sent.rbe >= 140.0!
        // - On R17+ (rnd >= 17), NEVER liquidate a cooldown SMFC into farms right before R18 MOAB + Grouped Rainbow timing
        //   (its 50s cooldown expires around R18-R19 for a free activation, and floating smfc_exact_buf keeps instant $612 reset armed!).
        // - Against 0-farm pressure opponents (!opp_has_farms) on long maps (!short_map), stop farm sell-back after R15
        //   (rnd <= 15) so we never destroy ~$3,000 of liquid equity 1-2 rounds before an R18 Grouped Rainbow wave!
        // - In farming mirrors (opp_has_farms), allow R13-R16 farm rebuild sell-back when calm (sent.rbe < 140.0).
        // - On short maps (Offside, < 19s RBS) vs 0-farm rushers (!opp_has_farms), KEEP cooldown SMFC armed and float $750
        //   cash for instant $612 buy-and-resell against R15 Wave-2 all-outs, scaling passive defense with surplus cash!
        if rnd >= 13
            && !smfc_active_now
            && !massive_r13_flood
            && ((rnd <= 17 && sent.has_lead && n_juggs_t4 == 0)
                || (short_map
                    && rnd <= 16
                    && farms.len() <= 1
                    && cash < 2000.0
                    && sent.rbe < 120.0
                    && !r14_17_wave2_smfc_resell
                    && (n_ods_aces == 0 || n_trips < 3))
                || (!smfc_sent_threat
                    && sent.rbe < 140.0
                    && ((opp_has_farms && rnd <= 16)
                        || (!opp_has_farms && !short_map && rnd <= 15))
                    && (farms.is_empty() || farms.len() < 2 || n_juggs_t4 < 2)))
        {
            if let Some(cs) = first_cd_smfc {
                out.push(Action::Sell { tower_id: cs.id });
                return;
            }
        }

        // 2d. Post-Defense Lethal Counter-Rush STRICTLY vs Sold-Out / Thin-Board Opponent (R13-R17)
        // Runs ONLY AFTER SMFC/GZ defense (2a-2c) & cooldown SMFC cash-out (2c-bis), when we are safe or SMFC is active!
        if !in_pregame
            && rnd >= 13
            && rnd < self.close_round
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
            && (smfc_active_now
                || ready_smfc.is_some()
                || (!massive_r13_flood && !smfc_sent_threat && sent.rbe < 180.0)
                || (!massive_r13_flood
                    && n_juggs_t4 >= 2
                    && !opp.towers.iter().any(|t| t.pops_lead())
                    && opp.towers.iter().filter(|t| t.kind != TowerKind::BananaFarm).count() <= 2
                    && sent.rbe < 380.0))
        {
            let opp_def_cnt = opp.towers.iter().filter(|t| t.kind != TowerKind::BananaFarm).count();
            let opp_def_val: f32 = opp
                .towers
                .iter()
                .filter(|t| t.kind != TowerKind::BananaFarm)
                .map(|t| t.total_invested)
                .sum();
            let opp_has_camo = opp.towers.iter().any(|t| t.detects_camo());
            let opp_camo_cnt = opp.towers.iter().filter(|t| t.detects_camo()).count();
            let opp_has_lead = opp.towers.iter().any(|t| t.pops_lead());
            let opp_has_smfc = opp
                .towers
                .iter()
                .any(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4);
            let opp_farms = opp.towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
            let opp_aces = opp.towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce).count();
            // Authentic BTDB1 punish vs sold-out R13 all-out opponents AND 0-farm rushers (never fires in
            // DFA farming mirrors where opp_farms > 0!).
            // - On short maps (< 19s RBS): punish 0-farm/0-ace rushers with Camo Regrow Rainbows + Camo Leads
            //   while reserving Jugg #2 equity so we never go broke.
            // - On long maps (>= 19s RBS): only punish genuinely naked/0-Lead boards with cheap Camo Leads
            //   (don't waste $4,900 rushing a 6-Dart long-map board — outscale cleanly to R20!).
            let opp_zero_lead_vuln = opp_farms == 0
                && opp_aces == 0
                && !opp_has_lead
                && n_juggs_t4 >= 1
                && if short_map {
                    (n_juggs_t4 >= 2 && cash >= 500.0) || cash >= 1800.0
                } else {
                    cash >= 500.0 && (n_juggs_t4 >= 2 || farms.len() >= 1 || n_smfcs >= 1)
                };
            let opp_thin_or_vuln = opp_def_val < 5200.0 || !opp_has_camo || !opp_has_lead;
            let opp_naked = !opp_has_smfc
                && opp_thin_or_vuln
                && ((opp_def_cnt <= 1 && opp.cash < 2200.0)
                    || (opp_def_cnt <= 2 && opp_def_val < 5200.0 && opp.cash < 1500.0)
                    || opp_zero_lead_vuln
                    || (short_map
                        && opp_farms == 0
                        && opp_aces == 0
                        && (opp_camo_cnt <= 2 || !opp_has_camo || opp_def_val < 5200.0)
                        && (cash >= 2800.0 || (n_plant_plus >= 2 && cash >= 2200.0))
                        && (n_juggs_t4 >= 1 || cash >= 4800.0)));
            if opp_naked {
                let bs = &cfg.bot_sends;
                let avail_cr = |opt: Option<usize>| -> Option<usize> {
                    let idx = opt?;
                    let spec = &cfg.sends[idx];
                    if spec.is_available(rnd) && p.send_cooldowns[idx] <= 0.0 {
                        Some(idx)
                    } else {
                        None
                    }
                };
                let mut candidates: Vec<usize> = Vec::with_capacity(6);
                let order: [Option<usize>; 5] = if !short_map && opp_def_cnt >= 3 && !opp_has_lead {
                    // Long map vs 0-Lead board: cheap lethal CamoLeads + SpacedLeads without draining macro!
                    [bs.camo_leads, bs.spaced_leads, None, None, None]
                } else if !opp_has_camo {
                    [bs.camo_regrow_rainbows, bs.camo_leads, bs.regrow_rainbows, bs.grouped_rainbows, bs.grouped_zebras]
                } else if !opp_has_lead && cash < 2800.0 {
                    [bs.camo_leads, bs.spaced_leads, None, None, None]
                } else if !opp_has_lead {
                    [bs.camo_leads, bs.spaced_leads, bs.camo_regrow_rainbows, bs.regrow_rainbows, bs.grouped_rainbows]
                } else if opp_def_cnt <= 1 {
                    [bs.grouped_rainbows, bs.regrow_rainbows, bs.grouped_zebras, bs.grouped_pinks, None]
                } else {
                    [bs.camo_regrow_rainbows, bs.regrow_rainbows, bs.grouped_rainbows, bs.grouped_zebras, None]
                };
                for opt in order {
                    if let Some(idx) = avail_cr(opt) {
                        if !candidates.contains(&idx) {
                            candidates.push(idx);
                        }
                    }
                }
                if !candidates.is_empty() {
                    // Reserve $1,900 when we only have 1 Jugg so we always finish Jugg #2 if opponent holds
                    // (except cheap $198 CamoLeads / $90 SpacedLeads when !opp_has_lead!)
                    let only_cheap_leads = !opp_has_lead
                        && candidates.iter().all(|&i| Some(i) == bs.camo_leads || Some(i) == bs.spaced_leads);
                    let reserve = if opp_def_cnt <= 1 || only_cheap_leads {
                        0.0
                    } else if !short_map && first_cd_smfc.is_some() {
                        900.0
                    } else if n_juggs_t4 < 2 {
                        1900.0
                    } else {
                        0.0
                    };
                    let min_cost = cfg.sends[candidates[0]].cost;
                    let mut sim_cash = (cash - reserve).max(0.0);
                    // Only liquidate Ace/Farm if our track is calm (< 100 RBE) and opponent has <= 1 tower!
                    if sim_cash < min_cost + 500.0 && sent.rbe < 100.0 && opp_def_cnt <= 1 && lives >= 40.0 {
                        if let Some(oa) = aces.iter().find(|a| {
                            a.p2 < 4 && !(rnd >= 10 && a.p2 >= 1 && n_juggs_t4 == 0 && n_lead_aces <= 1)
                        }) {
                            out.push(Action::Sell { tower_id: oa.id });
                            sim_cash += oa.sell_val;
                        } else if let Some(cf) = cheapest_farm(&farms) {
                            out.push(Action::Sell { tower_id: cf.id });
                            sim_cash += cf.sell_val;
                        }
                    }
                    let mut sent_any = false;
                    let mut q_len = opp.incoming_sends.len();
                    for idx in candidates {
                        if q_len >= crate::state::MAX_SEND_QUEUE {
                            break;
                        }
                        let c = cfg.sends[idx].cost;
                        if sim_cash + 1e-4 >= c {
                            if !sent_any && can_bb && !bb_active {
                                out.push(Action::BloonBoost);
                            }
                            out.push(Action::SendBloon { send_idx: idx });
                            sim_cash -= c;
                            q_len += 1;
                            sent_any = true;
                        }
                    }
                    if sent_any {
                        return;
                    }
                }
            }
        }

        // GZ sell-back after nuking (preserve last Lead popper on R10+!)
        if let Some(cg) = first_cd_gz {
            let can_sell_gz_back = !(rnd >= 10 && n_juggs_t4 == 0 && n_lead_aces <= 1);
            if can_sell_gz_back && !extreme_rush && ((farms.len() < 3 && rnd <= 22) || total_towers >= 21 || cd_gz_cnt >= 2) {
                out.push(Action::Sell { tower_id: cg.id });
                return;
            }
        }

        // =====================================================================
        // PRIORITY 3: PROACTIVE & REACTIVE DEFENSE MILESTONES
        // =====================================================================

        // 3a. Opening Dart (R1) -> 0-1 -> 0-2 -> 0-3 Triple Dart
        if darts.is_empty() {
            if total_towers < max_slots && cash_eps >= dart_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartTrip) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
            return;
        }

        if (n_trips + n_smfcs) == 0 {
            if let Some(lead_dart) = darts
                .iter()
                .filter(|d| d.p1 == 0 && d.p2 <= 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                let need_02 = (rnd >= 3
                    || sent.rbe >= 10.0
                    || ai.rbe_55 >= 10.0
                    || (ultra_short_map && rnd >= 2 && (sent.rbe >= 6.0 || ai.rbe_45 >= 8.0 || lives < 150.0)))
                    && lead_dart.p2 < 2;
                let need_03 = (rnd >= 4
                    || early_pink_pressure
                    || sent.rbe >= 15.0
                    || ai.rbe_55 >= 20.0
                    || (ultra_short_map && rnd >= 3 && (sent.rbe >= 10.0 || ai.rbe_55 >= 12.0 || lives <= 140.0)))
                    && lead_dart.p2 < 3;
                if need_02 || need_03 {
                    if let Some(act) = try_upgrade(lead_dart.idx, 1) {
                        out.push(act);
                    } else if ultra_short_map && rnd >= 5 && lives <= 115.0 {
                        if let Some(act) = try_sell_farm_for_cost(p.towers[lead_dart.idx].upgrade_cost(1, tcfg)) {
                            out.push(act);
                        }
                    }
                    return;
                }
            }
        }

        // 3b. Second Trip Dart proactively by R4 on `dart_trip_exit`
        // (and 3rd/4th Trip Dart on short / ultra-short / multi-lane maps under sustained early eco-spam)
        let jugg_in_progress = darts.iter().any(|d| d.p1 >= 1 && d.p1 < 4 && d.p2 == 0);
        let r8_10_short_need_trip3 = short_map
            && rnd >= 8
            && rnd <= 10
            && !sent.has_lead
            && (sent.rbe >= 60.0
                || (sent.max_layer >= 5 && sent.rbe >= 45.0)
                || (lives <= 125.0 && sent.rbe >= 30.0));
        let ultra_short_need_trip3 = ultra_short_map
            && rnd >= 4
            && rnd <= 10
            && !sent.has_lead
            && (sent.rbe >= 10.0
                || ai.rbe_55 >= 12.0
                || lives < 148.0
                || (multi_lane && rnd >= 5));
        let ultra_short_need_trip4 = ultra_short_map
            && rnd >= 6
            && rnd <= 10
            && !sent.has_lead
            && lives <= 95.0
            && (sent.rbe >= 35.0 || ai.rbe_55 >= 30.0);
        let target_early_trips = if ultra_short_need_trip4 {
            4
        } else if (rnd <= 7
            && (sent.rbe >= 45.0 || (rnd >= 6 && sent.max_layer >= 4 && sent.rbe >= 28.0)))
            || r8_10_short_need_trip3
            || ultra_short_need_trip3
        {
            3
        } else if rnd >= 4
            || early_pink_pressure
            || (ultra_short_map && rnd >= 3 && (sent.rbe >= 8.0 || ai.rbe_45 >= 10.0 || lives < 150.0))
        {
            2
        } else {
            1
        };
        let ultra_short_emergency_farm_sell = ultra_short_map
            && rnd >= 6
            && rnd <= 9
            && (lives <= 90.0
                || (lives <= 115.0 && (sent.rbe_55 >= 28.0 || ai.rbe_65 >= 28.0))
                || sent.rbe_65 >= 35.0);
        if (!jugg_in_progress
            || r8_10_short_need_trip3
            || ultra_short_need_trip3
            || ultra_short_need_trip4)
            && (n_trips + n_smfcs) < target_early_trips
        {
            if let Some(d) = darts
                .iter()
                .filter(|d| d.p1 == 0 && d.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade(d.idx, 1) {
                    out.push(act);
                } else if ultra_short_emergency_farm_sell {
                    if let Some(act) = try_sell_farm_for_cost(p.towers[d.idx].upgrade_cost(1, tcfg)) {
                        out.push(act);
                    }
                }
                return;
            } else if total_towers < max_slots {
                if cash_eps >= dart_base {
                    let has_exit_trip = darts.iter().any(|d| d.p1 < 3 && d.sent_frac >= 0.75);
                    let role = if !has_exit_trip {
                        DfaRefRole::DartTripExit
                    } else {
                        DfaRefRole::DartTrip
                    };
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, role) {
                        out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                } else if ultra_short_emergency_farm_sell {
                    if let Some(act) = try_sell_farm_for_cost(Some(dart_base)) {
                        out.push(act);
                    }
                }
                return;
            }
        }

        // 3c. Proactive R8-R9 Lead defense: Jugg #1 on `dart_jugg` (4-0 before R10 Leads!)
        let need_jugg1 = (rnd >= 8 || sent.has_lead || ai.max_layer >= 7) && n_juggs_t4 < 1;
        if need_jugg1 {
            if let Some(j) = darts
                .iter()
                .filter(|d| d.p2 == 0 && d.p1 < 4)
                .max_by(|a, b| {
                    a.p1.cmp(&b.p1)
                        .then_with(|| b.slot_key.cmp(&a.slot_key))
                })
            {
                if let Some(act) = try_upgrade(j.idx, 0) {
                    out.push(act);
                    return;
                }
                if sent.has_lead || ai.max_layer >= 7 {
                    let need_cost = p.towers[j.idx].upgrade_cost(0, tcfg);
                    if let Some(act) = try_sell_farm_for_cost(need_cost) {
                        out.push(act);
                        return;
                    }
                    // Never sit frozen at 3-0 Spike-o-pult under live Leads with dead equity in fan darts / cooldown SMFC!
                    if sent.has_lead && !smfc_active_now && !massive_r13_flood {
                        if let Some(cs) = first_cd_smfc {
                            out.push(Action::Sell { tower_id: cs.id });
                            return;
                        }
                    }
                    if sent.has_lead && n_lead_aces == 0 {
                        if let Some(ed) = darts
                            .iter()
                            .filter(|d| d.p1 < 3 && d.p2 < 3 && d.id != j.id)
                            .min_by(|a, b| a.sell_val.total_cmp(&b.sell_val).then_with(|| a.slot_key.cmp(&b.slot_key)))
                        {
                            out.push(Action::Sell { tower_id: ed.id });
                            return;
                        }
                        if n_trips >= 2 || n_smfcs >= 1 {
                            if let Some(et) = darts
                                .iter()
                                .filter(|d| d.p2 == 3)
                                .min_by(|a, b| a.is_exit.cmp(&b.is_exit).then_with(|| a.sell_val.total_cmp(&b.sell_val)).then_with(|| a.slot_key.cmp(&b.slot_key)))
                            {
                                out.push(Action::Sell { tower_id: et.id });
                                return;
                            }
                        }
                    }
                }
                return;
            } else if total_towers < max_slots {
                if cash_eps >= dart_base {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartJugg) {
                        out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    }
                }
                return;
            }
        }

        // Note: 4-0 Juggernaut already has 100 pierce + Camo; 4-1/4-2 adds only +1/+3 pierce for $310
        // (and must never waste cash or sell a farm to crosspath a 4-0 Juggernaut).

        // 3d. R12 Camo detection & +64px range on Trip Darts & SMFCs (2-3 / 2-4)
        // Float exact SMFC resell cash whenever holding a cooldown SMFC (short-map vs 0-farm, long-map R16+ vs 0-farm, or R17+)!
        let keep_smfc_resell_buf = first_cd_smfc.is_some()
            && ((!opp_has_farms && (short_map || rnd >= 16)) || rnd >= 17);
        let n_camo_trips = darts.iter().filter(|d| (d.p2 == 3 || d.p2 >= 4) && d.p1 >= 2).count();
        let ultra_short_early_range = ultra_short_map
            && rnd >= 4
            && rnd < 12
            && (sent.rbe >= 10.0 || ai.rbe_55 >= 12.0 || lives < 148.0 || multi_lane);
        if rnd >= 12 || sent.has_camo || ai.has_camo || ultra_short_early_range {
            let block_camo_for_smfc_buf =
                keep_smfc_resell_buf && n_trips >= 1 && !sent.has_camo && n_camo_trips >= 1 && cash < smfc_exact_buf + 250.0;
            // On short_map R12-R14 while building H6 1-3 ODS, 2x 2-3 Camo Trips (+ 0-2 Spy Plane Ace)
            // already cover R12-R14 natural Camo cleanly — don't delay $3,300 ODS by $420 on Trips #3/#4!
            let cap_camo_for_short_h6_ods = short_map
                && rnd <= 14
                && n_ods_aces == 0
                && n_smfcs == 0
                && !sent.has_camo
                && n_camo_trips >= 2;
            let desired_trip_p1: u8 = if rnd >= 12 || sent.has_camo || ai.has_camo { 2 } else { 1 };
            if !block_camo_for_smfc_buf && !cap_camo_for_short_h6_ods {
                for d in darts.iter().filter(|d| d.p2 == 3 || d.p2 >= 4) {
                    if d.p1 < desired_trip_p1 {
                        if let Some(act) = try_upgrade(d.idx, 0) {
                            out.push(act);
                            return;
                        }
                        if sent.has_camo || rnd >= 12 || ultra_short_early_range {
                            return;
                        }
                    }
                }
                // When live Camo bloons are on track with SMFC on board, immediately promote
                // 0-0 / 1-0 fan darts to 2-0 Enhanced Eyesight right here in Priority 3d!
                if (sent.has_camo || ai.has_camo) && n_smfcs >= 1 {
                    for d in darts.iter().filter(|d| d.p1 < 2) {
                        if let Some(act) = try_upgrade(d.idx, 0) {
                            out.push(act);
                            return;
                        }
                    }
                }
            }
        }

        // Finish 2nd 2-0 Plantation on R9-R12 breather BEFORE optional Jugg #2 (keeps Bot Max 2-0+ >= 1.95/g!)
        // Once Jugg #1 (4-2) + 2x Trip Darts are online, light R10-R12 Spaced Leads are already covered cleanly!
        // On scarce-land maps (e.g. `in_ruins` aftCore=1), NEVER return when `pick_spot(FarmPack)` is None!
        // On ultra-short / multi-lane maps, require 3x Trips + healthy lives before placing Farm #2.
        let min_trips_for_r9_farm2 = if ultra_short_map { 3 } else { 2 };
        let min_lives_for_r9_farm2 = if ultra_short_map { 85.0 } else { 65.0 };
        let max_sent_rbe_for_r9_farm2 = if ultra_short_map { 45.0 } else { 90.0 };
        if rnd >= 9
            && rnd <= 12
            && n_plant_plus < 2
            && n_juggs_t4 >= 1
            && (n_trips + n_smfcs) >= min_trips_for_r9_farm2
            && lives >= min_lives_for_r9_farm2
            && !heavy_rush
            && !extreme_rush
            && !r13_zebra_rush
            && sent.rbe < max_sent_rbe_for_r9_farm2
        {
            if let Some(f10) = first_farm_10 {
                if let Some(act) = try_upgrade(f10.idx, 0) {
                    out.push(act);
                }
                return;
            } else if let Some(f00) = first_farm_00 {
                if let Some(act) = try_upgrade(f00.idx, 0) {
                    out.push(act);
                }
                return;
            } else if farms.len() < 2 && total_towers < max_slots {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack) {
                    if cash_eps >= farm_base {
                        out.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                    }
                    return;
                }
            }
        }

        // 3e. Jugg #2 on Sent-Exit spot (`dart_jugg_exit`, sent_frac >= 0.65)
        // Do NOT panic-sell Plantations or burn $1,900 on Jugg #2 in the middle of an active R13+ Rainbow rush
        // when we already have Jugg #1 (save Plantation equity for atomic SMFC + Fan Club!)
        // When sitting on a cooldown SMFC with 0 farms, ensure we keep 1 backup Trip Dart first,
        // and under live Lead pressure (`sent.has_lead`) immediately prioritize Jugg #2 / 0-1 Ace so
        // continuous R14-R15 SpacedLeads cannot overwhelm a single Juggernaut on curved tracks like Offside!
        let r13_active_rainbow_rush = rnd >= 13
            && ((sent.max_layer >= 9 && (sent.rbe >= 80.0 || sent.has_regrow || opp_bb))
                || (opp_bb && sent.rbe >= 100.0));
        let preserve_smfc_resell_buf = first_cd_smfc.is_some()
            && !smfc_active_now
            && farms.is_empty()
            && cash < 900.0
            && !(sent.has_lead && n_juggs_t4 < 2 && n_trips >= 1 && n_non_jugg_darts >= 4);
        if n_smfcs >= 1 && n_trips == 0 {
            if let Some(d) = darts
                .iter()
                .filter(|d| d.p1 < 3 && d.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| a.p1.cmp(&b.p1)).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade(d.idx, 1) {
                    out.push(act);
                    return;
                }
                return;
            }
        }
        // R18+ immediate Bloon-Boosted fast Ceramic/Rainbow + MOAB punish vs 0-SMFC / 0-Ace opponent!
        if rnd >= 18
            && rnd < self.close_round
            && !in_pregame
            && !extreme_rush
            && !massive_r13_flood
            && sent.moab_hp < 50.0
            && sent.rbe < 260.0
            && (!opp_has_farms || (ultra_short_map && (n_ods_aces >= 1 || n_smfcs >= 1)))
            && (n_smfcs >= 1 || n_plant_plus >= 2 || (bb_active && cash >= 1200.0))
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_has_smfc = opp.towers.iter().any(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4);
            let opp_has_ace = opp.towers.iter().any(|t| t.kind == TowerKind::MonkeyAce);
            if !opp_has_smfc && !opp_has_ace {
                let bs = &cfg.bot_sends;
                let mut q_len = opp.incoming_sends.len();
                let mut sim_cash = cash;
                let mut launched = false;
                if let Some(moab_idx) = bs.moab {
                    let spec = &cfg.sends[moab_idx];
                    let moab_def_buf = if first_cd_smfc.is_some() && !smfc_active_now && ready_smfc.is_none() {
                        smfc_exact_buf
                    } else {
                        0.0
                    };
                    if spec.is_available(rnd) && p.send_cooldowns[moab_idx] <= 0.0 {
                        if sim_cash - moab_def_buf + 1e-4 >= spec.cost {
                            if can_bb && !bb_active {
                                out.push(Action::BloonBoost);
                            }
                            out.push(Action::SendBloon { send_idx: moab_idx });
                            sim_cash -= spec.cost;
                            q_len += 1;
                            launched = true;
                        } else if short_map && farms.is_empty() && !smfc_active_now && sent.rbe < 140.0 {
                            // Calm-screen zero-farm post-SMFC R18 close vs 0-MOAB-defense opponent:
                            // cash out cooldown SMFC ($7,188-$7,388) to unleash fast 2.5x Ceramics + Regrow Rainbows + MOAB
                            // while retaining ~$3,000+ cash for defense!
                            if let Some(cs) = first_cd_smfc {
                                out.push(Action::Sell { tower_id: cs.id });
                                sim_cash += cs.sell_val;
                                if can_bb && !bb_active {
                                    out.push(Action::BloonBoost);
                                }
                                // Queue fast 2.5x/2.2x Ceramics + Rainbows FIRST so they hit in ~5s, followed by MOAB!
                                for opt in [bs.fc_ceramic, bs.regrow_rainbows, bs.grouped_rainbows, bs.moab] {
                                    if q_len >= crate::state::MAX_SEND_QUEUE {
                                        break;
                                    }
                                    if let Some(sidx) = opt {
                                        let sspec = &cfg.sends[sidx];
                                        if sspec.is_available(rnd)
                                            && p.send_cooldowns[sidx] <= 0.0
                                            && sim_cash - 2200.0 + 1e-4 >= sspec.cost
                                        {
                                            out.push(Action::SendBloon { send_idx: sidx });
                                            sim_cash -= sspec.cost;
                                            q_len += 1;
                                            launched = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if launched || bb_active {
                    let keep_def_cash = if n_smfcs >= 1 && !launched { 650.0 } else { 2200.0 };
                    for opt in [bs.fc_ceramic, bs.regrow_rainbows, bs.grouped_rainbows] {
                        if q_len >= crate::state::MAX_SEND_QUEUE {
                            break;
                        }
                        if let Some(sidx) = opt {
                            let sspec = &cfg.sends[sidx];
                            if sspec.is_available(rnd)
                                && p.send_cooldowns[sidx] <= 0.0
                                && sim_cash - keep_def_cash + 1e-4 >= sspec.cost
                            {
                                out.push(Action::SendBloon { send_idx: sidx });
                                sim_cash -= sspec.cost;
                                q_len += 1;
                                launched = true;
                            }
                        }
                    }
                }
                if launched {
                    return;
                }
            }
        }
        // Short-map vs 0-farm rusher with armed cooldown SMFC + >= 1 backup Trip Dart:
        // Strictly float exact SMFC resell cash (+ $80 margin) so 2b NEVER has to sell a fan dart!
        // Spend only surplus cash ABOVE smfc_exact_buf on 2-3 camo upgrade, fan darts, Plantations,
        // AND fall through to Priority 3e-4 with `spend_cash = (cash - smfc_exact_buf).max(0.0)` so
        // Jugg #2, ODS Ace, 3-0 Republics, and 4-0 BRFs are NEVER deadlocked across R13-R19!
        // On R18-R25 with SMFC on board and < 2 Plantations in calm windows (or light eco sends),
        // prioritize rebuilding 2x 2-0 Plantations ahead of luxury 5th-7th support darts, non-emergency ODS, and 2-0 upgrades!
        let has_legal_farm_spot =
            self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack).is_some();
        let can_add_or_upgrade_to_plant =
            has_legal_farm_spot || first_farm_00.is_some() || first_farm_10.is_some();
        let min_plants_core: usize = if has_legal_farm_spot {
            2
        } else {
            farms.len().clamp(1, 2)
        };
        let r20_light_eco_only = sent.moab_hp < 50.0
            && total_moab_hp < 400.0
            && !sent.has_regrow
            && sent.max_layer <= 8
            && sent.rbe_55 < 100.0 * rbs_scale
            && sent.rbe < if sent_rbs >= 22.0 { 320.0 } else { 200.0 };
        let r20_calm_farm_rebuild_prio = rnd >= 18
            && rnd <= 25
            && n_plant_plus < 2
            && can_add_or_upgrade_to_plant
            && n_smfcs >= 1
            && total_towers < 20
            && !extreme_rush
            && ((!heavy_rush && total_moab_hp < 400.0 && sent.rbe < 140.0) || r20_light_eco_only);
        let smfc_reserve_buf = if keep_smfc_resell_buf
            && n_trips >= 1
            && !(r20_calm_farm_rebuild_prio
                && total_moab_hp < 50.0
                && sent.rbe_55 < 80.0 * rbs_scale)
        {
            smfc_exact_buf
        } else {
            0.0
        };
        let spend_cash = (cash - smfc_reserve_buf).max(0.0);
        let spend_cash_eps = spend_cash + 1e-4;
        let try_upgrade_spend = |tw_idx: usize, path: u8| -> Option<Action> {
            let tw = &p.towers[tw_idx];
            let cost = tw.upgrade_cost(path, tcfg)?;
            if spend_cash_eps >= cost {
                Some(Action::Upgrade {
                    tower_id: tw.id,
                    path,
                })
            } else {
                None
            }
        };

        let r14_18_live_sustain = rnd >= 14
            && rnd <= 18
            && first_cd_smfc.is_some()
            && !smfc_active_now
            && sent.moab_hp < 50.0
            && !massive_r13_flood
            && (sent.max_layer >= 7 || sent.rbe >= 60.0 || heavy_rush);
        // Under sustained non-Rainbow Zebra/Lead pressure (max_layer <= 8) during SMFC cooldown with thin passive
        // defense (< 2 Juggs or < 3 backup Trips), invest cash directly into:
        //   1) 2nd backup 0-3 Triple Dart ($140/$170/$475 -> 3 Triple-Dart shooters including SMFC),
        //   2) 2nd 3-0 Spike-o-pult -> 4-0 Juggernaut (100 pierce + 2nd Lead popper!),
        //   3) 3rd backup 0-3 Triple Dart (4 Triple-Dart shooters total),
        // rather than hoarding $700 while leaking White/Black/Zebra/Lead children into a $612 SMFC-resell death spiral!
        if r14_18_live_sustain && sent.max_layer <= 8 {
            if n_trips < 3 {
                if let Some(d) = darts
                    .iter()
                    .filter(|d| d.p1 < 3 && d.p2 < 3)
                    .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| a.p1.cmp(&b.p1)).then_with(|| b.slot_key.cmp(&a.slot_key)))
                {
                    if let Some(act) = try_upgrade(d.idx, 1) {
                        out.push(act);
                        return;
                    }
                } else if total_towers < max_slots && cash_eps >= dart_base {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartTripExit) {
                        out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
            } else if n_juggs_t4 < 2 {
                if let Some(j) = darts
                    .iter()
                    .filter(|d| d.p2 == 0 && d.p1 < 4 && (d.is_exit || d.p1 >= 1))
                    .max_by(|a, b| {
                        a.p1.cmp(&b.p1)
                            .then_with(|| a.is_exit.cmp(&b.is_exit))
                            .then_with(|| b.slot_key.cmp(&a.slot_key))
                    })
                {
                    if let Some(act) = try_upgrade(j.idx, 0) {
                        out.push(act);
                        return;
                    }
                    // While saving $1,900 from 3-0 Spike-o-pult -> 4-0 Juggernaut #2, promote a 4th backup Trip Dart if no ODS
                    if j.p1 == 3 && n_ods_aces == 0 && n_trips < 4 {
                        if let Some(d) = darts
                            .iter()
                            .filter(|d| d.p1 < 3 && d.p2 < 3)
                            .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| a.p1.cmp(&b.p1)).then_with(|| b.slot_key.cmp(&a.slot_key)))
                        {
                            if let Some(act) = try_upgrade(d.idx, 1) {
                                out.push(act);
                                return;
                            }
                        }
                    }
                } else if total_towers < max_slots && cash_eps >= dart_base {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartJuggExit) {
                        out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
            }
        }

        if keep_smfc_resell_buf && n_trips >= 1 {
            let surplus = spend_cash;
            // (a) Upgrade backup Trip Dart to 2-3 with surplus cash (cuts future SMFC resell cost $812 -> $612!)
            for d in darts.iter().filter(|d| d.p2 == 3 && d.p1 < 2) {
                if let Some(c) = p.towers[d.idx].upgrade_cost(0, tcfg) {
                    if surplus + 1e-4 >= c {
                        out.push(Action::Upgrade { tower_id: d.id, path: 0 });
                        return;
                    }
                }
            }
            // (b) Pad to 6 fan darts with surplus cash
            if n_non_jugg_darts < 6
                && total_towers < 21
                && !(r20_calm_farm_rebuild_prio && n_non_jugg_darts >= 4)
                && surplus + 1e-4 >= dart_base
            {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartSmfc) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
            // (b2) R14-R18 SMFC-cooldown live grouped Zebra/Rainbow sustain (surplus above smfc_exact_buf):
            // Promote existing fan darts to 0-3 Triple Darts (up to 3 backup Trips) under live pressure
            // BEFORE waiting on $1,900 Jugg #2 or buying new 0-0 Farms!
            if r14_18_live_sustain && n_trips < 3 {
                if let Some(d) = darts
                    .iter()
                    .filter(|d| d.p1 < 3 && d.p2 < 3)
                    .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| a.p1.cmp(&b.p1)).then_with(|| b.slot_key.cmp(&a.slot_key)))
                {
                    if let Some(act) = try_upgrade_spend(d.idx, 1) {
                        out.push(act);
                        return;
                    }
                }
            }
            // (c) Upgrade existing 0-0 / 1-0 farms to 2-0 Plantations with surplus cash (R14-R16);
            // only place NEW 0-0 Farms once Jugg #2 and >= 2 backup Trip Darts are online (never starve sustain!).
            if rnd <= 16 {
                if let Some(f00) = first_farm_00 {
                    if let Some(c) = p.towers[f00.idx].upgrade_cost(0, tcfg) {
                        if surplus + 1e-4 >= c {
                            out.push(Action::Upgrade { tower_id: f00.id, path: 0 });
                            return;
                        }
                    }
                }
                if let Some(f10) = first_farm_10 {
                    if let Some(c) = p.towers[f10.idx].upgrade_cost(0, tcfg) {
                        if surplus + 1e-4 >= c {
                            out.push(Action::Upgrade { tower_id: f10.id, path: 0 });
                            return;
                        }
                    }
                }
                if farms.len() < 2
                    && n_juggs_t4 >= 2
                    && n_trips >= 2
                    && total_towers < 20
                    && n_non_jugg_darts >= 5
                    && !heavy_rush
                    && surplus + 1e-4 >= farm_base
                {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack) {
                        out.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                        return;
                    }
                }
            }
        }
        let brf_nearly_done = first_farm_30.is_some()
            && spend_cash + 2000.0 >= tcfg.banana_farm.path1_costs[3];
        let short_r14_16_post_smfc_h6 = short_map
            && rnd >= 14
            && rnd <= 16
            && n_juggs_t4 >= 1
            && n_smfcs == 0
            && (n_ods_aces + n_gz_aces) == 0;
        let short_r14_17_rebuild_ods = short_map
            && rnd >= 14
            && rnd <= 17
            && n_juggs_t4 >= 1
            && (n_trips + n_smfcs) >= 3
            && (n_ods_aces + n_gz_aces) == 0;
        let short_r18_need_ods = short_map
            && rnd >= 18
            && (n_ods_aces + n_gz_aces) == 0
            && !brf_nearly_done;
        let short_r18_need_trip3 = short_map
            && rnd >= 18
            && n_trips < 3
            && !brf_nearly_done
            && (sent.has_lead
                || sent.rbe >= 45.0
                || (first_cd_smfc.is_some() && !smfc_active_now && cash >= 1400.0)
                || ((n_ods_aces + n_gz_aces) == 0 && !smfc_active_now));

        let has_j3_for_jugg2 = n_juggs_t4 == 1 && darts.iter().any(|d| d.p1 == 3 && d.p2 <= 2);
        let can_finish_jugg2_cash = has_j3_for_jugg2
            && spend_cash_eps >= tcfg.dart_monkey.path1_costs[3];
        // Short-map H6 priority: defer Jugg #2 ($2,860) on R10-R16 until 1-3 ODS is online
        // (unless severe live Lead leak danger), prioritizing 3rd/4th 2-3 Trips + 1-3 ODS first!
        let defer_jugg2_for_short_h6 = short_map
            && rnd >= 10
            && rnd <= 16
            && n_juggs_t4 >= 1
            && (n_ods_aces + n_gz_aces) == 0
            && n_smfcs == 0
            && !(sent.has_lead && sent.rbe_55 >= 120.0);
        let need_jugg2 = (lead_pressure
            || heavy_rush
            || (rnd >= 11 && n_plant_plus >= min_plants_core)
            || (rnd >= 13 && n_juggs_t4 < 2 && spend_cash >= 1900.0)
            || (n_smfcs >= 1 && !opp_has_farms && n_trips >= 1 && n_non_jugg_darts >= 4))
            && n_juggs_t4 < 2
            && !defer_jugg2_for_short_h6
            && (!(r13_active_rainbow_rush && n_juggs_t4 >= 1) || can_finish_jugg2_cash || (rnd == 13 && has_j3_for_jugg2 && spend_cash >= 1100.0))
            && !preserve_smfc_resell_buf;
        if need_jugg2 {
            if let Some(j) = darts
                .iter()
                .filter(|d| d.p2 == 0 && d.p1 < 4 && (d.is_exit || d.p1 >= 1))
                .max_by(|a, b| {
                    a.is_exit
                        .cmp(&b.is_exit)
                        .then_with(|| a.p1.cmp(&b.p1))
                        .then_with(|| b.slot_key.cmp(&a.slot_key))
                })
            {
                if let Some(act) = try_upgrade_spend(j.idx, 0) {
                    out.push(act);
                    return;
                }
                // R14-R18 SMFC-cooldown sustain while saving $1,900 for Jugg #2:
                // Promote a 3rd/4th existing fan dart to 0-3 Triple Dart so grouped Zebra/Rainbow children don't leak
                // (never waste $310 crosspathing a 3-0 Spike-o-pult to 3-2).
                if r14_18_live_sustain && j.p1 == 3 {
                    let target_cd_trips = if n_ods_aces == 0 && (heavy_rush || (sent.max_layer >= 8 && sent.rbe >= 120.0)) {
                        4
                    } else {
                        3
                    };
                    if n_trips < target_cd_trips {
                        if let Some(d) = darts
                            .iter()
                            .filter(|d| d.p1 < 3 && d.p2 < 3)
                            .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| a.p1.cmp(&b.p1)).then_with(|| b.slot_key.cmp(&a.slot_key)))
                        {
                            if let Some(act) = try_upgrade_spend(d.idx, 1) {
                                out.push(act);
                                return;
                            }
                        }
                    }
                }
                // Under live Leads with only 1 Jugg and 0 Aces, if we can afford a $1,050 0-1 Ace right now
                // while waiting on $1,900 Jugg #2, place the Ace instead of freezing at $1,600 cash!
                if sent.has_lead
                    && n_juggs_t4 == 1
                    && aces.is_empty()
                    && spend_cash_eps >= ace_base + tcfg.monkey_ace.path2_costs[0]
                    && total_towers < max_slots
                {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds) {
                        out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
                if r13_zebra_rush && sent.max_layer < 9 && !short_h6_online {
                    if let Some(act) = try_sell_farm_for_cost(p.towers[j.idx].upgrade_cost(0, tcfg)) {
                        out.push(act);
                        return;
                    }
                }
                if (heavy_rush || lead_pressure || rnd >= 11) && (n_smfcs == 0 || n_non_jugg_darts >= 4) {
                    return;
                }
            } else if total_towers < max_slots {
                if spend_cash_eps >= dart_base {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartJuggExit) {
                        out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                        return;
                    }
                }
                if r13_zebra_rush && sent.max_layer < 9 {
                    if let Some(act) = try_sell_farm_for_cost(Some(dart_base)) {
                        out.push(act);
                        return;
                    }
                }
                if (heavy_rush || lead_pressure || rnd >= 11) && (n_smfcs == 0 || n_non_jugg_darts >= 4) {
                    return;
                }
            }
        }

        // Early 0-1 Pineapple Ace -> 1-3 ODS Ace (on short_map R11-R14, build 3rd & 4th Trips immediately
        // under R11 Zebra pressure to hold 6x Zebras without TB/farm sells, then prioritize 0-1 -> 1-3 ODS!)
        let short_h6_need_trip4_now = short_map
            && rnd >= 11
            && rnd <= 14
            && n_juggs_t4 >= 1
            && n_ods_aces == 0
            && (n_trips + n_smfcs) < 4
            && ((sent.max_layer >= 8 && sent.rbe >= 140.0)
                || (sent.has_lead && sent.rbe >= 130.0 && sent.max_frac >= 0.55)
                || heavy_rush);
        let short_h6_ods_ready = short_map
            && rnd >= 10
            && rnd <= 14
            && n_juggs_t4 >= 1
            && (n_trips + n_smfcs) >= 3
            && (n_plant_plus >= 2 || (ultra_short_map && n_plant_plus >= 1))
            && !short_h6_need_trip4_now;
        let need_pineapple_ace = (short_h6_ods_ready
            || short_r14_17_rebuild_ods
            || short_r18_need_ods
            || (rnd >= 11 && lead_pressure && n_juggs_t4 >= 2)
            || (heavy_rush
                && !r13_active_rainbow_rush
                && !(short_map && rnd <= 14 && (n_trips + n_smfcs) < 3))
            || (rnd >= 14
                && n_plant_plus >= min_plants_core
                && !r13_active_rainbow_rush
                && !(rnd >= self.close_round && rnd <= 25 && n_brf == 0 && n_smfcs >= 1))
            || total_moab_hp > 0.0)
            && !short_h6_need_trip4_now
            && !(short_r14_16_post_smfc_h6 && (n_trips + n_smfcs) < 3)
            && !(!short_map && rnd == 13 && n_juggs_t4 < 2 && (sent.rbe >= 40.0 || opp_bb))
            && aces.is_empty()
            && !preserve_smfc_resell_buf;
        if need_pineapple_ace && total_towers < max_slots {
            if spend_cash_eps >= ace_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds) {
                    out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                    return;
                }
            }
            if r13_zebra_rush && sent.max_layer < 9 && n_juggs_t4 < 2 {
                if let Some(act) = try_sell_farm_for_cost(Some(ace_base)) {
                    out.push(act);
                    return;
                }
            }
            if short_h6_ods_ready
                || short_r14_17_rebuild_ods
                || short_r18_need_ods
                || (lead_pressure && n_juggs_t4 >= 2)
                || heavy_rush
                || rnd >= 15
            {
                return;
            }
        }

        // Immediately upgrade any 0-0 Ace to 0-1 Pineapple Present
        for a in &aces {
            if a.p2 == 0 {
                if let Some(act) = try_upgrade_spend(a.idx, 1) {
                    out.push(act);
                }
                return;
            }
        }

        // 3f. Proactive R17-R18 MOAB/FC-Ceramic Defense -> 2-4 SMFC + 7 non-Jugg Darts!
        // On R17 with 0 farms (e.g. immediately after 2c-bis sold cooldown SMFC), rebuild Plantations first!
        let need_smfc = ((rnd >= 18 || (rnd == 17 && !farms.is_empty()))
            || total_moab_hp > 50.0
            || (sent.max_layer >= 10 && sent.rbe >= 150.0))
            && n_smfcs < 1
            && !(rnd >= 24 && n_gz_aces >= 1);
        if need_smfc {
            if let Some(best_t) = darts
                .iter()
                .filter(|d| d.p2 == 3)
                .max_by(|a, b| {
                    (!a.is_exit)
                        .cmp(&(!b.is_exit))
                        .then_with(|| a.p1.cmp(&b.p1))
                        .then_with(|| b.slot_key.cmp(&a.slot_key))
                })
            {
                if let Some(act) = try_upgrade(best_t.idx, 1) {
                    out.push(act);
                    return;
                }
                if total_moab_hp > 50.0 || (rnd >= 17 && n_plant_plus >= min_plants_core) || rnd >= 18 {
                    return;
                }
            } else if total_towers < max_slots && cash_eps >= dart_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartSmfc) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
        }

        // Populate up to 7 non-Jugg Darts once SMFC is on board (respecting `spend_cash_eps` above smfc_exact_buf!)
        if n_smfcs >= 1
            && n_non_jugg_darts < 7
            && total_towers < 21
            && !(r20_calm_farm_rebuild_prio && n_non_jugg_darts >= 4)
        {
            if spend_cash_eps >= dart_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartSmfc) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
            if rnd >= 17 && spend_cash < dart_base {
                return;
            }
        }

        // Always maintain 3-4 backup Trip Darts during R14-R18 SMFC cooldown under live Zebra/Rainbow
        // pressure, >= 3 backup Trips on short_map R14-R17 recovery or R18+ SpacedLeads/cooldown sustain,
        // 2 backup Trip Darts at R17-R19, and 1 at R20+
        let short_r14_17_backup_trip3 = short_map
            && rnd >= 14
            && rnd <= 17
            && !smfc_active_now
            && (farms.len() <= 1 || n_juggs_t4 < 2 || sent.rbe >= 60.0)
            && ((n_ods_aces + n_gz_aces) == 0 || n_trips < 3);
        let min_backup_trips = if r14_18_live_sustain {
            if n_ods_aces == 0 && (heavy_rush || (sent.max_layer >= 8 && sent.rbe >= 120.0)) {
                4
            } else {
                3
            }
        } else if short_r18_need_trip3 || short_r14_17_backup_trip3 {
            3
        } else if rnd <= 19 && (n_juggs_t4 >= 2 || opp_has_farms) {
            2
        } else {
            1
        };
        if n_smfcs >= 1 && n_trips < min_backup_trips {
            if let Some(d) = darts
                .iter()
                .filter(|d| d.p1 < 3 && d.p2 < 3)
                .max_by(|a, b| {
                    a.p2.cmp(&b.p2)
                        .then_with(|| a.p1.cmp(&b.p1))
                        .then_with(|| b.slot_key.cmp(&a.slot_key))
                })
            {
                if let Some(act) = try_upgrade_spend(d.idx, 1) {
                    out.push(act);
                    return;
                }
                if short_r18_need_trip3 && !farms.is_empty() && sent.moab_hp < 50.0 {
                    if let Some(act) = try_upgrade(d.idx, 1) {
                        out.push(act);
                        return;
                    }
                }
                if short_r18_need_trip3 {
                    return;
                }
            } else if short_r18_need_trip3 && total_towers < max_slots && spend_cash_eps >= dart_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartTripExit) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                    return;
                }
            }
        }

        // Proactive 3rd Trip Dart (2nd exit-zone cleanup Dart) by R10 under pressure / R11 with 2+ Plantations
        // (on short_map R10-R16, remove n_juggs_t4 >= 2 prerequisite so H6 builds 3rd Trip immediately!)
        let short_h6_trip3 = short_map
            && rnd >= 10
            && rnd <= 14
            && n_juggs_t4 >= 1
            && (n_plant_plus >= 2
                || lead_pressure
                || heavy_rush
                || sent.rbe >= 60.0
                || (lives <= 115.0 && sent.rbe >= 30.0));
        let need_trip3 = rnd >= 10
            && ((n_juggs_t4 >= 2 && (lead_pressure || heavy_rush || sent.rbe >= 80.0))
                || short_h6_trip3
                || short_r14_16_post_smfc_h6
                || (short_r18_need_trip3 && n_smfcs == 0))
            && (n_trips + n_smfcs) < 3
            && total_towers < max_slots;
        if need_trip3 {
            if let Some(d) = darts
                .iter()
                .filter(|d| d.p1 < 3 && d.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade_spend(d.idx, 1) {
                    out.push(act);
                    return;
                }
                if r13_zebra_rush {
                    if let Some(act) = try_sell_farm_for_cost(p.towers[d.idx].upgrade_cost(1, tcfg)) {
                        out.push(act);
                        return;
                    }
                }
                return;
            } else if spend_cash_eps >= dart_base {
                let n_exit_trips = darts.iter().filter(|d| d.p1 < 3 && d.sent_frac >= 0.75).count();
                let role = if n_exit_trips < 2 {
                    DfaRefRole::DartTripExit
                } else {
                    DfaRefRole::DartTrip
                };
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, role) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
                return;
            } else if r13_zebra_rush {
                if let Some(act) = try_sell_farm_for_cost(Some(dart_base)) {
                    out.push(act);
                    return;
                }
            }
        }

        // Reactive 4th Trip Dart at R11-R18 under heavy pressure while waiting for ODS
        // (on short_map R11-R16, build 4th Trip immediately after ODS is online OR if leaking before ODS!)
        let need_trip4 = rnd >= 11
            && rnd <= 18
            && (n_juggs_t4 >= 2 || r14_18_live_sustain || (short_map && rnd <= 16 && n_juggs_t4 >= 1))
            && (n_ods_aces == 0 || (short_map && rnd <= 16))
            && !(!short_map && r13_zebra_rush && !aces.is_empty())
            && if short_map && rnd <= 14 && n_ods_aces == 0 {
                short_h6_need_trip4_now
            } else {
                (sent.max_layer >= 8 && sent.rbe >= 140.0)
                    || (sent.has_lead && sent.rbe >= 130.0 && sent.max_frac >= 0.55)
                    || heavy_rush
                    || (short_map
                        && rnd <= 16
                        && n_ods_aces >= 1
                        && ((rnd <= 14 && n_plant_plus >= 1) || (rnd >= 15 && n_smfcs == 0)))
            }
            && (n_trips + n_smfcs) < 4
            && total_towers < max_slots;
        if need_trip4 {
            if let Some(d) = darts
                .iter()
                .filter(|d| d.p1 < 3 && d.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade_spend(d.idx, 1) {
                    out.push(act);
                    return;
                }
                if r13_zebra_rush {
                    if let Some(act) = try_sell_farm_for_cost(p.towers[d.idx].upgrade_cost(1, tcfg)) {
                        out.push(act);
                        return;
                    }
                }
                return;
            } else if spend_cash_eps >= dart_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::DartTripExit) {
                    out.push(Action::Place { kind: TowerKind::DartMonkey, x, y });
                }
                return;
            } else if r13_zebra_rush {
                if let Some(act) = try_sell_farm_for_cost(Some(dart_base)) {
                    out.push(act);
                    return;
                }
            }
        }

        // Upgrade Ace to 1-3 ODS (never panic-sell Plantations for 0-2 Spy Plane / $3,300 ODS
        // against R13+ Rainbows/Ceramics or TB-handled pokes — save Plantation equity!)
        let severe_r13_ods_rush = rnd >= 11
            && rnd <= 16
            && sent.max_layer < 9
            && !r13_active_rainbow_rush
            && (sent.rbe >= 360.0 * rbs_scale
                || sent.rbe_45 >= 180.0 * rbs_scale
                || (sent.has_regrow && sent.rbe >= 240.0 * rbs_scale)
                || (opp_bb && !tb_active && sent.rbe >= 260.0 * rbs_scale)
                || (ultra_short_map
                    && lives <= 75.0
                    && (sent.rbe_45 >= 80.0 || sent.rbe >= 130.0 || ai.rbe_55 >= 80.0)));
        let need_ods = (short_h6_ods_ready
            || short_h6_tb_ods_transition
            || short_r14_17_rebuild_ods
            || short_r18_need_ods
            || (rnd <= 16 && (lead_pressure || severe_r13_ods_rush) && n_plant_plus >= min_plants_core && rnd >= 11)
            || (rnd <= 16 && rnd >= 14 && n_plant_plus >= 3)
            || (n_smfcs >= 1
                && rnd >= 18
                && !r20_calm_farm_rebuild_prio
                && !(rnd >= self.close_round && rnd <= 25 && n_brf == 0 && !heavy_rush))
            || severe_r13_ods_rush)
            && !(!short_map && n_juggs_t4 < 2 && (r13_active_rainbow_rush || (rnd == 13 && (sent.max_layer >= 9 || opp_bb))))
            && (n_ods_aces + n_gz_aces) < 1;
        if need_ods {
            if let Some(a) = aces
                .iter()
                .filter(|a| a.p2 < 3)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade_spend(a.idx, 1) {
                    out.push(act);
                    return;
                }
                if short_r18_need_ods && !farms.is_empty() && sent.moab_hp < 50.0 {
                    if let Some(act) = try_upgrade(a.idx, 1) {
                        out.push(act);
                        return;
                    }
                }
                if severe_r13_ods_rush
                    || (short_h6_tb_ods_transition && (heavy_rush || r13_active_rainbow_rush))
                {
                    let full_ods_cost: f32 = (a.p2 as usize..3).map(|t| tcfg.monkey_ace.path2_costs[t]).sum();
                    if short_h6_tb_ods_transition {
                        // Atomically sell ONE Plantation + upgrade Ace straight to 0-3 ODS in 1 tick
                        // so >= 1 Plantation stays intact and short_h6_online activates immediately!
                        if let Some(cf) = cheapest_farm(&farms) {
                            if cash + cf.sell_val >= full_ods_cost - 1.0 && cash < full_ods_cost - 1.0 {
                                out.push(Action::Sell { tower_id: cf.id });
                                for _ in a.p2..3 {
                                    out.push(Action::Upgrade { tower_id: a.id, path: 1 });
                                }
                                return;
                            }
                        }
                    } else if let Some(act) = try_sell_farm_for_cost(Some(full_ods_cost)) {
                        out.push(act);
                        return;
                    }
                }
                if short_h6_ods_ready
                    || short_h6_tb_ods_transition
                    || short_r14_17_rebuild_ods
                    || short_r18_need_ods
                    || severe_r13_ods_rush
                    || (rnd >= 11 && rnd <= 16 && (lead_pressure || n_plant_plus >= 3))
                    || (n_smfcs >= 1 && rnd >= 18 && rnd < self.close_round && !r20_calm_farm_rebuild_prio)
                {
                    return;
                }
            } else if total_towers < max_slots {
                if spend_cash_eps >= ace_base {
                    if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds) {
                        out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                        return;
                    }
                }
                if severe_r13_ods_rush {
                    if let Some(act) = try_sell_farm_for_cost(Some(ace_base)) {
                        out.push(act);
                        return;
                    }
                }
                if short_h6_ods_ready
                    || short_h6_tb_ods_transition
                    || short_r14_17_rebuild_ods
                    || short_r18_need_ods
                    || severe_r13_ods_rush
                    || (rnd >= 11 && rnd <= 16 && (lead_pressure || n_plant_plus >= 3))
                {
                    return;
                }
            }
        }

        // Crosspath ODS Ace to 1-3 (Rapid Fire)
        for a in aces.iter().filter(|a| a.p2 == 3) {
            let short_ods_crosspath = short_map && (rnd <= 17 || (rnd >= 18 && !brf_nearly_done));
            if a.p1 < 1 && (rnd <= 16 || short_ods_crosspath || (n_smfcs >= 1 && !r20_calm_farm_rebuild_prio)) {
                if let Some(act) = try_upgrade_spend(a.idx, 0) {
                    out.push(act);
                    return;
                }
                if short_map && rnd >= 18 && !brf_nearly_done && !farms.is_empty() && sent.moab_hp < 50.0 {
                    if let Some(act) = try_upgrade(a.idx, 0) {
                        out.push(act);
                        return;
                    }
                }
                if heavy_rush || (rnd >= 11 && rnd <= 16) || short_ods_crosspath {
                    return;
                }
            }
        }

        // Upgrade support darts to 2-0 (Camo + range) by R20+, then 2-3 once BRFs are rolling
        if n_smfcs >= 1 {
            if (rnd >= 20 && !r20_calm_farm_rebuild_prio) || n_brf >= 1 || sent.has_camo || ai.has_camo {
                for d in darts.iter().filter(|d| d.p1 < 3) {
                    if d.p1 < 2 {
                        if let Some(act) = try_upgrade_spend(d.idx, 0) {
                            out.push(act);
                            return;
                        }
                    }
                }
            }
            if n_brf >= 2 {
                for d in darts.iter().filter(|d| d.p1 < 3) {
                    if d.p2 < 3 {
                        if let Some(act) = try_upgrade_spend(d.idx, 1) {
                            out.push(act);
                            return;
                        }
                    }
                }
            }
        }

        // Opponent defense & BRF macro-scaling helper (R20-R25: scale into 4-2 BRFs before sending into SMFC/GZ/ODS!)
        let opp_smfc_cnt = opp
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4)
            .count();
        let opp_gz_cnt = opp
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 4)
            .count();
        let opp_ods_plus_cnt = opp
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 3)
            .count();
        let opp_trips_plus_cnt = opp
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 3)
            .count();
        let opp_has_moab_def = opp_smfc_cnt >= 1
            || opp_gz_cnt >= 1
            || opp_ods_plus_cnt >= 1
            || (sent_rbs >= 22.0 && opp_trips_plus_cnt >= 6);
        let target_brfs: usize = if has_legal_farm_spot {
            2
        } else {
            farms.len().clamp(1, 2)
        };
        let can_grow_farms = (!farms.is_empty() && (n_brf < farms.len() || best_farm_40.is_some()))
            || (rnd >= self.close_round && total_towers < 20 && has_legal_farm_spot);
        let need_brf_scale = rnd >= self.close_round
            && rnd <= 25
            && !extreme_rush
            && !heavy_rush
            && n_smfcs >= 1
            && opp_has_moab_def
            && can_grow_farms
            && (n_brf < target_brfs || best_farm_40.is_some());
        let zomg_off_cd = cfg
            .bot_sends
            .zomg
            .map_or(false, |idx| cfg.sends[idx].is_available(rnd) && p.send_cooldowns[idx] <= 0.0)
            || cfg
                .bot_sends
                .fc_zomg
                .map_or(false, |idx| cfg.sends[idx].is_available(rnd) && p.send_cooldowns[idx] <= 0.0);
        let zomg_eco_backed = n_brf >= 1
            || (n_rep >= 2 && !(rnd <= 26 && n_brf == 0))
            || p.eco >= 850.0;
        let r26_calm_zomg_spike = rnd >= 24
            && !in_pregame
            && !extreme_rush
            && !heavy_rush
            && total_moab_hp < 400.0
            && zomg_off_cd
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
            && ((zomg_eco_backed && cash_eps >= 9000.0)
                || (rnd >= 26 && cash_eps >= 16000.0 && (rnd >= 27 || farms.is_empty())));
        let need_first_brf_base = rnd >= self.close_round
            && rnd <= 25
            && n_smfcs >= 1
            && opp_has_moab_def
            && can_grow_farms
            && (n_brf == 0 || best_farm_40.is_some());
        let need_first_brf = need_first_brf_base && !extreme_rush && !heavy_rush;
        let finish_brf1_from_2rep = rnd <= 26
            && n_brf == 0
            && n_rep >= target_brfs
            && opp_has_moab_def
            && (rnd <= 25 || cash >= 6000.0);
        let zomg_priority_now = rnd >= 22
            && !in_pregame
            && !extreme_rush
            && !heavy_rush
            && !need_first_brf
            && !finish_brf1_from_2rep
            && zomg_off_cd
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
            && (n_brf >= 1
                || (n_rep >= 2 && !(rnd <= 26 && n_brf == 0))
                || r26_calm_zomg_spike)
            && cash_eps >= 9000.0;

        // Prioritize upgrading 3-0 Republics -> 4-0 BRFs BEFORE proactive GZs
        // Build 2x 3-0 Republics before holding $12,500 for BRF #1!
        let ready_to_save_brf1 = n_rep >= target_brfs
            || (first_farm_20.is_none() && (farms.len() >= target_brfs || rnd >= 24));
        if let Some(f30) = first_farm_30 {
            if n_brf < 4
                && !extreme_rush
                && (rnd < self.close_round
                    || (!heavy_rush && (need_brf_scale || need_first_brf || finish_brf1_from_2rep)))
            {
                if let Some(act) = try_upgrade_spend(f30.idx, 0) {
                    out.push(act);
                    return;
                }
                if rnd >= self.close_round
                    && n_brf == 0
                    && (need_first_brf || finish_brf1_from_2rep)
                    && ready_to_save_brf1
                    && best_farm_40.is_none()
                    && first_farm_00.is_none()
                    && first_farm_10.is_none()
                {
                    return;
                }
            }
        }

        // Late-game (R22+): cap proactive GZ at 1 (and defer to 0 while saving for BRF #1 or firing a ZOMG / BRF-backed BFB behind a live ZOMG!);
        // Priority 2a still handles emergency GZ atomically, and post-Priority-5 endurance dumps >=$25k into extra GZs.
        let opp_has_live_zomg = opp
            .bloons
            .iter()
            .any(|b| b.is_sent && matches!(b.kind, BloonKind::Zomg));
        let opp_live_bfbs = opp
            .bloons
            .iter()
            .filter(|b| b.is_sent && matches!(b.kind, BloonKind::Bfb))
            .count();
        let fc_bfb_off_cd = cfg
            .bot_sends
            .fc_bfb
            .map_or(false, |idx| cfg.sends[idx].is_available(rnd) && p.send_cooldowns[idx] <= 0.0);
        let layer_bfb_priority_now = rnd >= 22
            && !in_pregame
            && !extreme_rush
            && !heavy_rush
            && !need_first_brf
            && n_brf >= 1
            && opp_has_live_zomg
            && opp_live_bfbs < 2
            && fc_bfb_off_cd
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
            && cash_eps >= 2500.0;
        let target_gz = if need_first_brf_base || zomg_priority_now || layer_bfb_priority_now {
            0
        } else if rnd >= 24 || (rnd >= 22 && n_brf >= 1) {
            1
        } else {
            0
        };
        if n_gz_aces < target_gz && (n_brf >= 1 || rnd >= 24) {
            if let Some(a) = aces
                .iter()
                .filter(|a| a.p2 < 4)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade_spend(a.idx, 1) {
                    out.push(act);
                    return;
                }
                if total_moab_hp >= 550.0 && (n_brf >= 1 || cash + farm_sell_val >= 14000.0) {
                    return;
                }
            } else if total_towers < 22 && spend_cash_eps >= ace_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds) {
                    out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                    return;
                }
            }
        }

        // =====================================================================
        // PRIORITY 4: REAL UPGRADED FARMING (2-0 -> 3-0 -> 4-2 BRFs!)
        // =====================================================================
        let max_farms_cap = if rnd >= 22 {
            7
        } else if rnd >= 15 {
            5
        } else {
            4
        };

        // 4a. Immediately crosspath any 4-0 BRF to 4-2 Valuable Bananas
        if let Some(f40) = best_farm_40 {
            if let Some(act) = try_upgrade_spend(f40.idx, 1) {
                out.push(act);
                return;
            }
            if !heavy_rush {
                return;
            }
        }

        // 4b. Never leave 0-0 or 1-0 farms un-upgraded!
        // Always upgrade existing 0-0 / 1-0 farms to 2-0 when calm (!extreme_rush && (!heavy_rush || r20_calm_farm_rebuild_prio)),
        // even at rnd >= 20, so no farm is ever abandoned as a zombie 0-0!
        let closing_now = rnd >= self.close_round && n_smfcs >= 1;
        let can_upgrade_low_farm =
            !closing_now || (!extreme_rush && (!heavy_rush || r20_calm_farm_rebuild_prio));
        if let Some(f00) = first_farm_00 {
            if can_upgrade_low_farm {
                if let Some(act) = try_upgrade_spend(f00.idx, 0) {
                    out.push(act);
                }
                return;
            }
        }
        if let Some(f10) = first_farm_10 {
            if can_upgrade_low_farm {
                if let Some(act) = try_upgrade_spend(f10.idx, 0) {
                    out.push(act);
                }
                return;
            }
        }

        let ready_to_close = rnd >= self.close_round
            && !extreme_rush
            && (n_smfcs >= 1 || n_gz_aces >= 1)
            && !need_first_brf;

        // 4c. Scale into 3 Plantations (2-0) on R1-R15 (never dropping a zombie 3rd 0-0 Farm on R16-R18 right before R17 SMFC!),
        // plus calm-window R16-R25 rebuild to 2x 2-0 Plantations
        // (plus calm R26-R28 farm recovery when farms.is_empty() vs MOAB defender without blocking ZOMG spikes).
        let calm_farm_rebuild = rnd >= 16
            && !(ultra_short_map && rnd >= self.close_round && !opp_has_moab_def)
            && (rnd <= 25
                || (rnd <= 28
                    && farms.is_empty()
                    && opp_has_moab_def
                    && !zomg_priority_now
                    && cash < 5000.0))
            && farms.len() < 2
            && !extreme_rush
            && (!heavy_rush || r20_calm_farm_rebuild_prio)
            && !zomg_priority_now
            && (rnd < self.close_round
                || p.eco < 500.0
                || ((need_brf_scale
                    || need_first_brf
                    || (r20_calm_farm_rebuild_prio && need_first_brf_base))
                    && farms.len() < target_brfs));
        let ultra_short_early_farm_cap: usize = if !ultra_short_map {
            3
        } else if (rnd >= 8
            && n_juggs_t4 >= 1
            && (n_trips + n_smfcs) >= 3
            && lives >= 100.0
            && sent.rbe < 25.0
            && ai.rbe_55 < 20.0)
            || (rnd >= 11
                && n_juggs_t4 >= 1
                && (n_trips + n_smfcs) >= 3
                && ((lives >= 85.0 && sent.rbe < 45.0)
                    || ((n_ods_aces >= 1 || n_juggs_t4 >= 2) && !heavy_rush && lives >= 50.0)))
        {
            3
        } else if rnd >= 6
            && (n_trips + n_smfcs) >= 3
            && lives >= 135.0
            && sent.rbe < 15.0
            && ai.rbe_55 < 15.0
            && opp_has_farms
        {
            2
        } else if (rnd >= 4 && (n_trips + n_smfcs) < 3)
            || lives < 135.0
            || sent.rbe >= 14.0
            || ai.rbe_55 >= 14.0
        {
            let need_t = if rnd >= 4 { 3 } else { 2 };
            if (n_trips + n_smfcs) >= need_t { 1 } else { 0 }
        } else {
            1
        };
        if has_legal_farm_spot
            && total_towers < 20
            && !extreme_rush
            && (!heavy_rush || r20_calm_farm_rebuild_prio)
            && ((farms.len() < ultra_short_early_farm_cap
                && !ready_to_close
                && rnd < 16
                && !(rnd >= 8 && rnd <= 10 && lives <= 80.0 && sent.rbe >= 35.0))
                || calm_farm_rebuild)
        {
            if spend_cash_eps >= farm_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack) {
                    out.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                    return;
                }
            } else {
                return;
            }
        }

        // 4d. Upgrade 2-0 Plantations -> 3-0 Republics
        // On R20+, gate on `(n_rep + n_brf) < target_brfs` so cash flows cleanly into 4e (3-0 -> 4-0 BRF)
        // once `target_brfs` farms are Republic/BRF!
        let need_rep_now = rnd < self.close_round || (n_rep + n_brf) < target_brfs;
        if let Some(f20) = first_farm_20 {
            if !extreme_rush && !heavy_rush && !ready_to_close && need_rep_now {
                if let Some(act) = try_upgrade_spend(f20.idx, 0) {
                    out.push(act);
                    return;
                }
                if rnd < self.close_round || n_brf < target_brfs {
                    return;
                }
            }
        }

        // 4e. Upgrade 3-0 Republics -> 4-0 BRFs
        if let Some(f30) = first_farm_30 {
            if !extreme_rush && !heavy_rush && !ready_to_close {
                if let Some(act) = try_upgrade_spend(f30.idx, 0) {
                    out.push(act);
                    return;
                }
                if rnd < self.close_round || n_brf < target_brfs {
                    return;
                }
            }
        }

        // 4f. Add more Farms once all existing farms are 4-2 BRFs (never during extreme_rush or heavy_rush!)
        if has_legal_farm_spot
            && farms.len() < max_farms_cap
            && (!ultra_short_map || rnd >= 16 || farms.len() < ultra_short_early_farm_cap)
            && total_towers < 19
            && !extreme_rush
            && !heavy_rush
            && !ready_to_close
            && rnd < 30
            && spend_cash_eps >= farm_base
        {
            if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack) {
                out.push(Action::Place { kind: TowerKind::BananaFarm, x, y });
                return;
            }
        }

        // =====================================================================
        // PRIORITY 5: LATE-GAME CLOSING OFFENSE (`outscale` mode, R20+; plus R18 MOAB punish vs 0-SMFC/0-Ace/0-Farm boards)
        // =====================================================================
        if rnd >= 18
            && rnd < self.close_round
            && !in_pregame
            && !extreme_rush
            && !massive_r13_flood
            && sent.rbe < 180.0
            && !opp_has_farms
            && (n_smfcs >= 1 || n_plant_plus >= 2)
            && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
        {
            let opp_has_smfc = opp.towers.iter().any(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4);
            let opp_has_ace = opp.towers.iter().any(|t| t.kind == TowerKind::MonkeyAce);
            if !opp_has_smfc && !opp_has_ace {
                if let Some(moab_idx) = cfg.bot_sends.moab {
                    let spec = &cfg.sends[moab_idx];
                    let moab_res = if first_cd_smfc.is_some() && !smfc_active_now && ready_smfc.is_none() {
                        smfc_exact_buf.max(400.0)
                    } else {
                        400.0
                    };
                    if spec.is_available(rnd) && p.send_cooldowns[moab_idx] <= 0.0 && cash_eps >= spec.cost + moab_res {
                        if can_bb && !bb_active {
                            out.push(Action::BloonBoost);
                        }
                        out.push(Action::SendBloon { send_idx: moab_idx });
                        return;
                    }
                }
            }
        }

        if rnd >= self.close_round && !extreme_rush && !need_first_brf_base && !finish_brf1_from_2rep {
            let have_smfc_cycle = ready_smfc.is_some() || (first_cd_smfc.is_some() && n_trips >= 1);
            let gz_need = if ready_gz.is_some()
                || have_smfc_cycle
                || (!heavy_rush && total_moab_hp < 400.0 && (n_brf >= 1 || rnd >= 24))
            {
                0.0
            } else if n_ods_aces > 0 {
                17500.0
            } else {
                22000.0
            };
            let spendable = ((cash + farm_sell_val) - gz_need).max(0.0);
            let mut avail = cash.min(spendable);
            if ready_smfc.is_none()
                && !smfc_active_now
                && first_cd_smfc.is_some()
                && n_trips > 0
                && !(ultra_short_map && !opp_has_moab_def && !heavy_rush && cash >= 2500.0)
            {
                avail = (avail - 1000.0).max(0.0);
            }

            let can_send = |opt: Option<usize>, min_avail: f32| -> Option<usize> {
                if in_pregame || avail < min_avail || opp.incoming_sends.len() >= crate::state::MAX_SEND_QUEUE {
                    return None;
                }
                let idx = opt?;
                let spec = &cfg.sends[idx];
                if spec.is_available(rnd) && p.send_cooldowns[idx] <= 0.0 && cash_eps >= spec.cost {
                    Some(idx)
                } else {
                    None
                }
            };
            let is_send_ready = |opt: Option<usize>| -> bool {
                opt.map_or(false, |idx| {
                    cfg.sends[idx].is_available(rnd) && p.send_cooldowns[idx] <= 0.0
                })
            };

            let mut opp_active_zomgs = 0usize;
            let mut opp_active_bfbs = 0usize;
            for b in &opp.bloons {
                if b.is_sent {
                    match b.kind {
                        BloonKind::Zomg => opp_active_zomgs += 1,
                        BloonKind::Bfb => opp_active_bfbs += 1,
                        _ => {}
                    }
                }
            }

            let bfb_eco_safe = |idx: usize| -> bool {
                let next_eco = p.eco + cfg.sends[idx].eco_delta;
                if n_brf >= 1 {
                    n_brf >= 2 || opp_active_zomgs >= 1 || next_eco >= 60.0
                } else if !opp_has_moab_def {
                    next_eco >= 100.0 || (cash >= 4000.0 && next_eco >= 60.0)
                } else {
                    (n_rep >= 1 || n_plant_plus >= 2) && p.eco >= 200.0 && next_eco >= 110.0
                }
            };
            let bfb_stack_ok = !opp_has_moab_def
                || avail >= 5000.0
                || opp_active_zomgs >= 1
                || opp_active_bfbs >= 1
                || bb_active;
            let can_send_bfb_safe = |opt: Option<usize>| -> Option<usize> {
                let idx = can_send(opt, 2500.0)?;
                if bfb_eco_safe(idx) && bfb_stack_ok {
                    Some(idx)
                } else {
                    None
                }
            };

            let bs = &cfg.bot_sends;
            let mut holding_for_heavy_send = false;
            if rnd >= 22 {
                // On R22+, prefer BRF-funded regular Zomg ($9,000) ahead of fc_zomg ($10,000),
                // layer up to 2 Bloon-Boosted fc_bfbs behind an active Zomg while regular Zomg is on CD,
                // hold cash when Zomg is economically reachable & ready, enforce fc_bfb eco floor & anti-dribble,
                // and block fc_moab/moab into opp SMFC!
                let zomg_eco_safe = |idx: usize| -> bool {
                    let next_eco = p.eco + cfg.sends[idx].eco_delta;
                    n_brf >= 1
                        || (n_rep >= 2 && rnd >= 27)
                        || next_eco >= 250.0
                        || (rnd >= 26 && cash >= 16000.0 && (rnd >= 27 || farms.is_empty()))
                };
                let can_send_zomg_safe = |opt: Option<usize>, min_avail: f32| -> Option<usize> {
                    let idx = can_send(opt, min_avail)?;
                    if zomg_eco_safe(idx) {
                        Some(idx)
                    } else {
                        None
                    }
                };
                let zomg_funded = n_brf >= 1
                    || (n_rep >= 2 && !(rnd <= 26 && n_brf == 0))
                    || p.eco >= 850.0
                    || (rnd >= 26 && cash >= 16000.0 && (rnd >= 27 || farms.is_empty()));
                let zomg_economical = zomg_funded
                    && ((rnd >= 22 && n_brf >= 1)
                        || (rnd >= 24 && (n_brf >= 1 || n_rep >= 2 || cash + farm_sell_val >= 7500.0)));
                let zomg_ready = is_send_ready(bs.zomg) || is_send_ready(bs.fc_zomg);
                let fc_bfb_ready = is_send_ready(bs.fc_bfb);
                let fc_bfb_eco_ok = bs.fc_bfb.map_or(false, |idx| bfb_eco_safe(idx));
                let layer_bfb_behind_zomg = opp_active_zomgs >= 1
                    && opp_active_bfbs < 2
                    && fc_bfb_ready
                    && fc_bfb_eco_ok;

                let can_send_moab_safe = |opt: Option<usize>| -> Option<usize> {
                    if opp_smfc_cnt >= 1 {
                        return None;
                    }
                    let idx = can_send(opt, 1500.0)?;
                    if farms.len() < 2 && p.eco + cfg.sends[idx].eco_delta < 150.0 {
                        return None;
                    }
                    Some(idx)
                };

                let chosen = if let Some(s) = if zomg_funded {
                    can_send_zomg_safe(bs.zomg, 9000.0)
                } else {
                    None
                } {
                    Some(s)
                } else if layer_bfb_behind_zomg {
                    holding_for_heavy_send = true;
                    can_send_bfb_safe(bs.fc_bfb)
                } else if let Some(s) = if zomg_funded {
                    can_send_zomg_safe(bs.fc_zomg, 10000.0)
                } else {
                    None
                } {
                    Some(s)
                } else if zomg_economical && zomg_ready {
                    holding_for_heavy_send = true;
                    None
                } else if fc_bfb_ready {
                    if fc_bfb_eco_ok || !opp_has_moab_def {
                        holding_for_heavy_send = true;
                        can_send_bfb_safe(bs.fc_bfb)
                    } else {
                        None
                    }
                } else {
                    can_send_moab_safe(bs.fc_moab).or_else(|| can_send_moab_safe(bs.moab))
                };

                if let Some(s) = chosen {
                    if can_bb && !bb_active {
                        out.push(Action::BloonBoost);
                    }
                    out.push(Action::SendBloon { send_idx: s });
                    return;
                }
            } else {
                // On R20-R21, prioritize Bfb ($2,500) ahead of fc_moab ($1,500) with eco/anti-dribble guard,
                // and skip fc_moab/moab entirely when opponent has MOAB defense!
                let bfb_ready = is_send_ready(bs.bfb);
                let bfb_eco_ok = bs.bfb.map_or(false, |idx| bfb_eco_safe(idx));
                let chosen = if bfb_ready {
                    if bfb_eco_ok || !opp_has_moab_def {
                        holding_for_heavy_send = true;
                        can_send_bfb_safe(bs.bfb)
                    } else {
                        None
                    }
                } else if !opp_has_moab_def {
                    can_send(bs.fc_moab, 1500.0).or_else(|| can_send(bs.moab, 1500.0))
                } else {
                    None
                };
                if let Some(s) = chosen {
                    if can_bb && !bb_active {
                        out.push(Action::BloonBoost);
                    }
                    out.push(Action::SendBloon { send_idx: s });
                    return;
                }
            }

            if !holding_for_heavy_send {
                if let Some(f20) = first_farm_20 {
                    if let Some(act) = try_upgrade(f20.idx, 0) {
                        out.push(act);
                        return;
                    }
                }
                if let Some(f30) = first_farm_30 {
                    if let Some(act) = try_upgrade(f30.idx, 0) {
                        out.push(act);
                        return;
                    }
                }
            }
        }

        // In R26+ endurance, dump excess cash into extra ready GZs (up to 4)
        if rnd >= 26 && cash >= 25000.0 && total_towers < 23 {
            if let Some(a) = aces
                .iter()
                .filter(|a| a.p2 < 4)
                .max_by(|a, b| a.p2.cmp(&b.p2).then_with(|| b.slot_key.cmp(&a.slot_key)))
            {
                if let Some(act) = try_upgrade(a.idx, 1) {
                    out.push(act);
                    return;
                }
            } else if n_gz_aces < 4 && cash_eps >= ace_base {
                if let Some((x, y)) = self.pick_spot(state, player_idx, oracle, DfaRefRole::AceOds) {
                    out.push(Action::Place { kind: TowerKind::MonkeyAce, x, y });
                    return;
                }
            }
        }
    }
}

impl Default for DfaReferenceBot {
    fn default() -> Self {
        Self::new()
    }
}

impl Bot for DfaReferenceBot {
    fn name(&self) -> &str {
        "DFA-ReferenceBot"
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

// ============================================================================
// R13 ALL-OUT PUNISHER BOT (`bot=23`, map-agnostic 3-variant R13/R14 + R18 + R20+)
// ============================================================================

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum R13PunisherPhase {
    Init,
    BuildUp,
    R13AllOut,
    RebuildForR18,
    R18FollowUp,
    LateMacro,
}

/// Map-agnostic 3-variant R13/R14 All-Out Punisher Bot (`bot=23`) composing `DfaReferenceBot`:
///   - 50% Variant 0 (`exp_r16_self` R13.0 mirror): BloonBoost + 8..=11 GroupedRainbows + 2..=3 SpacedLeads (Rainbows-first sandwich)
///   - 25% Variant 1 (`exp_r16_cross` R13.6-R14.0 counter-rush): BloonBoost + 6..=8 GroupedRainbows + 2..=3 GroupedZebras + 2..=3 SpacedLeads
///   - 25% Variant 2 (`r16_s1_gen` R14 Camo-Regrow killer): BloonBoost + 3..=4 CamoRegrowRainbows + 4..=6 GroupedRainbows + 1..=2 CamoLeads
/// Always preserves a safe defense floor (`>= 1x 4-2 Jugg + 2x 2-3 Trips`), runs free micro first,
/// rebuilds on R15-R17 for an R18 `BloonBoost + 1x Moab + 4x GroupedRainbows` follow-up, and hands off
/// cleanly to Part-A BRF/ZOMG `DfaReferenceBot` on R20+ (and on fork-archive starts!).
pub struct R13AllOutPunisherBot {
    inner: DfaReferenceBot,
    seed: u64,
    match_counter: u64,
    phase: R13PunisherPhase,
    pub variant: u8,
    pub trigger_round: u32,
    pub trigger_elapsed_s: f32,
    rem_rainbows: u8,
    rem_leads: u8,
    rem_zebras: u8,
    rem_camo_regrow_rbws: u8,
    rem_camo_leads: u8,
    sent_rainbows: u8,
    sent_camo_regrow_rbws: u8,
    r13_bb_used: bool,
    r13_stalled_ticks: u16,
    r13_def_defer_ticks: u8,
    r18_done: bool,
    r18_rem_moab: u8,
    r18_rem_rainbows: u8,
    r18_bb_used: bool,
    r18_stalled_ticks: u16,
}

impl R13AllOutPunisherBot {
    pub fn new() -> Self {
        Self::new_with_seed(0)
    }

    pub fn new_with_seed(seed: u64) -> Self {
        let mut s = Self {
            inner: DfaReferenceBot::new(),
            seed,
            match_counter: 0,
            phase: R13PunisherPhase::Init,
            variant: 0,
            trigger_round: 13,
            trigger_elapsed_s: 0.0,
            rem_rainbows: 0,
            rem_leads: 0,
            rem_zebras: 0,
            rem_camo_regrow_rbws: 0,
            rem_camo_leads: 0,
            sent_rainbows: 0,
            sent_camo_regrow_rbws: 0,
            r13_bb_used: false,
            r13_stalled_ticks: 0,
            r13_def_defer_ticks: 0,
            r18_done: false,
            r18_rem_moab: 0,
            r18_rem_rainbows: 0,
            r18_bb_used: false,
            r18_stalled_ticks: 0,
        };
        s.roll_episode_plan();
        s
    }

    #[inline]
    fn roll_episode_plan(&mut self) {
        let h = splitmix64(
            self.seed
                .wrapping_add(self.match_counter.wrapping_mul(0xD1B5_4A32_D192_ED03)),
        );
        let h2 = splitmix64(h);
        let h3 = splitmix64(h2);
        let h4 = splitmix64(h3);

        self.phase = R13PunisherPhase::Init;
        self.sent_rainbows = 0;
        self.sent_camo_regrow_rbws = 0;
        self.r13_bb_used = false;
        self.r13_stalled_ticks = 0;
        self.r13_def_defer_ticks = 0;
        self.r18_done = false;
        self.r18_rem_moab = 1;
        self.r18_rem_rainbows = 4;
        self.r18_bb_used = false;
        self.r18_stalled_ticks = 0;

        match h % 4 {
            0 | 1 => {
                // 50% Variant 0: R13.0 Rainbows-first + SpacedLeads sandwich
                const V0_ELAPSED: [f32; 6] = [0.0, 0.3, 0.7, 1.2, 1.8, 2.6];
                self.variant = 0;
                self.trigger_round = 13;
                self.trigger_elapsed_s = V0_ELAPSED[(h2 as usize) % V0_ELAPSED.len()];
                self.rem_rainbows = 8 + (h3 % 4) as u8;
                self.rem_leads = 2 + (h4 % 2) as u8;
                self.rem_zebras = 0;
                self.rem_camo_regrow_rbws = 0;
                self.rem_camo_leads = 0;
            }
            2 => {
                // 25% Variant 1: Late R13 / early R14 counter-rush (Rainbows + Zebras + Leads)
                const V1_R13_ELAPSED: [f32; 4] = [2.6, 3.0, 3.3, 3.6];
                const V1_R14_ELAPSED: [f32; 4] = [0.0, 0.3, 0.5, 0.8];
                self.variant = 1;
                if (h2 & 1) == 0 {
                    self.trigger_round = 13;
                    self.trigger_elapsed_s = V1_R13_ELAPSED[((h2 >> 1) as usize) % V1_R13_ELAPSED.len()];
                } else {
                    self.trigger_round = 14;
                    self.trigger_elapsed_s = V1_R14_ELAPSED[((h2 >> 1) as usize) % V1_R14_ELAPSED.len()];
                }
                self.rem_rainbows = 6 + (h3 % 3) as u8;
                self.rem_zebras = 2 + ((h3 >> 8) % 2) as u8;
                self.rem_leads = 2 + (h4 % 2) as u8;
                self.rem_camo_regrow_rbws = 0;
                self.rem_camo_leads = 0;
            }
            _ => {
                // 25% Variant 2: R14 Camo-Regrow Rainbow killer + Rainbows + CamoLeads
                const V2_ELAPSED: [f32; 4] = [0.0, 0.5, 1.2, 2.0];
                self.variant = 2;
                self.trigger_round = 14;
                self.trigger_elapsed_s = V2_ELAPSED[(h2 as usize) % V2_ELAPSED.len()];
                self.rem_camo_regrow_rbws = 3 + (h3 % 2) as u8;
                self.rem_rainbows = 4 + ((h3 >> 8) % 3) as u8;
                self.rem_camo_leads = 1 + (h4 % 2) as u8;
                self.rem_zebras = 0;
                self.rem_leads = 0;
            }
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset();
        self.match_counter = self.match_counter.wrapping_add(1);
        self.roll_episode_plan();
    }

    fn scan_threats(state: &MatchState, player_idx: usize) -> (DfaRefBloonStats, DfaRefBloonStats) {
        let p = &state.players[player_idx];
        let cfg = &state.config;
        let map = &state.map;
        let mut ai = DfaRefBloonStats::empty();
        let mut sent = DfaRefBloonStats::empty();
        let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
        let inv_sent_len = if map.same_paths {
            inv_ai_len
        } else {
            1.0 / map.sent_path.total_length.max(1.0)
        };
        let same_paths = map.same_paths;
        let single_lane = map.single_lane;
        for b in &p.bloons {
            let inv_len = if single_lane {
                if same_paths || !b.is_sent {
                    inv_ai_len
                } else {
                    inv_sent_len
                }
            } else {
                1.0 / map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0)
            };
            let frac = (b.dist * inv_len).clamp(0.0, 1.0);
            let k = b.kind as usize;
            let layer = k as i32;
            let rbe = cfg.bloons.rbe[k] as f32;
            let is_moab = cfg.bloons.is_moab[k];
            let st_ref = if b.is_sent { &mut sent } else { &mut ai };
            st_ref.rbe += rbe;
            if frac > st_ref.max_frac {
                st_ref.max_frac = frac;
            }
            if layer > st_ref.max_layer {
                st_ref.max_layer = layer;
            }
            if frac >= 0.45 {
                st_ref.rbe_45 += rbe;
            }
            if frac >= 0.55 {
                st_ref.rbe_55 += rbe;
            }
            if frac >= 0.65 {
                st_ref.rbe_65 += rbe;
            }
            if frac >= 0.75 {
                st_ref.rbe_75 += rbe;
            }
            if b.camo {
                st_ref.has_camo = true;
            }
            if b.regrow {
                st_ref.has_regrow = true;
            }
            if matches!(b.kind, BloonKind::Lead) {
                st_ref.has_lead = true;
            }
            if is_moab {
                st_ref.moab_hp += b.hp as f32;
                if frac > st_ref.max_moab_frac {
                    st_ref.max_moab_frac = frac;
                }
            } else {
                st_ref.non_moab_rbe += rbe;
                if frac > st_ref.max_non_moab_frac {
                    st_ref.max_non_moab_frac = frac;
                }
                if frac >= 0.45 {
                    st_ref.non_moab_rbe_45 += rbe;
                }
                if frac >= 0.55 {
                    st_ref.non_moab_rbe_55 += rbe;
                }
                if frac >= 0.65 {
                    st_ref.non_moab_rbe_65 += rbe;
                }
            }
        }
        (ai, sent)
    }

    /// Runs free (zero-cash) defensive micro first: ready GZ, ready SMFC, Spikes, TowerBoost, Jugg targeting, Ace path, Bank collect.
    fn push_free_micro(
        state: &MatchState,
        player_idx: usize,
        ai: &DfaRefBloonStats,
        sent: &DfaRefBloonStats,
        out: &mut Vec<Action>,
    ) {
        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let map = &state.map;
        let tcfg = &state.config.towers;
        let rnd = state.round;
        let lives = p.lives as f32;
        let in_pregame = state.pregame_remaining_s > 0.0;
        let tb_active = p.tower_boost_active_s > 0.0;
        let opp_bb = opp.bloon_boost_active_s > 0.0;
        let can_tb = !in_pregame && p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0;
        let can_spikes = !in_pregame && p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0;
        let active_spike_pierce: f32 = p.spike_piles.iter().map(|s| s.pierce_left as f32).sum();
        let active_spike_norm = (active_spike_pierce * (1.0 / 60.0)).clamp(0.0, 1.0);
        let total_moab_hp = ai.moab_hp + sent.moab_hp;
        let max_moab_frac = ai.max_moab_frac.max(sent.max_moab_frac);

        let ready_gz = p
            .towers
            .iter()
            .find(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 4 && t.ability_cooldown <= 0.0)
            .map(|t| t.id);
        let ready_smfc = p
            .towers
            .iter()
            .find(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4 && t.ability_cooldown <= 0.0)
            .map(|t| t.id);
        let smfc_active_now = p
            .towers
            .iter()
            .any(|t| t.kind == TowerKind::DartMonkey && t.smfc_remaining_s > 0.0);

        // 1. Ready Ground Zero
        if let Some(gz_id) = ready_gz {
            let gz_trigger = (sent.non_moab_rbe >= 260.0 && sent.max_non_moab_frac >= 0.30)
                || sent.non_moab_rbe_45 >= 140.0
                || (sent.non_moab_rbe_65 >= 80.0 && rnd >= 13)
                || (total_moab_hp >= 150.0 && max_moab_frac >= 0.30)
                || ai.non_moab_rbe_55 >= 180.0;
            if gz_trigger {
                out.push(Action::ActivateAbility { tower_id: gz_id });
            }
        }

        // 2. Ready SMFC
        if let Some(smfc_id) = ready_smfc {
            if !smfc_active_now {
                let smfc_trigger = total_moab_hp >= 50.0
                    || (sent.max_layer >= 10 && sent.rbe >= 80.0 && sent.max_frac >= 0.18)
                    || (sent.max_layer >= 8 && sent.rbe >= 160.0 && sent.max_frac >= 0.20)
                    || (sent.rbe >= 260.0 && sent.max_frac >= 0.25)
                    || (sent.rbe_55 >= 90.0 && rnd >= 13)
                    || (sent.rbe_65 >= 55.0 && rnd >= 13)
                    || ai.rbe_45 >= 160.0;
                if smfc_trigger {
                    out.push(Action::ActivateAbility { tower_id: smfc_id });
                }
            }
        }

        // 3. Emergency Red Hot Spikes
        if can_spikes && active_spike_norm < 0.20 {
            if (rnd >= 12 && (sent.rbe_75 >= 25.0 || (sent.max_frac >= 0.82 && sent.rbe >= 40.0)))
                || (sent.has_lead && sent.rbe_75 >= 20.0 && rnd >= 10)
                || (lives <= 35.0
                    && (sent.rbe_75 >= 10.0 || (sent.max_frac >= 0.80 && sent.rbe >= 12.0)))
            {
                out.push(Action::PlaceSpikes { track_frac: 0.94 });
            } else if (rnd >= 12 && ai.rbe_75 >= 45.0)
                || (lives <= 35.0
                    && (ai.rbe_75 >= 15.0 || (ai.max_frac >= 0.85 && ai.rbe >= 12.0)))
            {
                out.push(if map.same_paths {
                    Action::PlaceSpikes { track_frac: 0.94 }
                } else {
                    Action::PlaceSpikesAi { track_frac: 0.94 }
                });
            }
        }

        // 4. Emergency Tower Boost
        if can_tb && !tb_active {
            let tb_trigger = (sent.rbe_55 >= 140.0 && rnd >= 10)
                || (sent.has_lead && sent.rbe_55 >= 45.0 && rnd >= 10)
                || (sent.rbe_55 >= 40.0 && lives <= 45.0)
                || (sent.max_layer >= 8 && sent.rbe >= 110.0 && sent.max_frac >= 0.22 && rnd >= 11)
                || (opp_bb && sent.rbe >= 70.0 && sent.max_frac >= 0.18 && rnd >= 11)
                || (sent.rbe_45 >= 160.0 && rnd >= 11)
                || (sent.moab_hp >= 150.0 && sent.max_moab_frac >= 0.20 && ready_gz.is_none())
                || (ai.rbe_65 >= 180.0 && ready_gz.is_none());
            if tb_trigger {
                out.push(Action::TowerBoost);
            }
        }

        // 5. Smart Juggernaut targeting & Ace Figure-8 & full Bank collect
        for t in &p.towers {
            if t.kind == TowerKind::DartMonkey && t.path1 >= 3 && t.target_cd_s <= 0.0 {
                let want_first = (sent.has_lead && sent.max_frac >= 0.50) || sent.rbe_55 >= 65.0;
                let desired = if want_first { TargetMode::First } else { TargetMode::Strong };
                if t.target_mode != desired {
                    out.push(Action::SetTarget { tower_id: t.id, mode: desired });
                    break;
                }
            } else if t.kind == TowerKind::MonkeyAce
                && t.path2 >= 1
                && t.flight_path != AceFlightPath::FigureEight
                && t.ace_path_cd_s <= 0.0
            {
                out.push(Action::SetAcePath { tower_id: t.id, path: AceFlightPath::FigureEight });
                break;
            } else if t.kind == TowerKind::BananaFarm && t.is_bank() && t.bank_balance > 0.0 {
                let cap = t.bank_capacity(tcfg).max(1.0);
                if t.bank_balance / cap >= 0.90 {
                    out.push(Action::CollectBank { tower_id: t.id });
                    break;
                }
            }
        }
    }

    /// Plans sells strictly respecting the Safe Defense Floor (`>= 1x 4-2 Jugg + 2x 2-3 Trips`, plus any SMFC/GZ).
    /// Returns `(sell_ids, projected_cash, has_any_sellable_left)`.
    fn plan_safe_sells(state: &MatchState, player_idx: usize, target_cash: f32) -> (Vec<u32>, f32, bool) {
        let p = &state.players[player_idx];
        let sell_ratio = state.config.towers.sell_ratio;
        let mut sim_cash = p.cash.max(0.0);

        // Identify protected core defense floor: 1x best Jugg (4-x, fallback 3-x) + 2x best Trips (p2 == 3, camo first)
        let protected_jugg = p
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
            .max_by_key(|t| (t.path1, t.path2, std::cmp::Reverse(t.id)))
            .or_else(|| {
                p.towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 3)
                    .max_by_key(|t| (t.path1, t.path2, std::cmp::Reverse(t.id)))
            })
            .map(|t| t.id);

        let mut trip_cands: Vec<&crate::tower::Tower> = p
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3)
            .collect();
        trip_cands.sort_by_key(|t| {
            (
                std::cmp::Reverse(u8::from(t.path1 >= 2)),
                std::cmp::Reverse(t.path1),
                t.id,
            )
        });
        let protected_trip_0 = trip_cands.first().map(|t| t.id);
        let protected_trip_1 = trip_cands.get(1).map(|t| t.id);

        let is_protected = |t: &crate::tower::Tower| -> bool {
            if Some(t.id) == protected_jugg
                || Some(t.id) == protected_trip_0
                || Some(t.id) == protected_trip_1
            {
                return true;
            }
            // Protect ready/active SMFC and GZ abilities; on R13-R15 allow selling a spent cooldown SMFC
            // when >= 2 backup Trips are already protected so V1/V2 can still launch its counter-all-out!
            let smfc_protected = t.kind == TowerKind::DartMonkey
                && t.path2 >= 4
                && !(state.round <= 15
                    && t.ability_cooldown > 0.0
                    && t.smfc_remaining_s <= 0.0
                    && protected_trip_0.is_some()
                    && protected_trip_1.is_some());
            smfc_protected || (t.kind == TowerKind::MonkeyAce && t.path2 >= 4)
        };

        // Ordered sell list: (1) Banana Farms, (2) non-GZ Aces, (3) excess non-protected Darts
        let mut sell_list: Vec<(u8, u8, u8, f32, u32)> = Vec::new();
        for t in &p.towers {
            if is_protected(t) {
                continue;
            }
            let tier_bucket = match t.kind {
                TowerKind::BananaFarm => 0u8,
                TowerKind::MonkeyAce => 1u8,
                TowerKind::DartMonkey => 2u8,
                _ => 3u8,
            };
            sell_list.push((
                tier_bucket,
                t.path1,
                t.path2,
                t.total_invested * sell_ratio,
                t.id,
            ));
        }
        sell_list.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
        });

        let mut planned = Vec::new();
        let mut sold_count = 0usize;
        for &(_, _, _, val, tid) in &sell_list {
            if sim_cash >= target_cash - 1.0 {
                break;
            }
            planned.push(tid);
            sim_cash += val;
            sold_count += 1;
        }
        let has_any_left = sold_count < sell_list.len();
        (planned, sim_cash, has_any_left)
    }

    pub fn decide_into(&mut self, state: &MatchState, player_idx: usize, out: &mut Vec<Action>) {
        self.decide_into_with_oracle(state, player_idx, None, out);
    }

    pub fn decide_into_with_oracle(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        oracle: Option<&V5OracleCandidates>,
        out: &mut Vec<Action>,
    ) {
        out.clear();
        let rnd = state.round;

        // Fork-Archive Safety: initialize phase cleanly from starting round on first call
        if self.phase == R13PunisherPhase::Init {
            if rnd >= 20 {
                self.phase = R13PunisherPhase::LateMacro;
            } else if rnd >= 15 {
                self.phase = R13PunisherPhase::RebuildForR18;
            } else {
                self.phase = R13PunisherPhase::BuildUp;
            }
        }
        // R20+: unconditionally hand off to Part-A BRF/ZOMG DfaReferenceBot!
        if rnd >= 20 {
            self.phase = R13PunisherPhase::LateMacro;
        }

        if self.phase == R13PunisherPhase::LateMacro {
            self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
            return;
        }

        let p = &state.players[player_idx];
        let opp = &state.players[1 - player_idx];
        let cfg = &state.config;
        let bs = &cfg.bot_sends;
        let in_pregame = state.pregame_remaining_s > 0.0;
        let sent_rbs = state
            .map
            .sent_rbs(state.map.effective_red_speed(cfg.bloons.red_speed_px_per_s));
        let short_map = sent_rbs < 18.0;

        // Short-map pre-trigger counter-rush deferral: defer BuildUp -> R13AllOut by <= 10 macro frames
        // (<= 3.0s) during an active RL R13.0 counter-all-out so `inner` pops TB/defends before firing V1/V2!
        let (_ai_pre, sent_pre) =
            if short_map && self.phase == R13PunisherPhase::BuildUp && rnd >= 13 && rnd <= 15 {
                Self::scan_threats(state, player_idx)
            } else {
                (DfaRefBloonStats::empty(), DfaRefBloonStats::empty())
            };
        let smfc_active_pre = p
            .towers
            .iter()
            .any(|t| t.kind == TowerKind::DartMonkey && t.smfc_remaining_s > 0.0);
        let opp_r13_counter_rush = short_map
            && rnd >= 13
            && rnd <= 15
            && !smfc_active_pre
            && ((opp.bloon_boost_active_s > 0.0 && sent_pre.rbe >= 90.0)
                || (sent_pre.max_layer >= 9 && sent_pre.rbe >= 120.0)
                || sent_pre.rbe_45 >= 120.0);
        let defer_r13_for_def = opp_r13_counter_rush && self.r13_def_defer_ticks < 10;
        if defer_r13_for_def {
            self.r13_def_defer_ticks = self.r13_def_defer_ticks.saturating_add(1);
        }

        // Phase transitions
        if self.phase == R13PunisherPhase::BuildUp
            && !in_pregame
            && !defer_r13_for_def
            && (rnd > self.trigger_round
                || (rnd == self.trigger_round && state.round_elapsed_s >= self.trigger_elapsed_s))
        {
            self.phase = R13PunisherPhase::R13AllOut;
        }
        if self.phase == R13PunisherPhase::RebuildForR18
            && !in_pregame
            && !self.r18_done
            && rnd >= 18
            && (state.round_elapsed_s >= 0.3 || rnd >= 19)
        {
            self.phase = R13PunisherPhase::R18FollowUp;
            self.r18_rem_moab = 1;
            self.r18_rem_rainbows = 4;
            self.r18_bb_used = false;
            self.r18_stalled_ticks = 0;
        }

        match self.phase {
            R13PunisherPhase::Init | R13PunisherPhase::LateMacro => {
                self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
            }
            R13PunisherPhase::BuildUp => {
                let (ai, sent) = Self::scan_threats(state, player_idx);
                let calm = sent.rbe < 45.0
                    && !sent.has_lead
                    && !sent.has_camo
                    && ai.rbe_65 < 40.0
                    && sent.max_frac < 0.55
                    && p.lives > 60;

                // Pre-R11.5 War Chest Preservation:
                // Once rnd >= 11 and core safe defense + 2 Plantations are online, ensure 2x 2-3 Camo Trips
                // then float cash (skipping Farm #3 / Jugg #2 / Ace) to build a $7,000-$8,000+ instant war chest!
                if rnd >= 11 && calm && !in_pregame {
                    let n_juggs_t4 = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                        .count();
                    let n_trips = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3)
                        .count();
                    let n_camo_trips = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 3 && t.path1 >= 2)
                        .count();
                    let n_plant_plus = p
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                        .count();

                    let min_trips_buildup = if short_map && self.variant != 0 { 3 } else { 2 };
                    if n_juggs_t4 >= 1 && n_trips >= min_trips_buildup && n_plant_plus >= 2 {
                        Self::push_free_micro(state, player_idx, &ai, &sent, out);
                        if n_camo_trips < 2 {
                            // Finish 2-3 Camo on our 2 core Trips without letting inner buy Jugg #2 / Farm #3!
                            if let Some(t) = p
                                .towers
                                .iter()
                                .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3 && t.path1 < 2)
                                .max_by_key(|t| (t.path1, std::cmp::Reverse(t.id)))
                            {
                                if let Some(cost) = t.upgrade_cost(0, &cfg.towers) {
                                    if p.cash + 1e-4 >= cost {
                                        out.push(Action::Upgrade { tower_id: t.id, path: 0 });
                                    }
                                }
                            }
                            return;
                        }
                        // Core floor (`1x 4-2 Jugg + 2x 2-3 Camo Trips`) + 2 Plantations online -> float cash!
                        return;
                    }
                }

                self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
            }
            R13PunisherPhase::R13AllOut => {
                let (ai, sent) = Self::scan_threats(state, player_idx);
                // 1. ALWAYS run Free Micro FIRST (SMFC/GZ/Spikes/TowerBoost/Targeting)
                Self::push_free_micro(state, player_idx, &ai, &sent, out);

                let total_rem = self.rem_rainbows as usize
                    + self.rem_leads as usize
                    + self.rem_zebras as usize
                    + self.rem_camo_regrow_rbws as usize
                    + self.rem_camo_leads as usize;
                if total_rem == 0 || rnd >= 16 {
                    self.phase = R13PunisherPhase::RebuildForR18;
                    if out.is_empty() {
                        self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
                    }
                    return;
                }

                let cost_of = |opt: Option<usize>| -> f32 {
                    opt.map_or(0.0, |idx| cfg.sends[idx].cost)
                };
                let needed_cash = (self.rem_camo_regrow_rbws as f32) * cost_of(bs.camo_regrow_rainbows)
                    + (self.rem_rainbows as f32) * cost_of(bs.grouped_rainbows)
                    + (self.rem_zebras as f32) * cost_of(bs.grouped_zebras)
                    + (self.rem_leads as f32) * cost_of(bs.spaced_leads)
                    + (self.rem_camo_leads as f32) * cost_of(bs.camo_leads);

                // 2. Sell farms & excess towers down to Safe Defense Floor (`>= 1x 4-2 Jugg + 2x 2-3 Trips`)
                let (planned_sells, mut sim_cash, has_sellable_left) =
                    Self::plan_safe_sells(state, player_idx, needed_cash);
                for tid in planned_sells {
                    out.push(Action::Sell { tower_id: tid });
                }

                // Variant 2 graceful fallback: if all eligible assets are sold (and no active SMFC is about to
                // become sellable on cooldown!) and we cannot afford another $2,200 CamoRegrowRainbow, yield
                // remaining CRB slots so remaining cash flows into Rainbows + CamoLeads!
                let has_active_smfc = p.towers.iter().any(|t| {
                    t.kind == TowerKind::DartMonkey && t.path2 >= 4 && t.smfc_remaining_s > 0.0
                });
                if self.rem_camo_regrow_rbws > 0 && !has_sellable_left && !has_active_smfc {
                    let crb_cost = cost_of(bs.camo_regrow_rainbows);
                    if sim_cash + 1e-4 < crb_cost
                        && (self.sent_camo_regrow_rbws >= 2
                            || sim_cash < 1500.0
                            || self.r13_stalled_ticks >= 12)
                    {
                        self.rem_camo_regrow_rbws = 0;
                    }
                }

                let bb_active = p.bloon_boost_active_s > 0.0;
                let can_bb = !in_pregame && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0;
                let mut q_len = opp.incoming_sends.len();
                let mut sent_any_this_tick = false;

                let try_fire = |opt: Option<usize>,
                                    rem: &mut u8,
                                    sent_cnt: Option<&mut u8>,
                                    sim_cash: &mut f32,
                                    q_len: &mut usize,
                                    r13_bb_used: &mut bool,
                                    sent_any: &mut bool,
                                    out: &mut Vec<Action>| {
                    if *rem == 0 || *q_len >= crate::state::MAX_SEND_QUEUE || in_pregame {
                        return;
                    }
                    let Some(idx) = opt else {
                        *rem = 0;
                        return;
                    };
                    let spec = &cfg.sends[idx];
                    if !spec.is_available(rnd) || p.send_cooldowns[idx] > 0.0 {
                        return;
                    }
                    if *sim_cash + 1e-4 < spec.cost {
                        return;
                    }
                    if !*r13_bb_used && !bb_active && can_bb {
                        out.push(Action::BloonBoost);
                        *r13_bb_used = true;
                    }
                    out.push(Action::SendBloon { send_idx: idx });
                    *sim_cash -= spec.cost;
                    *q_len += 1;
                    *rem = rem.saturating_sub(1);
                    if let Some(sc) = sent_cnt {
                        *sc = sc.saturating_add(1);
                    }
                    *sent_any = true;
                };

                match self.variant {
                    0 => {
                        // Variant 0: Rainbows-first sandwich (GroupedRainbows -> layer SpacedLeads after >=2 Rainbows)
                        try_fire(
                            bs.grouped_rainbows,
                            &mut self.rem_rainbows,
                            Some(&mut self.sent_rainbows),
                            &mut sim_cash,
                            &mut q_len,
                            &mut self.r13_bb_used,
                            &mut sent_any_this_tick,
                            out,
                        );
                        if self.sent_rainbows >= 2 || self.rem_rainbows == 0 {
                            try_fire(
                                bs.spaced_leads,
                                &mut self.rem_leads,
                                None,
                                &mut sim_cash,
                                &mut q_len,
                                &mut self.r13_bb_used,
                                &mut sent_any_this_tick,
                                out,
                            );
                        }
                    }
                    1 => {
                        // Variant 1: GroupedRainbows + GroupedZebras + SpacedLeads
                        try_fire(
                            bs.grouped_rainbows,
                            &mut self.rem_rainbows,
                            Some(&mut self.sent_rainbows),
                            &mut sim_cash,
                            &mut q_len,
                            &mut self.r13_bb_used,
                            &mut sent_any_this_tick,
                            out,
                        );
                        if self.sent_rainbows >= 1 || self.rem_rainbows == 0 {
                            try_fire(
                                bs.grouped_zebras,
                                &mut self.rem_zebras,
                                None,
                                &mut sim_cash,
                                &mut q_len,
                                &mut self.r13_bb_used,
                                &mut sent_any_this_tick,
                                out,
                            );
                        }
                        if self.sent_rainbows >= 2 || self.rem_rainbows == 0 {
                            try_fire(
                                bs.spaced_leads,
                                &mut self.rem_leads,
                                None,
                                &mut sim_cash,
                                &mut q_len,
                                &mut self.r13_bb_used,
                                &mut sent_any_this_tick,
                                out,
                            );
                        }
                    }
                    _ => {
                        // Variant 2: CamoRegrowRainbows FIRST + GroupedRainbows + CamoLeads
                        try_fire(
                            bs.camo_regrow_rainbows,
                            &mut self.rem_camo_regrow_rbws,
                            Some(&mut self.sent_camo_regrow_rbws),
                            &mut sim_cash,
                            &mut q_len,
                            &mut self.r13_bb_used,
                            &mut sent_any_this_tick,
                            out,
                        );
                        if self.sent_camo_regrow_rbws >= 1 || self.rem_camo_regrow_rbws == 0 {
                            try_fire(
                                bs.grouped_rainbows,
                                &mut self.rem_rainbows,
                                Some(&mut self.sent_rainbows),
                                &mut sim_cash,
                                &mut q_len,
                                &mut self.r13_bb_used,
                                &mut sent_any_this_tick,
                                out,
                            );
                            try_fire(
                                bs.camo_leads,
                                &mut self.rem_camo_leads,
                                None,
                                &mut sim_cash,
                                &mut q_len,
                                &mut self.r13_bb_used,
                                &mut sent_any_this_tick,
                                out,
                            );
                        }
                    }
                }

                if sent_any_this_tick {
                    self.r13_stalled_ticks = 0;
                } else {
                    self.r13_stalled_ticks = self.r13_stalled_ticks.saturating_add(1);
                }

                let rem_after = self.rem_rainbows as usize
                    + self.rem_leads as usize
                    + self.rem_zebras as usize
                    + self.rem_camo_regrow_rbws as usize
                    + self.rem_camo_leads as usize;
                if rem_after == 0 || (!has_sellable_left && self.r13_stalled_ticks >= 25) {
                    self.phase = R13PunisherPhase::RebuildForR18;
                }
            }
            R13PunisherPhase::RebuildForR18 => {
                // On R17 right before R18FollowUp, float cash once core floor + 2 Plantations (or $3,800 cash)
                // are ready and track is calm, so inner doesn't drain cash into an $8k SMFC right before R18.0!
                if rnd == 17 && !self.r18_done && !in_pregame {
                    let (ai, sent) = Self::scan_threats(state, player_idx);
                    let calm = sent.moab_hp < 50.0
                        && sent.rbe < 90.0
                        && ai.rbe_65 < 60.0
                        && p.lives > 60;
                    if calm {
                        let n_juggs_t4 = p
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                            .count();
                        let n_trips = p
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3)
                            .count();
                        let n_plant_plus = p
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                            .count();
                        let farm_sell: f32 = p
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::BananaFarm)
                            .map(|t| t.total_invested * cfg.towers.sell_ratio)
                            .sum();
                        if n_juggs_t4 >= 1
                            && n_trips >= 2
                            && (n_plant_plus >= 2 || p.cash >= 3800.0)
                            && (p.cash + farm_sell) >= 3800.0
                        {
                            Self::push_free_micro(state, player_idx, &ai, &sent, out);
                            return;
                        }
                    }
                }
                self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
            }
            R13PunisherPhase::R18FollowUp => {
                let (ai, sent) = Self::scan_threats(state, player_idx);
                // 1. ALWAYS run Free Micro FIRST
                Self::push_free_micro(state, player_idx, &ai, &sent, out);

                if self.r18_rem_moab == 0 && self.r18_rem_rainbows == 0 {
                    self.r18_done = true;
                    self.phase = R13PunisherPhase::RebuildForR18;
                    if out.is_empty() {
                        self.inner.decide_into_with_oracle(state, player_idx, oracle, out);
                    }
                    return;
                }

                let moab_cost = bs.moab.map_or(0.0, |idx| cfg.sends[idx].cost);
                let rbw_cost = bs.grouped_rainbows.map_or(0.0, |idx| cfg.sends[idx].cost);
                let needed_cash = (self.r18_rem_moab as f32) * moab_cost
                    + (self.r18_rem_rainbows as f32) * rbw_cost;

                let (planned_sells, mut sim_cash, has_sellable_left) =
                    Self::plan_safe_sells(state, player_idx, needed_cash);
                for tid in planned_sells {
                    out.push(Action::Sell { tower_id: tid });
                }

                let bb_active = p.bloon_boost_active_s > 0.0;
                let can_bb = !in_pregame && p.bloon_boosts_left > 0 && p.bloon_boost_cooldown_s <= 0.0;
                let mut q_len = opp.incoming_sends.len();
                let mut sent_any = false;

                // Fire 1x Moab FIRST (with BloonBoost!), then 4x GroupedRainbows
                if self.r18_rem_moab > 0 && q_len < crate::state::MAX_SEND_QUEUE && !in_pregame {
                    if let Some(m_idx) = bs.moab {
                        let spec = &cfg.sends[m_idx];
                        if spec.is_available(rnd)
                            && p.send_cooldowns[m_idx] <= 0.0
                            && sim_cash + 1e-4 >= spec.cost
                        {
                            if !self.r18_bb_used && !bb_active && can_bb {
                                out.push(Action::BloonBoost);
                                self.r18_bb_used = true;
                            }
                            out.push(Action::SendBloon { send_idx: m_idx });
                            sim_cash -= spec.cost;
                            q_len += 1;
                            self.r18_rem_moab = self.r18_rem_moab.saturating_sub(1);
                            sent_any = true;
                        }
                    } else {
                        self.r18_rem_moab = 0;
                    }
                }
                if self.r18_rem_rainbows > 0 && q_len < crate::state::MAX_SEND_QUEUE && !in_pregame {
                    if let Some(r_idx) = bs.grouped_rainbows {
                        let spec = &cfg.sends[r_idx];
                        if spec.is_available(rnd)
                            && p.send_cooldowns[r_idx] <= 0.0
                            && sim_cash + 1e-4 >= spec.cost
                        {
                            if !self.r18_bb_used && !bb_active && can_bb {
                                out.push(Action::BloonBoost);
                                self.r18_bb_used = true;
                            }
                            out.push(Action::SendBloon { send_idx: r_idx });
                            q_len += 1;
                            self.r18_rem_rainbows = self.r18_rem_rainbows.saturating_sub(1);
                            sent_any = true;
                        }
                    } else {
                        self.r18_rem_rainbows = 0;
                    }
                }
                let _ = q_len;

                if sent_any {
                    self.r18_stalled_ticks = 0;
                } else {
                    self.r18_stalled_ticks = self.r18_stalled_ticks.saturating_add(1);
                }

                if (self.r18_rem_moab == 0 && self.r18_rem_rainbows == 0)
                    || (!has_sellable_left && self.r18_stalled_ticks >= 25)
                {
                    self.r18_done = true;
                    self.phase = R13PunisherPhase::RebuildForR18;
                }
            }
        }
    }
}

impl Default for R13AllOutPunisherBot {
    fn default() -> Self {
        Self::new()
    }
}

impl Bot for R13AllOutPunisherBot {
    fn name(&self) -> &str {
        "R13-AllOutPunisherBot"
    }

    fn decide(&mut self, state: &MatchState, player_idx: usize) -> Vec<Action> {
        let mut actions = Vec::new();
        self.decide_into(state, player_idx, &mut actions);
        actions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ActionResult;
    use crate::bloon::Bloon;
    use crate::config::GameConfig;
    use crate::map::OffsideMap;
    use crate::placement_oracle::{build_v5_oracle_candidates_cached, V5_ORACLE_K_DEFAULT};
    use crate::Winner;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn dfa_reference_bot_survives_r13_rainbows_plus_spaced_leads_sandwich() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let grouped_zeb_idx = cfg.bot_sends.grouped_zebras.expect("GroupedZebras send exists");
        let grouped_rbw_idx = cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows send exists");
        let spaced_lead_idx = cfg.bot_sends.spaced_leads.expect("SpacedLeads send exists");

        let mut r11_zebra_poke_injected = false;
        let mut r13_rainbows_injected = false;
        let mut r13_leads_injected = false;
        let mut saw_lead_popper_r10_plus = false;
        let mut max_plantations_pre_r13 = 0usize;
        let mut min_lead_poppers_after_first = usize::MAX;

        // Part 1: Full R1 -> R15 Offside match with moderate R11 Zebra poke + R13 Rainbows-then-Leads sandwich!
        for tick in 0..9000 {
            if st.is_done() || st.round >= 15 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);

                // Moderate R11 Zebra poke (1 set = 92 RBE): must NOT panic-sell Farm #2!
                if st.round == 11 && !r11_zebra_poke_injected && st.round_elapsed_s >= 2.0 {
                    r11_zebra_poke_injected = true;
                    st.players[1].cash += 1000.0;
                    st.players[1].send_cooldowns[grouped_zeb_idx] = 0.0;
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: grouped_zeb_idx });
                }

                // R13.5: Massive Bloon-Boosted GroupedRainbows FIRST (sent.has_lead == false when SMFC triggers!)
                if st.round == 13 && !r13_rainbows_injected && st.round_elapsed_s >= 0.5 {
                    r13_rainbows_injected = true;
                    st.players[1].cash += 12000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                    for _ in 0..10 {
                        st.players[1].send_cooldowns[grouped_rbw_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx });
                    }
                }

                // R13.5 + 0.9s: Immediately follow with SpacedLeads sandwich!
                if st.round == 13 && r13_rainbows_injected && !r13_leads_injected && st.round_elapsed_s >= 1.4 {
                    r13_leads_injected = true;
                    st.players[1].cash += 2000.0;
                    for _ in 0..5 {
                        st.players[1].send_cooldowns[spaced_lead_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx });
                    }
                }

                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }

            if st.round <= 13 && !r13_rainbows_injected {
                let n_plant = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                    .count();
                if n_plant > max_plantations_pre_r13 {
                    max_plantations_pre_r13 = n_plant;
                }
            }

            if st.round >= 10 {
                let n_lead_poppers = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| {
                        (t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                            || (t.kind == TowerKind::MonkeyAce && t.path2 >= 1)
                    })
                    .count();
                if n_lead_poppers >= 1 {
                    saw_lead_popper_r10_plus = true;
                }
                if saw_lead_popper_r10_plus && n_lead_poppers < min_lead_poppers_after_first {
                    min_lead_poppers_after_first = n_lead_poppers;
                }
            }
        }

        assert!(r11_zebra_poke_injected, "Match must reach R11 Zebra poke");
        assert!(r13_rainbows_injected && r13_leads_injected, "Match must inject R13 Rainbows + Leads sandwich");
        assert!(
            max_plantations_pre_r13 >= 2,
            "DfaReferenceBot must preserve >= 2 Plantations into R13 despite R11 Zebra poke, got {max_plantations_pre_r13}"
        );
        assert!(
            saw_lead_popper_r10_plus && min_lead_poppers_after_first >= 1,
            "DfaReferenceBot must NEVER drop to 0 Lead poppers on R10+! min_lead_poppers={min_lead_poppers_after_first}"
        );
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive R13 GroupedRainbows + SpacedLeads sandwich cleanly! lives={}, round={}",
            st.players[0].lives,
            st.round
        );

        // Part 2: Direct Emergency Lead Popper Guard verification (frozen 3-0 Spike-o-pult + cooldown SMFC + Leads with RBE >= 140)
        let mut st2 = MatchState::new_at_round(cfg.clone(), map.clone(), 13);
        st2.pregame_remaining_s = 0.0;
        st2.tick = 100;
        st2.players[0].towers.clear();
        st2.players[0].cash = 15_000.0;
        // Place 1 cooldown 2-4 SMFC, 1 stuck 3-0 Spike-o-pult, and 3x 0-0 fan darts (ZERO Lead poppers!)
        let mut placed_ids = Vec::new();
        for &(px, py) in &[(294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0), (354.0, 520.0)] {
            let sp = find_best_spot(&st2, 0, TowerKind::DartMonkey, px, py).expect("dart spot");
            assert_eq!(
                st2.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }),
                ActionResult::Applied
            );
            placed_ids.push(st2.players[0].towers.last().unwrap().id);
        }
        // Upgrade tower 0 -> 2-4 SMFC on cooldown
        for path in [0, 0, 1, 1, 1, 1] {
            assert_eq!(st2.apply_action(0, Action::Upgrade { tower_id: placed_ids[0], path }), ActionResult::Applied);
        }
        st2.players[0].towers[0].ability_cooldown = 35.0;
        st2.players[0].towers[0].smfc_remaining_s = 0.0;
        // Upgrade tower 1 -> 3-0 Spike-o-pult
        for _ in 0..3 {
            assert_eq!(st2.apply_action(0, Action::Upgrade { tower_id: placed_ids[1], path: 0 }), ActionResult::Applied);
        }
        st2.players[0].cash = 200.0;
        // Spawn 8 live sent Leads (8 * 23 = 184 RBE >= 140.0!)
        for i in 0..8 {
            let id = st2.players[0].alloc_id();
            let b = Bloon::spawn(id, BloonKind::Lead, BloonKind::Lead, 40.0 + (i as f32) * 18.0, true, false, false, 13, &cfg.bloons, &map);
            st2.players[0].bloons.push(b);
        }

        let mut guard_bot = DfaReferenceBot::new();
        let mut acts = Vec::new();
        let mut got_lead_popper = false;
        for step in 0..30 {
            if step % 6 == 0 {
                guard_bot.decide_into_with_oracle(&st2, 0, Some(&oracle), &mut acts);
                st2.step(&acts, &[]);
            } else {
                st2.step(&[], &[]);
            }
            if st2.players[0].towers.iter().any(|t| {
                (t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                    || (t.kind == TowerKind::MonkeyAce && t.path2 >= 1)
            }) {
                got_lead_popper = true;
                break;
            }
        }
        assert!(
            got_lead_popper,
            "Emergency Lead Popper Guard must immediately liquidate fan darts / cooldown SMFC and buy a 0-1 Ace or 4-0 Jugg!"
        );
    }

    #[test]
    fn dfa_reference_bot_holds_r13_five_rainbow_poke_with_tb_without_selling_plantations() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let grouped_rbw_idx = st.config.bot_sends.grouped_rainbows.expect("GroupedRainbows send exists");
        let mut poke_started = false;
        let mut poke_sends_left = 5usize;
        let mut pre_poke_plantations = 0usize;
        let mut min_plantations_during_poke = usize::MAX;
        let mut used_tb = false;

        // Play R1 -> R15 on battle_park (long map, 27.82s RBS); at R13.5 inject a moderate Bloon-Boosted
        // 5x GroupedRainbows ($2,750) poke, verifying DfaReferenceBot holds via TowerBoost WITHOUT selling its 2-0 Plantations!
        for tick in 0..12000 {
            if st.is_done() || st.round >= 15 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);

                if st.round == 13 && !poke_started && st.round_elapsed_s >= 0.5 {
                    poke_started = true;
                    pre_poke_plantations = st.players[0]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                        .count();
                    st.players[1].cash += 3000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if poke_started && poke_sends_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(1000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                        poke_sends_left -= 1;
                    }
                }

                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }

            if poke_started {
                if st.players[0].tower_boosts_left < cfg.towers.boosts.starting_tower_boosts {
                    used_tb = true;
                }
                let cur_plant = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                    .count();
                if cur_plant < min_plantations_during_poke {
                    min_plantations_during_poke = cur_plant;
                }
            }
        }

        assert!(poke_started && poke_sends_left == 0, "All 5 GroupedRainbows poke sends must fire");
        assert!(
            pre_poke_plantations >= 2,
            "DfaReferenceBot must enter R13 with >= 2 Plantations, got {pre_poke_plantations}"
        );
        assert!(used_tb, "DfaReferenceBot must rely on TowerBoost to hold the moderate R13 Rainbow poke");
        assert!(
            min_plantations_during_poke >= 2,
            "DfaReferenceBot must NOT panic-sell its 2-0 Plantations on a moderate 5-Rainbow poke! min_plantations={min_plantations_during_poke}"
        );
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive the R13 5-Rainbow poke cleanly! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
    }

    #[test]
    fn dfa_reference_bot_survives_r12_bloon_boosted_zebra_all_out() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let grouped_zeb_idx = cfg.bot_sends.grouped_zebras.expect("GroupedZebras send exists");
        let mut allout_started = false;
        let mut zebra_sends_left = 30usize;

        // Play R1 -> R14 Offside; at R12.0 unleash a 30x Bloon-Boosted GroupedZebras all-out!
        for tick in 0..9000 {
            if st.is_done() || st.round >= 14 {
                break;
            }
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);

                if st.round == 12 && !allout_started {
                    allout_started = true;
                    st.players[1].cash += 10_000.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if allout_started && zebra_sends_left > 0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    // Rapidly queue GroupedZebras (respecting queue capacity) to simulate a full R12.0 Zebra flood
                    while zebra_sends_left > 0
                        && st.players[0].incoming_sends.len() < crate::state::MAX_SEND_QUEUE
                    {
                        st.players[1].send_cooldowns[grouped_zeb_idx] = 0.0;
                        if st.apply_action(1, Action::SendBloon { send_idx: grouped_zeb_idx })
                            == ActionResult::Applied
                        {
                            zebra_sends_left -= 1;
                        } else {
                            break;
                        }
                    }
                }

                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(allout_started && zebra_sends_left == 0, "All 30 GroupedZebras sends must fire at R12.0");
        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive R12 30x Bloon-Boosted GroupedZebras all-out! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
    }

    #[test]
    fn dfa_reference_bot_keep_smfc_resell_buf_scales_without_deadlock() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        // Short map (Offside) vs 0-farm opponent at R15 with an armed cooldown SMFC + 2-3 Trip + 4 fan darts + 1 Jugg + 2x 2-0 Plantations
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 15);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        // Give P1 solid non-farm defense (0 farms!) so `!opp_has_farms` holds without triggering 2d naked-opp counter-rush!
        st.players[1].cash = 25_000.0;
        for &(px, py) in &[(294.0, 256.0), (238.0, 316.0), (348.0, 384.0), (242.0, 434.0)] {
            let sp = find_best_spot(&st, 1, TowerKind::DartMonkey, px, py).expect("p1 dart spot");
            assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st.players[1].towers.last().unwrap().id;
            for path in [0, 0, 1, 1, 1] {
                let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path });
            }
        }
        st.players[0].cash = 25_000.0;

        // Place 1x 2-4 cooldown SMFC, 1x 2-3 Trip, 4x 0-0 fan darts, 1x 4-2 Jugg
        let mut dart_ids = Vec::new();
        for &(px, py) in &[
            (294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0),
            (354.0, 520.0), (348.0, 384.0), (242.0, 434.0),
        ] {
            let sp = find_best_spot(&st, 0, TowerKind::DartMonkey, px, py).expect("dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dart_ids.push(st.players[0].towers.last().unwrap().id);
        }
        // dart_ids[0] -> 2-4 SMFC on cooldown
        for path in [0, 0, 1, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dart_ids[0], path }), ActionResult::Applied);
        }
        st.players[0].towers[0].ability_cooldown = 40.0;
        st.players[0].towers[0].smfc_remaining_s = 0.0;
        // dart_ids[1] -> 2-3 backup Trip Dart
        for path in [0, 0, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dart_ids[1], path }), ActionResult::Applied);
        }
        // dart_ids[6] -> 4-2 Jugg #1 (on Strong)
        for path in [0, 0, 0, 0, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dart_ids[6], path }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::SetTarget { tower_id: dart_ids[6], mode: TargetMode::Strong }), ActionResult::Applied);
        // 2x 2-0 Plantations
        for &(fx, fy) in &[(74.0, 82.0), (144.0, 82.0)] {
            let sp = find_best_spot(&st, 0, TowerKind::BananaFarm, fx, fy).expect("farm spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let fid = st.players[0].towers.last().unwrap().id;
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }), ActionResult::Applied);
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }), ActionResult::Applied);
        }

        let smfc_sell = st.players[0].towers[0].total_invested * cfg.towers.sell_ratio;
        let smfc_exact_buf = (cfg.towers.dart_monkey.path2_costs[3] - smfc_sell + 80.0).max(700.0);
        st.players[0].cash = 24_000.0;

        let mut bot = DfaReferenceBot::new();
        let mut acts = Vec::new();
        let mut min_cash_seen = st.players[0].cash;
        for step in 0..240 {
            if step % 6 == 0 {
                // Keep SMFC on cooldown so keep_smfc_resell_buf stays active throughout test!
                if let Some(t) = st.players[0].towers.iter_mut().find(|t| t.kind == TowerKind::DartMonkey && t.path2 == 4) {
                    t.ability_cooldown = 35.0;
                }
                bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
                st.step(&acts, &[]);
                min_cash_seen = min_cash_seen.min(st.players[0].cash);
            } else {
                st.step(&[], &[]);
            }
        }

        let n_juggs = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4).count();
        let n_aces = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce).count();
        let n_reps = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 3).count();
        assert!(
            n_juggs >= 2,
            "DfaReferenceBot must build Jugg #2 with surplus cash above smfc_exact_buf, got n_juggs={n_juggs}, n_aces={n_aces}, n_reps={n_reps}"
        );
        assert!(
            n_aces >= 1,
            "DfaReferenceBot must build ODS/Pineapple Ace with surplus cash above smfc_exact_buf, got n_aces={n_aces}"
        );
        assert!(
            n_reps >= 1,
            "DfaReferenceBot must upgrade 2-0 Plantations to 3-0 Republics with surplus cash above smfc_exact_buf, got n_reps={n_reps}"
        );
        assert!(
            min_cash_seen + 1e-2 >= smfc_exact_buf - 1.0,
            "DfaReferenceBot must preserve smfc_exact_buf ({smfc_exact_buf:.1}) while scaling, dipped to {min_cash_seen:.1}"
        );
    }

    #[test]
    fn dfa_reference_bot_upgrades_fan_darts_to_camo_on_r15_camo_regrow_rainbows() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 15);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[0].cash = 15_000.0;
        st.players[0].tower_boosts_left = 0; // Focus directly on SMFC + Camo fan-dart response!

        // Place 1x 4-2 Jugg (Strong), 1x 2-3 Trip, and 3x 0-0 blind fan darts
        let mut ids = Vec::new();
        for &(px, py) in &[(348.0, 384.0), (294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0)] {
            let sp = find_best_spot(&st, 0, TowerKind::DartMonkey, px, py).expect("dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            ids.push(st.players[0].towers.last().unwrap().id);
        }
        for path in [0, 0, 0, 0, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: ids[0], path }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::SetTarget { tower_id: ids[0], mode: TargetMode::Strong }), ActionResult::Applied);
        for path in [0, 0, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: ids[1], path }), ActionResult::Applied);
        }
        st.players[0].cash = 11_000.0;

        // Spawn 16 Camo Regrow Rainbows at frac=0.22 (RBE = 752 -> triggers 2c massive_r13_flood!)
        let sent_len = map.sent_path.total_length;
        for i in 0..16 {
            let bid = st.players[0].alloc_id();
            let b = Bloon::spawn(
                bid, BloonKind::Rainbow, BloonKind::Rainbow,
                sent_len * 0.22 + (i as f32) * 3.0, true, true, true, 15, &cfg.bloons, &map,
            );
            st.players[0].bloons.push(b);
        }

        let mut bot = DfaReferenceBot::new();
        let mut acts = Vec::new();
        for step in 0..24 {
            if step % 6 == 0 {
                bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
                st.step(&acts, &[]);
            } else {
                st.step(&[], &[]);
            }
        }

        let camo_fan_darts = st.players[0]
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 < 3 && t.detects_camo())
            .count();
        let has_smfc = st.players[0]
            .towers
            .iter()
            .any(|t| t.kind == TowerKind::DartMonkey && t.path2 == 4);
        assert!(has_smfc, "DfaReferenceBot must buy SMFC against massive R15 Camo Regrow Rainbow rush");
        assert!(
            camo_fan_darts >= 4,
            "DfaReferenceBot must upgrade fan darts to 2-0 Camo when sent.has_camo is true! got camo_fan_darts={camo_fan_darts}"
        );
    }

    #[test]
    fn dfa_reference_bot_gz_skips_intact_zomg_and_atomically_nukes_bfb_flood() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        // Part A: Ready GZ must NOT fire on an intact 4,000 HP ZOMG at frac=0.30!
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 22);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[0].cash = 30_000.0;
        let ace_sp = find_best_spot(&st, 0, TowerKind::MonkeyAce, 200.0, 240.0).expect("ace spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let ace_id = st.players[0].towers[0].id;
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: ace_id, path: 1 }), ActionResult::Applied);
        }
        let sent_len = map.sent_path.total_length;
        let zid = st.players[0].alloc_id();
        let zomg = Bloon::spawn(
            zid, BloonKind::Zomg, BloonKind::Zomg, sent_len * 0.30, true, false, false, 22, &cfg.bloons, &map,
        );
        st.players[0].bloons.push(zomg);

        let mut bot = DfaReferenceBot::new();
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.iter().any(|a| matches!(a, Action::ActivateAbility { tower_id } if *tower_id == ace_id)),
            "Ready GZ must NOT waste a $4,340 nuke on an intact 4,000 HP ZOMG at frac=0.30! acts={acts:?}"
        );

        // Part B: Once ZOMG cracks into BFB insides (700 HP BFB at frac=0.35), ready GZ fires immediately!
        let bfb_id = st.players[0].alloc_id();
        let bfb = Bloon::spawn(
            bfb_id, BloonKind::Bfb, BloonKind::Bfb, sent_len * 0.35, true, false, false, 22, &cfg.bloons, &map,
        );
        st.players[0].bloons.push(bfb);
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::ActivateAbility { tower_id } if *tower_id == ace_id)),
            "Ready GZ must immediately nuke BFB insides at frac=0.35! acts={acts:?}"
        );

        // Part C: Atomic 2a Emergency Buy-Nuke from existing 0-3 ODS Ace + Farm liquidation in ONE single tick!
        let mut st2 = MatchState::new_at_round(cfg.clone(), map.clone(), 22);
        st2.pregame_remaining_s = 0.0;
        st2.players[0].towers.clear();
        st2.players[0].cash = 35_000.0;
        st2.players[0].tower_boosts_left = 0; // Test 2a directly without 1d TB taking tick 0
        assert_eq!(st2.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let ods_id = st2.players[0].towers[0].id;
        for _ in 0..3 {
            assert_eq!(st2.apply_action(0, Action::Upgrade { tower_id: ods_id, path: 1 }), ActionResult::Applied);
        }
        assert_eq!(st2.apply_action(0, Action::SetAcePath { tower_id: ods_id, path: AceFlightPath::FigureEight }), ActionResult::Applied);
        // Place a 4-0 BRF ($14,960 sell value) and leave $2,500 cash ($17,460 >= $17,000) ->
        // must atomically sell BRF + Upgrade 0-3->0-4 + ActivateAbility in 1 tick!
        let f_sp = find_best_spot(&st2, 0, TowerKind::BananaFarm, 74.0, 82.0).expect("farm spot");
        assert_eq!(st2.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
        let brf_id = st2.players[0].towers.last().unwrap().id;
        for _ in 0..4 {
            assert_eq!(st2.apply_action(0, Action::Upgrade { tower_id: brf_id, path: 0 }), ActionResult::Applied);
        }
        st2.players[0].cash = 2_500.0;
        let bid2 = st2.players[0].alloc_id();
        let bfb2 = Bloon::spawn(
            bid2, BloonKind::Bfb, BloonKind::Bfb, sent_len * 0.42, true, false, false, 22, &cfg.bloons, &map,
        );
        st2.players[0].bloons.push(bfb2);

        bot.decide_into_with_oracle(&st2, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::Sell { tower_id } if *tower_id == brf_id))
                && acts.iter().any(|a| matches!(a, Action::Upgrade { tower_id, path: 1 } if *tower_id == ods_id))
                && acts.iter().any(|a| matches!(a, Action::ActivateAbility { tower_id } if *tower_id == ods_id)),
            "2a Emergency GZ must atomically Sell + Upgrade to 0-4 + ActivateAbility in 1 tick! acts={acts:?}"
        );
    }

    #[test]
    fn dfa_reference_bot_sends_bfb_ahead_of_fc_moab_on_r20() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb send exists");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send exists");

        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 20);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[0].bloon_boosts_left = 0; // Skip BB so Priority 5 sends immediately!

        // Build full defense so Priorities 1-4 are satisfied: 2x 4-2 Jugg (Strong), 1x 2-4 ready SMFC, 1x 2-3 Trip, 5x 2-0 fan darts, 1x 1-3 ODS Ace
        let dart_spots = [
            (294.0, 256.0), (238.0, 316.0), (268.0, 474.0), (170.0, 454.0),
            (354.0, 520.0), (348.0, 384.0), (242.0, 434.0), (124.0, 525.0), (102.0, 432.0),
        ];
        let mut dids = Vec::new();
        for &(px, py) in &dart_spots {
            let sp = find_best_spot(&st, 0, TowerKind::DartMonkey, px, py).expect("dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        // 2-4 SMFC (ready)
        for path in [0, 0, 1, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dids[0], path }), ActionResult::Applied);
        }
        // 2-3 Trip
        for path in [0, 0, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dids[1], path }), ActionResult::Applied);
        }
        // 5x 2-0 fan darts
        for &id in &dids[2..7] {
            for path in [0, 0] {
                assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: id, path }), ActionResult::Applied);
            }
        }
        // 2x 4-2 Juggs on Strong
        for &id in &dids[7..9] {
            for path in [0, 0, 0, 0, 1, 1] {
                assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: id, path }), ActionResult::Applied);
            }
            assert_eq!(st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong }), ActionResult::Applied);
        }
        let ace_sp = find_best_spot(&st, 0, TowerKind::MonkeyAce, 200.0, 240.0).expect("ace spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for path in [1, 1, 1, 0] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: aid, path }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight }), ActionResult::Applied);

        // Case 1: $3,500 cash at R20 -> MUST send Bfb ($2,500), NOT fc_moab ($1,500)!
        st.players[0].cash = 3_500.0;
        let mut bot = DfaReferenceBot::new();
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert_eq!(
            acts,
            vec![Action::SendBloon { send_idx: bfb_idx }],
            "DfaReferenceBot must send Bfb ($2,500) on R20 ahead of fc_moab!"
        );

        // Case 2: $1,800 cash at R20 while Bfb is off cooldown -> must NOT drain cash on fc_moab!
        st.players[0].cash = 1_800.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == fc_moab_idx)),
            "DfaReferenceBot must save for off-cooldown Bfb instead of draining $1,500 on fc_moab! acts={acts:?}"
        );

        // Case 3: Once Bfb is on cooldown, $1,800 cash sends fc_moab!
        st.players[0].send_cooldowns[bfb_idx] = 8.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert_eq!(
            acts,
            vec![Action::SendBloon { send_idx: fc_moab_idx }],
            "While Bfb is on cooldown on R20, DfaReferenceBot should follow up with fc_moab!"
        );
    }

    #[test]
    fn grandmaster_and_profarm_use_spatial_coords_on_ood_maps() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        for slug in ["battle_park", "bloon_circles", "marsh"] {
            let mut mcfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
            mcfg.map = crate::config::MapConfig::load_from_file(data_dir.join(format!("maps/{slug}.toml")))
                .expect("load map config");
            let cfg = Arc::new(mcfg);
            let map = Arc::new(OffsideMap::from_config_with_radii(
                &cfg.map,
                cfg.towers.dart_monkey.footprint_radius,
                cfg.towers.monkey_ace.footprint_radius,
                cfg.towers.banana_farm.footprint_radius,
            ));

            // 1. ProFarmBot at R19 with core board + ample cash places spatial Aces & Fan Darts cleanly
            let mut st_pf = MatchState::new_at_round(cfg.clone(), map.clone(), 19);
            st_pf.pregame_remaining_s = 0.0;
            st_pf.players[0].cash = 60_000.0;
            // Seed 2 Juggs + 3 Camo Trips + 2 Farms so ProFarmBot enters R16+ Fan Dart & R17+/R19+ Ace branches immediately
            for i in 0..5 {
                let sp = pick_spatial_dart_spot(&st_pf, 0, i < 2, 28.0).expect("seed dart");
                assert_eq!(st_pf.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
                let tid = st_pf.players[0].towers.last().unwrap().id;
                if i < 2 {
                    for p_i in [0, 0, 0, 0, 1, 1] { let _ = st_pf.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                } else {
                    for p_i in [0, 0, 1, 1, 1] { let _ = st_pf.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                }
            }
            for _ in 0..2 {
                let fp = pick_spatial_farm_spot(&st_pf, 0).expect("seed farm");
                assert_eq!(st_pf.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fp.0, y: fp.1 }), ActionResult::Applied);
                let fid = st_pf.players[0].towers.last().unwrap().id;
                for _ in 0..3 { let _ = st_pf.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
            }
            st_pf.players[0].cash = 50_000.0;
            let expected_ace_spot = pick_spatial_ace_spot(&st_pf, 0).expect("expected spatial ace");

            let mut pf = ProFarmBot::new();
            let mut acts = Vec::new();
            let mut first_pf_ace: Option<(f32, f32)> = None;
            let mut placed_fan_darts = 0usize;
            for step in 0..400 {
                if step % 6 == 0 {
                    pf.decide_into(&st_pf, 0, &mut acts);
                    for a in &acts {
                        if let Action::Place { kind: TowerKind::MonkeyAce, x, y } = *a {
                            assert!(
                                st_pf.players[0].can_place_tower(TowerKind::MonkeyAce, x, y, &map, &cfg),
                                "ProFarmBot Ace placement on {slug} must be strictly legal: ({x}, {y})"
                            );
                            if first_pf_ace.is_none() {
                                first_pf_ace = Some((x, y));
                            }
                        }
                        if let Action::Place { kind: TowerKind::DartMonkey, x, y } = *a {
                            assert!(
                                st_pf.players[0].can_place_tower(TowerKind::DartMonkey, x, y, &map, &cfg),
                                "ProFarmBot Dart placement on {slug} must be strictly legal: ({x}, {y})"
                            );
                            placed_fan_darts += 1;
                        }
                    }
                    st_pf.step(&acts, &[]);
                } else {
                    st_pf.step(&[], &[]);
                }
            }
            assert!(
                first_pf_ace.is_some() && placed_fan_darts >= 3,
                "ProFarmBot must place spatial Ace ({first_pf_ace:?}) & Fan Darts ({placed_fan_darts}) on {slug}"
            );
            assert_eq!(
                first_pf_ace.unwrap(),
                expected_ace_spot,
                "ProFarmBot Ace on OOD map {slug} must use pick_spatial_ace_spot, not hardcoded Offside coords!"
            );

            // 2. GrandmasterDfaBot at R18 with core board + ample cash places spatial ODS/GZ Aces cleanly
            let mut st_gm = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
            st_gm.pregame_remaining_s = 0.0;
            st_gm.players[0].cash = 60_000.0;
            for i in 0..5 {
                let sp = pick_spatial_dart_spot(&st_gm, 0, i < 2, 28.0).expect("seed dart");
                assert_eq!(st_gm.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
                let tid = st_gm.players[0].towers.last().unwrap().id;
                if i < 2 {
                    for p_i in [0, 0, 0, 0] { let _ = st_gm.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                } else {
                    for p_i in [0, 0, 1, 1, 1] { let _ = st_gm.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                }
            }
            for _ in 0..2 {
                let fp = pick_spatial_farm_spot(&st_gm, 0).expect("seed farm");
                assert_eq!(st_gm.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fp.0, y: fp.1 }), ActionResult::Applied);
            }
            st_gm.players[0].cash = 50_000.0;
            let expected_gm_ace = pick_spatial_ace_spot(&st_gm, 0).expect("expected spatial ace");

            let mut gm = GrandmasterDfaBot::new();
            let mut first_gm_ace: Option<(f32, f32)> = None;
            for step in 0..200 {
                if step % 6 == 0 {
                    gm.decide_into(&st_gm, 0, &mut acts);
                    for a in &acts {
                        if let Action::Place { kind: TowerKind::MonkeyAce, x, y } = *a {
                            assert!(
                                st_gm.players[0].can_place_tower(TowerKind::MonkeyAce, x, y, &map, &cfg),
                                "GrandmasterDfaBot Ace placement on {slug} must be strictly legal: ({x}, {y})"
                            );
                            if first_gm_ace.is_none() {
                                first_gm_ace = Some((x, y));
                            }
                        }
                    }
                    st_gm.step(&acts, &[]);
                } else {
                    st_gm.step(&[], &[]);
                }
            }
            assert_eq!(
                first_gm_ace,
                Some(expected_gm_ace),
                "GrandmasterDfaBot Ace on OOD map {slug} must use pick_spatial_ace_spot, not hardcoded Offside coords!"
            );
        }
    }

    #[test]
    fn dfa_reference_bot_survives_r18_grouped_rainbows_on_battle_park_and_reaches_r20() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut act0 = Vec::new();

        // Give P1 a 0-farm eco-rusher board (solid Dart defense, 0 farms) so P1 mirrors r13_s1_gen
        // and survives into R20+ so we can verify DfaReferenceBot's R20+ Bfb / fc_moab counter-pressure!
        st.players[1].cash = 25_000.0;
        for i in 0..6 {
            let sp = pick_spatial_dart_spot(&st, 1, i < 2, 26.0).expect("p1 dart spot");
            assert_eq!(
                st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }),
                ActionResult::Applied
            );
            let tid = st.players[1].towers.last().unwrap().id;
            if i < 2 {
                for p_i in [0, 0, 0, 0, 1, 1] {
                    let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i });
                }
            } else {
                for p_i in [0, 0, 1, 1, 1] {
                    let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i });
                }
            }
        }
        st.players[1].cash = 5_000.0;

        let grouped_rbw_idx = cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows send exists");
        let spaced_lead_idx = cfg.bot_sends.spaced_leads.expect("SpacedLeads send exists");
        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb send exists");
        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb send exists");
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg send exists");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send exists");
        let moab_idx = cfg.bot_sends.moab.expect("Moab send exists");

        let mut r15_16_rbws_left = 10usize;
        let mut r16_leads_left = 6usize;
        let mut r18_rbws_left = 13usize;
        let mut r18_bb_fired = false;

        let mut saw_smfc_pre_r18 = false;
        let mut suicide_sold_smfc_r17 = false;
        let mut fired_r20_heavy_counter = false;
        let mut reached_r20 = false;

        // Full R1 -> R21 Battle Park match:
        // - R13-R15: steady GroupedRainbows + SpacedLeads pressure
        // - R16: Bloon-Boosted GroupedRainbows + SpacedLeads wave (forces SMFC pop on R16!)
        // - R17: calm breather (the exact trap where 2c-bis used to sell cooldown SMFC into $600 cash!)
        // - R18: 13x Bloon-Boosted GroupedRainbows dump
        // - R20+: verify survival past R18 into R20+ and R20+ Bfb / fc_bfb / Zomg / fc_moab counter-pressure!
        for tick in 0..38000 {
            if st.is_done() || (st.round >= 21 && fired_r20_heavy_counter) {
                break;
            }
            // Keep P1 alive every tick (simulated eco opponent) so match cleanly reaches R20+ BFB sends
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                let smfc_before = st.players[0]
                    .towers
                    .iter()
                    .any(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4);
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);

                // Track R20+ Bfb / fc_bfb / Zomg / fc_moab counter-pressure from DfaReferenceBot
                if st.round >= 20 {
                    reached_r20 = true;
                    for a in &act0 {
                        if let Action::SendBloon { send_idx } = *a {
                            if send_idx == bfb_idx
                                || send_idx == fc_bfb_idx
                                || send_idx == zomg_idx
                                || send_idx == fc_moab_idx
                                || send_idx == moab_idx
                            {
                                fired_r20_heavy_counter = true;
                            }
                        }
                    }
                }

                // Keep P1 alive on R18-R21 (simulated eco opponent) so match cleanly reaches R20+ BFB sends
                st.players[1].lives = st.players[1].lives.max(100);

                // R13-R14: moderate SpacedLeads + GroupedRainbows pressure
                if (st.round == 13 || st.round == 14) && tick % 72 == 0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx });
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx });
                }

                // R16: Heavy wave of 10x GroupedRainbows + 6x SpacedLeads (forces SMFC on R16!)
                if st.round == 16 && r15_16_rbws_left > 0 {
                    st.players[1].cash = st.players[1].cash.max(4000.0);
                    if st.players[1].bloon_boosts_left > 0 && st.players[1].bloon_boost_cooldown_s <= 0.0 {
                        let _ = st.apply_action(1, Action::BloonBoost);
                    }
                    if st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0
                        && st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied
                    {
                        r15_16_rbws_left -= 1;
                    }
                    if r16_leads_left > 0
                        && st.players[1].send_cooldowns[spaced_lead_idx] <= 0.0
                        && st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx }) == ActionResult::Applied
                    {
                        r16_leads_left -= 1;
                    }
                }

                // R17: Intentionally calm breather to test the 2c-bis R17 SMFC suicide-sell trap!

                // R18: Dump 13x Bloon-Boosted GroupedRainbows (exact Reviewer #3 wave!)
                if st.round == 18 && r18_rbws_left > 0 && st.round_elapsed_s >= 0.5 {
                    st.players[1].cash = st.players[1].cash.max(8000.0);
                    if !r18_bb_fired {
                        r18_bb_fired = true;
                        st.players[1].bloon_boosts_left = st.players[1].bloon_boosts_left.max(1);
                        st.players[1].bloon_boost_cooldown_s = 0.0;
                        let _ = st.apply_action(1, Action::BloonBoost);
                    }
                    if st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0
                        && st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied
                    {
                        r18_rbws_left -= 1;
                    }
                }

                st.step(&act0, &[]);

                let smfc_after = st.players[0]
                    .towers
                    .iter()
                    .any(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 4);
                if st.round < 18 && smfc_after {
                    saw_smfc_pre_r18 = true;
                }
                // Detect R17 suicide-sell: had SMFC before tick, sold it without rebuying SMFC, leaving smfc=0!
                if st.round == 17 && smfc_before && !smfc_after {
                    suicide_sold_smfc_r17 = true;
                }
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(saw_smfc_pre_r18, "DfaReferenceBot must build/pop SMFC during R13-R17 pressure");
        assert!(
            !suicide_sold_smfc_r17,
            "DfaReferenceBot must NOT suicide-sell its cooldown SMFC on R17 into farm rebuild!"
        );
        assert_eq!(
            r18_rbws_left, 0,
            "All 13x R18 GroupedRainbows must be sent (remaining={r18_rbws_left}, round={}, lives={})",
            st.round, st.players[0].lives
        );
        assert!(
            st.players[0].lives > 0 && reached_r20,
            "DfaReferenceBot must survive R18 13x GroupedRainbows on battle_park and reach R20+! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
        assert!(
            fired_r20_heavy_counter,
            "DfaReferenceBot must fire R20+ Bfb / fc_moab counter-pressure after surviving R18! round={}, cash={:.0}",
            st.round,
            st.players[0].cash
        );
    }

    #[test]
    fn dfa_reference_bot_sustains_r14_r16_grouped_zebras_and_leads_on_offside() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load data configs"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        // Start at R14 on Offside right after an R13 SMFC pop using real oracle placements:
        // 1x 4-2 Jugg, 1x 2-4 SMFC (on cooldown), 1x 2-3 Trip Dart, 3x 0-0 fan darts, 0 farms, $250 cash.
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 14);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 25_000.0;
        st.players[0].tower_boosts_left = 1;
        st.players[1].cash = 25_000.0;
        // Solid 0-farm opponent so `!opp_has_farms` holds and P1 doesn't trigger naked-board counter-rush
        for &(px, py) in &[(294.0, 256.0), (238.0, 316.0), (348.0, 384.0), (242.0, 434.0)] {
            let sp = find_best_spot(&st, 1, TowerKind::DartMonkey, px, py).expect("p1 dart");
            assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st.players[1].towers.last().unwrap().id;
            for p_i in [0, 0, 1, 1, 1] {
                let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i });
            }
        }
        let mut bot0 = DfaReferenceBot::new();
        bot0.ensure_oracle_cache(&oracle);
        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartTrip,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot0.pick_spot(&st, 0, Some(&oracle), role).expect("oracle dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        // 4-2 Jugg #1
        for p_i in [0, 0, 0, 0, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dids[0], path: p_i }), ActionResult::Applied);
        }
        assert_eq!(st.apply_action(0, Action::SetTarget { tower_id: dids[0], mode: TargetMode::Strong }), ActionResult::Applied);
        // 2-4 SMFC on 45s cooldown
        for p_i in [0, 0, 1, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dids[1], path: p_i }), ActionResult::Applied);
        }
        st.players[0].towers[1].ability_cooldown = 45.0;
        st.players[0].towers[1].smfc_remaining_s = 0.0;
        // 2-3 Trip Dart #1 on DartTripExit
        for p_i in [0, 0, 1, 1, 1] {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }), ActionResult::Applied);
        }
        st.players[0].cash = 250.0;
        st.players[0].eco = 320.0;

        let grouped_zeb_idx = cfg.bot_sends.grouped_zebras.expect("GroupedZebras send exists");
        let spaced_lead_idx = cfg.bot_sends.spaced_leads.expect("SpacedLeads send exists");

        let mut act0 = Vec::new();
        let mut max_trips_seen = 0usize;
        let mut max_spult_jugg_seen = 0usize;

        // Relentless R14-R16 GroupedZebras + SpacedLeads spam through R17
        for tick in 0..3200 {
            if st.is_done() || st.round >= 17 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                st.players[1].cash = st.players[1].cash.max(2000.0);
                // Sustained GroupedZebras (~$730/6s) + SpacedLeads (~$180/6s) = realistic R14-R16 eco pressure
                if tick % 54 == 0 && st.players[1].send_cooldowns[grouped_zeb_idx] <= 0.0 {
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: grouped_zeb_idx });
                }
                if tick % 96 == 0 && st.players[1].send_cooldowns[spaced_lead_idx] <= 0.0 {
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx });
                }
                st.step(&act0, &[]);

                let n_trips = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3)
                    .count();
                let n_spult_jugg = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 3)
                    .count();
                max_trips_seen = max_trips_seen.max(n_trips);
                max_spult_jugg_seen = max_spult_jugg_seen.max(n_spult_jugg);
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(
            st.players[0].lives > 0,
            "DfaReferenceBot must survive relentless R14-R16 GroupedZebras + SpacedLeads on Offside! lives={}, round={}, max_trips={max_trips_seen}, max_spult_jugg={max_spult_jugg_seen}",
            st.players[0].lives,
            st.round
        );
        assert!(
            max_trips_seen >= 2 || max_spult_jugg_seen >= 2,
            "DfaReferenceBot must scale Trip Darts (>=2) or Jugg #2 (3-2/4-2) during R14-R16 SMFC cooldown! max_trips={max_trips_seen}, max_spult_jugg={max_spult_jugg_seen}"
        );
    }

    #[test]
    fn dfa_reference_bot_rebuilds_farms_and_sends_bfb_zomg_r20_to_r26_without_gz_freeze() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb send exists");
        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb send exists");
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg send exists");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg send exists");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send exists");
        let moab_idx = cfg.bot_sends.moab.expect("Moab send exists");

        // Part 1: Direct R26 GZ-unfreeze & R22 fc_moab eco-guard checks on battle_park
        {
            let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 26);
            st.pregame_remaining_s = 0.0;
            st.players[0].towers.clear();
            st.players[1].towers.clear();
            st.players[0].cash = 50_000.0;
            st.players[0].bloon_boosts_left = 0;

            let mut bot = DfaReferenceBot::new();
            bot.ensure_oracle_cache(&oracle);
            let roles = [
                DfaRefRole::DartJugg,
                DfaRefRole::DartJuggExit,
                DfaRefRole::DartTrip,
                DfaRefRole::DartTripExit,
                DfaRefRole::DartSmfc,
                DfaRefRole::DartSmfc,
                DfaRefRole::DartSmfc,
                DfaRefRole::DartSmfc,
                DfaRefRole::DartSmfc,
            ];
            let mut dids = Vec::new();
            for role in roles {
                let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("dart spot");
                assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
                dids.push(st.players[0].towers.last().unwrap().id);
            }
            for &id in &dids[0..2] {
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
                let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
            }
            for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[3], path: p_i }); }
            for &id in &dids[4..9] {
                for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            }
            let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
            let aid = st.players[0].towers.last().unwrap().id;
            for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
            let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });

            // R26 with 0 farms, $4,500 cash, 150 eco vs 0-MOAB-def -> must NOT eco-suicide to 10 eco (< 60 floor)!
            st.players[0].cash = 4_500.0;
            st.players[0].eco = 150.0;
            let mut acts = Vec::new();
            bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
            assert!(
                !acts.contains(&Action::SendBloon { send_idx: fc_bfb_idx }),
                "On R26 with 0 farms & 150 eco, DfaReferenceBot must NOT eco-suicide below 60 eco! acts={acts:?}"
            );

            // R26 with 0 farms, $4,500 cash, 200 eco (next_eco=60 >= 60) vs 0-MOAB-def -> must NOT freeze in target_gz; must fire fc_bfb!
            st.players[0].cash = 4_500.0;
            st.players[0].eco = 200.0;
            bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
            assert_eq!(
                acts,
                vec![Action::SendBloon { send_idx: fc_bfb_idx }],
                "On R26 with 0 farms, $4,500 cash & 200 eco, DfaReferenceBot must NOT freeze in target_gz — must send fc_bfb! acts={acts:?}"
            );

            // R22 with 0 farms, $1,800 cash, 180 eco, fc_bfb off cooldown -> must hold cash, NOT burn on fc_moab!
            st.round = 22;
            st.players[0].cash = 1_800.0;
            st.players[0].eco = 180.0;
            st.players[0].send_cooldowns[fc_bfb_idx] = 0.0;
            // Temporarily give 2x 2-0 farms so 4c doesn't trigger rebuild here, testing Priority 5 hold directly:
            for _ in 0..2 {
                let fp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("farm spot");
                st.players[0].cash += 3_000.0;
                assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: fp.0, y: fp.1 }), ActionResult::Applied);
                let fid = st.players[0].towers.last().unwrap().id;
                let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 });
                let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 });
            }
            st.players[0].cash = 1_800.0;
            bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
            assert!(
                !acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == fc_moab_idx || *send_idx == moab_idx)),
                "On R22 with fc_bfb off cooldown and $1,800 cash, DfaReferenceBot must hold for fc_bfb instead of spamming fc_moab! acts={acts:?}"
            );

            // R23 with 0 farms, $1,800 cash, 170 eco, fc_bfb ON cooldown -> must NOT drain eco below 150 via fc_moab (-56)!
            st.round = 23;
            st.players[0].towers.retain(|t| t.kind != TowerKind::BananaFarm);
            st.players[0].cash = 1_800.0;
            st.players[0].eco = 170.0;
            st.players[0].send_cooldowns[fc_bfb_idx] = 1.0;
            bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
            assert!(
                !acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == fc_moab_idx)),
                "On R23 with 0 farms and 170 eco, DfaReferenceBot must NOT drain eco below 150 via fc_moab! acts={acts:?}"
            );
        }

        // Part 2: Full R18 -> R27 Battle Park simulation starting from post-R18 SMFC farm liquidation (0 farms, 250 eco)
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[1].cash = 50_000.0;

        let mut bot0 = DfaReferenceBot::new();
        bot0.ensure_oracle_cache(&oracle);

        // Post-R18 SMFC liquidation board: 2x 4-2 Jugg, 1x 2-4 SMFC (on cooldown), 2x 2-3 Trip, 4x 2-0 fan darts, 1x 1-3 ODS, 0 Farms!
        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartTrip,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot0.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        st.players[0].towers[2].ability_cooldown = 25.0;
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot0.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("p0 ace spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });

        st.players[0].cash = 600.0;
        st.players[0].eco = 250.0;

        let mut act0 = Vec::new();
        let mut max_rebuilt_plantations = 0usize;
        let mut max_zombie_00_streak_ticks = 0usize;
        let mut cur_zombie_00_streak_ticks = 0usize;
        let mut bfb_zomg_sends_r20_25 = 0usize;
        let mut fc_moab_eco_suicide = false;
        let mut r26_freeze_streak_ticks = 0usize;
        let mut max_r26_freeze_streak_ticks = 0usize;
        let mut reached_r27 = false;

        for tick in 0..30000 {
            if st.is_done() {
                break;
            }
            if st.round >= 27 {
                reached_r27 = true;
                break;
            }
            // Keep P1 alive so the game reaches R27 naturally
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                let n_farms_before = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm).count();
                let eco_before = st.players[0].eco;
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);

                for a in &act0 {
                    if let Action::SendBloon { send_idx } = *a {
                        if st.round >= 20 && st.round <= 25
                            && (send_idx == bfb_idx || send_idx == fc_bfb_idx || send_idx == zomg_idx || send_idx == fc_zomg_idx)
                        {
                            bfb_zomg_sends_r20_25 += 1;
                        }
                        if st.round >= 22
                            && (send_idx == fc_moab_idx || send_idx == moab_idx)
                            && n_farms_before < 2
                            && eco_before + cfg.sends[send_idx].eco_delta < 150.0
                        {
                            fc_moab_eco_suicide = true;
                        }
                    }
                }

                // Track R26+ GZ freeze: sitting idle with >= $4,000 cash and <= 150 eco while holding 0 GZ
                let n_gz = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 4).count();
                if st.round >= 26 && st.players[0].cash >= 4_000.0 && st.players[0].eco <= 150.0 && n_gz == 0 && act0.is_empty() {
                    r26_freeze_streak_ticks += 6;
                    max_r26_freeze_streak_ticks = max_r26_freeze_streak_ticks.max(r26_freeze_streak_ticks);
                } else {
                    r26_freeze_streak_ticks = 0;
                }

                st.step(&act0, &[]);

                let n_plant = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                    .count();
                max_rebuilt_plantations = max_rebuilt_plantations.max(n_plant);

                // Detect zombie 0-0 farm sitting un-upgraded while having cash >= $1,600 (well above $400 1-0 upgrade!)
                let has_zombie_00 = st.players[0]
                    .towers
                    .iter()
                    .any(|t| t.kind == TowerKind::BananaFarm && t.path1 == 0 && t.path2 == 0);
                if has_zombie_00 && st.players[0].cash >= 1_600.0 {
                    cur_zombie_00_streak_ticks += 6;
                    max_zombie_00_streak_ticks = max_zombie_00_streak_ticks.max(cur_zombie_00_streak_ticks);
                } else {
                    cur_zombie_00_streak_ticks = 0;
                }
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(
            st.players[0].lives > 0 && reached_r27,
            "DfaReferenceBot must survive R18->R27 on battle_park after R18 SMFC farm liquidation! round={}, lives={}, cash={:.0}, eco={:.0}",
            st.round, st.players[0].lives, st.players[0].cash, st.players[0].eco
        );
        assert!(
            max_rebuilt_plantations >= 2,
            "DfaReferenceBot must rebuild 2x 2-0+ Plantations during R18-R22 calm windows! max_rebuilt_plantations={max_rebuilt_plantations}"
        );
        assert!(
            max_zombie_00_streak_ticks < 360,
            "DfaReferenceBot must NOT leave zombie 0-0 farms un-upgraded! max_zombie_00_streak_ticks={max_zombie_00_streak_ticks}"
        );
        assert!(
            bfb_zomg_sends_r20_25 >= 1,
            "DfaReferenceBot must send Bfb/fc_bfb/Zomg on R20-R25! bfb_zomg_sends_r20_25={bfb_zomg_sends_r20_25}"
        );
        assert!(
            !fc_moab_eco_suicide,
            "DfaReferenceBot must NOT drain eco below 150 via fc_moab/moab spam on R22+ with < 2 farms!"
        );
        assert!(
            max_r26_freeze_streak_ticks < 600,
            "DfaReferenceBot must NOT freeze on R26+ with >=$4k cash and <=150 eco! max_r26_freeze_streak_ticks={max_r26_freeze_streak_ticks}"
        );
    }

    #[test]
    fn dfa_reference_bot_scales_brfs_and_sends_zomg_vs_smfc_defender_on_battle_park() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb send exists");
        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb send exists");
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg send exists");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg send exists");
        let moab_idx = cfg.bot_sends.moab.expect("Moab send exists");
        let fc_moab_idx = cfg.bot_sends.fc_moab.expect("FastCooldownMoab send exists");
        let fc_cer_idx = cfg.bot_sends.fc_ceramic.expect("FastCooldownCeramic send exists");

        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[1].cash = 100_000.0;

        let mut bot0 = DfaReferenceBot::new();
        bot0.ensure_oracle_cache(&oracle);

        // P0: Authentic post-R18 SMFC liquidation board (2x 4-2 Jugg, 1x 2-4 SMFC on CD, 2x 2-3 Trip, 4x 2-0 fan darts, 1x 1-3 ODS, 0 Farms)
        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartTrip,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot0.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        st.players[0].towers[2].ability_cooldown = 25.0;
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot0.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("p0 ace spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });
        // Authentic post-R18 SMFC board retains 1x 2-0 Plantation alongside SMFC + ODS + 2x Jugg
        let farm_sp = bot0.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("p0 farm spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: farm_sp.0, y: farm_sp.1 }), ActionResult::Applied);
        let fid = st.players[0].towers.last().unwrap().id;
        for _ in 0..2 { let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }

        // P1: Heavy SMFC defender board (2x 2-4 SMFC + 8x 2-3 Trip Darts -> opp_has_moab_def == true!)
        for i in 0..10 {
            let sp = bot0.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart spot");
            assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st.players[1].towers.last().unwrap().id;
            if i < 2 {
                for p_i in [0, 0, 1, 1, 1, 1] {
                    assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }), ActionResult::Applied);
                }
            } else {
                for p_i in [0, 0, 1, 1, 1] {
                    assert_eq!(st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }), ActionResult::Applied);
                }
            }
        }

        st.players[0].cash = 600.0;
        st.players[0].eco = 250.0;
        st.players[1].cash = 25_000.0;

        let mut act0 = Vec::new();
        let mut max_republics = 0usize;
        let mut max_brfs = 0usize;
        let mut saw_brf_42 = false;
        let mut zomg_sends = 0usize;
        let mut bfb_sends = 0usize;
        let mut zero_eco_suicide = false;
        let mut r26_freeze_streak_ticks = 0usize;
        let mut max_r26_freeze_streak_ticks = 0usize;
        let mut reached_r31 = false;
        let mut sent_r19_poke = false;
        let mut sent_r21_poke = false;
        let mut sent_r23_poke = false;

        for tick in 0..64000 {
            if st.is_done() {
                break;
            }
            if st.round >= 31 {
                reached_r31 = true;
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                let n_brf_before = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 == 4)
                    .count();
                let n_rep_before = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 == 3)
                    .count();
                let eco_before = st.players[0].eco;

                // Periodic R19-R24 opponent pokes (MOAB + Ceramics on R19, fc_moab on R21, BFB on R23)
                // testing A1 SMFC-resell preference & Republic/BRF preservation under pressure!
                st.players[1].cash = st.players[1].cash.max(20_000.0);
                if st.round == 19 && !sent_r19_poke && st.round_elapsed_s >= 1.5 {
                    sent_r19_poke = true;
                    st.players[1].send_cooldowns[moab_idx] = 0.0;
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: moab_idx });
                    for _ in 0..2 {
                        st.players[1].send_cooldowns[fc_cer_idx] = 0.0;
                        let _ = st.apply_action(1, Action::SendBloon { send_idx: fc_cer_idx });
                    }
                }
                if st.round == 21 && !sent_r21_poke && st.round_elapsed_s >= 2.0 {
                    sent_r21_poke = true;
                    st.players[1].send_cooldowns[fc_moab_idx] = 0.0;
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: fc_moab_idx });
                }
                if st.round == 23 && !sent_r23_poke && st.round_elapsed_s >= 2.0 {
                    sent_r23_poke = true;
                    st.players[1].send_cooldowns[fc_bfb_idx] = 0.0;
                    let _ = st.apply_action(1, Action::SendBloon { send_idx: fc_bfb_idx });
                }

                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);

                for a in &act0 {
                    if let Action::SendBloon { send_idx } = *a {
                        if send_idx == zomg_idx || send_idx == fc_zomg_idx {
                            zomg_sends += 1;
                        }
                        if send_idx == bfb_idx || send_idx == fc_bfb_idx {
                            bfb_sends += 1;
                        }
                        if (send_idx == fc_bfb_idx || send_idx == bfb_idx)
                            && n_brf_before == 0
                            && n_rep_before < 2
                            && eco_before + cfg.sends[send_idx].eco_delta < 60.0
                        {
                            zero_eco_suicide = true;
                        }
                    }
                }

                let n_gz = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 4)
                    .count();
                if st.round >= 26 && st.players[0].cash >= 4_000.0 && st.players[0].eco <= 150.0 && n_gz == 0 && act0.is_empty() {
                    r26_freeze_streak_ticks += 6;
                    max_r26_freeze_streak_ticks = max_r26_freeze_streak_ticks.max(r26_freeze_streak_ticks);
                } else {
                    r26_freeze_streak_ticks = 0;
                }

                st.step(&act0, &[]);

                let n_rep_or_brf = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 3)
                    .count();
                let n_brf_now = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 == 4)
                    .count();
                if st.players[0]
                    .towers
                    .iter()
                    .any(|t| t.kind == TowerKind::BananaFarm && t.path1 == 4 && t.path2 >= 2)
                {
                    saw_brf_42 = true;
                }
                max_republics = max_republics.max(n_rep_or_brf);
                max_brfs = max_brfs.max(n_brf_now);
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(sent_r19_poke && sent_r21_poke && sent_r23_poke, "All periodic R19-R24 pokes must fire");
        assert!(
            st.players[0].lives > 0 && reached_r31,
            "DfaReferenceBot must survive R18->R31 vs SMFC defender + R19-R24 pokes on battle_park! round={}, lives={}, cash={:.0}, eco={:.0}",
            st.round, st.players[0].lives, st.players[0].cash, st.players[0].eco
        );
        assert!(
            max_republics >= 1,
            "DfaReferenceBot must scale Republic/BRF farms vs SMFC defender on battle_park! max_republics={max_republics}"
        );
        assert!(
            max_brfs >= 1 && saw_brf_42,
            "DfaReferenceBot must reach >= 1 4-2 BRF vs SMFC defender + pokes on battle_park! max_brfs={max_brfs}, saw_brf_42={saw_brf_42}"
        );
        assert!(
            zomg_sends >= 1 && bfb_sends >= 1,
            "DfaReferenceBot must send >= 1 ZOMG and >= 1 BFB vs SMFC defender on battle_park! zomg_sends={zomg_sends}, bfb_sends={bfb_sends}, max_brfs={max_brfs}, cash={:.0}, eco={:.0}",
            st.players[0].cash, st.players[0].eco
        );
        assert!(
            !zero_eco_suicide,
            "DfaReferenceBot must NEVER eco-suicide below 60 via fc_bfb/bfb without BRFs or >= 2 Republics!"
        );
        assert!(
            max_r26_freeze_streak_ticks < 600,
            "DfaReferenceBot must NOT freeze on R26+! max_r26_freeze_streak_ticks={max_r26_freeze_streak_ticks}"
        );
    }

    #[test]
    fn dfa_reference_bot_r26_calm_farm_recovery_and_zomg_priority_over_target_gz() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg send exists");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg send exists");

        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 26);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[0].bloon_boosts_left = 0;
        st.players[1].cash = 50_000.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        // P0: 2x 4-2 Jugg, 1x 2-4 SMFC (ready), 2x 2-3 Trip, 4x 2-0 fan darts, 1x 1-3 ODS, 0 Farms, 0 GZ!
        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartTrip,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });

        // P1: MOAB defender (1x 2-4 SMFC) -> opp_has_moab_def == true!
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart spot");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        // Case 1: Calm R26 with $18,000 cash, 0 farms, 0 GZ -> MUST fire ZOMG instead of buying proactive GZ!
        st.players[0].cash = 18_000.0;
        st.players[0].eco = 250.0;
        st.players[0].send_cooldowns[zomg_idx] = 0.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == zomg_idx || *send_idx == fc_zomg_idx)),
            "On calm R26 with $18k cash and 0 farms, DfaReferenceBot must prioritize firing ZOMG over target_gz! acts={acts:?}"
        );

        // Case 2: Calm R26 with $2,500 cash, 0 farms, vs MOAB defender -> MUST recover economy via Place BananaFarm!
        st.players[0].cash = 2_500.0;
        st.players[0].eco = 250.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::Place { kind: TowerKind::BananaFarm, .. })),
            "On calm R26 with $2.5k cash and 0 farms vs MOAB defender, DfaReferenceBot must place BananaFarm for recovery! acts={acts:?}"
        );
    }

    #[test]
    fn r13_all_out_punisher_bot_all_three_variants_and_r18_followup_map_agnostic() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let off_cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let off_map = Arc::new(OffsideMap::from_config_with_radii(
            &off_cfg.map,
            off_cfg.towers.dart_monkey.footprint_radius,
            off_cfg.towers.monkey_ace.footprint_radius,
            off_cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let off_oracle = build_v5_oracle_candidates_cached(&off_map, &off_cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let grouped_rbw_idx = off_cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows");
        let spaced_lead_idx = off_cfg.bot_sends.spaced_leads.expect("SpacedLeads");
        let grouped_zeb_idx = off_cfg.bot_sends.grouped_zebras.expect("GroupedZebras");
        let camo_regrow_rbw_idx = off_cfg.bot_sends.camo_regrow_rainbows.expect("CamoRegrowRainbows");
        let camo_lead_idx = off_cfg.bot_sends.camo_leads.expect("CamoLeads");
        let moab_idx = off_cfg.bot_sends.moab.expect("Moab");

        // Part 1: Verify all 3 variants appear deterministically across seeds and find one seed for each!
        let mut seed_for_variant: [Option<u64>; 3] = [None; 3];
        for seed in 0..64u64 {
            let b = R13AllOutPunisherBot::new_with_seed(seed);
            let v = b.variant as usize;
            assert!(v < 3);
            if seed_for_variant[v].is_none() {
                seed_for_variant[v] = Some(seed);
            }
        }
        for v in 0..3 {
            assert!(seed_for_variant[v].is_some(), "Variant {v} must be rolled across seeds 0..64");
        }

        // Part 2: Run all 3 variants on Offside vs a J=0 Trip-Dart defender -> verify each variant's exact
        // sends fire, kills the J=0 defender, AND keeps safe floor >= 1x 4-2 Jugg + 2x 2-3 Trips!
        for v in 0..3 {
            let seed = seed_for_variant[v].unwrap();
            let mut st = MatchState::new(off_cfg.clone(), off_map.clone());
            let mut punisher = R13AllOutPunisherBot::new_with_seed(seed);
            let mut helper = DfaReferenceBot::new();
            helper.ensure_oracle_cache(&off_oracle);
            let mut act0 = Vec::new();

            // Place J=0 Trip-Dart defender on P1 (2x 0-3 Trips + 1x 0-0 Dart -> NO Juggernaut!)
            st.players[1].cash = 5_000.0;
            for i in 0..2 {
                let role = if i == 0 { DfaRefRole::DartTrip } else { DfaRefRole::DartTripExit };
                let sp = helper.pick_spot(&st, 1, Some(&off_oracle), role).expect("p1 trip spot");
                assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
                let tid = st.players[1].towers.last().unwrap().id;
                for _ in 0..3 {
                    let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: 1 });
                }
            }
            st.players[1].cash = 650.0;

            let mut fired_bb = false;
            let mut rbw_cnt = 0usize;
            let mut lead_cnt = 0usize;
            let mut zeb_cnt = 0usize;
            let mut crb_cnt = 0usize;
            let mut cl_cnt = 0usize;
            let mut min_juggs_after_r13_start = usize::MAX;
            let mut min_trips_after_r13_start = usize::MAX;

            for tick in 0..12000 {
                if st.is_done() || st.round >= 16 {
                    break;
                }
                if tick % 6 == 0 {
                    punisher.decide_into_with_oracle(&st, 0, Some(&off_oracle), &mut act0);
                    if st.round >= 13 {
                        for a in &act0 {
                            match *a {
                                Action::BloonBoost => fired_bb = true,
                                Action::SendBloon { send_idx } if send_idx == grouped_rbw_idx => rbw_cnt += 1,
                                Action::SendBloon { send_idx } if send_idx == spaced_lead_idx => lead_cnt += 1,
                                Action::SendBloon { send_idx } if send_idx == grouped_zeb_idx => zeb_cnt += 1,
                                Action::SendBloon { send_idx } if send_idx == camo_regrow_rbw_idx => crb_cnt += 1,
                                Action::SendBloon { send_idx } if send_idx == camo_lead_idx => cl_cnt += 1,
                                _ => {}
                            }
                        }
                    }
                    st.step(&act0, &[]);
                    if st.round >= 13 {
                        let nj = st.players[0]
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                            .count();
                        let nt = st.players[0]
                            .towers
                            .iter()
                            .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3)
                            .count();
                        min_juggs_after_r13_start = min_juggs_after_r13_start.min(nj);
                        min_trips_after_r13_start = min_trips_after_r13_start.min(nt);
                    }
                } else {
                    st.step(&[], &[]);
                }
            }

            assert!(fired_bb, "Variant {v} must pop BloonBoost on R13/R14 all-out");
            match v {
                0 => assert!(rbw_cnt >= 3, "Variant 0 must send GroupedRainbows, got rbw={rbw_cnt}, lead={lead_cnt}"),
                1 => assert!(rbw_cnt >= 2 && (zeb_cnt >= 1 || st.winner == Some(Winner::Player0)), "Variant 1 must send Rainbows+Zebras, got rbw={rbw_cnt}, zeb={zeb_cnt}, lead={lead_cnt}"),
                _ => assert!(crb_cnt >= 1, "Variant 2 must send CamoRegrowRainbows, got crb={crb_cnt}, rbw={rbw_cnt}, cl={cl_cnt}"),
            }
            assert_eq!(
                st.winner,
                Some(Winner::Player0),
                "Variant {v} must kill J=0 Trip-Dart defender on Offside! winner={:?}, round={}, p1_lives={}, rbw={rbw_cnt}, crb={crb_cnt}, zeb={zeb_cnt}, lead={lead_cnt}, cl={cl_cnt}",
                st.winner, st.round, st.players[1].lives
            );
            assert!(
                min_juggs_after_r13_start >= 1 && min_trips_after_r13_start >= 2,
                "Variant {v} must NEVER sell below safe defense floor (1 Jugg + 2 Trips)! min_juggs={min_juggs_after_r13_start}, min_trips={min_trips_after_r13_start}"
            );
        }

        // Part 3: Map-agnostic Battle Park full R1 -> R20 test vs fortified P1 defender:
        // verifies R13 all-out fires cleanly, rebuilds on R15-R17, and launches R18 Boosted MOAB + >= 3 Rainbows!
        let mut bp_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let bp_cfg = Arc::new(bp_cfg_raw);
        let bp_map = Arc::new(OffsideMap::from_config_with_radii(
            &bp_cfg.map,
            bp_cfg.towers.dart_monkey.footprint_radius,
            bp_cfg.towers.monkey_ace.footprint_radius,
            bp_cfg.towers.banana_farm.footprint_radius,
        ));
        let bp_oracle = build_v5_oracle_candidates_cached(&bp_map, &bp_cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st_bp = MatchState::new(bp_cfg.clone(), bp_map.clone());
        let mut punisher_bp = R13AllOutPunisherBot::new_with_seed(seed_for_variant[0].unwrap());
        let mut defender_bp = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let mut r13_rbws_bp = 0usize;
        let mut r13_leads_bp = 0usize;
        let mut r18_bb_bp = false;
        let mut r18_moabs_bp = 0usize;
        let mut r18_rbws_bp = 0usize;
        let mut min_juggs_r13_r19 = usize::MAX;
        let mut min_trips_r13_r19 = usize::MAX;

        for tick in 0..24000 {
            if st_bp.is_done() || st_bp.round >= 20 {
                break;
            }
            // Fortify P1 lives so the match cleanly reaches R18 follow-up & R20 LateMacro handoff
            st_bp.players[1].lives = st_bp.players[1].lives.max(5000);
            if tick % 6 == 0 {
                punisher_bp.decide_into_with_oracle(&st_bp, 0, Some(&bp_oracle), &mut act0);
                defender_bp.decide_into_with_oracle(&st_bp, 1, Some(&bp_oracle), &mut act1);
                // Keep P1 purely defensive in this test so we isolate P0's R13 + R18 offensive phases cleanly
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                for a in &act0 {
                    match *a {
                        Action::BloonBoost if st_bp.round >= 18 => r18_bb_bp = true,
                        Action::SendBloon { send_idx } if st_bp.round >= 13 && st_bp.round <= 15 && send_idx == grouped_rbw_idx => {
                            r13_rbws_bp += 1;
                        }
                        Action::SendBloon { send_idx } if st_bp.round >= 13 && st_bp.round <= 15 && send_idx == spaced_lead_idx => {
                            r13_leads_bp += 1;
                        }
                        Action::SendBloon { send_idx } if st_bp.round >= 18 && send_idx == moab_idx => {
                            r18_moabs_bp += 1;
                        }
                        Action::SendBloon { send_idx } if st_bp.round >= 18 && send_idx == grouped_rbw_idx => {
                            r18_rbws_bp += 1;
                        }
                        _ => {}
                    }
                }

                st_bp.step(&act0, &act1);
                if st_bp.round >= 13 && st_bp.round < 20 {
                    let nj = st_bp.players[0]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                        .count();
                    let nt = st_bp.players[0]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && (t.path2 == 3 || t.path2 == 4))
                        .count();
                    min_juggs_r13_r19 = min_juggs_r13_r19.min(nj);
                    min_trips_r13_r19 = min_trips_r13_r19.min(nt);
                }
            } else {
                st_bp.step(&[], &[]);
            }
        }

        assert!(
            st_bp.players[0].lives > 0 && st_bp.round >= 20,
            "R13AllOutPunisherBot must survive R1->R20 on battle_park! lives={}, round={}",
            st_bp.players[0].lives, st_bp.round
        );
        assert!(
            r13_rbws_bp >= 8 && r13_leads_bp >= 2,
            "R13AllOutPunisherBot Variant 0 must fire >= 8 GroupedRainbows + >= 2 SpacedLeads on battle_park! rbw={r13_rbws_bp}, leads={r13_leads_bp}"
        );
        assert!(
            r18_bb_bp && r18_moabs_bp >= 1 && r18_rbws_bp >= 3,
            "R13AllOutPunisherBot must fire R18 Bloon-Boosted MOAB + >= 3 Rainbows on battle_park! bb={r18_bb_bp}, moabs={r18_moabs_bp}, rbws={r18_rbws_bp}"
        );
        assert!(
            min_juggs_r13_r19 >= 1 && min_trips_r13_r19 >= 2,
            "R13AllOutPunisherBot must preserve safe defense floor through R13-R19 on battle_park! min_juggs={min_juggs_r13_r19}, min_trips={min_trips_r13_r19}"
        );
    }

    #[test]
    fn dfa_reference_bot_offside_h6_survives_r11_zebras_r13_bb_rainbows_leads_and_r14_wave2_with_plantation() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let grouped_zeb_idx = cfg.bot_sends.grouped_zebras.expect("GroupedZebras");
        let grouped_rbw_idx = cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows");
        let spaced_lead_idx = cfg.bot_sends.spaced_leads.expect("SpacedLeads");

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let mut r11_zebs_left = 6usize;
        let mut r11_started = false;
        let mut r13_started = false;
        let mut r13_rbws_left = 10usize;
        let mut r13_leads_left = 8usize;
        let mut r14_started = false;
        let mut r14_rbws_left = 4usize;
        let mut r14_leads_left = 4usize;

        let mut tb_left_at_r13_start = 0u8;
        let mut tb_cd_at_r13_start = 99.0_f32;
        let mut saw_ods_r13_14 = false;
        let mut min_plantations_r13_14 = usize::MAX;

        for tick in 0..11000 {
            if st.is_done() || st.round >= 15 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                // Keep P1 purely defensive outside our scripted R11 / R13 / R14 rush script
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                // R11.2: 6x GroupedZebras (unboosted TB-bait check)
                if st.round == 11 && !r11_started && st.round_elapsed_s >= 0.5 {
                    r11_started = true;
                }
                if r11_started && r11_zebs_left > 0 && st.players[1].send_cooldowns[grouped_zeb_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: grouped_zeb_idx }) == ActionResult::Applied {
                        r11_zebs_left -= 1;
                    }
                }

                // R13.0: BloonBoost + 10x GroupedRainbows + 8x SpacedLeads
                if st.round == 13 && !r13_started {
                    r13_started = true;
                    tb_left_at_r13_start = st.players[0].tower_boosts_left;
                    tb_cd_at_r13_start = st.players[0].tower_boost_cooldown_s;
                    st.players[1].cash += 12_000.0;
                    st.players[1].bloon_boost_cooldown_s = 0.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if r13_started && (r13_rbws_left > 0 || r13_leads_left > 0) {
                    st.players[1].cash = st.players[1].cash.max(3000.0);
                    if r13_rbws_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                        if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                            r13_rbws_left -= 1;
                        }
                    }
                    if r13_rbws_left <= 7 && r13_leads_left > 0 && st.players[1].send_cooldowns[spaced_lead_idx] <= 0.0 {
                        if st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx }) == ActionResult::Applied {
                            r13_leads_left -= 1;
                        }
                    }
                }

                // R14.2: Wave 2 follow-up (4x GroupedRainbows + 4x SpacedLeads)
                if st.round == 14 && !r14_started && st.round_elapsed_s >= 0.5 {
                    r14_started = true;
                }
                if r14_started && (r14_rbws_left > 0 || r14_leads_left > 0) {
                    st.players[1].cash = st.players[1].cash.max(3000.0);
                    if r14_rbws_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                        if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                            r14_rbws_left -= 1;
                        }
                    }
                    if r14_leads_left > 0 && st.players[1].send_cooldowns[spaced_lead_idx] <= 0.0 {
                        if st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx }) == ActionResult::Applied {
                            r14_leads_left -= 1;
                        }
                    }
                }

                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }

            if st.round >= 13 && st.round <= 14 {
                let n_ods = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 3)
                    .count();
                if n_ods >= 1 {
                    saw_ods_r13_14 = true;
                }
                let n_plant = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                    .count();
                min_plantations_r13_14 = min_plantations_r13_14.min(n_plant);
            }
        }

        assert_eq!(r11_zebs_left, 0, "All 6 R11 Zebras must send");
        assert_eq!((r13_rbws_left, r13_leads_left), (0, 0), "All R13 BB Rainbows + Leads must send");
        assert_eq!((r14_rbws_left, r14_leads_left), (0, 0), "All R14 Wave-2 sends must send");
        assert!(
            tb_left_at_r13_start >= cfg.towers.boosts.starting_tower_boosts && tb_cd_at_r13_start <= 0.0,
            "DfaReferenceBot must NOT burn TB on R11 6x Zebras! tb_left={tb_left_at_r13_start}, tb_cd={tb_cd_at_r13_start:.2}, lives={}, end_rnd={}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(
            saw_ods_r13_14,
            "DfaReferenceBot H6 must prioritize 1-3 ODS on Offside by R13-R14! lives={}, rnd={}, cash={:.0}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.players[0].cash,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(
            st.players[0].lives > 0 && st.round >= 15,
            "DfaReferenceBot H6 must survive R11 6x Zebras -> R13 BB 10x Rainbows + 8x Leads -> R14 Wave 2 on Offside! lives={}, round={}",
            st.players[0].lives,
            st.round
        );
        let end_plantations = st.players[0]
            .towers
            .iter()
            .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
            .count();
        assert!(
            end_plantations >= 1 && min_plantations_r13_14 >= 1,
            "DfaReferenceBot H6 must hold with >= 1 2-0+ Plantation intact! end_plantations={end_plantations}, min_r13_14={min_plantations_r13_14}"
        );
    }

    #[test]
    fn dfa_reference_bot_r20_calm_farm_rebuild_precedes_support_darts_and_ods() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg_raw);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 20);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 25_000.0;
        st.players[1].cash = 25_000.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        // P0 post-R19 SMFC board: 2x 4-2 Jugg, 1x 2-4 SMFC (on CD), 1x 2-3 Trip, 2x 0-0 fan darts (n_non_jugg_darts=4), 0 Aces, 0 Farms
        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        st.players[0].towers[2].ability_cooldown = 40.0;
        st.players[0].towers[2].smfc_remaining_s = 0.0;
        for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[3], path: p_i }); }

        // P1: SMFC defender so opp_has_moab_def == true
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        st.players[0].cash = 1_100.0;
        st.players[0].eco = 250.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::Place { kind: TowerKind::BananaFarm, .. })),
            "R20 calm farm rebuild must place BananaFarm ahead of support darts/ODS/upgrades! acts={acts:?}"
        );

        // Run R20 -> R24 calm -> must reach >= 2 2-0+ Plantations without spending on non-emergency ODS/support dart upgrades first!
        let mut max_plants = 0usize;
        let mut aces_before_2plants = 0usize;
        for tick in 0..11000 {
            if st.is_done() || st.round >= 25 || max_plants >= 2 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
                st.step(&acts, &[]);
                let np = st.players[0]
                    .towers
                    .iter()
                    .filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 2)
                    .count();
                if max_plants < 2 && np < 2 {
                    aces_before_2plants = aces_before_2plants.max(
                        st.players[0].towers.iter().filter(|t| t.kind == TowerKind::MonkeyAce).count(),
                    );
                }
                max_plants = max_plants.max(np);
            } else {
                st.step(&[], &[]);
            }
        }
        assert!(
            max_plants >= 2,
            "R20 calm farm rebuild must reach >= 2 2-0+ Plantations, got {max_plants} (round={}, lives={}, cash={:.0}, towers={:?})",
            st.round,
            st.players[0].lives,
            st.players[0].cash,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert_eq!(aces_before_2plants, 0, "Must not buy non-emergency ODS Ace before 2x 2-0 Plantations");
    }

    #[test]
    fn dfa_reference_bot_scales_two_republics_before_saving_for_brf1() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg_raw);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        // (a) Single-tick R21: 1x 3-0 Republic + 1x 2-0 Plantation, $3,500 cash vs SMFC defender -> MUST upgrade 2nd Republic!
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 21);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[1].cash = 25_000.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });

        // Place Farm #1 (3-0 Republic) & Farm #2 (2-0 Plantation)
        let f1_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("f1");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f1_sp.0, y: f1_sp.1 }), ActionResult::Applied);
        let f1_id = st.players[0].towers.last().unwrap().id;
        for _ in 0..3 { let _ = st.apply_action(0, Action::Upgrade { tower_id: f1_id, path: 0 }); }

        let f2_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("f2");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f2_sp.0, y: f2_sp.1 }), ActionResult::Applied);
        let f2_id = st.players[0].towers.last().unwrap().id;
        for _ in 0..2 { let _ = st.apply_action(0, Action::Upgrade { tower_id: f2_id, path: 0 }); }

        // P1: SMFC defender
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        st.players[0].cash = 3_500.0;
        st.players[0].eco = 250.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.contains(&Action::Upgrade { tower_id: f2_id, path: 0 }),
            "With 1x 3-0 Republic + 1x 2-0 Plantation and $3.5k on R21, DfaRef MUST upgrade 2nd Republic instead of idle-holding! acts={acts:?}"
        );

        // (b) Full R18 -> R31 battle_park sim starting with 0 farms vs SMFC defender -> must build >=2 Republics, 4-2 BRF, and send BFB & ZOMG!
        let mut st2 = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st2.pregame_remaining_s = 0.0;
        st2.players[0].towers.clear();
        st2.players[1].towers.clear();
        st2.players[0].cash = 50_000.0;
        st2.players[1].cash = 25_000.0;
        let mut dids2 = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st2, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(st2.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids2.push(st2.players[0].towers.last().unwrap().id);
        }
        for &id in &dids2[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st2.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st2.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st2.apply_action(0, Action::Upgrade { tower_id: dids2[2], path: p_i }); }
        for &id in &dids2[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st2.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids2[5..9] {
            for p_i in [0, 0] { let _ = st2.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp2 = bot.pick_spot(&st2, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace2");
        assert_eq!(st2.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp2.0, y: ace_sp2.1 }), ActionResult::Applied);
        let aid2 = st2.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st2.apply_action(0, Action::Upgrade { tower_id: aid2, path: p_i }); }
        let _ = st2.apply_action(0, Action::SetAcePath { tower_id: aid2, path: AceFlightPath::FigureEight });
        let p1_sp2 = bot.pick_spot(&st2, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart");
        assert_eq!(st2.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp2.0, y: p1_sp2.1 }), ActionResult::Applied);
        let p1_id2 = st2.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st2.apply_action(1, Action::Upgrade { tower_id: p1_id2, path: p_i }); }
        st2.players[0].cash = 1_500.0;
        st2.players[0].eco = 350.0;

        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb");
        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb");
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg");

        let mut max_reps = 0usize;
        let mut max_brfs = 0usize;
        let mut saw_brf_42 = false;
        let mut bfb_sends = 0usize;
        let mut zomg_sends = 0usize;

        for tick in 0..24000 {
            if st2.is_done() || st2.round >= 32 {
                break;
            }
            st2.players[1].lives = st2.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot.decide_into_with_oracle(&st2, 0, Some(&oracle), &mut acts);
                for a in &acts {
                    if let Action::SendBloon { send_idx } = *a {
                        if send_idx == bfb_idx || send_idx == fc_bfb_idx {
                            bfb_sends += 1;
                        } else if send_idx == zomg_idx || send_idx == fc_zomg_idx {
                            zomg_sends += 1;
                        }
                    }
                }
                st2.step(&acts, &[]);
                let reps = st2.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 3).count();
                let brfs = st2.players[0].towers.iter().filter(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 4).count();
                if st2.players[0].towers.iter().any(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 4 && t.path2 >= 2) {
                    saw_brf_42 = true;
                }
                max_reps = max_reps.max(reps);
                max_brfs = max_brfs.max(brfs);
            } else {
                st2.step(&[], &[]);
            }
        }

        assert!(
            st2.players[0].lives > 0 && st2.round >= 26,
            "DfaRef must survive R18->R26+ from 0 farms without R26+ never-GZ starvation! lives={}, round={}",
            st2.players[0].lives,
            st2.round
        );
        assert!(max_reps >= 2, "Must scale >= 2 Republics before BRF #1, got max_reps={max_reps}");
        assert!(
            max_brfs >= 1 && saw_brf_42,
            "Must complete 4-2 BRF, got max_brfs={max_brfs}, saw_brf_42={saw_brf_42}, max_reps={max_reps}, bfb={bfb_sends}, zomg={zomg_sends}, end_rnd={}, cash={:.0}, eco={:.0}, towers={:?}",
            st2.round,
            st2.players[0].cash,
            st2.players[0].eco,
            st2.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(zomg_sends >= 1, "Must send >= 1 ZOMG once BRF is online, got zomg_sends={zomg_sends}");
        assert!(
            bfb_sends >= 1,
            "Must send >= 1 BFB/FC-BFB in R22-R30 closing, got bfb_sends={bfb_sends}, zomg_sends={zomg_sends}, max_brfs={max_brfs}, end_rnd={}, cash={:.0}, eco={:.0}, opp_bloons={}",
            st2.round,
            st2.players[0].cash,
            st2.players[0].eco,
            st2.players[1].bloons.iter().filter(|b| b.is_sent).count()
        );
    }

    #[test]
    fn dfa_reference_bot_r26_never_deadlocks_target_gz_or_priority5_bfb() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg_raw);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb");
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 26);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[1].cash = 25_000.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let ods_id = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: ods_id, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: ods_id, path: AceFlightPath::FigureEight });

        // P1: SMFC defender
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        // (a) R26, 0 farms, 0 BRFs, 0 GZ, 1x 1-3 ODS, $5,500 cash, 250 eco, fc_bfb ready:
        // Must NOT zero-farm eco-suicide on fc_bfb vs MOAB defender!
        st.players[0].cash = 5_500.0;
        st.players[0].eco = 250.0;
        st.players[0].send_cooldowns[fc_bfb_idx] = 0.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.contains(&Action::SendBloon { send_idx: fc_bfb_idx }),
            "On R26 with 0 farms vs MOAB defender, DfaRef must NOT fire fc_bfb! acts={acts:?}"
        );

        // (b) R26, $17,500 cash (GZ = $17,000), 250 eco, fc_bfb & ZOMGs on CD -> MUST upgrade ODS -> Ground Zero (target_gz == 1)!
        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg");
        st.players[0].cash = 17_500.0;
        st.players[0].eco = 250.0;
        st.players[0].send_cooldowns[fc_bfb_idx] = 5.0;
        st.players[0].send_cooldowns[zomg_idx] = 5.0;
        st.players[0].send_cooldowns[fc_zomg_idx] = 5.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.contains(&Action::Upgrade { tower_id: ods_id, path: 1 }),
            "On R26 with $17.5k and 0 GZ, target_gz must be 1 and immediately upgrade ODS -> GZ! acts={acts:?}"
        );

        // (c) R26 with 1x 3-0 Republic (0 BRFs, 0 GZ), $5,500 cash, 250 eco, fc_bfb ready -> Priority 5 IS unlocked and fires fc_bfb!
        st.players[0].cash = 10_000.0;
        let f_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("farm spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
        let fid = st.players[0].towers.last().unwrap().id;
        for _ in 0..3 { let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
        st.players[0].cash = 5_500.0;
        st.players[0].eco = 250.0;
        st.players[0].send_cooldowns[fc_bfb_idx] = 0.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.contains(&Action::SendBloon { send_idx: fc_bfb_idx }),
            "On R26 with 1x 3-0 Republic, $5.5k, 250 eco and fc_bfb ready, Priority 5 must be unlocked and send fc_bfb! acts={acts:?}"
        );
    }

    #[test]
    fn dfa_reference_bot_zomg_never_zero_ecos_without_brf_or_two_republics() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut bp_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        bp_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/battle_park.toml"))
            .expect("load battle_park map config");
        let cfg = Arc::new(bp_cfg_raw);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let zomg_idx = cfg.bot_sends.zomg.expect("Zomg");
        let fc_zomg_idx = cfg.bot_sends.fc_zomg.expect("FastCooldownZomg");
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 26);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 50_000.0;
        st.players[1].cash = 25_000.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        let roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        for &id in &dids[5..9] {
            for p_i in [0, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let gz_id = st.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: gz_id, path: p_i }); }
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: gz_id, path: AceFlightPath::FigureEight });

        // P1: SMFC defender
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 dart");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        // 0 Farms, $9,500 cash, 250 eco -> MUST NOT send ZOMG / FC-ZOMG (would wipe eco to 0.0!)
        st.players[0].cash = 9_500.0;
        st.players[0].eco = 250.0;
        st.players[0].send_cooldowns[zomg_idx] = 0.0;
        st.players[0].send_cooldowns[fc_zomg_idx] = 0.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == zomg_idx || *send_idx == fc_zomg_idx)),
            "Without BRF / 2x Republic / >=850 eco, DfaRef must NOT fire -600 eco ZOMG at $9.5k! acts={acts:?}"
        );

        // Add 1x 4-2 BRF at the exact same $9,500 cash & 250 eco -> MUST fire ZOMG immediately!
        st.players[0].cash = 40_000.0;
        let f_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("brf spot");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
        let fid = st.players[0].towers.last().unwrap().id;
        for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: p_i }); }
        st.players[0].cash = 9_500.0;
        st.players[0].eco = 250.0;
        bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == zomg_idx)),
            "With 1x 4-2 BRF and $9.5k cash on R26, DfaRef MUST immediately fire ZOMG! acts={acts:?}"
        );
    }

    #[test]
    fn r13_all_out_punisher_bot_survives_offside_r13_counter_rush_and_fires_v2() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let grouped_rbw_idx = cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows");
        let camo_regrow_rbw_idx = cfg.bot_sends.camo_regrow_rainbows.expect("CamoRegrowRainbows");

        // Find a deterministic V2 seed (trigger_round == 14)
        let v2_seed = (0..64u64)
            .find(|&s| R13AllOutPunisherBot::new_with_seed(s).variant == 2)
            .expect("find V2 seed");

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut punisher = R13AllOutPunisherBot::new_with_seed(v2_seed);
        let mut p1_helper = DfaReferenceBot::new();
        p1_helper.ensure_oracle_cache(&oracle);
        // Place realistic defending board on P1 (1x 4-2 Jugg + 2x 2-3 Trips + 1x 2-0 Plantation) so P0 doesn't
        // see an AFK 0-tower P1 and waste R13 BloonBoost in DfaRef Priority 2d before V2 fires on R14!
        st.players[1].cash = 20_000.0;
        for (i, role) in [DfaRefRole::DartJugg, DfaRefRole::DartTrip, DfaRefRole::DartTripExit].iter().enumerate() {
            let sp = p1_helper.pick_spot(&st, 1, Some(&oracle), *role).expect("p1 dart");
            assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st.players[1].towers.last().unwrap().id;
            if i == 0 {
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }); }
            } else {
                for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }); }
            }
        }
        let p1_fsp = p1_helper.pick_spot(&st, 1, Some(&oracle), DfaRefRole::FarmPack).expect("p1 farm");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::BananaFarm, x: p1_fsp.0, y: p1_fsp.1 }), ActionResult::Applied);
        let p1_fid = st.players[1].towers.last().unwrap().id;
        for _ in 0..2 { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_fid, path: 0 }); }
        st.players[1].cash = 650.0;
        let mut act0 = Vec::new();

        let mut counter_rush_started = false;
        let mut counter_rbws_left = 8usize;
        let mut v2_bb_fired = false;
        let mut v2_crb_sent = 0usize;
        let mut min_juggs_r13_plus = usize::MAX;

        for tick in 0..12000 {
            if st.is_done() || st.round >= 16 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                punisher.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                if st.round >= 14 {
                    for a in &act0 {
                        match *a {
                            Action::BloonBoost => v2_bb_fired = true,
                            Action::SendBloon { send_idx } if send_idx == camo_regrow_rbw_idx => v2_crb_sent += 1,
                            _ => {}
                        }
                    }
                }
                // Scripted P1 fires R13.0 BloonBoost + 8x GroupedRainbows counter-all-out
                if st.round == 13 && !counter_rush_started {
                    counter_rush_started = true;
                    st.players[1].cash += 8_000.0;
                    st.players[1].bloon_boost_cooldown_s = 0.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if counter_rush_started && counter_rbws_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                        counter_rbws_left -= 1;
                    }
                }

                st.step(&act0, &[]);
                if st.round >= 13 {
                    let nj = st.players[0]
                        .towers
                        .iter()
                        .filter(|t| t.kind == TowerKind::DartMonkey && t.path1 >= 4)
                        .count();
                    min_juggs_r13_plus = min_juggs_r13_plus.min(nj);
                }
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(counter_rush_started && counter_rbws_left == 0, "P1 must send all 8 R13.0 BB Rainbows");
        assert!(
            st.players[0].lives > 0,
            "R13AllOutPunisherBot V2 must survive P1's R13.0 BB 8x Rainbows counter-rush on Offside! lives={}, round={}, elapsed={:.2}, cash={:.0}, tb_left={}, v2_bb={v2_bb_fired}, v2_crb={v2_crb_sent}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.round_elapsed_s,
            st.players[0].cash,
            st.players[0].tower_boosts_left,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(
            min_juggs_r13_plus >= 1,
            "R13AllOutPunisherBot must NEVER sell Juggernaut! min_juggs={min_juggs_r13_plus}"
        );
        assert!(
            v2_bb_fired && v2_crb_sent >= 1,
            "R13AllOutPunisherBot V2 must STILL fire BloonBoost + CamoRegrowRainbows on R14! bb={v2_bb_fired}, crb={v2_crb_sent}, cash={:.0}, rnd={}, towers={:?}",
            st.players[0].cash,
            st.round,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2, t.smfc_remaining_s > 0.0, t.ability_cooldown > 0.0)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dfa_reference_bot_offside_survives_r8_r9_spaced_whites_and_keeps_tb_ready_for_r13() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let spaced_whites_idx = cfg.send_index_by_name("SpacedWhites").expect("SpacedWhites");
        let grouped_zeb_idx = cfg.bot_sends.grouped_zebras.expect("GroupedZebras");

        // (a) Continuous R8-R9 SpacedWhites (10/rnd) on Offside (with and without R9 BloonBoost):
        // DfaReferenceBot must build 3rd Trip Dart, survive cleanly through R11+, and NEVER die at R9-R10 with TB=3 untouched!
        for boost_r9 in [false, true] {
            let mut st = MatchState::new(cfg.clone(), map.clone());
            let mut bot0 = DfaReferenceBot::new();
            let mut bot1 = DfaReferenceBot::new();
            let mut act0 = Vec::new();
            let mut act1 = Vec::new();

            let mut r8_whites_left = 10usize;
            let mut r9_whites_left = 10usize;
            let mut r9_boosted = false;

            for tick in 0..9000 {
                if st.is_done() || st.round >= 11 {
                    break;
                }
                st.players[1].lives = st.players[1].lives.max(5000);
                if tick % 6 == 0 {
                    bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                    bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                    act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                    if st.round == 8 && r8_whites_left > 0 && st.players[1].send_cooldowns[spaced_whites_idx] <= 0.0 {
                        st.players[1].cash = st.players[1].cash.max(2000.0);
                        if st.apply_action(1, Action::SendBloon { send_idx: spaced_whites_idx }) == ActionResult::Applied {
                            r8_whites_left -= 1;
                        }
                    }
                    if st.round == 9 && boost_r9 && !r9_boosted {
                        r9_boosted = true;
                        st.players[1].bloon_boost_cooldown_s = 0.0;
                        let _ = st.apply_action(1, Action::BloonBoost);
                    }
                    if st.round == 9 && r9_whites_left > 0 && st.players[1].send_cooldowns[spaced_whites_idx] <= 0.0 {
                        st.players[1].cash = st.players[1].cash.max(2000.0);
                        if st.apply_action(1, Action::SendBloon { send_idx: spaced_whites_idx }) == ActionResult::Applied {
                            r9_whites_left -= 1;
                        }
                    }

                    st.step(&act0, &act1);
                } else {
                    st.step(&[], &[]);
                }
            }

            assert!(
                r8_whites_left <= 2 && r9_whites_left <= 2,
                "Most R8-R9 SpacedWhites must send within round duration! boost_r9={boost_r9}, r8_left={r8_whites_left}, r9_left={r9_whites_left}"
            );
            assert!(
                st.players[0].lives > 0 && st.round >= 11,
                "DfaReferenceBot must survive continuous R8-R9 SpacedWhites (boost_r9={boost_r9}) on Offside without dying at R9-R10! lives={}, round={}, tb_left={}, towers={:?}",
                st.players[0].lives,
                st.round,
                st.players[0].tower_boosts_left,
                st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
            );
            let n_trips = st.players[0]
                .towers
                .iter()
                .filter(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 3)
                .count();
            assert!(
                n_trips >= 3,
                "DfaReferenceBot must proactively build 3rd Trip Dart against R8-R9 SpacedWhites on Offside! boost_r9={boost_r9}, n_trips={n_trips}"
            );
        }

        // (b) R11 6x GroupedZebras on Offside -> anti-TB-bait must remain 100% intact, keeping TB=3 ready for R13.0!
        let mut st_r11 = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();
        let mut r11_zebs_left = 6usize;
        let mut r11_started = false;
        let mut tb_left_at_r13 = 0u8;
        let mut tb_cd_at_r13 = 99.0_f32;

        for tick in 0..10000 {
            if st_r11.is_done() || st_r11.round >= 13 {
                tb_left_at_r13 = st_r11.players[0].tower_boosts_left;
                tb_cd_at_r13 = st_r11.players[0].tower_boost_cooldown_s;
                break;
            }
            st_r11.players[1].lives = st_r11.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st_r11, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st_r11, 1, Some(&oracle), &mut act1);
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));
                if st_r11.round == 11 && !r11_started && st_r11.round_elapsed_s >= 0.5 {
                    r11_started = true;
                }
                if r11_started && r11_zebs_left > 0 && st_r11.players[1].send_cooldowns[grouped_zeb_idx] <= 0.0 {
                    st_r11.players[1].cash = st_r11.players[1].cash.max(2000.0);
                    if st_r11.apply_action(1, Action::SendBloon { send_idx: grouped_zeb_idx }) == ActionResult::Applied {
                        r11_zebs_left -= 1;
                    }
                }
                st_r11.step(&act0, &act1);
            } else {
                st_r11.step(&[], &[]);
            }
        }
        assert_eq!(r11_zebs_left, 0, "All 6 R11 Zebras must send");
        assert!(
            st_r11.players[0].lives > 0 && st_r11.round >= 13,
            "DfaReferenceBot must survive R11 6x Zebras to R13.0! lives={}, round={}",
            st_r11.players[0].lives,
            st_r11.round
        );
        assert!(
            tb_left_at_r13 >= cfg.towers.boosts.starting_tower_boosts && tb_cd_at_r13 <= 0.0,
            "R11 6x Zebras must NOT bait TB — TB=3 must be ready for R13.0! tb_left={tb_left_at_r13}, tb_cd={tb_cd_at_r13:.2}, lives={}",
            st_r11.players[0].lives
        );
    }

    #[test]
    fn dfa_reference_bot_no_r16_zombie_third_farm_and_no_r26_zero_farm_fc_bfb_suicide() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        // (a) R16-R18 with 2x 2-0 Plantations and $1,200 cash -> must NOT drop a zombie 3rd 0-0 Farm!
        for test_rnd in [16u32, 17, 18] {
            let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), test_rnd);
            st.pregame_remaining_s = 0.0;
            st.players[0].towers.clear();
            st.players[1].towers.clear();
            st.players[0].cash = 50_000.0;
            let roles = [
                DfaRefRole::DartJugg,
                DfaRefRole::DartJuggExit,
                DfaRefRole::DartTrip,
                DfaRefRole::DartTripExit,
                DfaRefRole::DartTrip,
            ];
            for (i, role) in roles.iter().enumerate() {
                let sp = bot.pick_spot(&st, 0, Some(&oracle), *role).expect("dart spot");
                assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
                let tid = st.players[0].towers.last().unwrap().id;
                if i < 2 {
                    for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                } else {
                    for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                }
            }
            let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace spot");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
            let aid = st.players[0].towers.last().unwrap().id;
            for p_i in [1, 1, 1, 0] { let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: p_i }); }
            let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });
            for _ in 0..2 {
                let f_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("farm spot");
                assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
                let fid = st.players[0].towers.last().unwrap().id;
                for _ in 0..2 { let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
            }
            st.players[0].cash = 1_200.0;
            st.players[0].eco = 300.0;
            let mut acts = Vec::new();
            bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
            assert!(
                !acts.iter().any(|a| matches!(a, Action::Place { kind: TowerKind::BananaFarm, .. })),
                "On R{test_rnd} with 2x 2-0 Plantations and $1.2k cash, DfaRef must NOT drop a zombie 3rd 0-0 Farm! acts={acts:?}"
            );
        }

        // (b) R26 with 0 farms, $5,500 cash, 250 eco vs MOAB defender -> must NOT zero-eco on fc_bfb!
        let fc_bfb_idx = cfg.bot_sends.fc_bfb.expect("FastCooldownBfb");
        let bfb_idx = cfg.bot_sends.bfb.expect("Bfb");
        let mut st26 = MatchState::new_at_round(cfg.clone(), map.clone(), 26);
        st26.pregame_remaining_s = 0.0;
        st26.players[0].towers.clear();
        st26.players[1].towers.clear();
        st26.players[0].cash = 80_000.0;
        st26.players[1].cash = 30_000.0;
        let roles26 = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        for (i, role) in roles26.iter().enumerate() {
            let sp = bot.pick_spot(&st26, 0, Some(&oracle), *role).expect("p0 dart");
            assert_eq!(st26.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st26.players[0].towers.last().unwrap().id;
            if i < 2 {
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = st26.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
            } else if i == 2 {
                for p_i in [0, 0, 1, 1, 1, 1] { let _ = st26.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
            } else if i < 5 {
                for p_i in [0, 0, 1, 1, 1] { let _ = st26.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
            } else {
                for p_i in [0, 0] { let _ = st26.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
            }
        }
        let ace_sp26 = bot.pick_spot(&st26, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace26");
        assert_eq!(st26.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp26.0, y: ace_sp26.1 }), ActionResult::Applied);
        let aid26 = st26.players[0].towers.last().unwrap().id;
        for p_i in [1, 1, 1, 1, 0] { let _ = st26.apply_action(0, Action::Upgrade { tower_id: aid26, path: p_i }); }
        let p1_sp = bot.pick_spot(&st26, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 smfc");
        assert_eq!(st26.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st26.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st26.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }

        st26.players[0].cash = 5_500.0;
        st26.players[0].eco = 250.0;
        st26.players[0].send_cooldowns[fc_bfb_idx] = 0.0;
        st26.players[0].send_cooldowns[bfb_idx] = 0.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st26, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.iter().any(|a| matches!(a, Action::SendBloon { send_idx } if *send_idx == fc_bfb_idx || *send_idx == bfb_idx)),
            "On R26 with 0 farms vs MOAB defender, DfaRef must NOT fire fc_bfb/bfb! acts={acts:?}"
        );

        // (c) R26 with 2x 3-0 Republics, $6,500 cash vs MOAB defender -> finish_brf1_from_2rep holds for BRF #1 instead of sending fc_bfb!
        st26.players[0].cash = 30_000.0;
        for _ in 0..2 {
            let f_sp = bot.pick_spot(&st26, 0, Some(&oracle), DfaRefRole::FarmPack).expect("rep spot");
            assert_eq!(st26.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
            let fid = st26.players[0].towers.last().unwrap().id;
            for _ in 0..3 { let _ = st26.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
        }
        st26.players[0].cash = 6_500.0;
        st26.players[0].eco = 250.0;
        bot.decide_into_with_oracle(&st26, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.iter().any(|a| matches!(a, Action::SendBloon { .. })),
            "On R26 with 2x 3-0 Republics and $6.5k cash vs MOAB defender, finish_brf1_from_2rep must hold for BRF #1 instead of sending! acts={acts:?}"
        );
    }

    #[test]
    fn dfa_reference_bot_offside_r18_r20_spaced_leads_builds_ods_and_never_dies_to_ai_leaks() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let spaced_lead_idx = cfg.bot_sends.spaced_leads.expect("SpacedLeads");

        // (a) Forensic reproduction: R19 on Offside with 2x 4-2 Jugg, 2x 2-3 Trips, 1x 2-4 SMFC (on CD),
        // 2x 0-0 fan darts, 1x 0-1 Ace (ODS=0), 2x 2-0 Plantations, cash=$1,500, TB_left=1,
        // under relentless SpacedLeads spam (~7 sets/15s) + R19-R20 AI bloons!
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 19);
        st.pregame_remaining_s = 0.0;
        st.players[0].towers.clear();
        st.players[1].towers.clear();
        st.players[0].cash = 60_000.0;
        st.players[1].cash = 30_000.0;
        st.players[0].tower_boosts_left = 1;
        st.players[0].tower_boost_cooldown_s = 0.0;
        st.players[0].spikes_left = 3;
        st.players[0].spikes_cooldown_s = 0.0;

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        let dart_roles = [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartTrip,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ];
        let mut dids = Vec::new();
        for role in dart_roles {
            let sp = bot.pick_spot(&st, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            dids.push(st.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
            let _ = st.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i }); }
        st.players[0].towers[2].ability_cooldown = 40.0;
        st.players[0].towers[2].smfc_remaining_s = 0.0;
        for &id in &dids[3..5] {
            for p_i in [0, 0, 1, 1, 1] { let _ = st.apply_action(0, Action::Upgrade { tower_id: id, path: p_i }); }
        }
        // 1x 0-1 Pineapple Ace (stuck at 0-1 in old code!)
        let ace_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::AceOds).expect("p0 ace");
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: ace_sp.0, y: ace_sp.1 }), ActionResult::Applied);
        let aid = st.players[0].towers.last().unwrap().id;
        let _ = st.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 });
        let _ = st.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });
        // 2x 2-0 Plantations
        for _ in 0..2 {
            let f_sp = bot.pick_spot(&st, 0, Some(&oracle), DfaRefRole::FarmPack).expect("p0 farm");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
            let fid = st.players[0].towers.last().unwrap().id;
            for _ in 0..2 { let _ = st.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
        }
        // P1 has farms + SMFC so we simulate farm_s1_macro/farm_s2_combat matchup
        let p1_sp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 smfc");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }), ActionResult::Applied);
        let p1_id = st.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i }); }
        let p1_fsp = bot.pick_spot(&st, 1, Some(&oracle), DfaRefRole::FarmPack).expect("p1 farm");
        assert_eq!(st.apply_action(1, Action::Place { kind: TowerKind::BananaFarm, x: p1_fsp.0, y: p1_fsp.1 }), ActionResult::Applied);

        st.players[0].cash = 1_500.0;
        st.players[0].eco = 320.0;

        let mut acts = Vec::new();
        let mut saw_13_ods = false;
        let mut max_backup_trips = 0usize;
        let mut leads_sent = 0usize;

        for tick in 0..2800 {
            if st.is_done() || st.round >= 21 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot.decide_into_with_oracle(&st, 0, Some(&oracle), &mut acts);
                // Spam SpacedLeads at ~7 sets per 15s (every ~66 ticks = 2.06s)
                if tick % 66 == 0 && st.players[1].send_cooldowns[spaced_lead_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: spaced_lead_idx }) == ActionResult::Applied {
                        leads_sent += 1;
                    }
                }
                st.step(&acts, &[]);
                if st.players[0].towers.iter().any(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 3 && t.path1 >= 1) {
                    saw_13_ods = true;
                }
                let nt = st.players[0].towers.iter().filter(|t| t.kind == TowerKind::DartMonkey && t.path2 == 3).count();
                max_backup_trips = max_backup_trips.max(nt);
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(leads_sent >= 12, "Expected sustained SpacedLeads spam, sent {leads_sent}");
        assert!(
            st.players[0].lives > 0 && st.round >= 21,
            "DfaReferenceBot must survive R19-R20 AI + SpacedLeads on Offside! lives={}, round={}, cash={:.0}, tb_left={}, saw_13_ods={saw_13_ods}, max_trips={max_backup_trips}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.players[0].cash,
            st.players[0].tower_boosts_left,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(
            saw_13_ods,
            "DfaReferenceBot must finish 1-3 ODS at R18-R20 on Offside instead of staying stuck at 0-1 Ace! towers={:?}",
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert!(
            max_backup_trips >= 3,
            "DfaReferenceBot must maintain >= 3 backup Trip Darts alongside 2 Juggs under R19-R20 SpacedLeads! max_trips={max_backup_trips}"
        );

        // (b) Direct Priority 1d / 1c / 2b AI-leak reaction checks at R19 on Offside:
        let mut st_ai = MatchState::new_at_round(cfg.clone(), map.clone(), 19);
        st_ai.pregame_remaining_s = 0.0;
        st_ai.players[0].towers.clear();
        st_ai.players[0].cash = 50_000.0;
        for (i, role) in [DfaRefRole::DartJugg, DfaRefRole::DartSmfc, DfaRefRole::DartTripExit, DfaRefRole::DartSmfc, DfaRefRole::DartSmfc].iter().enumerate() {
            let sp = bot.pick_spot(&st_ai, 0, Some(&oracle), *role).expect("dart");
            assert_eq!(st_ai.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st_ai.players[0].towers.last().unwrap().id;
            if i == 0 {
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = st_ai.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                let _ = st_ai.apply_action(0, Action::SetTarget { tower_id: tid, mode: TargetMode::Strong });
            } else if i == 1 {
                for p_i in [0, 0, 1, 1, 1, 1] { let _ = st_ai.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
                st_ai.players[0].towers.last_mut().unwrap().ability_cooldown = 35.0;
            } else if i == 2 {
                for p_i in [0, 0, 1, 1, 1] { let _ = st_ai.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i }); }
            }
        }
        st_ai.players[0].cash = 1_500.0;
        st_ai.players[0].lives = 100;
        st_ai.players[0].tower_boosts_left = 1;
        st_ai.players[0].tower_boost_cooldown_s = 0.0;
        st_ai.players[0].spikes_left = 0;
        // Spawn 12 AI Pinks (60 RBE >= 50) at frac=0.68 -> MUST immediately trigger TowerBoost!
        let ai_len = map.ai_path.total_length;
        for i in 0..12 {
            let id = st_ai.players[0].alloc_id();
            let b = Bloon::spawn(id, BloonKind::Pink, BloonKind::Pink, ai_len * 0.68 + (i as f32) * 2.0, false, false, false, 19, &cfg.bloons, &map);
            st_ai.players[0].bloons.push(b);
        }
        bot.decide_into_with_oracle(&st_ai, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::TowerBoost)),
            "R19 AI leak (ai.rbe_65 >= 50) must immediately trigger TowerBoost instead of dying with unspent TB! acts={acts:?}"
        );

        // Now set TB_left=0, lives=65, move AI bloons to frac=0.80 (ai.rbe_75 >= 35):
        // With spikes available -> MUST drop PlaceSpikes/PlaceSpikesAi!
        st_ai.players[0].bloons.clear();
        for i in 0..10 {
            let id = st_ai.players[0].alloc_id();
            let b = Bloon::spawn(id, BloonKind::Pink, BloonKind::Pink, ai_len * 0.80 + (i as f32) * 2.0, false, false, false, 19, &cfg.bloons, &map);
            st_ai.players[0].bloons.push(b);
        }
        st_ai.players[0].lives = 65;
        st_ai.players[0].tower_boosts_left = 0;
        st_ai.players[0].spikes_left = 1;
        st_ai.players[0].spikes_cooldown_s = 0.0;
        bot.decide_into_with_oracle(&st_ai, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::PlaceSpikes { .. } | Action::PlaceSpikesAi { .. })),
            "R19 AI leak (ai.rbe_75 >= 35 && lives <= 70) must drop Road Spikes on AI path! acts={acts:?}"
        );

        // With spikes exhausted too -> MUST atomically resell cooldown SMFC and activate fresh SMFC!
        st_ai.players[0].spikes_left = 0;
        bot.decide_into_with_oracle(&st_ai, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::Sell { .. }))
                && acts.iter().any(|a| matches!(a, Action::Upgrade { path: 1, .. }))
                && acts.iter().any(|a| matches!(a, Action::ActivateAbility { .. })),
            "R19 AI leak (ai.rbe_75 >= 35 && lives <= 70) with TB/spikes exhausted must atomically resell & activate SMFC! acts={acts:?}"
        );
    }

    #[test]
    fn dfa_reference_bot_offside_survives_r13_plus_r15_r16_double_rainbow_wave() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let grouped_rbw_idx = cfg.bot_sends.grouped_rainbows.expect("GroupedRainbows");

        // (a) Full R1 -> R17 Offside match: Wave 1 (R13.0 BB 10x Rainbows) + Wave 2 (R15.5 BB 9x Rainbows)
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let mut w1_started = false;
        let mut w1_left = 10usize;
        let mut w2_started = false;
        let mut w2_left = 9usize;

        for tick in 0..14000 {
            if st.is_done() || st.round >= 17 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                if st.round == 13 && !w1_started {
                    w1_started = true;
                    st.players[1].cash += 12_000.0;
                    st.players[1].bloon_boost_cooldown_s = 0.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if w1_started && w1_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                        w1_left -= 1;
                    }
                }

                if st.round == 15 && !w2_started && st.round_elapsed_s >= 1.5 {
                    w2_started = true;
                    st.players[1].cash += 12_000.0;
                    st.players[1].bloon_boost_cooldown_s = 0.0;
                    let _ = st.apply_action(1, Action::BloonBoost);
                }
                if w2_started && w2_left > 0 && st.players[1].send_cooldowns[grouped_rbw_idx] <= 0.0 {
                    st.players[1].cash = st.players[1].cash.max(2000.0);
                    if st.apply_action(1, Action::SendBloon { send_idx: grouped_rbw_idx }) == ActionResult::Applied {
                        w2_left -= 1;
                    }
                }

                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
        }

        assert_eq!((w1_left, w2_left), (0, 0), "Both Wave 1 (R13) and Wave 2 (R15) Rainbow bombs must fully send");
        assert!(
            st.players[0].lives > 0 && st.round >= 17,
            "DfaReferenceBot must survive R13 + R15 double BB Rainbow waves on Offside! lives={}, round={}, cash={:.0}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.players[0].cash,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );

        // (b) Direct forensic R16 cooldown SMFC tests (1 Farm + cooldown SMFC + 1 Trip + 1 Jugg):
        // Sub-test 1: Calm R16 recovery -> 2c-bis sells cooldown SMFC even with 1 Farm and rebuilds 1-3 ODS + 3 Trips!
        let mut st_rec = MatchState::new_at_round(cfg.clone(), map.clone(), 16);
        st_rec.pregame_remaining_s = 0.0;
        st_rec.players[0].towers.clear();
        st_rec.players[1].towers.clear();
        st_rec.players[0].cash = 50_000.0;
        let mut bot_rec = DfaReferenceBot::new();
        bot_rec.ensure_oracle_cache(&oracle);

        let mut r_dids = Vec::new();
        for role in [
            DfaRefRole::DartJugg,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ] {
            let sp = bot_rec.pick_spot(&st_rec, 0, Some(&oracle), role).expect("dart");
            assert_eq!(st_rec.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            r_dids.push(st_rec.players[0].towers.last().unwrap().id);
        }
        for p_i in [0, 0, 0, 0, 1, 1] { let _ = st_rec.apply_action(0, Action::Upgrade { tower_id: r_dids[0], path: p_i }); }
        let _ = st_rec.apply_action(0, Action::SetTarget { tower_id: r_dids[0], mode: TargetMode::Strong });
        for p_i in [0, 0, 1, 1, 1, 1] { let _ = st_rec.apply_action(0, Action::Upgrade { tower_id: r_dids[1], path: p_i }); }
        st_rec.players[0].towers[1].ability_cooldown = 35.0;
        st_rec.players[0].towers[1].smfc_remaining_s = 0.0;
        for p_i in [0, 0, 1, 1, 1] { let _ = st_rec.apply_action(0, Action::Upgrade { tower_id: r_dids[2], path: p_i }); }
        // 1x 2-0 Plantation intact
        let f_sp = bot_rec.pick_spot(&st_rec, 0, Some(&oracle), DfaRefRole::FarmPack).expect("farm");
        assert_eq!(st_rec.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
        let fid = st_rec.players[0].towers.last().unwrap().id;
        for _ in 0..2 { let _ = st_rec.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 }); }
        // Solid P1 defending board (1x 4-2 Jugg + 3x 2-3 Trips, >$5.2k def + Lead/Camo) so 2d naked-opp punish doesn't distract
        st_rec.players[1].cash = 30_000.0;
        for (i, role) in [DfaRefRole::DartJugg, DfaRefRole::DartSmfc, DfaRefRole::DartTripExit, DfaRefRole::DartTrip].iter().enumerate() {
            let sp = bot_rec.pick_spot(&st_rec, 1, Some(&oracle), *role).expect("p1 dart");
            assert_eq!(st_rec.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }), ActionResult::Applied);
            let tid = st_rec.players[1].towers.last().unwrap().id;
            if i == 0 {
                for p_i in [0, 0, 0, 0, 1, 1] { let _ = st_rec.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }); }
            } else {
                for p_i in [0, 0, 1, 1, 1] { let _ = st_rec.apply_action(1, Action::Upgrade { tower_id: tid, path: p_i }); }
            }
        }
        st_rec.players[0].cash = 830.0;
        st_rec.players[0].tower_boost_cooldown_s = 14.4;

        // Sub-test 2 (clone before stepping): Immediate Wave-2 Rainbow wave at frac=0.50 with cash=$400 + 1 Farm
        // -> MUST atomically sell cooldown SMFC + 1 Farm -> re-buy & activate fresh 2-4 SMFC in 1 tick!
        let mut st_bomb = st_rec.clone();
        st_bomb.players[0].cash = 400.0;
        let sent_len = map.sent_path.total_length;
        for i in 0..6 {
            let id = st_bomb.players[0].alloc_id();
            let b = Bloon::spawn(id, BloonKind::Rainbow, BloonKind::Rainbow, sent_len * 0.50 + (i as f32) * 4.0, true, false, false, 16, &cfg.bloons, &map);
            st_bomb.players[0].bloons.push(b);
        }
        let mut bomb_acts = Vec::new();
        bot_rec.decide_into_with_oracle(&st_bomb, 0, Some(&oracle), &mut bomb_acts);
        let sells_smfc = bomb_acts.iter().any(|a| matches!(a, Action::Sell { tower_id } if *tower_id == r_dids[1]));
        let sells_farm = bomb_acts.iter().any(|a| matches!(a, Action::Sell { tower_id } if *tower_id == fid));
        let rebuys_smfc = bomb_acts.iter().any(|a| matches!(a, Action::Upgrade { tower_id, path: 1 } if *tower_id == r_dids[2]));
        let activates_smfc = bomb_acts.iter().any(|a| matches!(a, Action::ActivateAbility { tower_id } if *tower_id == r_dids[2]));
        assert!(
            sells_smfc && sells_farm && rebuys_smfc && activates_smfc,
            "R16 Wave-2 Rainbow bomb during SMFC CD must atomically sell CD SMFC + 1 Farm -> rebuy & activate fresh SMFC! acts={bomb_acts:?}"
        );

        // Now run Sub-test 1 (calm R16 recovery) for 200 ticks -> must sell CD SMFC and build 1-3 ODS + 3 Trips!
        let mut rec_acts = Vec::new();
        for tick in 0..240 {
            if tick % 6 == 0 {
                bot_rec.decide_into_with_oracle(&st_rec, 0, Some(&oracle), &mut rec_acts);
                st_rec.step(&rec_acts, &[]);
            } else {
                st_rec.step(&[], &[]);
            }
        }
        let has_ods = st_rec.players[0].towers.iter().any(|t| t.kind == TowerKind::MonkeyAce && t.path2 >= 3 && t.path1 >= 1);
        let n_trips = st_rec.players[0].towers.iter().filter(|t| t.kind == TowerKind::DartMonkey && t.path2 >= 3).count();
        assert!(
            has_ods && n_trips >= 3,
            "R16 calm cooldown SMFC sell-back with 1 Farm must rebuild 1-3 ODS + >=3 Trips! has_ods={has_ods}, n_trips={n_trips}, cash={:.0}, towers={:?}",
            st_rec.players[0].cash,
            st_rec.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dfa_reference_bot_never_upgrades_path2_on_sub_brf_farms_r1_to_r26_offside() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(&data_dir).expect("load offside cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();

        let mut saw_farm_placed = false;
        let mut saw_brf_p2_upgrade = false;

        for tick in 0..36000 {
            if st.is_done() || st.round >= 26 {
                break;
            }
            // Keep P1 alive with an SMFC so P0 scales cleanly through R1-R26 BRFs
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 6 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                for (p_idx, acts) in [(0usize, &act0), (1usize, &act1)] {
                    for a in acts {
                        match *a {
                            Action::Place { kind: TowerKind::BananaFarm, .. } if p_idx == 0 => {
                                saw_farm_placed = true;
                            }
                            Action::Upgrade { tower_id, path: 1 } => {
                                if let Some(t) = st.players[p_idx].towers.iter().find(|t| t.id == tower_id) {
                                    if t.kind == TowerKind::BananaFarm {
                                        assert_eq!(
                                            t.path1, 4,
                                            "DfaReferenceBot must NEVER buy Path-2 (Long Life Bananas) on < 4-0 BananaFarm! p={p_idx}, rnd={}, farm=({}-{})",
                                            st.round, t.path1, t.path2
                                        );
                                        if p_idx == 0 {
                                            saw_brf_p2_upgrade = true;
                                        }
                                    } else if t.kind == TowerKind::DartMonkey {
                                        assert!(
                                            t.path1 < 3,
                                            "DfaReferenceBot must NEVER buy Path-2 on 3-x Spike-o-pult or 4-x Juggernaut! p={p_idx}, rnd={}, dart=({}-{})",
                                            st.round, t.path1, t.path2
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                st.step(&act0, &act1);
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(st.round >= 26, "Match must reach R26 on Offside, ended at R{} (lives={})", st.round, st.players[0].lives);
        assert!(saw_farm_placed, "DfaReferenceBot must place Banana Farms during R1-R26");
        assert!(
            saw_brf_p2_upgrade,
            "DfaReferenceBot must reach 4-0 -> 4-2 BRF upgrades during R1-R26 Offside game! towers={:?}",
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dfa_reference_bot_in_ruins_scarce_land_no_freeze_no_starvation_and_reaches_brf_42() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
        cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/in_ruins.toml"))
            .expect("load in_ruins map config");
        let cfg = Arc::new(cfg_raw);
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        let cache_dir = data_dir.join("oracle_cache");
        let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

        let mut bot = DfaReferenceBot::new();
        bot.ensure_oracle_cache(&oracle);

        // (a) R10 scarce-land non-freeze check: core defense + 1x 2-0 Plantation consumes all Farm spots
        // (`pick_spot(FarmPack) == None`). With $1,200 cash at R10 calm, DfaRef MUST NOT return empty!
        let mut st10 = MatchState::new_at_round(cfg.clone(), map.clone(), 10);
        st10.pregame_remaining_s = 0.0;
        st10.players[0].towers.clear();
        st10.players[0].cash = 50_000.0;
        for (i, role) in [
            DfaRefRole::DartTrip,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartJugg,
        ]
        .iter()
        .enumerate()
        {
            let sp = bot.pick_spot(&st10, 0, Some(&oracle), *role).expect("dart spot");
            assert_eq!(
                st10.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }),
                ActionResult::Applied
            );
            let tid = st10.players[0].towers.last().unwrap().id;
            if i < 2 {
                for p_i in [1, 1, 1] {
                    let _ = st10.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i });
                }
            } else {
                for p_i in [0, 0, 0, 0] {
                    let _ = st10.apply_action(0, Action::Upgrade { tower_id: tid, path: p_i });
                }
                let _ = st10.apply_action(0, Action::SetTarget { tower_id: tid, mode: TargetMode::Strong });
            }
        }
        // Place the single legal Farm (and exhaust any 2nd spot if DartJugg didn't overlap it)
        let f_sp = bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::FarmPack).expect("in_ruins farm 1");
        assert_eq!(
            st10.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }),
            ActionResult::Applied
        );
        let fid = st10.players[0].towers.last().unwrap().id;
        for _ in 0..2 {
            let _ = st10.apply_action(0, Action::Upgrade { tower_id: fid, path: 0 });
        }
        // Place AceOds + JuggExit so remaining farm spots = 0 (mirrors live aftCore=1 state)
        if bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::FarmPack).is_some() {
            let asp = bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::AceOds).expect("ace spot");
            let _ = st10.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: asp.0, y: asp.1 });
            let aid = st10.players[0].towers.last().unwrap().id;
            let _ = st10.apply_action(0, Action::Upgrade { tower_id: aid, path: 1 });
            let _ = st10.apply_action(0, Action::SetAcePath { tower_id: aid, path: AceFlightPath::FigureEight });
        }
        if bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::FarmPack).is_some() {
            let jsp = bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::DartJuggExit).expect("jugg exit");
            let _ = st10.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: jsp.0, y: jsp.1 });
        }
        assert!(
            bot.pick_spot(&st10, 0, Some(&oracle), DfaRefRole::FarmPack).is_none(),
            "Fixture must saturate in_ruins farm capacity (0 legal FarmPack spots remaining)"
        );
        st10.players[0].cash = 3_200.0;
        let mut acts = Vec::new();
        bot.decide_into_with_oracle(&st10, 0, Some(&oracle), &mut acts);
        assert!(
            !acts.is_empty(),
            "in_ruins R10 with 1x 2-0 Farm and 0 remaining farm spots MUST NOT freeze! cash={:.0}, towers={:?}",
            st10.players[0].cash,
            st10.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );

        // (b) R20 scarce-land non-starvation & dynamic target_brfs=1 check:
        // With 1x 3-0 Republic, 0 remaining farm spots, SMFC + 4 non-Jugg darts, 0 Aces:
        //   - At $500 cash, must build 5th fan dart (NOT starved by r20_calm_farm_rebuild_prio!).
        //   - At $12,600 cash vs SMFC defender, must immediately upgrade lone 3-0 Republic -> 4-0 BRF!
        let mut st20 = MatchState::new_at_round(cfg.clone(), map.clone(), 20);
        st20.pregame_remaining_s = 0.0;
        st20.players[0].towers.clear();
        st20.players[1].towers.clear();
        st20.players[0].cash = 60_000.0;
        st20.players[1].cash = 30_000.0;
        let mut dids = Vec::new();
        for role in [
            DfaRefRole::DartJugg,
            DfaRefRole::DartJuggExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartTripExit,
            DfaRefRole::DartSmfc,
            DfaRefRole::DartSmfc,
        ] {
            let sp = bot.pick_spot(&st20, 0, Some(&oracle), role).expect("p0 dart");
            assert_eq!(
                st20.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 }),
                ActionResult::Applied
            );
            dids.push(st20.players[0].towers.last().unwrap().id);
        }
        for &id in &dids[0..2] {
            for p_i in [0, 0, 0, 0] {
                let _ = st20.apply_action(0, Action::Upgrade { tower_id: id, path: p_i });
            }
            let _ = st20.apply_action(0, Action::SetTarget { tower_id: id, mode: TargetMode::Strong });
        }
        for p_i in [0, 0, 1, 1, 1, 1] {
            let _ = st20.apply_action(0, Action::Upgrade { tower_id: dids[2], path: p_i });
        }
        for p_i in [0, 0, 1, 1, 1] {
            let _ = st20.apply_action(0, Action::Upgrade { tower_id: dids[3], path: p_i });
        }
        let f20_sp = bot.pick_spot(&st20, 0, Some(&oracle), DfaRefRole::FarmPack).expect("in_ruins r20 farm");
        assert_eq!(
            st20.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f20_sp.0, y: f20_sp.1 }),
            ActionResult::Applied
        );
        let f20_id = st20.players[0].towers.last().unwrap().id;
        for _ in 0..3 {
            let _ = st20.apply_action(0, Action::Upgrade { tower_id: f20_id, path: 0 });
        }
        // P1: SMFC defender
        let p1_sp = bot.pick_spot(&st20, 1, Some(&oracle), DfaRefRole::DartSmfc).expect("p1 smfc");
        assert_eq!(
            st20.apply_action(1, Action::Place { kind: TowerKind::DartMonkey, x: p1_sp.0, y: p1_sp.1 }),
            ActionResult::Applied
        );
        let p1_id = st20.players[1].towers.last().unwrap().id;
        for p_i in [0, 0, 1, 1, 1, 1] {
            let _ = st20.apply_action(1, Action::Upgrade { tower_id: p1_id, path: p_i });
        }
        assert!(
            bot.pick_spot(&st20, 0, Some(&oracle), DfaRefRole::FarmPack).is_none(),
            "in_ruins R20 fixture must have 0 remaining legal farm spots"
        );

        st20.players[0].cash = 400.0;
        st20.players[0].eco = 300.0;
        bot.decide_into_with_oracle(&st20, 0, Some(&oracle), &mut acts);
        assert!(
            acts.iter().any(|a| matches!(a, Action::Place { kind: TowerKind::DartMonkey, .. })),
            "in_ruins R20 with 1x 3-0 Farm and 0 legal farm spots must NOT starve 5th fan dart! acts={acts:?}"
        );

        st20.players[0].cash = 12_600.0;
        bot.decide_into_with_oracle(&st20, 0, Some(&oracle), &mut acts);
        // Once fan darts are padded or upgrading BRF, ensure adding 3 more darts triggers immediate 3-0 -> 4-0 BRF!
        for _ in 0..3 {
            let sp = bot.pick_spot(&st20, 0, Some(&oracle), DfaRefRole::DartSmfc).expect("fan dart");
            st20.players[0].cash = 20_000.0;
            let _ = st20.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: sp.0, y: sp.1 });
        }
        for t in &mut st20.players[0].towers {
            if t.kind == TowerKind::DartMonkey && t.path1 < 2 {
                t.path1 = 2;
            }
        }
        st20.players[0].cash = 12_600.0;
        bot.decide_into_with_oracle(&st20, 0, Some(&oracle), &mut acts);
        assert!(
            acts.contains(&Action::Upgrade { tower_id: f20_id, path: 0 }),
            "in_ruins R20 with 1x 3-0 Republic (target_brfs=1) and $12.6k MUST upgrade 3-0 -> 4-0 BRF! acts={acts:?}"
        );

        // (c) Full R1 -> R27 in_ruins match (P0 DfaRef vs P1 DfaRef defender):
        // Must have zero R9-R11 freeze, survive cleanly, and upgrade its single 3-0 Republic -> 4-2 BRF!
        let mut st = MatchState::new(cfg.clone(), map.clone());
        let mut bot0 = DfaReferenceBot::new();
        let mut bot1 = DfaReferenceBot::new();
        let mut act0 = Vec::new();
        let mut act1 = Vec::new();
        let mut r9_11_rich_idle_frames = 0usize;
        let mut saw_brf_42 = false;

        for tick in 0..38000 {
            if st.is_done() || st.round >= 27 {
                break;
            }
            st.players[1].lives = st.players[1].lives.max(5000);
            if tick % 18 == 0 {
                bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                bot1.decide_into_with_oracle(&st, 1, Some(&oracle), &mut act1);
                act1.retain(|a| !matches!(a, Action::SendBloon { .. } | Action::BloonBoost));

                if st.round >= 9
                    && st.round <= 11
                    && act0.is_empty()
                    && st.players[0].cash >= 3_200.0
                {
                    r9_11_rich_idle_frames += 1;
                }
                st.step(&act0, &act1);
                if st.players[0]
                    .towers
                    .iter()
                    .any(|t| t.kind == TowerKind::BananaFarm && t.path1 >= 4 && t.path2 >= 2)
                {
                    saw_brf_42 = true;
                }
            } else {
                st.step(&[], &[]);
            }
        }

        assert!(
            st.players[0].lives > 0 && st.round >= 26,
            "DfaReferenceBot must survive R1->R26+ on in_ruins! lives={}, round={}, towers={:?}",
            st.players[0].lives,
            st.round,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
        assert_eq!(
            r9_11_rich_idle_frames, 0,
            "in_ruins R9-R11 must NEVER freeze idle while holding >=$3.2k cash! rich_idle={r9_11_rich_idle_frames}"
        );
        assert!(
            saw_brf_42,
            "in_ruins must cleanly upgrade its lone 3-0 Republic to 4-2 BRF by R27! end_rnd={}, cash={:.0}, towers={:?}",
            st.round,
            st.players[0].cash,
            st.players[0].towers.iter().map(|t| (t.kind, t.path1, t.path2)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dfa_reference_bot_ultra_short_and_multilane_survives_r6_r9_tfw_and_nfm() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cache_dir = data_dir.join("oracle_cache");

        // (a) Direct R6 emergency Tower Boost & R7 emergency Farm-sell on zen_garden (sent_rbs < 11.5)
        {
            let mut zg_cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
            zg_cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join("maps/zen_garden.toml"))
                .expect("load zen_garden");
            let zg_cfg = Arc::new(zg_cfg_raw);
            let zg_map = Arc::new(OffsideMap::from_config_with_radii(
                &zg_cfg.map,
                zg_cfg.towers.dart_monkey.footprint_radius,
                zg_cfg.towers.monkey_ace.footprint_radius,
                zg_cfg.towers.banana_farm.footprint_radius,
            ));
            let zg_oracle = build_v5_oracle_candidates_cached(&zg_map, &zg_cfg, V5_ORACLE_K_DEFAULT, &cache_dir);
            let mut bot = DfaReferenceBot::new();
            bot.ensure_oracle_cache(&zg_oracle);

            let mut st = MatchState::new_at_round(zg_cfg.clone(), zg_map.clone(), 6);
            st.pregame_remaining_s = 0.0;
            st.players[0].towers.clear();
            st.players[0].cash = 10_000.0;
            let d1_sp = bot.pick_spot(&st, 0, Some(&zg_oracle), DfaRefRole::DartTrip).expect("d1");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d1_sp.0, y: d1_sp.1 }), ActionResult::Applied);
            let d1_id = st.players[0].towers.last().unwrap().id;
            for _ in 0..3 { let _ = st.apply_action(0, Action::Upgrade { tower_id: d1_id, path: 1 }); }
            let d2_sp = bot.pick_spot(&st, 0, Some(&zg_oracle), DfaRefRole::DartTripExit).expect("d2");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d2_sp.0, y: d2_sp.1 }), ActionResult::Applied);
            let f_sp = bot.pick_spot(&st, 0, Some(&zg_oracle), DfaRefRole::FarmPack).expect("f1");
            assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_sp.0, y: f_sp.1 }), ActionResult::Applied);
            let f_id = st.players[0].towers.last().unwrap().id;
            let _ = st.apply_action(0, Action::Upgrade { tower_id: f_id, path: 0 });

            st.players[0].cash = 80.0;
            st.players[0].lives = 120;
            st.players[0].tower_boosts_left = 3;
            st.players[0].tower_boost_cooldown_s = 0.0;
            let sent_len = zg_map.sent_path.total_length;
            for i in 0..8 {
                let id = st.players[0].alloc_id();
                let b = Bloon::spawn(
                    id,
                    BloonKind::Yellow,
                    BloonKind::Yellow,
                    sent_len * 0.74 + (i as f32) * 2.0,
                    true,
                    false,
                    false,
                    6,
                    &zg_cfg.bloons,
                    &zg_map,
                );
                st.players[0].bloons.push(b);
            }
            let mut acts = Vec::new();
            bot.decide_into_with_oracle(&st, 0, Some(&zg_oracle), &mut acts);
            assert!(
                acts.contains(&Action::TowerBoost),
                "On ultra-short zen_garden R6 with deep Yellows (frac=0.74), DfaRef MUST trigger TowerBoost! acts={acts:?}"
            );

            // With TB on cooldown and lives=80 on R7, DfaRef MUST sell its 1-0 Farm to finish Trip Dart #2!
            st.round = 7;
            st.players[0].lives = 80;
            st.players[0].tower_boost_cooldown_s = 20.0;
            st.players[0].spikes_left = 0;
            bot.decide_into_with_oracle(&st, 0, Some(&zg_oracle), &mut acts);
            assert!(
                acts.contains(&Action::Sell { tower_id: f_id }),
                "On ultra-short zen_garden R7 lethal eco-spam (lives=80, cash=$80, TB on CD), DfaRef MUST sell Farm to upgrade defense! acts={acts:?}"
            );
        }

        // (b) Full R1->R24 matches on a_game (1v2L), zen_garden (8.93 RBS), indoor_pools (2v1L)
        // vs BOTH TfwBot (TackFarmWiz, agg=true) and NfmBot (NinjaFarmMortar, agg=true) at 0.30s macro rate!
        let mut failures = Vec::new();
        for slug in ["a_game", "zen_garden", "indoor_pools"] {
            let mut cfg_raw = GameConfig::load_from_dir(&data_dir).expect("load data configs");
            cfg_raw.map = crate::config::MapConfig::load_from_file(data_dir.join(format!("maps/{slug}.toml")))
                .expect("load map config");
            let cfg = Arc::new(cfg_raw);
            let map = Arc::new(OffsideMap::from_config_with_radii(
                &cfg.map,
                cfg.towers.dart_monkey.footprint_radius,
                cfg.towers.monkey_ace.footprint_radius,
                cfg.towers.banana_farm.footprint_radius,
            ));
            let oracle = build_v5_oracle_candidates_cached(&map, &cfg, V5_ORACLE_K_DEFAULT, &cache_dir);

            for (opp_name, loadout) in [
                ("TfwBot", MetaLoadout::TackFarmWiz),
                ("NfmBot", MetaLoadout::NinjaFarmMortar),
            ] {
                let mut st = MatchState::new(cfg.clone(), map.clone());
                let mut bot0 = DfaReferenceBot::new();
                let mut bot1 = MetaLoadoutBot::new(loadout, true);
                let mut act0 = Vec::new();
                let mut act1 = Vec::new();

                for tick in 0..36000 {
                    if st.is_done() {
                        break;
                    }
                    if tick % 18 == 0 {
                        bot0.decide_into_with_oracle(&st, 0, Some(&oracle), &mut act0);
                        bot1.decide_into(&st, 1, &mut act1);
                        st.step(&act0, &act1);
                    } else {
                        st.step(&[], &[]);
                    }
                }

                if st.players[0].lives <= 0 || st.players[1].lives > 0 {
                    failures.push(format!(
                        "{slug} vs {opp_name} failed to win at R{} (p0={}, p1={}, tb={}, cash={:.0})",
                        st.round,
                        st.players[0].lives,
                        st.players[1].lives,
                        st.players[0].tower_boosts_left,
                        st.players[0].cash,
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "DfaReferenceBot failed ultra-short/multi-lane matchups: {failures:?}"
        );
    }
}
