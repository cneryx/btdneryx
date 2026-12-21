//! Authentic BTDB1 (Mobile/Steam v6.x) Phase-2 Tier-1 Meta Opponent Tower Mechanics:
//! Ninja, Wizard, Tack, Buccaneer, Sub, Bomb, Mortar, Ice, and Monkey Village.
//!
//! Designed for zero-allocation 20 Hz stepping and zero overhead on pure DFA matches.

use crate::action::ActionResult;
use crate::bloon::{
    Bloon, BloonStatusTable, DamageType, STATUS_FROZEN, STATUS_ICE_SHARDS, STATUS_PERMAFROST,
};
use crate::config::{GameConfig, TowersConfig, DT};
use crate::map::BattleMap;
use crate::projectile::{Projectile, ProjectileKind};
use crate::state::{PlayerState, RoadSpikePile, SpatialGrid};
use crate::tower::{Tower, TowerKind};
use std::f32::consts::TAU;

/// Recomputes cached Village & Bloontonium Reactor aura buffs across all towers.
/// Called ONLY when a Village/Sub is placed, upgraded, sold, or Call to Arms toggles -> zero per-tick cost!
pub fn recompute_support_auras(towers: &mut [Tower], cfg: &TowersConfig) {
    let vcfg = &cfg.extra.monkey_village;
    let scfg = &cfg.extra.monkey_sub;

    for t in towers.iter_mut() {
        t.village_rate_mult = 1.0;
        t.village_range_mult = 1.0;
        t.village_pierce_bonus = 0;
        t.village_camo = false;
        t.village_mib = false;
        t.village_cd_mult = 1.0;
        t.village_cash_mult = 1.0;
    }

    // Snapshot support tower parameters on stack (zero heap alloc!)
    let mut sources = [(TowerKind::MonkeyVillage, 0.0_f32, 0.0_f32, 0.0_f32, 0u8, 0u8, false); 12];
    let mut n_sources = 0usize;
    for t in towers.iter() {
        if n_sources >= sources.len() {
            break;
        }
        if t.kind == TowerKind::MonkeyVillage {
            sources[n_sources] = (
                t.kind,
                t.x,
                t.y,
                t.range(cfg),
                t.path1,
                t.path2,
                t.ability_active_s > 0.0,
            );
            n_sources += 1;
        } else if t.kind == TowerKind::MonkeySub && t.path1 >= 4 && t.sub_submerged {
            sources[n_sources] = (t.kind, t.x, t.y, t.range(cfg), t.path1, t.path2, false);
            n_sources += 1;
        }
    }
    if n_sources == 0 {
        return;
    }

    for t in towers.iter_mut() {
        if t.kind == TowerKind::MonkeyVillage {
            continue;
        }
        for &(skind, sx, sy, sr, sp1, sp2, cta_on) in &sources[..n_sources] {
            let dx = t.x - sx;
            let dy = t.y - sy;
            if dx * dx + dy * dy > sr * sr {
                continue;
            }
            if skind == TowerKind::MonkeyVillage {
                let r_mult = if sp1 >= 1 {
                    vcfg.bigger_range_mult
                } else {
                    vcfg.base_range_mult
                };
                if r_mult > t.village_range_mult {
                    t.village_range_mult = r_mult;
                }
                if sp1 >= 2 {
                    t.village_rate_mult = t.village_rate_mult.max(vcfg.jungle_drums_rate_mult);
                }
                if sp1 >= 3 {
                    t.village_cash_mult = t.village_cash_mult.max(vcfg.monkey_town_cash_mult);
                }
                if sp1 >= 4 {
                    t.village_cd_mult = t.village_cd_mult.min(vcfg.heb_cd_mult);
                }
                if sp2 >= 1 {
                    t.village_pierce_bonus = t.village_pierce_bonus.max(1);
                }
                if sp2 >= 2 {
                    t.village_camo = true;
                }
                if sp2 >= 3 {
                    t.village_mib = true;
                }
                if cta_on {
                    t.village_rate_mult *= vcfg.cta_rate_mult;
                    t.village_pierce_bonus = t.village_pierce_bonus.saturating_add(3);
                }
            } else if skind == TowerKind::MonkeySub && t.kind.is_water_tower() {
                t.village_cd_mult = t.village_cd_mult.min(scfg.reactor_cd_mult);
            }
        }
    }
}

#[inline]
fn eff_dmg_type(tower: &Tower, base: DamageType) -> DamageType {
    if tower.village_mib {
        DamageType::Normal
    } else {
        base
    }
}

#[inline]
fn mk_proj(
    kind: ProjectileKind,
    tower: &Tower,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    radius: f32,
    pierce: u16,
    damage: i32,
    dmg_type: DamageType,
    lifetime_s: f32,
) -> Projectile {
    Projectile {
        kind,
        source_tower_id: tower.id,
        x,
        y,
        vx,
        vy,
        radius,
        pierce_left: pierce.saturating_add(tower.village_pierce_bonus),
        damage,
        ceramic_bonus: 0,
        moab_bonus: 0,
        dmg_type: eff_dmg_type(tower, dmg_type),
        sees_camo: tower.detects_camo(),
        lifetime_s,
        bounces_left: 0,
        homing_turn_rate: 0.0,
        blast_radius: 0.0,
        stun_s: 0.0,
        push_back_px: 0.0,
        split_count: 0,
        split_is_cluster: false,
    }
}

/// Finds the best bloon target in `range` (or globally if `global == true` / Advanced Intel).
fn find_target_bloon(
    tower: &Tower,
    all_towers: &[Tower],
    bloons: &[Bloon],
    grid: &SpatialGrid,
    cfg: &GameConfig,
    global: bool,
) -> Option<usize> {
    let sees_camo = tower.detects_camo();
    let adv_intel = tower.kind == TowerKind::MonkeySub && tower.path1 >= 2;
    let r = tower.range(&cfg.towers);
    if !global && !adv_intel && grid.small_mode {
        let strong = matches!(tower.target_mode, crate::tower::TargetMode::Strong);
        return grid.select_center_target_small(bloons, tower.x, tower.y, r, sees_camo, strong);
    }
    let r2 = r * r;

    // Hoist Advanced Intel spotter positions & squared ranges ONCE outside the bloon loop!
    let mut intel_spots = [(0.0_f32, 0.0_f32, 0.0_f32, false); 32];
    let mut n_intel = 0usize;
    if adv_intel {
        for ot in all_towers {
            if ot.id == tower.id || ot.kind == TowerKind::BananaFarm {
                continue;
            }
            if n_intel < intel_spots.len() {
                let or = ot.range(&cfg.towers);
                intel_spots[n_intel] = (ot.x, ot.y, or * or, ot.detects_camo());
                n_intel += 1;
            }
        }
    }

    let mut best_idx: Option<usize> = None;
    let mut best_dist = -1.0_f32;
    let mut best_rank = -1i32;

    for (bi, b) in bloons.iter().enumerate() {
        if b.camo && !sees_camo {
            if !adv_intel {
                continue;
            }
            let mut spotted_camo = false;
            for &(ox, oy, or2, ocamo) in &intel_spots[..n_intel] {
                if ocamo {
                    let dx = b.x - ox;
                    let dy = b.y - oy;
                    if dx * dx + dy * dy <= or2 {
                        spotted_camo = true;
                        break;
                    }
                }
            }
            if !spotted_camo {
                continue;
            }
        }
        if !global {
            let dx = b.x - tower.x;
            let dy = b.y - tower.y;
            let mut in_range = dx * dx + dy * dy <= r2;
            if !in_range && adv_intel {
                for &(ox, oy, or2, _) in &intel_spots[..n_intel] {
                    let odx = b.x - ox;
                    let ody = b.y - oy;
                    if odx * odx + ody * ody <= or2 {
                        in_range = true;
                        break;
                    }
                }
            }
            if !in_range {
                continue;
            }
        }

        match tower.target_mode {
            crate::tower::TargetMode::Strong => {
                let rank = b.kind as i32;
                if rank > best_rank || (rank == best_rank && b.dist > best_dist) {
                    best_rank = rank;
                    best_dist = b.dist;
                    best_idx = Some(bi);
                }
            }
            _ => {
                if b.dist > best_dist {
                    best_dist = b.dist;
                    best_idx = Some(bi);
                }
            }
        }
    }
    best_idx
}

/// Applies instant AoE damage + optional status effects directly to `bloons` within `radius` of `(cx, cy)`.
/// Returns `(total_pops, total_cash, grid_mutated)`.
#[allow(clippy::too_many_arguments)]
fn apply_instant_aoe(
    cx: f32,
    cy: f32,
    radius: f32,
    max_hits: usize,
    damage: i32,
    moab_bonus: i32,
    dmg_type: DamageType,
    sees_camo: bool,
    strip_camo: bool,
    stun_s: f32,
    burn_s: f32,
    burn_tick_s: f32,
    bloons: &mut Vec<Bloon>,
    scratch_children: &mut Vec<Bloon>,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    cfg: &GameConfig,
    map: &BattleMap,
) -> (u64, i32, bool) {
    let radii = &cfg.bloons.radius;
    let mut hits = 0usize;
    let mut total_pops = 0u64;
    let mut total_cash = 0i32;
    let mut grid_mutated = false;
    scratch_children.clear();

    let mut i = 0;
    while i < bloons.len() && hits < max_hits {
        let b = &mut bloons[i];
        if b.camo && !sees_camo && !strip_camo {
            i += 1;
            continue;
        }
        let dx = b.x - cx;
        let dy = b.y - cy;
        let hit_r = radius + radii[b.kind as usize];
        if dx * dx + dy * dy > hit_r * hit_r {
            i += 1;
            continue;
        }
        hits += 1;
        if strip_camo && b.camo {
            b.camo = false;
            grid_mutated = true;
        }
        if stun_s > 0.0 {
            b.apply_stun(stun_s, &cfg.bloons, statuses);
        }
        if burn_s > 0.0 {
            b.apply_burn(burn_s, burn_tick_s, statuses);
        }
        if damage > 0 {
            let (pops, cash, alive) = b.apply_damage_ext_inplace(
                damage,
                dmg_type,
                0,
                moab_bonus,
                &cfg.bloons,
                map,
                next_id,
                scratch_children,
                statuses,
            );
            if pops > 0 {
                grid_mutated = true;
            }
            total_pops += pops as u64;
            total_cash += cash;
            if !alive {
                bloons.swap_remove(i);
                continue;
            }
        }
        i += 1;
    }
    if !scratch_children.is_empty() {
        grid_mutated = true;
        bloons.append(scratch_children);
    }
    (total_pops, total_cash, grid_mutated)
}

/// Activates Tier-4 Path-2 ability for any of the 9 Phase-2 towers.
pub fn activate_extra_ability(
    p: &mut PlayerState,
    t_idx: usize,
    cfg: &GameConfig,
    map: &BattleMap,
) -> ActionResult {
    let kind = p.towers[t_idx].kind;
    let cd_mult = p.towers[t_idx].village_cd_mult;
    let ecfg = &cfg.towers.extra;

    match kind {
        TowerKind::NinjaMonkey => {
            // Sabotage Supply Lines: 60s CD, 15s global 50% slow on ALL bloons (incl. MOAB-class + new spawns!)
            let ncfg = &ecfg.ninja_monkey;
            p.towers[t_idx].ability_cooldown = ncfg.sabo_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = ncfg.sabo_duration_s;
            p.sabo_remaining_s = p.sabo_remaining_s.max(ncfg.sabo_duration_s);
            for b in &mut p.bloons {
                b.apply_slow(ncfg.sabo_duration_s, ncfg.sabo_speed_mult, &mut p.bloon_statuses);
            }
            ActionResult::Applied
        }
        TowerKind::WizardMonkey => {
            // Summon Phoenix: 60s CD, 23s global rapid Fire Phoenix!
            let wcfg = &ecfg.wizard_monkey;
            p.towers[t_idx].ability_cooldown = wcfg.phoenix_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = wcfg.phoenix_duration_s;
            p.towers[t_idx].tertiary_timer = 0.0;
            ActionResult::Applied
        }
        TowerKind::TackShooter => {
            // Blade Maelstrom: 20s CD, 3s spiral blade storm!
            let tcfg = &ecfg.tack_shooter;
            p.towers[t_idx].ability_cooldown = tcfg.maelstrom_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = tcfg.maelstrom_duration_s;
            p.towers[t_idx].secondary_timer = 0.0;
            ActionResult::Applied
        }
        TowerKind::MonkeyBuccaneer => {
            // Monkey Pirates: 45s CD, hooks & instantly destroys strongest MOAB or BFB (NOT ZOMG!) with ZERO children!
            let bcfg = &ecfg.monkey_buccaneer;
            let target = p
                .bloons
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    matches!(
                        b.kind,
                        crate::config::BloonKind::Moab | crate::config::BloonKind::Bfb
                    )
                })
                .max_by(|(_, a), (_, b)| {
                    (a.kind as u8)
                        .cmp(&(b.kind as u8))
                        .then_with(|| a.dist.total_cmp(&b.dist))
                })
                .map(|(i, _)| i);
            let Some(bi) = target else {
                return ActionResult::RejectedCooldownOrUnavailable;
            };
            let hooked = p.bloons.swap_remove(bi);
            if (hooked.status_flags & crate::bloon::STATUS_FLOAT_MASK) != 0 {
                p.bloon_statuses.remove(hooked.id);
            }
            let pops = hooked.hp.max(1) as u64;
            p.towers[t_idx].ability_cooldown = bcfg.pirates_cooldown_s * cd_mult;
            p.towers[t_idx].pops += pops;
            p.total_pops += pops;
            ActionResult::Applied
        }
        TowerKind::MonkeySub => {
            // First Strike Capability: 60s CD, 4000 Normal single-target damage + 350 splash (one-shots a full ZOMG!)
            let scfg = &ecfg.monkey_sub;
            let target = p
                .bloons
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    (a.kind as u8)
                        .cmp(&(b.kind as u8))
                        .then_with(|| a.dist.total_cmp(&b.dist))
                })
                .map(|(i, _)| i);
            let Some(bi) = target else {
                return ActionResult::RejectedCooldownOrUnavailable;
            };
            p.towers[t_idx].ability_cooldown = scfg.first_strike_cooldown_s * cd_mult;
            let (tx, ty) = (p.bloons[bi].x, p.bloons[bi].y);
            let mut next_id = p.next_entity_id;
            let mut children = Vec::new();
            let (mut total_pops, mut total_cash, alive) = p.bloons[bi].apply_damage(
                scfg.first_strike_damage,
                DamageType::Normal,
                0,
                &cfg.bloons,
                map,
                &mut next_id,
                &mut children,
                &mut p.bloon_statuses,
            );
            if !alive {
                // Authentic BTDB1 First Strike overkill deletes MOAB/ZOMG cleanly if 4000 >= HP!
                let was_zomg_oneshot = p.bloons[bi].hp <= scfg.first_strike_damage
                    && cfg.bloons.get(p.bloons[bi].kind).is_moab;
                let removed = p.bloons.swap_remove(bi);
                if was_zomg_oneshot {
                    for ch in &children {
                        if (ch.status_flags & crate::bloon::STATUS_FLOAT_MASK) != 0 {
                            p.bloon_statuses.remove(ch.id);
                        }
                    }
                    children.clear();
                } else if (removed.status_flags & crate::bloon::STATUS_FLOAT_MASK) != 0 {
                    p.bloon_statuses.remove(removed.id);
                }
            }
            if !children.is_empty() {
                p.bloons.extend(children);
            }
            let mut splash_buf = Vec::new();
            let (sp_pops, sp_cash, _) = apply_instant_aoe(
                tx,
                ty,
                scfg.first_strike_splash_radius,
                80,
                scfg.first_strike_splash_damage,
                0,
                DamageType::Normal,
                true,
                false,
                0.0,
                0.0,
                0.0,
                &mut p.bloons,
                &mut splash_buf,
                &mut next_id,
                &mut p.bloon_statuses,
                cfg,
                map,
            );
            total_pops += sp_pops as u32;
            total_cash += sp_cash;
            p.next_entity_id = next_id;
            p.towers[t_idx].pops += total_pops as u64;
            p.total_pops += total_pops as u64;
            p.cash += (total_cash as f32) * p.towers[t_idx].village_cash_mult;
            ActionResult::Applied
        }
        TowerKind::BombTower => {
            // MOAB Assassin: 30s CD, 750 Normal damage directly to strongest MOAB-class bloon!
            let bcfg = &ecfg.bomb_tower;
            let target = p
                .bloons
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    (a.kind as u8)
                        .cmp(&(b.kind as u8))
                        .then_with(|| a.dist.total_cmp(&b.dist))
                })
                .map(|(i, _)| i);
            let Some(bi) = target else {
                return ActionResult::RejectedCooldownOrUnavailable;
            };
            p.towers[t_idx].ability_cooldown = bcfg.assassin_cooldown_s * cd_mult;
            let mut next_id = p.next_entity_id;
            let mut children = Vec::new();
            let (pops, cash, alive) = p.bloons[bi].apply_damage(
                bcfg.assassin_damage,
                DamageType::Normal,
                0,
                &cfg.bloons,
                map,
                &mut next_id,
                &mut children,
                &mut p.bloon_statuses,
            );
            if !alive {
                p.bloons.swap_remove(bi);
            }
            p.bloons.extend(children);
            p.next_entity_id = next_id;
            p.towers[t_idx].pops += pops as u64;
            p.total_pops += pops as u64;
            p.cash += (cash as f32) * p.towers[t_idx].village_cash_mult;
            ActionResult::Applied
        }
        TowerKind::MortarTower => {
            // Pop and Awe: 60s CD, 8s global stun shelling!
            let mcfg = &ecfg.mortar_tower;
            p.towers[t_idx].ability_cooldown = mcfg.pop_awe_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = mcfg.pop_awe_duration_s;
            p.towers[t_idx].secondary_timer = 0.0;
            ActionResult::Applied
        }
        TowerKind::IceTower => {
            // Absolute Zero: 20s CD, freezes all non-MOABs for 5s AND slows ALL bloons incl. MOABs to 55% speed (45% slow) for 10s!
            let icfg = &ecfg.ice_tower;
            p.towers[t_idx].ability_cooldown = icfg.az_cooldown_s * cd_mult;
            for b in &mut p.bloons {
                b.apply_freeze(icfg.az_freeze_s, true, false, true, &cfg.bloons, &mut p.bloon_statuses);
                b.apply_slow(icfg.az_slow_s, icfg.az_moab_slow_mult, &mut p.bloon_statuses);
            }
            ActionResult::Applied
        }
        TowerKind::MonkeyVillage => {
            // Call to Arms: 60s CD, 10s +50% speed & pierce aura to towers in range!
            let vcfg = &ecfg.monkey_village;
            p.towers[t_idx].ability_cooldown = vcfg.cta_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = vcfg.cta_duration_s;
            recompute_support_auras(&mut p.towers, &cfg.towers);
            ActionResult::Applied
        }
        TowerKind::HeliPilot => {
            // Support Chinook (0-4): Vital Supplies crate (+$1,500 cash & +10 lives, 60s CD)
            let hcfg = &ecfg.heli_pilot;
            p.towers[t_idx].ability_cooldown = hcfg.chinook_cooldown_s * cd_mult;
            p.cash += hcfg.chinook_cash;
            p.lives += hcfg.chinook_lives;
            ActionResult::Applied
        }
        TowerKind::BoomerangThrower => {
            // Turbo Charge (0-4): 40s CD, 10s hypersonic attack speed + 2 damage!
            let bcfg = &ecfg.boomerang_thrower;
            p.towers[t_idx].ability_cooldown = bcfg.turbo_ability_cooldown_s * cd_mult;
            p.towers[t_idx].ability_active_s = bcfg.turbo_ability_duration_s;
            ActionResult::Applied
        }
        TowerKind::SuperMonkey => {
            // Technological Terror (0-4): Bloon Annihilation — 60s CD, 1,000 Normal dmg in 135px radius!
            let scfg = &ecfg.super_monkey;
            p.towers[t_idx].ability_cooldown = scfg.tt_ability_cooldown_s * cd_mult;
            let (tx, ty) = (p.towers[t_idx].x, p.towers[t_idx].y);
            let mut next_id = p.next_entity_id;
            let mut scratch = Vec::new();
            let (pops, cash, _) = apply_instant_aoe(
                tx,
                ty,
                scfg.tt_ability_radius,
                200,
                scfg.tt_ability_damage,
                0,
                DamageType::Normal,
                true,
                false,
                0.0,
                0.0,
                0.0,
                &mut p.bloons,
                &mut scratch,
                &mut next_id,
                &mut p.bloon_statuses,
                cfg,
                map,
            );
            p.next_entity_id = next_id;
            p.towers[t_idx].pops += pops;
            p.total_pops += pops;
            p.cash += (cash as f32) * p.towers[t_idx].village_cash_mult;
            ActionResult::Applied
        }
        TowerKind::SpikeFactory => {
            // Spike Storm (0-4): 40s CD, blankets entire track with 24 spike piles (inherits White Hot + MOAB-SHREDR)!
            let fcfg = &ecfg.spike_factory;
            let t = &mut p.towers[t_idx];
            t.ability_cooldown = fcfg.storm_cooldown_s * cd_mult;
            let dmg_type = if t.village_mib {
                DamageType::Normal
            } else if t.path1 >= 2 {
                DamageType::Shatter
            } else {
                DamageType::Sharp
            };
            let moab_bonus = fcfg.shredr_moab_bonus;
            let total_len = map.ai_path.total_length.max(1.0);
            let n = fcfg.storm_pile_count.max(1);
            for k in 0..n {
                let frac = (k as f32 + 0.5) / (n as f32);
                let dist = (frac * total_len).clamp(4.0, total_len - 4.0);
                let (sx, sy) = map.ai_path.sample_pos(dist);
                p.spike_piles.push(RoadSpikePile {
                    x: sx,
                    y: sy,
                    dist,
                    pierce_left: fcfg.storm_pile_pierce,
                    rounds_left: 1,
                    dmg_type,
                    ceramic_bonus: 0,
                    moab_bonus,
                    is_mine: false,
                });
            }
            ActionResult::Applied
        }
        _ => ActionResult::RejectedInvalid,
    }
}

/// Steps one Phase-2 Tier-1 tower for 1 tick (20 Hz), firing projectiles or instant AoE/status effects.
/// Returns `(direct_pops, direct_cash, needs_aura_recompute, grid_mutated)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_extra_tower(
    t_idx: usize,
    towers: &mut [Tower],
    bloons: &mut Vec<Bloon>,
    grid: &SpatialGrid,
    projectiles: &mut Vec<Projectile>,
    scratch_children: &mut Vec<Bloon>,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    boost_speed_mult: f32,
    cfg: &GameConfig,
    map: &BattleMap,
) -> (u64, i32, bool, bool) {
    let mut direct_pops = 0u64;
    let mut direct_cash = 0i32;
    let mut aura_changed = false;
    let mut grid_mutated = false;

    let rate_mult = boost_speed_mult * towers[t_idx].village_rate_mult;
    {
        let t = &mut towers[t_idx];
        if t.ability_cooldown > 0.0 {
            t.ability_cooldown = (t.ability_cooldown - DT).max(0.0);
        }
        if t.ability_active_s > 0.0 {
            t.ability_active_s = (t.ability_active_s - DT).max(0.0);
            if t.ability_active_s <= 0.0 && t.kind == TowerKind::MonkeyVillage {
                aura_changed = true;
            }
        }
        if t.attack_timer > 0.0 {
            t.attack_timer -= DT * rate_mult;
        }
        if t.secondary_timer > 0.0 {
            t.secondary_timer -= DT * rate_mult;
        }
        if t.tertiary_timer > 0.0 && t.kind != TowerKind::Cobra {
            t.tertiary_timer -= DT * rate_mult;
        }
    }

    if bloons.is_empty() {
        return (0, 0, aura_changed, false);
    }

    let kind = towers[t_idx].kind;
    let ecfg = &cfg.towers.extra;

    match kind {
        TowerKind::NinjaMonkey => {
            let ncfg = &ecfg.ninja_monkey;
            if towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    let cd = if t.path1 >= 1 {
                        ncfg.base_attack_cooldown_s / ncfg.discipline_rate_mult
                    } else {
                        ncfg.base_attack_cooldown_s
                    };
                    t.attack_timer += cd;
                    t.attack_count += 1;

                    let base_ang = (ty - t.y).atan2(tx - t.x);
                    // Flash Bomb every 4th throw (x-3): AoE stun + pops Lead & Black!
                    if t.path2 >= 3 && (t.attack_count % ncfg.flash_bomb_every == 0) {
                        let mut pr = mk_proj(
                            ProjectileKind::FlashBomb,
                            t,
                            t.x,
                            t.y,
                            base_ang.cos() * ncfg.projectile_speed,
                            base_ang.sin() * ncfg.projectile_speed,
                            7.0,
                            ncfg.flash_bomb_pierce,
                            1,
                            DamageType::Normal,
                            ncfg.projectile_lifetime_s,
                        );
                        pr.blast_radius = ncfg.flash_bomb_radius;
                        pr.stun_s = ncfg.flash_bomb_stun_s;
                        projectiles.push(pr);
                    } else {
                        let count: usize = if t.path1 >= 4 {
                            5
                        } else if t.path1 >= 3 {
                            2
                        } else {
                            1
                        };
                        let pierce = if t.path1 >= 2 {
                            ncfg.sharp_shurikens_pierce
                        } else {
                            ncfg.base_pierce
                        };
                        let spread = 0.14_f32;
                        for k in 0..count {
                            let offset = (k as f32 - (count as f32 - 1.0) * 0.5) * spread;
                            let ang = base_ang + offset;
                            let mut pr = mk_proj(
                                ProjectileKind::Shuriken,
                                t,
                                t.x,
                                t.y,
                                ang.cos() * ncfg.projectile_speed,
                                ang.sin() * ncfg.projectile_speed,
                                ncfg.projectile_radius,
                                pierce,
                                ncfg.base_damage,
                                DamageType::Sharp,
                                ncfg.projectile_lifetime_s,
                            );
                            if t.path2 >= 1 {
                                pr.homing_turn_rate = ncfg.seeking_turn_rate;
                            }
                            if t.path2 >= 2 && ((t.attack_count + k as u32) % 4 == 0) {
                                pr.push_back_px = ncfg.distraction_push_px;
                            }
                            projectiles.push(pr);
                        }
                    }
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::WizardMonkey => {
            let wcfg = &ecfg.wizard_monkey;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            // Primary Magic Bolt (or Dragon's Breath flame stream on x-3!)
            if towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    let ang = (ty - t.y).atan2(tx - t.x);
                    if p2 >= 3 {
                        t.attack_timer += wcfg.dbreath_cooldown_s;
                        let pr = mk_proj(
                            ProjectileKind::Flame,
                            t,
                            t.x,
                            t.y,
                            ang.cos() * 420.0,
                            ang.sin() * 420.0,
                            9.0,
                            wcfg.dbreath_pierce,
                            1,
                            DamageType::Fire,
                            0.36,
                        );
                        projectiles.push(pr);
                    } else {
                        t.attack_timer += wcfg.base_attack_cooldown_s;
                        let pierce = if p1 >= 1 { wcfg.intense_pierce } else { wcfg.base_pierce };
                        let pr = mk_proj(
                            ProjectileKind::MagicBolt,
                            t,
                            t.x,
                            t.y,
                            ang.cos() * wcfg.projectile_speed,
                            ang.sin() * wcfg.projectile_speed,
                            wcfg.projectile_radius,
                            pierce,
                            wcfg.base_damage,
                            DamageType::Energy,
                            wcfg.projectile_lifetime_s,
                        );
                        projectiles.push(pr);
                    }
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }

            // Secondary: Lightning Bolt (2-x) OR Fireball (x-1)
            if (p1 >= 2 || p2 >= 1) && towers[t_idx].secondary_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let sees_camo = towers[t_idx].detects_camo();
                    if p1 >= 2 {
                        towers[t_idx].secondary_timer += wcfg.lightning_cooldown_s;
                        let (pops, cash, mutd) = apply_instant_aoe(
                            tx,
                            ty,
                            wcfg.lightning_chain_radius,
                            wcfg.lightning_max_hits,
                            1,
                            0,
                            eff_dmg_type(&towers[t_idx], DamageType::Energy),
                            sees_camo,
                            false,
                            0.0,
                            0.0,
                            0.0,
                            bloons,
                            scratch_children,
                            next_id,
                            statuses,
                            cfg,
                            map,
                        );
                        direct_pops += pops;
                        direct_cash += cash;
                        grid_mutated |= mutd;
                    }
                    if p2 >= 1 {
                        towers[t_idx].secondary_timer = towers[t_idx].secondary_timer.max(wcfg.fireball_cooldown_s);
                        let t = &towers[t_idx];
                        let ang = (ty - t.y).atan2(tx - t.x);
                        let mut pr = mk_proj(
                            ProjectileKind::Fireball,
                            t,
                            t.x,
                            t.y,
                            ang.cos() * 440.0,
                            ang.sin() * 440.0,
                            8.0,
                            wcfg.fireball_pierce,
                            1,
                            DamageType::Explosion,
                            0.80,
                        );
                        pr.blast_radius = wcfg.fireball_blast_radius;
                        projectiles.push(pr);
                    }
                }
            }

            // Tertiary: Whirlwind / Tempest Tornado (3-x / 4-x) OR Active Phoenix (x-4)!
            if p1 >= 3 && towers[t_idx].tertiary_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    towers[t_idx].tertiary_timer += wcfg.whirlwind_cooldown_s;
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let push = if p1 >= 4 { wcfg.tempest_push_px } else { wcfg.whirlwind_push_px };
                    let r2 = 60.0_f32 * 60.0;
                    let mut blown = 0usize;
                    let max_blow = if p1 >= 4 { 24 } else { 12 };
                    for b in bloons.iter_mut() {
                        if blown >= max_blow {
                            break;
                        }
                        if cfg.bloons.get(b.kind).is_moab || (b.camo && !towers[t_idx].detects_camo()) {
                            continue;
                        }
                        let dx = b.x - tx;
                        let dy = b.y - ty;
                        if dx * dx + dy * dy <= r2 {
                            b.dist = (b.dist - push).max(0.0);
                            let (nx, ny) = map.path_for_lane(b.is_sent, b.lane_idx).sample_pos(b.dist);
                            b.x = nx;
                            b.y = ny;
                            blown += 1;
                            grid_mutated = true;
                        }
                    }
                }
            } else if towers[t_idx].ability_active_s > 0.0 && towers[t_idx].tertiary_timer <= 0.0 {
                // Active Summon Phoenix (23s): global rapid Fire bolts!
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, true) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    t.tertiary_timer += wcfg.phoenix_attack_cooldown_s;
                    let px = map.width * 0.5;
                    let py = map.height * 0.5;
                    let ang = (ty - py).atan2(tx - px);
                    for s in [-0.08_f32, 0.08_f32] {
                        let a = ang + s;
                        let pr = mk_proj(
                            ProjectileKind::Flame,
                            t,
                            px,
                            py,
                            a.cos() * 620.0,
                            a.sin() * 620.0,
                            8.0,
                            wcfg.phoenix_pierce,
                            1,
                            DamageType::Fire,
                            0.95,
                        );
                        projectiles.push(pr);
                    }
                }
            }
        }
        TowerKind::TackShooter => {
            let tcfg = &ecfg.tack_shooter;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            // Active Blade Maelstrom ability: continuous radial spiral of high-pierce Sharp blades!
            if towers[t_idx].ability_active_s > 0.0 && towers[t_idx].secondary_timer <= 0.0 {
                let t = &mut towers[t_idx];
                t.secondary_timer += 0.08;
                t.attack_count += 1;
                let base_ang = (t.attack_count as f32) * 0.42;
                for k in 0..2 {
                    let ang = base_ang + (k as f32) * std::f32::consts::PI;
                    let pr = mk_proj(
                        ProjectileKind::Blade,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * 480.0,
                        ang.sin() * 480.0,
                        11.0,
                        tcfg.maelstrom_blade_pierce,
                        1,
                        DamageType::Sharp,
                        0.95,
                    );
                    projectiles.push(pr);
                }
            }

            if towers[t_idx].attack_timer <= 0.0 {
                if find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false).is_some() {
                    if p1 >= 4 {
                        // Ring of Fire: instant Fire AoE ring (80 pierce, pops Lead!)
                        towers[t_idx].attack_timer += tcfg.rof_cooldown_s;
                        let (pops, cash, mutd) = apply_instant_aoe(
                            towers[t_idx].x,
                            towers[t_idx].y,
                            towers[t_idx].range(&cfg.towers),
                            tcfg.rof_pierce as usize,
                            1,
                            0,
                            eff_dmg_type(&towers[t_idx], DamageType::Fire),
                            towers[t_idx].detects_camo(),
                            false,
                            0.0,
                            0.0,
                            0.0,
                            bloons,
                            scratch_children,
                            next_id,
                            statuses,
                            cfg,
                            map,
                        );
                        direct_pops += pops;
                        direct_cash += cash;
                        grid_mutated |= mutd;
                    } else {
                        let t = &mut towers[t_idx];
                        let cd = if p1 >= 2 {
                            tcfg.even_faster_cooldown_s
                        } else if p1 >= 1 {
                            tcfg.faster_cooldown_s
                        } else {
                            tcfg.base_attack_cooldown_s
                        };
                        t.attack_timer += cd;
                        let n_tacks: usize = if p1 >= 3 { 16 } else { 8 };
                        let pierce = if p2 >= 3 { tcfg.blade_pierce } else { tcfg.base_pierce };
                        let pkind = if p2 >= 3 { ProjectileKind::Blade } else { ProjectileKind::Tack };
                        let life = (t.range(&cfg.towers) / tcfg.projectile_speed).clamp(0.18, 0.45);
                        for k in 0..n_tacks {
                            let ang = (k as f32 / n_tacks as f32) * TAU;
                            let pr = mk_proj(
                                pkind,
                                t,
                                t.x,
                                t.y,
                                ang.cos() * tcfg.projectile_speed,
                                ang.sin() * tcfg.projectile_speed,
                                tcfg.projectile_radius,
                                pierce,
                                tcfg.base_damage,
                                DamageType::Sharp,
                                life,
                            );
                            projectiles.push(pr);
                        }
                    }
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::MonkeyBuccaneer => {
            let bcfg = &ecfg.monkey_buccaneer;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            if towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    let mult = if p1 >= 3 {
                        bcfg.destroyer_rate_mult
                    } else if p1 >= 1 {
                        bcfg.faster_rate_mult
                    } else {
                        1.0
                    };
                    t.attack_timer += bcfg.base_attack_cooldown_s / mult;
                    let ang = (ty - t.y).atan2(tx - t.x);
                    // Main Dart
                    projectiles.push(mk_proj(
                        ProjectileKind::Dart,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * bcfg.projectile_speed,
                        ang.sin() * bcfg.projectile_speed,
                        bcfg.projectile_radius,
                        bcfg.base_pierce,
                        bcfg.base_damage,
                        DamageType::Sharp,
                        bcfg.projectile_lifetime_s,
                    ));
                    // Grape Shot (2-x): 5 radial sharp grapes!
                    if p1 >= 2 {
                        for k in 0..bcfg.grape_count {
                            let off = (k as f32 - 2.0) * 0.24;
                            let ga = ang + off;
                            projectiles.push(mk_proj(
                                ProjectileKind::Dart,
                                t,
                                t.x,
                                t.y,
                                ga.cos() * 480.0,
                                ga.sin() * 480.0,
                                4.0,
                                bcfg.grape_pierce,
                                1,
                                DamageType::Sharp,
                                0.55,
                            ));
                        }
                    }
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }

            // Cannon Ship (x-3): periodic Explosive cannonball!
            if p2 >= 3 && towers[t_idx].secondary_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    t.secondary_timer += bcfg.cannon_cooldown_s;
                    let ang = (ty - t.y).atan2(tx - t.x);
                    let mut pr = mk_proj(
                        ProjectileKind::Bomb,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * 430.0,
                        ang.sin() * 430.0,
                        7.0,
                        bcfg.cannon_pierce,
                        1,
                        DamageType::Explosion,
                        0.85,
                    );
                    pr.blast_radius = bcfg.cannon_blast_radius;
                    projectiles.push(pr);
                }
            }

            // Aircraft Carrier (4-x): global rapid mini-plane dart stream!
            if p1 >= 4 && towers[t_idx].tertiary_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, true) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    t.tertiary_timer += bcfg.carrier_plane_cooldown_s;
                    let ang = (ty - t.y).atan2(tx - t.x);
                    let mut pr = mk_proj(
                        ProjectileKind::Dart,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * 640.0,
                        ang.sin() * 640.0,
                        5.0,
                        bcfg.carrier_plane_pierce,
                        1,
                        DamageType::Sharp,
                        0.95,
                    );
                    pr.homing_turn_rate = 6.0;
                    projectiles.push(pr);
                }
            }
        }
        TowerKind::MonkeySub => {
            let scfg = &ecfg.monkey_sub;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            if towers[t_idx].sub_submerged && p1 >= 3 {
                // Submerge & Support (3-x) / Bloontonium Reactor (4-x): continuous decamo + radiation pulse!
                if towers[t_idx].attack_timer <= 0.0 {
                    let is_reactor = p1 >= 4;
                    towers[t_idx].attack_timer += if is_reactor {
                        scfg.reactor_pulse_s
                    } else {
                        scfg.submerge_pulse_s
                    };
                    let (pops, cash, mutd) = apply_instant_aoe(
                        towers[t_idx].x,
                        towers[t_idx].y,
                        towers[t_idx].range(&cfg.towers),
                        if is_reactor { scfg.reactor_pierce as usize } else { 100 },
                        if is_reactor { 1 } else { 0 },
                        0,
                        eff_dmg_type(&towers[t_idx], DamageType::Energy),
                        true,
                        true, // strips Camo!
                        0.0,
                        0.0,
                        0.0,
                        bloons,
                        scratch_children,
                        next_id,
                        statuses,
                        cfg,
                        map,
                    );
                    direct_pops += pops;
                    direct_cash += cash;
                    grid_mutated |= mutd;
                }
            } else {
                // Surfaced Sub: homing darts (+ Twin Guns 2x + Airburst 3-way split + Advanced Intel global vision!)
                if towers[t_idx].attack_timer <= 0.0 {
                    if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                        let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                        let t = &mut towers[t_idx];
                        let mult = if p2 >= 1 { scfg.twin_guns_rate_mult } else { 1.0 };
                        t.attack_timer += scfg.base_attack_cooldown_s / mult;
                        let ang = (ty - t.y).atan2(tx - t.x);
                        let mut pr = mk_proj(
                            if p2 >= 2 { ProjectileKind::AirburstDart } else { ProjectileKind::Dart },
                            t,
                            t.x,
                            t.y,
                            ang.cos() * scfg.projectile_speed,
                            ang.sin() * scfg.projectile_speed,
                            scfg.projectile_radius,
                            scfg.base_pierce,
                            scfg.base_damage,
                            DamageType::Sharp,
                            scfg.projectile_lifetime_s,
                        );
                        pr.homing_turn_rate = 14.0;
                        if p2 >= 2 {
                            pr.split_count = scfg.airburst_split_count;
                        }
                        projectiles.push(pr);
                    } else {
                        towers[t_idx].attack_timer = 0.0;
                    }
                }
                // Ballistic Missile (x-3): homing Explosive missile with +3 MOAB bonus!
                if p2 >= 3 && towers[t_idx].secondary_timer <= 0.0 {
                    if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                        let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                        let t = &mut towers[t_idx];
                        t.secondary_timer += scfg.ballistic_cooldown_s;
                        let ang = (ty - t.y).atan2(tx - t.x);
                        let mut pr = mk_proj(
                            ProjectileKind::Missile,
                            t,
                            t.x,
                            t.y,
                            ang.cos() * 520.0,
                            ang.sin() * 520.0,
                            7.0,
                            scfg.ballistic_pierce,
                            3,
                            DamageType::Explosion,
                            1.10,
                        );
                        pr.homing_turn_rate = 10.0;
                        pr.blast_radius = scfg.ballistic_blast_radius;
                        pr.moab_bonus = scfg.ballistic_moab_bonus;
                        projectiles.push(pr);
                    }
                }
            }
        }
        TowerKind::BombTower => {
            let bcfg = &ecfg.bomb_tower;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;
            if towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    let cd = if p2 >= 2 {
                        bcfg.base_attack_cooldown_s / bcfg.missile_rate_mult
                    } else {
                        bcfg.base_attack_cooldown_s
                    };
                    t.attack_timer += cd;
                    let ang = (ty - t.y).atan2(tx - t.x);
                    let pierce = if p1 >= 4 {
                        bcfg.impact_pierce
                    } else if p2 >= 1 {
                        bcfg.bigger_bombs_pierce
                    } else {
                        bcfg.base_pierce
                    };
                    let blast_r = if p2 >= 1 || p1 >= 4 {
                        bcfg.bigger_bombs_radius
                    } else {
                        bcfg.base_blast_radius
                    };
                    let mut pr = mk_proj(
                        ProjectileKind::Bomb,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * bcfg.projectile_speed,
                        ang.sin() * bcfg.projectile_speed,
                        bcfg.projectile_radius,
                        pierce,
                        bcfg.base_damage,
                        DamageType::Explosion,
                        bcfg.projectile_lifetime_s,
                    );
                    pr.blast_radius = blast_r;
                    if p2 >= 3 {
                        pr.moab_bonus = bcfg.mauler_moab_bonus;
                    }
                    if p1 >= 4 {
                        pr.stun_s = bcfg.impact_stun_s;
                    } else if p1 >= 3 {
                        pr.split_count = 8;
                        pr.split_is_cluster = true;
                    } else if p1 >= 2 {
                        pr.split_count = 8;
                        pr.split_is_cluster = false;
                    }
                    projectiles.push(pr);
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::MortarTower => {
            let mcfg = &ecfg.mortar_tower;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            // Active Pop and Awe ability: global stun + damage pulse every 0.5s!
            if towers[t_idx].ability_active_s > 0.0 && towers[t_idx].secondary_timer <= 0.0 {
                towers[t_idx].secondary_timer += 0.50;
                let (pops, cash, mutd) = apply_instant_aoe(
                    map.width * 0.5,
                    map.height * 0.5,
                    900.0,
                    200,
                    1,
                    0,
                    eff_dmg_type(&towers[t_idx], DamageType::Explosion),
                    true,
                    p2 >= 3,
                    0.75,
                    0.0,
                    0.0,
                    bloons,
                    scratch_children,
                    next_id,
                    statuses,
                    cfg,
                    map,
                );
                direct_pops += pops;
                direct_cash += cash;
                grid_mutated |= mutd;
            }

            if towers[t_idx].attack_timer <= 0.0 {
                // Aim at front-most bloon (models active human Mortar micro) with authentic shell scatter
                // that shrinks once Path 1 tier 1 (Increased Accuracy) is purchased.
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, true) {
                    let (aim_x, aim_y) = (bloons[bi].x, bloons[bi].y);
                    towers[t_idx].mortar_target = [aim_x, aim_y];
                    let shot_seq = towers[t_idx].attack_count;
                    towers[t_idx].attack_count = shot_seq.wrapping_add(1);
                    let scatter_r = if p1 >= 1 {
                        mcfg.increased_accuracy_scatter_radius
                    } else {
                        mcfg.base_scatter_radius
                    };
                    let (tx, ty) = if scatter_r > 0.0 {
                        let mut z = (towers[t_idx].id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (shot_seq as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            ^ (bloons[bi].id as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        let u0 = ((z & 0xFFFF_FFFF) as f32) / (u32::MAX as f32);
                        let u1 = (((z >> 32) & 0xFFFF_FFFF) as f32) / (u32::MAX as f32);
                        let r = scatter_r * u0.sqrt();
                        let (sn, cs) = (u1 * std::f32::consts::TAU).sin_cos();
                        (aim_x + r * cs, aim_y + r * sn)
                    } else {
                        (aim_x, aim_y)
                    };
                    let mut rate = if p2 >= 1 { mcfg.rapid_reload_rate_mult } else { 1.0 };
                    if p2 >= 4 {
                        rate *= mcfg.pop_awe_rate_mult;
                    }
                    towers[t_idx].attack_timer += mcfg.base_attack_cooldown_s / rate;
                    let radius = if p1 >= 4 {
                        mcfg.big_one_radius
                    } else if p1 >= 2 {
                        mcfg.bigger_blast_radius
                    } else {
                        mcfg.base_blast_radius
                    };
                    let pierce = if p1 >= 4 {
                        mcfg.big_one_pierce
                    } else if p1 >= 2 {
                        mcfg.bigger_blast_pierce
                    } else {
                        mcfg.base_pierce
                    };
                    let dmg = if p1 >= 4 {
                        mcfg.big_one_damage
                    } else if p1 >= 3 {
                        2
                    } else {
                        mcfg.base_damage
                    };
                    let burn_s = if p2 >= 2 { mcfg.burny_duration_s } else { 0.0 };
                    let (pops, cash, mutd) = apply_instant_aoe(
                        tx,
                        ty,
                        radius,
                        pierce as usize,
                        dmg,
                        0,
                        eff_dmg_type(&towers[t_idx], DamageType::Explosion),
                        towers[t_idx].detects_camo() || p2 >= 3,
                        p2 >= 3, // Signal Flare permanently strips Camo!
                        0.0,
                        burn_s,
                        mcfg.burny_tick_s,
                        bloons,
                        scratch_children,
                        next_id,
                        statuses,
                        cfg,
                        map,
                    );
                    direct_pops += pops;
                    direct_cash += cash;
                    grid_mutated |= mutd;
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::IceTower => {
            let icfg = &ecfg.ice_tower;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;
            let ox = towers[t_idx].x;
            let oy = towers[t_idx].y;
            let r = towers[t_idx].range(&cfg.towers);
            let r2 = r * r;
            let sees_camo = towers[t_idx].detects_camo();

            // Arctic Wind (3-x): continuous 50% slow aura to all non-MOAB bloons in range!
            if p1 >= 3 {
                for b in bloons.iter_mut() {
                    if cfg.bloons.get(b.kind).is_moab || (b.camo && !sees_camo) {
                        continue;
                    }
                    let dx = b.x - ox;
                    let dy = b.y - oy;
                    if dx * dx + dy * dy <= r2 {
                        b.apply_slow(0.25, icfg.arctic_wind_slow_mult, statuses);
                    }
                }
            }

            if towers[t_idx].attack_timer <= 0.0 {
                let cd = if p1 >= 1 {
                    icfg.enhanced_cooldown_s
                } else {
                    icfg.base_attack_cooldown_s
                };
                let freeze_s = if p1 >= 4 {
                    icfg.viral_frost_freeze_s
                } else if p1 >= 1 {
                    icfg.enhanced_freeze_s
                } else {
                    icfg.base_freeze_s
                };
                let mut hit_any = false;
                let mut hits = 0usize;
                let max_hits = icfg.base_pierce as usize;
                let can_lead = p1 >= 2 || towers[t_idx].village_mib;
                let with_shards = p2 >= 3;
                let with_perma = p2 >= 2;
                let snap_dmg = if p1 >= 2 { 1 } else { 0 };
                let dmg_type = eff_dmg_type(&towers[t_idx], DamageType::Cold);

                scratch_children.clear();
                let mut i = 0;
                while i < bloons.len() && hits < max_hits {
                    let b = &mut bloons[i];
                    if b.camo && !sees_camo {
                        i += 1;
                        continue;
                    }
                    let dx = b.x - ox;
                    let dy = b.y - oy;
                    if dx * dx + dy * dy > r2 {
                        i += 1;
                        continue;
                    }
                    if cfg.bloons.get(b.kind).is_moab {
                        i += 1;
                        continue;
                    }
                    hit_any = true;
                    hits += 1;
                    b.apply_freeze(freeze_s, can_lead, with_shards, with_perma, &cfg.bloons, statuses);
                    if snap_dmg > 0 {
                        let (pops, cash, alive) = b.apply_damage(
                            snap_dmg,
                            dmg_type,
                            0,
                            &cfg.bloons,
                            map,
                            next_id,
                            scratch_children,
                            statuses,
                        );
                        if pops > 0 {
                            grid_mutated = true;
                        }
                        direct_pops += pops as u64;
                        direct_cash += cash;
                        if !alive {
                            bloons.swap_remove(i);
                            continue;
                        }
                    }
                    i += 1;
                }
                if !scratch_children.is_empty() {
                    grid_mutated = true;
                    // Viral Frost / Deep Freeze keeps freshly spawned children frozen/tagged
                    for ch in scratch_children.iter_mut() {
                        if p2 >= 1 || p1 >= 4 {
                            ch.apply_freeze(freeze_s * 0.75, can_lead, with_shards, with_perma, &cfg.bloons, statuses);
                        }
                        if with_perma {
                            ch.status_flags |= STATUS_PERMAFROST;
                        }
                    }
                    bloons.append(scratch_children);
                }
                if hit_any {
                    towers[t_idx].attack_timer += cd;
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::MonkeyVillage => {
            // 4-x High Energy Beacon periodic Energy beam
            if towers[t_idx].path1 >= 4 && towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    towers[t_idx].attack_timer += 0.85;
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let (pops, cash, mutd) = apply_instant_aoe(
                        tx,
                        ty,
                        36.0,
                        10,
                        2,
                        0,
                        DamageType::Energy,
                        true,
                        false,
                        0.0,
                        0.0,
                        0.0,
                        bloons,
                        scratch_children,
                        next_id,
                        statuses,
                        cfg,
                        map,
                    );
                    direct_pops += pops;
                    direct_cash += cash;
                    grid_mutated |= mutd;
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::Cobra => {
            // COBRA pistol attack (Double Tap 2x rate; Wired Funds / Bloon Adjustment / Attrition / Offensive Push / Misdirection handled in state.rs!)
            let ccfg = &ecfg.cobra;
            if towers[t_idx].attack_timer <= 0.0 {
                if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) {
                    let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                    let t = &mut towers[t_idx];
                    let cd = if t.path2 >= 1 {
                        ccfg.base_attack_cooldown_s / ccfg.double_tap_rate_mult
                    } else {
                        ccfg.base_attack_cooldown_s
                    };
                    t.attack_timer += cd;
                    let ang = (ty - t.y).atan2(tx - t.x);
                    let pr = mk_proj(
                        ProjectileKind::Dart,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * ccfg.projectile_speed,
                        ang.sin() * ccfg.projectile_speed,
                        ccfg.projectile_radius,
                        1,
                        1,
                        DamageType::Sharp,
                        ccfg.projectile_lifetime_s,
                    );
                    projectiles.push(pr);
                } else {
                    towers[t_idx].attack_timer = 0.0;
                }
            }
        }
        TowerKind::HeliPilot => {
            let hcfg = &ecfg.heli_pilot;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            // Fly helicopter smoothly toward front-most visible bloon (models Pursuit / Follow Mouse!)
            if let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, true) {
                let (bx, by) = (bloons[bi].x, bloons[bi].y);
                let t = &mut towers[t_idx];
                let dx = bx - t.plane_x;
                let dy = by - t.plane_y;
                let dist = (dx * dx + dy * dy).sqrt();
                let spd = hcfg.flight_speed * if p2 >= 1 { hcfg.bigger_jets_speed_mult } else { 1.0 };
                let step = spd * DT;
                if dist > 18.0 {
                    let inv = 1.0 / dist;
                    let mv = step.min(dist - 18.0);
                    t.plane_x = (t.plane_x + dx * inv * mv).clamp(16.0, map.width - 16.0);
                    t.plane_y = (t.plane_y + dy * inv * mv).clamp(16.0, map.height - 16.0);
                }
                let ang = dy.atan2(dx);

                // Primary dart volley (2 darts base, 4 darts 1-x Quad Darts, Apache rapid MG!)
                if t.attack_timer <= 0.0 {
                    if p1 >= 4 {
                        t.attack_timer += hcfg.apache_mg_cooldown_s;
                        let pr = mk_proj(
                            ProjectileKind::Dart,
                            t,
                            t.plane_x,
                            t.plane_y,
                            ang.cos() * hcfg.projectile_speed,
                            ang.sin() * hcfg.projectile_speed,
                            hcfg.projectile_radius,
                            hcfg.apache_mg_pierce,
                            hcfg.base_damage,
                            DamageType::Sharp,
                            hcfg.projectile_lifetime_s,
                        );
                        projectiles.push(pr);
                    } else {
                        t.attack_timer += hcfg.base_attack_cooldown_s;
                        let n_darts = if p1 >= 1 { 4 } else { 2 };
                        let perp_x = -ang.sin();
                        let perp_y = ang.cos();
                        for k in 0..n_darts {
                            let off = (k as f32 - (n_darts as f32 - 1.0) * 0.5) * 6.0;
                            let pr = mk_proj(
                                ProjectileKind::Dart,
                                t,
                                t.plane_x + perp_x * off,
                                t.plane_y + perp_y * off,
                                ang.cos() * hcfg.projectile_speed,
                                ang.sin() * hcfg.projectile_speed,
                                hcfg.projectile_radius,
                                hcfg.base_pierce,
                                hcfg.base_damage,
                                DamageType::Sharp,
                                hcfg.projectile_lifetime_s,
                            );
                            projectiles.push(pr);
                        }
                    }
                }

                // Secondary: Razor Rotors (3-x+, Shatter AoE pops Lead & Frozen!) OR Downdraft (x-3+, blows non-MOABs back!)
                if p1 >= 3 && towers[t_idx].secondary_timer <= 0.0 {
                    towers[t_idx].secondary_timer += hcfg.razor_rotors_cooldown_s;
                    let (hx, hy) = (towers[t_idx].plane_x, towers[t_idx].plane_y);
                    let (pops, cash, mutd) = apply_instant_aoe(
                        hx,
                        hy,
                        hcfg.razor_rotors_radius,
                        hcfg.razor_rotors_pierce as usize,
                        1,
                        0,
                        eff_dmg_type(&towers[t_idx], DamageType::Shatter),
                        towers[t_idx].detects_camo(),
                        false,
                        0.0,
                        0.0,
                        0.0,
                        bloons,
                        scratch_children,
                        next_id,
                        statuses,
                        cfg,
                        map,
                    );
                    direct_pops += pops;
                    direct_cash += cash;
                    grid_mutated |= mutd;
                } else if p2 >= 3 && towers[t_idx].secondary_timer <= 0.0 {
                    towers[t_idx].secondary_timer += hcfg.downdraft_cooldown_s;
                    let (hx, hy) = (towers[t_idx].plane_x, towers[t_idx].plane_y);
                    let r2 = hcfg.downdraft_radius * hcfg.downdraft_radius;
                    let sees_camo = towers[t_idx].detects_camo();
                    let mut blown = 0usize;
                    for b in bloons.iter_mut() {
                        if blown >= 6 {
                            break;
                        }
                        if cfg.bloons.get(b.kind).is_moab || (b.camo && !sees_camo) {
                            continue;
                        }
                        let bdx = b.x - hx;
                        let bdy = b.y - hy;
                        if bdx * bdx + bdy * bdy <= r2 {
                            b.dist = (b.dist - hcfg.downdraft_push_px).max(0.0);
                            let (nx, ny) = map.path_for_lane(b.is_sent, b.lane_idx).sample_pos(b.dist);
                            b.x = nx;
                            b.y = ny;
                            blown += 1;
                            grid_mutated = true;
                        }
                    }
                }

                // Tertiary: Apache Dartship (4-x) homing anti-MOAB missiles!
                if p1 >= 4 && towers[t_idx].tertiary_timer <= 0.0 {
                    let t = &mut towers[t_idx];
                    t.tertiary_timer += hcfg.apache_missile_cooldown_s;
                    let mut pr = mk_proj(
                        ProjectileKind::Missile,
                        t,
                        t.plane_x,
                        t.plane_y,
                        ang.cos() * 540.0,
                        ang.sin() * 540.0,
                        7.0,
                        hcfg.apache_missile_pierce,
                        hcfg.apache_missile_damage,
                        DamageType::Explosion,
                        1.0,
                    );
                    pr.homing_turn_rate = 10.0;
                    pr.blast_radius = hcfg.apache_missile_blast_radius;
                    pr.moab_bonus = hcfg.apache_missile_moab_bonus;
                    projectiles.push(pr);
                }
            }
        }
        TowerKind::BoomerangThrower => {
            let bcfg = &ecfg.boomerang_thrower;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            // Glaive Lord (4-x): permanent orbital Shatter glaives shredding everything within 60px!
            if p1 >= 4 && towers[t_idx].secondary_timer <= 0.0 {
                towers[t_idx].secondary_timer += bcfg.orbital_tick_s;
                let (pops, cash, mutd) = apply_instant_aoe(
                    towers[t_idx].x,
                    towers[t_idx].y,
                    bcfg.orbital_radius,
                    bcfg.orbital_pierce as usize,
                    1,
                    0,
                    eff_dmg_type(&towers[t_idx], DamageType::Shatter),
                    towers[t_idx].detects_camo(),
                    false,
                    0.0,
                    0.0,
                    0.0,
                    bloons,
                    scratch_children,
                    next_id,
                    statuses,
                    cfg,
                    map,
                );
                direct_pops += pops;
                direct_cash += cash;
                grid_mutated |= mutd;
            }

            let mut shots = 0u32;
            while towers[t_idx].attack_timer <= 0.0 && shots < 2 {
                let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) else {
                    towers[t_idx].attack_timer = 0.0;
                    break;
                };
                shots += 1;
                let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                let t = &mut towers[t_idx];
                let turbo_on = t.ability_active_s > 0.0;
                let cd = if turbo_on {
                    bcfg.turbo_cooldown_s
                } else if p2 >= 3 {
                    bcfg.bionic_cooldown_s
                } else {
                    bcfg.base_attack_cooldown_s
                };
                t.attack_timer += cd;
                let pierce = if p1 >= 3 {
                    bcfg.ricochet_pierce
                } else if p1 >= 2 {
                    bcfg.glaive_pierce
                } else if p1 >= 1 {
                    bcfg.multi_target_pierce
                } else {
                    bcfg.base_pierce
                } + if p2 >= 3 { 1 } else { 0 };
                let dmg = if turbo_on { bcfg.turbo_damage } else { bcfg.base_damage };
                let base_dt = if p2 >= 2 {
                    DamageType::Fire // Red Hot 'Rangs pops Lead & Frozen!
                } else if p2 >= 1 || p1 >= 4 {
                    DamageType::Shatter // Sonic Boom / Glaive Lord pops Frozen!
                } else {
                    DamageType::Sharp
                };
                let ang = (ty - t.y).atan2(tx - t.x);
                let mut pr = mk_proj(
                    ProjectileKind::Boomerang,
                    t,
                    t.x,
                    t.y,
                    ang.cos() * bcfg.projectile_speed,
                    ang.sin() * bcfg.projectile_speed,
                    bcfg.projectile_radius,
                    pierce,
                    dmg,
                    base_dt,
                    bcfg.projectile_lifetime_s,
                );
                if p1 >= 3 {
                    pr.homing_turn_rate = bcfg.ricochet_turn_rate;
                }
                projectiles.push(pr);
            }
        }
        TowerKind::SuperMonkey => {
            let scfg = &ecfg.super_monkey;
            let p1 = towers[t_idx].path1;
            let p2 = towers[t_idx].path2;

            let mut shots = 0u32;
            while towers[t_idx].attack_timer <= 0.0 && shots < 2 {
                let Some(bi) = find_target_bloon(&towers[t_idx], towers, bloons, grid, cfg, false) else {
                    towers[t_idx].attack_timer = 0.0;
                    break;
                };
                let (tx, ty) = (bloons[bi].x, bloons[bi].y);
                let t = &mut towers[t_idx];
                let cd = if p1 >= 2 || p2 >= 3 {
                    scfg.plasma_attack_cooldown_s
                } else {
                    scfg.base_attack_cooldown_s
                };
                t.attack_timer += cd;
                shots += 1;

                let (dmg, mut pierce, base_dt, count) = if p1 >= 4 {
                    (scfg.temple_damage, scfg.temple_pierce, DamageType::Normal, 3usize)
                } else if p1 >= 3 {
                    (1, scfg.sun_god_pierce, DamageType::Energy, 3usize)
                } else if p2 >= 4 {
                    (scfg.tt_damage, scfg.tt_pierce, DamageType::Energy, 2usize)
                } else if p2 >= 3 {
                    (1, scfg.plasma_pierce, DamageType::Energy, 2usize)
                } else if p1 >= 2 {
                    (1, scfg.plasma_pierce, DamageType::Energy, 1usize)
                } else if p1 >= 1 {
                    (1, scfg.laser_pierce, DamageType::Sharp, 1usize)
                } else {
                    (1, scfg.base_pierce, DamageType::Sharp, 1usize)
                };
                if p2 >= 2 && p1 < 4 && p2 < 4 {
                    pierce += 1;
                }
                let base_ang = (ty - t.y).atan2(tx - t.x);
                let pkind = if p1 >= 1 || p2 >= 3 {
                    ProjectileKind::LaserBeam
                } else {
                    ProjectileKind::Dart
                };
                let spread = if count == 3 { 0.16 } else if count == 2 { 0.10 } else { 0.0 };
                for k in 0..count {
                    let off = (k as f32 - (count as f32 - 1.0) * 0.5) * spread;
                    let ang = base_ang + off;
                    let pr = mk_proj(
                        pkind,
                        t,
                        t.x,
                        t.y,
                        ang.cos() * scfg.projectile_speed,
                        ang.sin() * scfg.projectile_speed,
                        scfg.projectile_radius,
                        pierce,
                        dmg,
                        base_dt,
                        scfg.projectile_lifetime_s,
                    );
                    projectiles.push(pr);
                }
            }
        }
        _ => {}
    }

    if direct_pops > 0 {
        towers[t_idx].pops += direct_pops;
    }
    let scaled_cash = if direct_cash > 0 {
        ((direct_cash as f32) * towers[t_idx].village_cash_mult).round() as i32
    } else {
        0
    };
    (direct_pops, scaled_cash, aura_changed, grid_mutated)
}

/// Triggers Ice Shards radial sharp burst when a frozen `STATUS_ICE_SHARDS`-tagged bloon pops!
#[allow(clippy::too_many_arguments)]
pub fn trigger_ice_shards_burst(
    cx: f32,
    cy: f32,
    bloons: &mut Vec<Bloon>,
    scratch_children: &mut Vec<Bloon>,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    cfg: &GameConfig,
    map: &BattleMap,
) -> (u64, i32) {
    let icfg = &cfg.towers.extra.ice_tower;
    let (pops, cash, _) = apply_instant_aoe(
        cx,
        cy,
        icfg.shards_burst_radius,
        icfg.shards_burst_hits,
        1,
        0,
        DamageType::Sharp,
        false,
        false,
        0.0,
        0.0,
        0.0,
        bloons,
        scratch_children,
        next_id,
        statuses,
        cfg,
        map,
    );
    (pops, cash)
}

#[inline]
pub fn has_ice_shards_trigger(b: &Bloon) -> bool {
    (b.status_flags & (STATUS_FROZEN | STATUS_ICE_SHARDS)) == (STATUS_FROZEN | STATUS_ICE_SHARDS)
}

/// Drops a persistent Spike Factory pile onto the nearest track point within range (works even when bloons.is_empty()!).
pub fn step_spike_factory(
    tower: &mut Tower,
    spike_piles: &mut Vec<RoadSpikePile>,
    boost_speed_mult: f32,
    cfg: &GameConfig,
    map: &BattleMap,
) {
    let fcfg = &cfg.towers.extra.spike_factory;
    if tower.ability_cooldown > 0.0 {
        tower.ability_cooldown = (tower.ability_cooldown - DT).max(0.0);
    }
    let rate_mult = boost_speed_mult * tower.village_rate_mult;
    if tower.attack_timer > 0.0 {
        tower.attack_timer -= DT * rate_mult;
    }
    if tower.attack_timer > 0.0 {
        return;
    }
    let prod_mult = if tower.path2 >= 2 {
        fcfg.even_faster_rate_mult
    } else if tower.path2 >= 1 {
        fcfg.faster_rate_mult
    } else {
        1.0
    };
    tower.attack_timer += fcfg.base_cooldown_s / prod_mult;

    // Cap total active piles per player to prevent unbounded buildup on empty rounds
    if spike_piles.len() >= 48 {
        return;
    }
    let range = tower.range(&cfg.towers);
    let (sx, sy, dist) = if tower.spike_drop_range == range {
        (tower.spike_drop[0], tower.spike_drop[1], tower.spike_drop[2])
    } else {
        let r2 = range * range;
        let total_len = map.ai_path.total_length.max(1.0);
        // Sample track near tower to find closest valid drop point within range
        let mut best: Option<(f32, f32, f32, f32)> = None;
        let steps = 48usize;
        for k in 0..=steps {
            let d = (k as f32 / steps as f32) * total_len;
            let (px, py) = map.ai_path.sample_pos(d);
            let dx = px - tower.x;
            let dy = py - tower.y;
            let d2 = dx * dx + dy * dy;
            if d2 <= r2 {
                if best.is_none() || d2 < best.unwrap().3 {
                    best = Some((px, py, d, d2));
                }
            }
        }
        let Some((px, py, d, _)) = best else {
            tower.spike_drop_range = range;
            tower.spike_drop = [f32::NAN, 0.0, 0.0];
            return;
        };
        tower.spike_drop_range = range;
        tower.spike_drop = [px, py, d];
        (px, py, d)
    };
    if sx.is_nan() {
        return;
    }
    let pierce = if tower.path1 >= 3 {
        fcfg.spiked_balls_pierce
    } else if tower.path1 >= 1 {
        fcfg.bigger_stacks_pierce
    } else {
        fcfg.base_pierce
    } + tower.village_pierce_bonus;
    let dmg_type = if tower.village_mib {
        DamageType::Normal
    } else if tower.path1 >= 2 {
        DamageType::Shatter
    } else {
        DamageType::Sharp
    };
    let ceram_b = if tower.path1 >= 4 {
        fcfg.spiked_mines_ceram_bonus
    } else if tower.path1 >= 3 {
        fcfg.spiked_balls_ceram_bonus
    } else {
        0
    };
    let moab_b = if tower.path2 >= 3 {
        fcfg.shredr_moab_bonus
    } else {
        0
    };
    spike_piles.push(RoadSpikePile {
        x: sx,
        y: sy,
        dist,
        pierce_left: pierce,
        rounds_left: 2,
        dmg_type,
        ceramic_bonus: ceram_b,
        moab_bonus: moab_b,
        is_mine: tower.path1 >= 4,
    });
}

/// Triggers a 4-0 Spiked Mines Fire explosion when a mine pile is depleted!
#[allow(clippy::too_many_arguments)]
pub fn trigger_spiked_mine_blast(
    cx: f32,
    cy: f32,
    bloons: &mut Vec<Bloon>,
    scratch_children: &mut Vec<Bloon>,
    next_id: &mut u32,
    statuses: &mut BloonStatusTable,
    cfg: &GameConfig,
    map: &BattleMap,
) -> (u64, i32) {
    let fcfg = &cfg.towers.extra.spike_factory;
    let (pops, cash, _) = apply_instant_aoe(
        cx,
        cy,
        fcfg.spiked_mines_blast_radius,
        fcfg.spiked_mines_blast_pierce as usize,
        fcfg.spiked_mines_blast_damage,
        0,
        DamageType::Fire,
        true,
        false,
        0.0,
        0.0,
        0.0,
        bloons,
        scratch_children,
        next_id,
        statuses,
        cfg,
        map,
    );
    (pops, cash)
}
