use crate::config::{GameConfig, TowersConfig};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TowerKind {
    DartMonkey = 0,
    BananaFarm = 1,
    MonkeyAce = 2,
    // Phase 2 Tier-1 Meta Opponent Towers (authentic BTDB1 Mobile/Steam v6.x)
    NinjaMonkey = 3,
    WizardMonkey = 4,
    TackShooter = 5,
    MonkeyBuccaneer = 6,
    MonkeySub = 7,
    BombTower = 8,
    MortarTower = 9,
    IceTower = 10,
    MonkeyVillage = 11,
    // Phase 2 Wave-2 High-ELO Staples (authentic BTDB1 Mobile/Steam v6.x)
    Cobra = 12,
    HeliPilot = 13,
    BoomerangThrower = 14,
    SuperMonkey = 15,
    SpikeFactory = 16,
}

impl TowerKind {
    pub const COUNT: usize = 17;

    #[inline]
    pub fn is_water_tower(self) -> bool {
        matches!(self, Self::MonkeyBuccaneer | Self::MonkeySub)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TargetMode {
    First = 0,
    Last = 1,
    Close = 2,
    Strong = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AceFlightPath {
    Circle = 0,
    FigureInfinite = 1,
    FigureEight = 2,
    CenteredPath = 3,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tower {
    pub id: u32,
    pub kind: TowerKind,
    /// Stable 0..24 observation slot index (`u8::MAX` if unassigned / >24th tower).
    #[serde(default = "default_obs_slot")]
    pub obs_slot: u8,
    pub x: f32,
    pub y: f32,
    pub path1: u8,
    pub path2: u8,
    pub total_invested: f32,
    pub target_mode: TargetMode,
    pub attack_timer: f32,
    pub ability_cooldown: f32,
    pub pops: u64,

    // Dart Monkey: active Super Monkey Fan Club transform timer
    pub smfc_remaining_s: f32,

    // Banana Farm state
    pub bunches_emitted_this_round: u8,
    pub bank_balance: f32,

    // Monkey Ace state
    pub flight_path: AceFlightPath,
    pub flight_phase: f32,
    pub phase_cos: f32,
    pub phase_sin: f32,
    pub plane_x: f32,
    pub plane_y: f32,
    pub plane_dx: f32,
    pub plane_dy: f32,
    pub pineapple_timer: f32,
    pub spectre_next_bomb: bool,
    pub ace_path_cd_s: f32,
    #[serde(default)]
    pub ace_lobe: u8,
    #[serde(default)]
    pub ace_lobe_armed: bool,
    pub target_cd_s: f32,

    // Phase-2 Tier-1 tower timers & state (zero cost in DFA matches!)
    #[serde(default)]
    pub secondary_timer: f32,
    #[serde(default)]
    pub tertiary_timer: f32,
    #[serde(default)]
    pub ability_active_s: f32,
    #[serde(default)]
    pub attack_count: u32,
    #[serde(default)]
    pub mortar_target: [f32; 2],
    #[serde(default)]
    pub sub_submerged: bool,
    /// Cached Spike Factory drop point `[sx, sy, dist]` keyed by `spike_drop_range`.
    #[serde(default)]
    pub spike_drop_range: f32,
    #[serde(default)]
    pub spike_drop: [f32; 3],

    // Cached Village / Reactor aura buffs (recomputed ONLY when a Village/Sub changes!)
    #[serde(default = "default_one")]
    pub village_rate_mult: f32,
    #[serde(default = "default_one")]
    pub village_range_mult: f32,
    #[serde(default)]
    pub village_pierce_bonus: u16,
    #[serde(default)]
    pub village_camo: bool,
    #[serde(default)]
    pub village_mib: bool,
    #[serde(default = "default_one")]
    pub village_cd_mult: f32,
    #[serde(default = "default_one")]
    pub village_cash_mult: f32,
}

fn default_one() -> f32 {
    1.0
}

fn default_obs_slot() -> u8 {
    u8::MAX
}

impl Tower {
    pub fn new(id: u32, kind: TowerKind, x: f32, y: f32, cfg: &TowersConfig) -> Self {
        let base_cost = Self::base_cost(kind, cfg);
        let plane_x = x + if kind == TowerKind::MonkeyAce { cfg.monkey_ace.circle_radius } else { 0.0 };
        Self {
            id,
            kind,
            obs_slot: u8::MAX,
            x,
            y,
            path1: 0,
            path2: 0,
            total_invested: base_cost,
            target_mode: TargetMode::First,
            attack_timer: 0.0,
            ability_cooldown: 0.0,
            pops: 0,
            smfc_remaining_s: 0.0,
            bunches_emitted_this_round: 0,
            bank_balance: 0.0,
            flight_path: AceFlightPath::Circle,
            flight_phase: 0.0,
            phase_cos: 1.0,
            phase_sin: 0.0,
            plane_x,
            plane_y: y,
            plane_dx: 0.0,
            plane_dy: -1.0,
            pineapple_timer: cfg.monkey_ace.pineapple_interval_s * 0.5,
            spectre_next_bomb: false,
            ace_path_cd_s: 0.0,
            ace_lobe: 0,
            ace_lobe_armed: false,
            target_cd_s: 0.0,
            secondary_timer: 0.0,
            tertiary_timer: 0.0,
            ability_active_s: 0.0,
            attack_count: 0,
            mortar_target: [x, y],
            sub_submerged: false,
            spike_drop_range: -1.0,
            spike_drop: [0.0; 3],
            village_rate_mult: 1.0,
            village_range_mult: 1.0,
            village_pierce_bonus: 0,
            village_camo: false,
            village_mib: false,
            village_cd_mult: 1.0,
            village_cash_mult: 1.0,
        }
    }

    #[inline]
    pub fn base_cost(kind: TowerKind, cfg: &TowersConfig) -> f32 {
        match kind {
            TowerKind::DartMonkey => cfg.dart_monkey.base_cost,
            TowerKind::BananaFarm => cfg.banana_farm.base_cost,
            TowerKind::MonkeyAce => cfg.monkey_ace.base_cost,
            TowerKind::NinjaMonkey => cfg.extra.ninja_monkey.base_cost,
            TowerKind::WizardMonkey => cfg.extra.wizard_monkey.base_cost,
            TowerKind::TackShooter => cfg.extra.tack_shooter.base_cost,
            TowerKind::MonkeyBuccaneer => cfg.extra.monkey_buccaneer.base_cost,
            TowerKind::MonkeySub => cfg.extra.monkey_sub.base_cost,
            TowerKind::BombTower => cfg.extra.bomb_tower.base_cost,
            TowerKind::MortarTower => cfg.extra.mortar_tower.base_cost,
            TowerKind::IceTower => cfg.extra.ice_tower.base_cost,
            TowerKind::MonkeyVillage => cfg.extra.monkey_village.base_cost,
            TowerKind::Cobra => cfg.extra.cobra.base_cost,
            TowerKind::HeliPilot => cfg.extra.heli_pilot.base_cost,
            TowerKind::BoomerangThrower => cfg.extra.boomerang_thrower.base_cost,
            TowerKind::SuperMonkey => cfg.extra.super_monkey.base_cost,
            TowerKind::SpikeFactory => cfg.extra.spike_factory.base_cost,
        }
    }

    #[inline]
    pub fn footprint_radius(kind: TowerKind, cfg: &TowersConfig) -> f32 {
        match kind {
            TowerKind::DartMonkey => cfg.dart_monkey.footprint_radius,
            TowerKind::BananaFarm => cfg.banana_farm.footprint_radius,
            TowerKind::MonkeyAce => cfg.monkey_ace.footprint_radius,
            TowerKind::NinjaMonkey => cfg.extra.ninja_monkey.footprint_radius,
            TowerKind::WizardMonkey => cfg.extra.wizard_monkey.footprint_radius,
            TowerKind::TackShooter => cfg.extra.tack_shooter.footprint_radius,
            TowerKind::MonkeyBuccaneer => cfg.extra.monkey_buccaneer.footprint_radius,
            TowerKind::MonkeySub => cfg.extra.monkey_sub.footprint_radius,
            TowerKind::BombTower => cfg.extra.bomb_tower.footprint_radius,
            TowerKind::MortarTower => cfg.extra.mortar_tower.footprint_radius,
            TowerKind::IceTower => cfg.extra.ice_tower.footprint_radius,
            TowerKind::MonkeyVillage => cfg.extra.monkey_village.footprint_radius,
            TowerKind::Cobra => cfg.extra.cobra.footprint_radius,
            TowerKind::HeliPilot => cfg.extra.heli_pilot.footprint_radius,
            TowerKind::BoomerangThrower => cfg.extra.boomerang_thrower.footprint_radius,
            TowerKind::SuperMonkey => cfg.extra.super_monkey.footprint_radius,
            TowerKind::SpikeFactory => cfg.extra.spike_factory.footprint_radius,
        }
    }

    #[inline]
    pub fn my_footprint(&self, cfg: &TowersConfig) -> f32 {
        Self::footprint_radius(self.kind, cfg)
    }

    /// BTDB1 2-path upgrade legality (max 4-2 or 2-4).
    pub fn upgrade_cost(&self, path: u8, cfg: &TowersConfig) -> Option<f32> {
        match path {
            0 => {
                if self.path1 >= 4 || (self.path1 >= 2 && self.path2 >= 3) {
                    return None;
                }
                let tier_idx = self.path1 as usize;
                let cost = match self.kind {
                    TowerKind::DartMonkey => cfg.dart_monkey.path1_costs[tier_idx],
                    TowerKind::BananaFarm => cfg.banana_farm.path1_costs[tier_idx],
                    TowerKind::MonkeyAce => cfg.monkey_ace.path1_costs[tier_idx],
                    TowerKind::NinjaMonkey => cfg.extra.ninja_monkey.path1_costs[tier_idx],
                    TowerKind::WizardMonkey => cfg.extra.wizard_monkey.path1_costs[tier_idx],
                    TowerKind::TackShooter => cfg.extra.tack_shooter.path1_costs[tier_idx],
                    TowerKind::MonkeyBuccaneer => cfg.extra.monkey_buccaneer.path1_costs[tier_idx],
                    TowerKind::MonkeySub => cfg.extra.monkey_sub.path1_costs[tier_idx],
                    TowerKind::BombTower => cfg.extra.bomb_tower.path1_costs[tier_idx],
                    TowerKind::MortarTower => cfg.extra.mortar_tower.path1_costs[tier_idx],
                    TowerKind::IceTower => cfg.extra.ice_tower.path1_costs[tier_idx],
                    TowerKind::MonkeyVillage => cfg.extra.monkey_village.path1_costs[tier_idx],
                    TowerKind::Cobra => cfg.extra.cobra.path1_costs[tier_idx],
                    TowerKind::HeliPilot => cfg.extra.heli_pilot.path1_costs[tier_idx],
                    TowerKind::BoomerangThrower => cfg.extra.boomerang_thrower.path1_costs[tier_idx],
                    TowerKind::SuperMonkey => cfg.extra.super_monkey.path1_costs[tier_idx],
                    TowerKind::SpikeFactory => cfg.extra.spike_factory.path1_costs[tier_idx],
                };
                Some(cost)
            }
            1 => {
                if self.path2 >= 4 || (self.path2 >= 2 && self.path1 >= 3) {
                    return None;
                }
                let tier_idx = self.path2 as usize;
                let cost = match self.kind {
                    TowerKind::DartMonkey => cfg.dart_monkey.path2_costs[tier_idx],
                    TowerKind::BananaFarm => cfg.banana_farm.path2_costs[tier_idx],
                    TowerKind::MonkeyAce => cfg.monkey_ace.path2_costs[tier_idx],
                    TowerKind::NinjaMonkey => cfg.extra.ninja_monkey.path2_costs[tier_idx],
                    TowerKind::WizardMonkey => cfg.extra.wizard_monkey.path2_costs[tier_idx],
                    TowerKind::TackShooter => cfg.extra.tack_shooter.path2_costs[tier_idx],
                    TowerKind::MonkeyBuccaneer => cfg.extra.monkey_buccaneer.path2_costs[tier_idx],
                    TowerKind::MonkeySub => cfg.extra.monkey_sub.path2_costs[tier_idx],
                    TowerKind::BombTower => cfg.extra.bomb_tower.path2_costs[tier_idx],
                    TowerKind::MortarTower => cfg.extra.mortar_tower.path2_costs[tier_idx],
                    TowerKind::IceTower => cfg.extra.ice_tower.path2_costs[tier_idx],
                    TowerKind::MonkeyVillage => cfg.extra.monkey_village.path2_costs[tier_idx],
                    TowerKind::Cobra => cfg.extra.cobra.path2_costs[tier_idx],
                    TowerKind::HeliPilot => cfg.extra.heli_pilot.path2_costs[tier_idx],
                    TowerKind::BoomerangThrower => cfg.extra.boomerang_thrower.path2_costs[tier_idx],
                    TowerKind::SuperMonkey => cfg.extra.super_monkey.path2_costs[tier_idx],
                    TowerKind::SpikeFactory => cfg.extra.spike_factory.path2_costs[tier_idx],
                };
                Some(cost)
            }
            _ => None,
        }
    }

    pub fn apply_upgrade(&mut self, path: u8, cost: f32, cfg: &TowersConfig) {
        let old_p1 = self.path1;
        if path == 0 {
            self.path1 += 1;
        } else {
            self.path2 += 1;
        }
        self.total_invested += cost;

        // Rescale mid-round emitted farm bunches proportionally on Path-1 upgrades
        // (crucial for 3-0 Republic [15 bunches] -> 4-0 BRF [6 boxes] mid-round!).
        if self.kind == TowerKind::BananaFarm && path == 0 && !self.is_bank() {
            let old_tot = cfg.banana_farm.bunches_per_round[old_p1 as usize] as u32;
            let new_tot = cfg.banana_farm.bunches_per_round[self.path1 as usize] as u32;
            if old_tot > 0 {
                self.bunches_emitted_this_round =
                    (((self.bunches_emitted_this_round as u32) * new_tot) / old_tot) as u8;
            }
        }

        // Apply initial ability cooldown when unlocking Tier-4 activated abilities (prevents instant buy-sell exploit with 0 delay if initial > 0)
        if self.kind == TowerKind::DartMonkey && path == 1 && self.path2 == 4 {
            self.ability_cooldown = cfg.dart_monkey.smfc_initial_cooldown_s;
        } else if self.kind == TowerKind::MonkeyAce && path == 1 && self.path2 == 4 {
            self.ability_cooldown = cfg.monkey_ace.gz_initial_cooldown_s;
        }
        // Auto-submerge Sub on 3-x Submerge & Support / 4-x Bloontonium Reactor
        if self.kind == TowerKind::MonkeySub && path == 0 && self.path1 >= 3 {
            self.sub_submerged = true;
        }
    }

    #[inline]
    pub fn sell_value(&self, cfg: &TowersConfig) -> f32 {
        (self.total_invested * cfg.sell_ratio).floor() + self.bank_balance
    }

    /// Screen-legal sell value computed purely from visible `(kind, path1, path2)` invested cost
    /// (excludes private `bank_balance` so opponent Monkey Banks / BIAs never leak hidden balance).
    #[inline]
    pub fn visible_sell_value(&self, cfg: &TowersConfig) -> f32 {
        (self.total_invested * cfg.sell_ratio).floor()
    }

    /// Screen-legal expected cash income per round for a Banana Farm based solely on visible `(path1, path2)`.
    /// Returns `0.0` for non-farm towers.
    #[inline]
    pub fn farm_income_per_round(&self, cfg: &TowersConfig) -> f32 {
        if self.kind != TowerKind::BananaFarm {
            return 0.0;
        }
        let fcfg = &cfg.banana_farm;
        if self.is_bank() {
            let p1_idx = (self.path1 as usize).min(2);
            if self.path2 >= 4 {
                fcfg.bia_income_by_p1[p1_idx]
            } else {
                fcfg.bank_income_by_p1[p1_idx]
            }
        } else {
            let p1_idx = (self.path1 as usize).min(4);
            let bunches = fcfg.bunches_per_round[p1_idx] as f32;
            let mut val = fcfg.value_per_bunch[p1_idx];
            if self.path2 >= 2 {
                val *= fcfg.valuable_bananas_mult;
            }
            bunches * val
        }
    }

    #[inline]
    pub fn detects_camo(&self) -> bool {
        if self.village_camo {
            return true;
        }
        match self.kind {
            TowerKind::DartMonkey => self.path1 >= 2,
            TowerKind::BananaFarm => false,
            TowerKind::MonkeyAce => self.path2 >= 2,
            TowerKind::NinjaMonkey => true,
            TowerKind::WizardMonkey => self.path2 >= 2,
            TowerKind::TackShooter => false,
            TowerKind::MonkeyBuccaneer => self.path2 >= 2,
            TowerKind::MonkeySub => self.path1 >= 3, // Submerge & Support / Reactor decamos
            TowerKind::BombTower => false,
            TowerKind::MortarTower => self.path2 >= 3, // Signal Flare hits & strips Camo
            TowerKind::IceTower => false,
            TowerKind::MonkeyVillage => self.path2 >= 2,
            TowerKind::Cobra => false, // Misdirection ability hits Camo directly
            TowerKind::HeliPilot => self.path2 >= 2, // IFR
            TowerKind::BoomerangThrower => false,
            TowerKind::SuperMonkey => self.path1 >= 4, // Temple sees Camo natively
            TowerKind::SpikeFactory => true, // Track spikes pop Camo natively!
        }
    }

    #[inline]
    pub fn pops_lead(&self) -> bool {
        if self.village_mib {
            return true;
        }
        match self.kind {
            TowerKind::DartMonkey => self.path1 >= 4, // Juggernaut only (3-0 Spike-o-pult cannot pop Leads!)
            TowerKind::BananaFarm | TowerKind::MonkeyVillage | TowerKind::Cobra => false,
            TowerKind::MonkeyAce => self.path1 >= 4, // Spectre only (0-1 Exploding Pineapple is unreliable along the flight path)
            TowerKind::NinjaMonkey => self.path2 >= 3,                  // Flash Bomb
            TowerKind::WizardMonkey => self.path1 >= 2 || self.path2 >= 1, // Lightning / Fireball (0-0 Wizard cannot pop Leads!)
            TowerKind::TackShooter => self.path1 >= 4,                  // Ring of Fire
            TowerKind::MonkeyBuccaneer => self.path2 >= 3,              // Cannon Ship
            TowerKind::MonkeySub => self.path1 >= 4 || self.path2 >= 3, // Reactor / Ballistic Missile
            TowerKind::BombTower | TowerKind::MortarTower => true,
            TowerKind::IceTower => self.path1 >= 2,                     // Snap Freeze / Viral Frost
            TowerKind::HeliPilot => self.path1 >= 3,                    // Razor Rotors / Apache
            TowerKind::BoomerangThrower => self.path2 >= 2 || self.path1 >= 4, // Red Hot Rangs / Glaive Lord
            TowerKind::SuperMonkey => self.path1 >= 2 || self.path2 >= 3, // Plasma / Robo-Sun-Temple
            TowerKind::SpikeFactory => self.path1 >= 2,                 // White Hot Spikes (Path 1!)
        }
    }

    #[inline]
    pub fn range(&self, cfg: &TowersConfig) -> f32 {
        let base_r = match self.kind {
            TowerKind::DartMonkey => {
                if self.smfc_remaining_s > 0.0 {
                    let mut r = cfg.dart_monkey.smfc_range;
                    if self.path1 >= 1 {
                        r += cfg.dart_monkey.long_range_bonus;
                    }
                    if self.path1 >= 2 {
                        r += cfg.dart_monkey.enhanced_eyesight_bonus;
                    }
                    r
                } else {
                    let mut r = cfg.dart_monkey.base_range;
                    if self.path1 >= 1 {
                        r += cfg.dart_monkey.long_range_bonus;
                    }
                    if self.path1 >= 2 {
                        r += cfg.dart_monkey.enhanced_eyesight_bonus;
                    }
                    if self.path1 >= 4 {
                        r += cfg.dart_monkey.juggernaut_range_bonus;
                    }
                    r
                }
            }
            TowerKind::BananaFarm => 0.0,
            TowerKind::MonkeyAce | TowerKind::MortarTower => return 9999.0,
            TowerKind::NinjaMonkey => {
                let mut r = cfg.extra.ninja_monkey.base_range;
                if self.path1 >= 1 {
                    r += cfg.extra.ninja_monkey.discipline_range_bonus;
                }
                r
            }
            TowerKind::WizardMonkey => cfg.extra.wizard_monkey.base_range,
            TowerKind::TackShooter => {
                let mut r = cfg.extra.tack_shooter.base_range;
                if self.path2 >= 1 {
                    r += cfg.extra.tack_shooter.extra_range_bonus;
                }
                if self.path2 >= 2 {
                    r += cfg.extra.tack_shooter.super_range_bonus;
                }
                if self.path1 >= 4 {
                    r = r.max(cfg.extra.tack_shooter.rof_radius);
                }
                r
            }
            TowerKind::MonkeyBuccaneer => {
                let mut r = cfg.extra.monkey_buccaneer.base_range;
                if self.path2 >= 1 {
                    r += cfg.extra.monkey_buccaneer.longer_range_bonus;
                }
                r
            }
            TowerKind::MonkeySub => {
                let mut r = cfg.extra.monkey_sub.base_range;
                if self.path1 >= 1 {
                    r += cfg.extra.monkey_sub.longer_range_bonus;
                }
                r
            }
            TowerKind::BombTower => {
                let mut r = cfg.extra.bomb_tower.base_range;
                if self.path1 >= 1 {
                    r += cfg.extra.bomb_tower.extra_range_bonus;
                }
                if self.path2 >= 2 {
                    r += cfg.extra.bomb_tower.missile_range_bonus;
                }
                r
            }
            TowerKind::IceTower => {
                let mut r = cfg.extra.ice_tower.base_range;
                if self.path1 >= 1 {
                    r += cfg.extra.ice_tower.enhanced_range_bonus;
                }
                if self.path1 >= 3 {
                    r = r.max(cfg.extra.ice_tower.arctic_wind_radius);
                }
                r
            }
            TowerKind::MonkeyVillage => {
                if self.path1 >= 1 {
                    cfg.extra.monkey_village.bigger_beacon_range
                } else {
                    cfg.extra.monkey_village.base_range
                }
            }
            TowerKind::Cobra => cfg.extra.cobra.base_range,
            TowerKind::HeliPilot => cfg.extra.heli_pilot.base_range,
            TowerKind::BoomerangThrower => cfg.extra.boomerang_thrower.base_range,
            TowerKind::SuperMonkey => {
                let mut r = cfg.extra.super_monkey.base_range;
                if self.path2 >= 1 {
                    r += cfg.extra.super_monkey.super_range_bonus;
                }
                if self.path2 >= 2 {
                    r += cfg.extra.super_monkey.epic_range_bonus;
                }
                r
            }
            TowerKind::SpikeFactory => cfg.extra.spike_factory.base_range,
        };
        if self.kind == TowerKind::MonkeyVillage {
            base_r
        } else {
            base_r * self.village_range_mult
        }
    }

    #[inline]
    pub fn has_activated_ability(&self) -> bool {
        self.path2 == 4 && self.kind != TowerKind::BananaFarm
    }

    /// 7-dim functional capability vector `[can_camo, can_lead, is_aoe, is_moab_dps, is_stall, is_eco, is_water]`
    /// for Phase-2 opponent-tower generalization.
    #[inline]
    pub fn capability_tags(&self) -> [f32; 7] {
        let can_camo = if self.detects_camo() { 1.0 } else { 0.0 };
        let can_lead = if self.pops_lead() { 1.0 } else { 0.0 };
        let is_aoe = if match self.kind {
            TowerKind::TackShooter | TowerKind::BombTower | TowerKind::MortarTower | TowerKind::IceTower => true,
            TowerKind::WizardMonkey => self.path1 >= 2 || self.path2 >= 1,
            TowerKind::MonkeySub => self.path1 >= 4 || self.path2 >= 2,
            TowerKind::MonkeyBuccaneer => self.path2 >= 3,
            TowerKind::MonkeyAce => self.path2 >= 4 || self.path1 >= 4,
            TowerKind::BoomerangThrower => self.path1 >= 3,
            TowerKind::HeliPilot => self.path1 >= 3,
            TowerKind::SuperMonkey => self.path2 >= 4,
            TowerKind::SpikeFactory => self.path1 >= 4 || self.path2 >= 4,
            _ => false,
        } {
            1.0
        } else {
            0.0
        };
        let is_moab_dps = if match self.kind {
            TowerKind::DartMonkey => self.path2 == 4,
            TowerKind::MonkeyAce => self.path1 >= 4 || self.path2 >= 4,
            TowerKind::NinjaMonkey => self.path1 >= 4,
            TowerKind::MonkeyBuccaneer => self.path1 >= 3 || self.path2 == 4,
            TowerKind::MonkeySub => self.path2 >= 3,
            TowerKind::BombTower => self.path2 >= 3,
            TowerKind::WizardMonkey => self.path2 == 4,
            TowerKind::HeliPilot => self.path1 >= 4,
            TowerKind::BoomerangThrower => self.path2 >= 4,
            TowerKind::SuperMonkey => true,
            TowerKind::SpikeFactory => self.path2 >= 3,
            TowerKind::Cobra => self.path2 >= 4,
            _ => false,
        } {
            1.0
        } else {
            0.0
        };
        let is_stall = if match self.kind {
            TowerKind::IceTower => true,
            TowerKind::NinjaMonkey => self.path2 >= 2,
            TowerKind::WizardMonkey => self.path1 >= 3,
            TowerKind::BombTower => self.path1 >= 4,
            TowerKind::MortarTower => self.path2 == 4,
            TowerKind::HeliPilot => self.path2 >= 3,
            _ => false,
        } {
            1.0
        } else {
            0.0
        };
        let is_eco = if self.kind == TowerKind::BananaFarm
            || (self.kind == TowerKind::MonkeyVillage && self.path1 >= 3)
            || (self.kind == TowerKind::Cobra && self.path1 >= 1)
            || (self.kind == TowerKind::HeliPilot && self.path2 >= 4)
        {
            1.0
        } else {
            0.0
        };
        let is_water = if self.kind.is_water_tower() { 1.0 } else { 0.0 };
        [can_camo, can_lead, is_aoe, is_moab_dps, is_stall, is_eco, is_water]
    }

    #[inline]
    pub fn is_bank(&self) -> bool {
        self.kind == TowerKind::BananaFarm && self.path2 >= 3
    }

    #[inline]
    pub fn bank_capacity(&self, cfg: &TowersConfig) -> f32 {
        if self.path2 >= 4 {
            cfg.banana_farm.bia_capacity
        } else {
            cfg.banana_farm.bank_capacity
        }
    }

    #[inline]
    pub fn plane_angle(&self) -> f32 {
        self.plane_dy.atan2(self.plane_dx)
    }

    /// Unit flight direction `(cos, sin)` without any trig calls.
    #[inline]
    pub fn plane_dir_cos_sin(&self) -> (f32, f32) {
        let d2 = self.plane_dx * self.plane_dx + self.plane_dy * self.plane_dy;
        if d2 > 1e-12 {
            let inv = 1.0 / d2.sqrt();
            (self.plane_dx * inv, self.plane_dy * inv)
        } else {
            (0.0, 1.0)
        }
    }

    /// Switches Monkey Ace flight path continuously without teleporting plane position or heading.
    /// When entering Figure Eight / Figure Infinite, selects the lobe matching the plane's current
    /// half-plane and disarms crossing hysteresis so rapid cycles can lock onto a single lobe.
    #[inline]
    pub fn set_ace_path(&mut self, path: AceFlightPath) {
        self.flight_path = path;
        match path {
            AceFlightPath::FigureEight => {
                self.ace_lobe = if self.plane_y <= self.y { 0 } else { 1 };
                self.ace_lobe_armed = false;
            }
            AceFlightPath::FigureInfinite => {
                self.ace_lobe = if self.plane_x <= self.x { 0 } else { 1 };
                self.ace_lobe_armed = false;
            }
            AceFlightPath::Circle | AceFlightPath::CenteredPath => {
                self.ace_lobe = 0;
                self.ace_lobe_armed = false;
            }
        }
    }

    /// Updates Monkey Ace flight using continuous, constant-speed, bounded turn-rate steering
    /// over authentic BTDB1 tangent-circle geometry (zero trig, zero teleporting on path switches!).
    #[inline]
    pub fn step_ace_flight(&mut self, dt: f32, cfg: &GameConfig) {
        if self.kind != TowerKind::MonkeyAce {
            return;
        }
        let ace = &cfg.towers.monkey_ace;
        let v = ace.flight_speed;
        let r_turn = ace.turn_radius.max(1.0);
        let max_turn = (v / r_turn) * dt;

        // Ensure unit heading vector (plane_dx, plane_dy) stays strictly normalized.
        let h2 = self.plane_dx * self.plane_dx + self.plane_dy * self.plane_dy;
        let (mut hx, mut hy) = if h2 > 1e-8 {
            if (h2 - 1.0).abs() < 1e-3 {
                let inv_n = 0.5 * (3.0 - h2);
                (self.plane_dx * inv_n, self.plane_dy * inv_n)
            } else {
                let inv_n = 1.0 / h2.sqrt();
                (self.plane_dx * inv_n, self.plane_dy * inv_n)
            }
        } else {
            (0.0, 1.0)
        };

        let (lx, ly, r, dir) = match self.flight_path {
            // Live BTDB1 v6.24 Sandbox measured: Circle orbits CCW in canonical left-pitch Y-down (CW on right pitch)
            AceFlightPath::Circle => (self.x, self.y, ace.circle_radius.max(1.0), -1.0_f32),
            AceFlightPath::CenteredPath => {
                (cfg.map.width * 0.5, cfg.map.height * 0.5, ace.circle_radius.max(1.0), -1.0_f32)
            }
            AceFlightPath::FigureEight => {
                let r8 = ace.figure_radius.max(1.0);
                // Hysteresis crossing switch: arm outside 0.45*R_8, flip once at closest approach inside 0.28*R_8.
                let pdx = self.plane_x - self.x;
                let pdy = self.plane_y - self.y;
                let pad_d2 = pdx * pdx + pdy * pdy;
                let arm_r = 0.45 * r8;
                let flip_r = 0.28 * r8;
                if !self.ace_lobe_armed {
                    if pad_d2 > arm_r * arm_r {
                        self.ace_lobe_armed = true;
                    }
                } else if pad_d2 < flip_r * flip_r && (pdx * hx + pdy * hy) >= 0.0 {
                    self.ace_lobe ^= 1;
                    self.ace_lobe_armed = false;
                }
                if self.ace_lobe == 0 {
                    // Top lobe (screen Y-down): CW tangent at pad (x, y) is (-1, 0)
                    (self.x, self.y - r8, r8, 1.0_f32)
                } else {
                    // Bottom lobe: CCW tangent at pad (x, y) is (-1, 0)
                    (self.x, self.y + r8, r8, -1.0_f32)
                }
            }
            AceFlightPath::FigureInfinite => {
                let r8 = ace.figure_radius.max(1.0);
                let pdx = self.plane_x - self.x;
                let pdy = self.plane_y - self.y;
                let pad_d2 = pdx * pdx + pdy * pdy;
                let arm_r = 0.45 * r8;
                let flip_r = 0.28 * r8;
                if !self.ace_lobe_armed {
                    if pad_d2 > arm_r * arm_r {
                        self.ace_lobe_armed = true;
                    }
                } else if pad_d2 < flip_r * flip_r && (pdx * hx + pdy * hy) >= 0.0 {
                    self.ace_lobe ^= 1;
                    self.ace_lobe_armed = false;
                }
                if self.ace_lobe == 0 {
                    // Left lobe: CW tangent at pad (x, y) is (0, +1)
                    (self.x - r8, self.y, r8, 1.0_f32)
                } else {
                    // Right lobe: CCW tangent at pad (x, y) is (0, +1)
                    (self.x + r8, self.y, r8, -1.0_f32)
                }
            }
        };

        // Midpoint vector-field orbit guidance: unit tangent blended with clamped radial convergence pull.
        // Evaluating at the half-step kills Euler outward drift so the plane hugs R_c and R_8 to sub-pixel accuracy.
        let half_step = 0.5 * v * dt;
        let rx = self.plane_x + hx * half_step - lx;
        let ry = self.plane_y + hy * half_step - ly;
        let dist_sq = rx * rx + ry * ry;
        let (ux, uy, dist) = if dist_sq > 1e-4 {
            let inv_d = 1.0 / dist_sq.sqrt();
            (rx * inv_d, ry * inv_d, dist_sq * inv_d)
        } else {
            (1.0, 0.0, 0.0)
        };
        let tx = -dir * uy;
        let ty = dir * ux;
        let k_rad = (((dist - r) / r) * 2.5).clamp(-1.0, 1.0);
        let dx_des = tx - k_rad * ux;
        let dy_des = ty - k_rad * uy;
        let d_len2 = dx_des * dx_des + dy_des * dy_des;
        let (ndx, ndy) = if d_len2 > 1e-6 {
            let inv_l = 1.0 / d_len2.sqrt();
            (dx_des * inv_l, dy_des * inv_l)
        } else {
            (tx, ty)
        };

        // Bounded turn-rate rotation (zero trig: Taylor sin/cos valid for |dtheta| <= ~0.2 rad + NR renorm).
        let dot = hx * ndx + hy * ndy;
        let cross = hx * ndy - hy * ndx;
        let dtheta = if dot < 0.0 {
            if cross >= 0.0 { max_turn } else { -max_turn }
        } else {
            cross.clamp(-max_turn, max_turn)
        };
        let dt2 = dtheta * dtheta;
        let sd = dtheta * (1.0 - dt2 * (1.0 / 6.0));
        let cd = 1.0 - 0.5 * dt2;
        let nhx = hx * cd - hy * sd;
        let nhy = hy * cd + hx * sd;
        let inv_h = 0.5 * (3.0 - (nhx * nhx + nhy * nhy));
        hx = nhx * inv_h;
        hy = nhy * inv_h;

        self.plane_dx = hx;
        self.plane_dy = hy;
        // Authentic BTDB1 Ace physics: planes follow their true orbit smoothly past map edges
        // (never wall-clamping/hovering along the pitch border!).
        self.plane_x += hx * v * dt;
        self.plane_y += hy * v * dt;
    }
}
