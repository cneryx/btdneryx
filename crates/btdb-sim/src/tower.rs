use crate::config::{GameConfig, TowersConfig};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TowerKind {
    DartMonkey = 0,
    BananaFarm = 1,
    MonkeyAce = 2,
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
    pub target_cd_s: f32,
}

impl Tower {
    pub fn new(id: u32, kind: TowerKind, x: f32, y: f32, cfg: &TowersConfig) -> Self {
        let base_cost = Self::base_cost(kind, cfg);
        let plane_x = x + if kind == TowerKind::MonkeyAce { cfg.monkey_ace.circle_radius } else { 0.0 };
        Self {
            id,
            kind,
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
            plane_dy: 1.0,
            pineapple_timer: cfg.monkey_ace.pineapple_interval_s * 0.5,
            spectre_next_bomb: false,
            ace_path_cd_s: 0.0,
            target_cd_s: 0.0,
        }
    }

    #[inline]
    pub fn base_cost(kind: TowerKind, cfg: &TowersConfig) -> f32 {
        match kind {
            TowerKind::DartMonkey => cfg.dart_monkey.base_cost,
            TowerKind::BananaFarm => cfg.banana_farm.base_cost,
            TowerKind::MonkeyAce => cfg.monkey_ace.base_cost,
        }
    }

    #[inline]
    pub fn footprint_radius(kind: TowerKind, cfg: &TowersConfig) -> f32 {
        match kind {
            TowerKind::DartMonkey => cfg.dart_monkey.footprint_radius,
            TowerKind::BananaFarm => cfg.banana_farm.footprint_radius,
            TowerKind::MonkeyAce => cfg.monkey_ace.footprint_radius,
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
    }

    #[inline]
    pub fn sell_value(&self, cfg: &TowersConfig) -> f32 {
        (self.total_invested * cfg.sell_ratio).floor() + self.bank_balance
    }

    #[inline]
    pub fn detects_camo(&self) -> bool {
        match self.kind {
            TowerKind::DartMonkey => self.path1 >= 2,
            TowerKind::BananaFarm => false,
            TowerKind::MonkeyAce => self.path2 >= 2,
        }
    }

    #[inline]
    pub fn range(&self, cfg: &TowersConfig) -> f32 {
        match self.kind {
            TowerKind::DartMonkey => {
                if self.smfc_remaining_s > 0.0 {
                    // Exact BTDB1 rule: SMFC 140 base range stacks with Long Range (+25) & Enhanced Eyesight (+25)
                    let mut r = cfg.dart_monkey.smfc_range;
                    if self.path1 >= 1 {
                        r += cfg.dart_monkey.long_range_bonus;
                    }
                    if self.path1 >= 2 {
                        r += cfg.dart_monkey.enhanced_eyesight_bonus;
                    }
                    return r;
                }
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
            TowerKind::BananaFarm => 0.0,
            TowerKind::MonkeyAce => 9999.0, // Global map coverage
        }
    }

    #[inline]
    pub fn has_activated_ability(&self) -> bool {
        (self.kind == TowerKind::DartMonkey && self.path2 == 4)
            || (self.kind == TowerKind::MonkeyAce && self.path2 == 4)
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

    /// Updates Monkey Ace flight position along its selected flight pattern (trig-free rotation!).
    #[inline]
    pub fn step_ace_flight(&mut self, dt: f32, cfg: &GameConfig) {
        if self.kind != TowerKind::MonkeyAce {
            return;
        }
        let ace = &cfg.towers.monkey_ace;
        let (ds, dc) = if ace.flight_speed == 135.0
            && ace.circle_radius == 88.0
            && (dt - (1.0 / 20.0)).abs() < 1e-6
        {
            // Exact (135.0 / 88.0 / 20.0).sin_cos()
            (0.07662925_f32, 0.99705964_f32)
        } else if ace.flight_speed == 135.0
            && ace.circle_radius == 88.0
            && (dt - (1.0 / 32.0)).abs() < 1e-6
        {
            // Exact (135.0 / 88.0 / 32.0).sin_cos()
            (0.047921985_f32, 0.99885106_f32)
        } else {
            #[cold]
            #[inline(never)]
            fn step_sc_cold(v: f32) -> (f32, f32) {
                v.sin_cos()
            }
            let omega = ace.flight_speed / ace.circle_radius.max(1.0);
            step_sc_cold(omega * dt)
        };
        let nc = self.phase_cos * dc - self.phase_sin * ds;
        let ns = self.phase_sin * dc + self.phase_cos * ds;
        // 1-step Newton-Raphson renormalization keeps c^2 + s^2 == 1.0 with zero trig & zero drift
        let inv_n = 0.5 * (3.0 - (nc * nc + ns * ns));
        let c = nc * inv_n;
        let s = ns * inv_n;
        self.phase_cos = c;
        self.phase_sin = s;

        let (cx, cy, r) = match self.flight_path {
            AceFlightPath::CenteredPath => (cfg.map.width * 0.5, cfg.map.height * 0.5, ace.figure_radius * 1.15),
            AceFlightPath::Circle => (self.x, self.y, ace.circle_radius),
            AceFlightPath::FigureInfinite | AceFlightPath::FigureEight => (self.x, self.y, ace.figure_radius),
        };

        let (nx, ny) = match self.flight_path {
            AceFlightPath::Circle | AceFlightPath::CenteredPath => (cx + r * c, cy + r * s),
            AceFlightPath::FigureInfinite => {
                // Horizontal Lissajous figure-8 (∞): sin(2t) = 2*s*c
                (cx + r * c, cy + (r * 0.55) * (2.0 * s * c))
            }
            AceFlightPath::FigureEight => {
                // Vertical figure-8 (8): sin(2t) = 2*s*c
                (cx + (r * 0.55) * (2.0 * s * c), cy + r * c)
            }
        };

        let dx = nx - self.plane_x;
        let dy = ny - self.plane_y;
        if dx * dx + dy * dy > 1e-6 {
            self.plane_dx = dx;
            self.plane_dy = dy;
        }
        self.plane_x = nx.clamp(4.0, cfg.map.width - 4.0);
        self.plane_y = ny.clamp(4.0, cfg.map.height - 4.0);
    }
}
