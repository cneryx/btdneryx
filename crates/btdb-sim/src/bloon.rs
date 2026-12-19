use crate::config::{BloonKind, BloonsConfig, RoundsConfig};
use crate::map::OffsideMap;
use serde::{Deserialize, Serialize};

pub const STATUS_FROZEN: u8 = 1 << 0;
pub const STATUS_STUNNED: u8 = 1 << 1;
pub const STATUS_SLOWED: u8 = 1 << 2;
pub const STATUS_BURNING: u8 = 1 << 3;
pub const STATUS_ICE_SHARDS: u8 = 1 << 4;
pub const STATUS_PERMAFROST: u8 = 1 << 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DamageType {
    Sharp,     // Blocked by Lead & Frozen (Dart, Ninja shuriken, Tack, Boat darts/grapes, Sub darts, Ace darts)
    Shatter,   // Pops Lead & Frozen & Black/White (Spike-o-pult, Juggernaut)
    Explosion, // Pops Lead & Frozen, blocked by Black & Zebra (Pineapple, Spectre Bomb, Bomb, Mortar, Fireball, Cannon Ship)
    Fire,      // Pops Lead & Frozen & Black & White (Ring of Fire, Dragon's Breath, Phoenix, Burny Stuff)
    Energy,    // Pops Lead & Frozen & Black & White (Wizard bolts/Lightning, Bloontonium Reactor)
    Cold,      // Blocked by White, Zebra, Lead (Snap Freeze / Ice Tower)
    Normal,    // Pops EVERYTHING (Ground Zero, MIB-buffed towers, First Strike, MOAB Assassin, Spikes)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bloon {
    // Hot spatial & identity fields packed in first 16 bytes for cache locality
    pub x: f32,
    pub y: f32,
    pub dist: f32,
    pub id: u32,
    pub hp: i32,
    pub regrow_timer: f32,
    pub spawn_round: u32,
    pub kind: BloonKind,
    pub original_kind: BloonKind,
    pub is_sent: bool,
    pub lane_idx: u8,
    pub camo: bool,
    pub regrow: bool,
    pub boosted: bool,
    /// Flat bitmask of active Phase-2 status effects (0 in pure DFA -> single predicted branch!).
    #[serde(default)]
    pub status_flags: u8,
    #[serde(default)]
    pub freeze_s: f32,
    #[serde(default)]
    pub stun_s: f32,
    #[serde(default)]
    pub slow_s: f32,
    #[serde(default)]
    pub slow_mult: f32,
    #[serde(default)]
    pub burn_s: f32,
    #[serde(default)]
    pub burn_tick_s: f32,
}

impl Bloon {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        id: u32,
        kind: BloonKind,
        original_kind: BloonKind,
        dist: f32,
        is_sent: bool,
        camo: bool,
        regrow: bool,
        spawn_round: u32,
        bloons_cfg: &BloonsConfig,
        map: &OffsideMap,
    ) -> Self {
        Self::spawn_on_lane(
            id,
            kind,
            original_kind,
            dist,
            is_sent,
            0,
            camo,
            regrow,
            spawn_round,
            bloons_cfg,
            map,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_on_lane(
        id: u32,
        kind: BloonKind,
        original_kind: BloonKind,
        dist: f32,
        is_sent: bool,
        lane_idx: u8,
        camo: bool,
        regrow: bool,
        spawn_round: u32,
        bloons_cfg: &BloonsConfig,
        map: &OffsideMap,
    ) -> Self {
        let stats = bloons_cfg.get(kind);
        let hp = if stats.is_moab {
            (stats.hp as f32 * RoundsConfig::moab_hp_scale(spawn_round)).round() as i32
        } else {
            stats.hp
        };
        let (x, y) = map.path_for_lane(is_sent, lane_idx).sample_pos(dist);
        Self {
            id,
            kind,
            original_kind,
            hp,
            dist,
            x,
            y,
            is_sent,
            lane_idx,
            camo,
            regrow,
            regrow_timer: bloons_cfg.regrow_interval_s,
            spawn_round,
            boosted: false,
            status_flags: 0,
            freeze_s: 0.0,
            stun_s: 0.0,
            slow_s: 0.0,
            slow_mult: 1.0,
            burn_s: 0.0,
            burn_tick_s: 0.0,
        }
    }

    #[inline]
    pub fn is_frozen(&self) -> bool {
        (self.status_flags & STATUS_FROZEN) != 0 && self.freeze_s > 0.0
    }

    #[inline]
    pub fn apply_freeze(&mut self, duration_s: f32, can_hit_lead: bool, with_shards: bool, with_permafrost: bool, bloons_cfg: &BloonsConfig) {
        let stats = bloons_cfg.get(self.kind);
        if stats.is_moab || self.kind == BloonKind::White || self.kind == BloonKind::Zebra {
            return;
        }
        if self.kind == BloonKind::Lead && !can_hit_lead {
            return;
        }
        self.freeze_s = self.freeze_s.max(duration_s);
        self.status_flags |= STATUS_FROZEN;
        if with_shards {
            self.status_flags |= STATUS_ICE_SHARDS;
        }
        if with_permafrost {
            self.status_flags |= STATUS_PERMAFROST;
        }
    }

    #[inline]
    pub fn apply_stun(&mut self, duration_s: f32, bloons_cfg: &BloonsConfig) {
        if bloons_cfg.get(self.kind).is_moab {
            return;
        }
        self.stun_s = self.stun_s.max(duration_s);
        self.status_flags |= STATUS_STUNNED;
    }

    #[inline]
    pub fn apply_slow(&mut self, duration_s: f32, speed_mult: f32) {
        if (self.status_flags & STATUS_SLOWED) == 0 || speed_mult <= self.slow_mult {
            self.slow_mult = speed_mult.clamp(0.15, 1.0);
        }
        self.slow_s = self.slow_s.max(duration_s);
        self.status_flags |= STATUS_SLOWED;
    }

    #[inline]
    pub fn apply_burn(&mut self, duration_s: f32, tick_s: f32) {
        if (self.status_flags & STATUS_BURNING) == 0 {
            self.burn_tick_s = tick_s;
        }
        self.burn_s = self.burn_s.max(duration_s);
        self.status_flags |= STATUS_BURNING;
    }

    #[inline]
    pub fn is_immune(&self, dmg_type: DamageType, bloons_cfg: &BloonsConfig) -> bool {
        let stats = bloons_cfg.get(self.kind);
        match dmg_type {
            DamageType::Sharp => stats.immune_sharp || self.is_frozen(),
            DamageType::Explosion => stats.immune_explosion,
            DamageType::Cold => {
                self.kind == BloonKind::White
                    || self.kind == BloonKind::Zebra
                    || self.kind == BloonKind::Lead
                    || stats.is_moab
            }
            DamageType::Shatter | DamageType::Fire | DamageType::Energy | DamageType::Normal => false,
        }
    }

    /// Applies `damage` to this bloon, cascading through child layers if popped.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_damage(
        &mut self,
        damage: i32,
        dmg_type: DamageType,
        ceramic_bonus: i32,
        bloons_cfg: &BloonsConfig,
        map: &OffsideMap,
        next_id: &mut u32,
        out_children: &mut Vec<Bloon>,
    ) -> (u32, i32, bool) {
        self.apply_damage_ext(
            damage,
            dmg_type,
            ceramic_bonus,
            0,
            bloons_cfg,
            map,
            next_id,
            out_children,
        )
    }

    /// Extended damage handler supporting MOAB-class bonus damage (e.g. MOAB Mauler / Ballistic Missile).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_damage_ext(
        &mut self,
        damage: i32,
        dmg_type: DamageType,
        ceramic_bonus: i32,
        moab_bonus: i32,
        bloons_cfg: &BloonsConfig,
        map: &OffsideMap,
        next_id: &mut u32,
        out_children: &mut Vec<Bloon>,
    ) -> (u32, i32, bool) {
        if damage <= 0 || self.is_immune(dmg_type, bloons_cfg) {
            return (0, 0, true);
        }

        let stats_pre = bloons_cfg.get(self.kind);
        let effective = damage
            + if self.kind == BloonKind::Ceramic { ceramic_bonus } else { 0 }
            + if stats_pre.is_moab { moab_bonus } else { 0 };

        if effective < self.hp {
            self.hp -= effective;
            return (effective as u32, 0, true);
        }

        // Bloon layer popped! (In BTDB1 Assault Mode, only natural AI bloons give pop cash; opponent-sent bloons give $0!)
        let leftover = effective - self.hp;
        let stats = bloons_cfg.get(self.kind);
        let mut total_pops = self.hp as u32;
        let mut total_cash = if self.is_sent { 0 } else { stats.cash_per_pop };

        let children = stats.children_slice();
        let child_count = children.len();
        if child_count == 0 {
            return (total_pops, total_cash, false);
        }

        let spacing = bloons_cfg.child_spacing_px;
        let path = map.path_for_lane(self.is_sent, self.lane_idx);

        // Fast path (covers ~98% of pops: 1-damage hits with leftover == 0):
        // Avoids initializing the 384-byte DFS stack and skips path.sample_pos for child 0!
        if leftover == 0 {
            let mut moab_scale = -1.0_f32;
            // Reverse order preserves exact LIFO child order & entity ID assignment!
            for i in (0..child_count).rev() {
                let ckind = children[i];
                let cstats = bloons_cfg.get(ckind);
                let chp = if cstats.is_moab {
                    if moab_scale < 0.0 {
                        moab_scale = RoundsConfig::moab_hp_scale(self.spawn_round);
                    }
                    (cstats.hp as f32 * moab_scale).round() as i32
                } else {
                    cstats.hp
                };
                // Child 0 inherits parent's bloon ID (exact BTDB1 behavior: a projectile that popped
                // Pink -> Yellow cannot re-hit the same bloon's child on subsequent ticks!).
                let id = if i == 0 {
                    self.id
                } else {
                    let nid = *next_id;
                    *next_id += 1;
                    nid
                };
                let (cdist, cx, cy) = if i == 0 && self.dist >= 0.0 {
                    (self.dist, self.x, self.y)
                } else {
                    let cd = (self.dist - (i as f32) * spacing).max(0.0);
                    let (px, py) = path.sample_pos(cd);
                    (cd, px, py)
                };
                out_children.push(Bloon {
                    id,
                    kind: ckind,
                    original_kind: self.original_kind,
                    hp: chp,
                    dist: cdist,
                    x: cx,
                    y: cy,
                    is_sent: self.is_sent,
                    lane_idx: self.lane_idx,
                    camo: self.camo && !cstats.is_moab,
                    regrow: self.regrow && !cstats.is_moab,
                    regrow_timer: bloons_cfg.regrow_interval_s,
                    spawn_round: self.spawn_round,
                    boosted: self.boosted,
                    status_flags: self.status_flags & (STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST),
                    freeze_s: 0.0,
                    stun_s: 0.0,
                    slow_s: self.slow_s,
                    slow_mult: self.slow_mult,
                    burn_s: self.burn_s,
                    burn_tick_s: self.burn_tick_s,
                });
            }
            return (total_pops, total_cash, false);
        }

        // Fixed stack DFS buffer for multi-layer damage cascade (Juggernaut vs Ceramic, Spectre Bomb, GZ).
        // Preserves exact LIFO order & entity ID assignment with zero heap allocations!
        let mut stack = [(BloonKind::Red, 0.0_f32, 0_i32); 32];
        let mut stack_len = 0usize;
        for (i, &child_kind) in children.iter().enumerate() {
            let offset = (i as f32) * spacing;
            let child_dist = (self.dist - offset).max(0.0);
            stack[stack_len] = (child_kind, child_dist, leftover);
            stack_len += 1;
        }

        let moab_scale = RoundsConfig::moab_hp_scale(self.spawn_round);
        let mut reused_self_id = false;

        while stack_len > 0 {
            stack_len -= 1;
            let (ckind, cdist, rem_dmg) = stack[stack_len];
            let cstats = bloons_cfg.get(ckind);
            let mut chp = if cstats.is_moab {
                (cstats.hp as f32 * moab_scale).round() as i32
            } else {
                cstats.hp
            };
            let immune = match dmg_type {
                DamageType::Sharp => cstats.immune_sharp,
                DamageType::Explosion => cstats.immune_explosion,
                DamageType::Cold => {
                    ckind == BloonKind::White
                        || ckind == BloonKind::Zebra
                        || ckind == BloonKind::Lead
                        || cstats.is_moab
                }
                DamageType::Shatter
                | DamageType::Fire
                | DamageType::Energy
                | DamageType::Normal => false,
            };
            if rem_dmg > 0 && !immune {
                let eff = if ckind == BloonKind::Ceramic {
                    rem_dmg + ceramic_bonus
                } else {
                    rem_dmg
                };
                if eff >= chp {
                    total_pops += chp as u32;
                    if !self.is_sent {
                        total_cash += cstats.cash_per_pop;
                    }
                    let next_rem = eff - chp;
                    for (j, &grandchild) in cstats.children_slice().iter().enumerate() {
                        debug_assert!(stack_len < stack.len());
                        stack[stack_len] =
                            (grandchild, (cdist - (j as f32) * spacing).max(0.0), next_rem);
                        stack_len += 1;
                    }
                    continue;
                } else {
                    chp -= eff;
                    total_pops += eff as u32;
                }
            }

            let id = if !reused_self_id {
                reused_self_id = true;
                self.id
            } else {
                let nid = *next_id;
                *next_id += 1;
                nid
            };
            let (cx, cy) = if cdist == self.dist && self.dist >= 0.0 {
                (self.x, self.y)
            } else {
                path.sample_pos(cdist)
            };
            out_children.push(Bloon {
                id,
                kind: ckind,
                original_kind: self.original_kind,
                hp: chp,
                dist: cdist,
                x: cx,
                y: cy,
                is_sent: self.is_sent,
                lane_idx: self.lane_idx,
                camo: self.camo && !cstats.is_moab,
                regrow: self.regrow && !cstats.is_moab,
                regrow_timer: bloons_cfg.regrow_interval_s,
                spawn_round: self.spawn_round,
                boosted: self.boosted,
                status_flags: self.status_flags & (STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST),
                freeze_s: 0.0,
                stun_s: 0.0,
                slow_s: self.slow_s,
                slow_mult: self.slow_mult,
                burn_s: self.burn_s,
                burn_tick_s: self.burn_tick_s,
            });
        }

        (total_pops, total_cash, false)
    }

    /// Fast-path projectile/blast damage handler: when a multi-layer bloon pops with `leftover == 0`,
    /// mutates `self` IN-PLACE into child 0 (which keeps `self.id`, `self.x`, `self.y`, `self.dist`)
    /// and pushes only extra siblings (`children[1..]`) to `out_children`, avoiding `swap_remove` +
    /// `SpatialGrid` removal + `extend` + `insert_range` on ~80% of all pops!
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn apply_damage_ext_inplace(
        &mut self,
        damage: i32,
        dmg_type: DamageType,
        ceramic_bonus: i32,
        moab_bonus: i32,
        bloons_cfg: &BloonsConfig,
        map: &OffsideMap,
        next_id: &mut u32,
        out_children: &mut Vec<Bloon>,
    ) -> (u32, i32, bool) {
        if damage <= 0 || self.is_immune(dmg_type, bloons_cfg) {
            return (0, 0, true);
        }

        let stats_pre = bloons_cfg.get(self.kind);
        let effective = damage
            + if self.kind == BloonKind::Ceramic { ceramic_bonus } else { 0 }
            + if stats_pre.is_moab { moab_bonus } else { 0 };

        if effective < self.hp {
            self.hp -= effective;
            return (effective as u32, 0, true);
        }

        let leftover = effective - self.hp;
        if leftover != 0 {
            return self.apply_damage_ext(
                damage,
                dmg_type,
                ceramic_bonus,
                moab_bonus,
                bloons_cfg,
                map,
                next_id,
                out_children,
            );
        }

        let total_pops = self.hp as u32;
        let total_cash = if self.is_sent { 0 } else { stats_pre.cash_per_pop };
        let children = stats_pre.children_slice();
        let child_count = children.len();
        if child_count == 0 {
            return (total_pops, total_cash, false);
        }

        let mut moab_scale = -1.0_f32;
        if child_count > 1 {
            let spacing = bloons_cfg.child_spacing_px;
            let path = map.path_for_lane(self.is_sent, self.lane_idx);
            let child_status = self.status_flags & (STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST);
            for i in (1..child_count).rev() {
                let ckind = children[i];
                let cstats = bloons_cfg.get(ckind);
                let chp = if cstats.is_moab {
                    if moab_scale < 0.0 {
                        moab_scale = RoundsConfig::moab_hp_scale(self.spawn_round);
                    }
                    (cstats.hp as f32 * moab_scale).round() as i32
                } else {
                    cstats.hp
                };
                let nid = *next_id;
                *next_id += 1;
                let cd = (self.dist - (i as f32) * spacing).max(0.0);
                let (px, py) = path.sample_pos(cd);
                out_children.push(Bloon {
                    id: nid,
                    kind: ckind,
                    original_kind: self.original_kind,
                    hp: chp,
                    dist: cd,
                    x: px,
                    y: py,
                    is_sent: self.is_sent,
                    lane_idx: self.lane_idx,
                    camo: self.camo && !cstats.is_moab,
                    regrow: self.regrow && !cstats.is_moab,
                    regrow_timer: bloons_cfg.regrow_interval_s,
                    spawn_round: self.spawn_round,
                    boosted: self.boosted,
                    status_flags: child_status,
                    freeze_s: 0.0,
                    stun_s: 0.0,
                    slow_s: self.slow_s,
                    slow_mult: self.slow_mult,
                    burn_s: self.burn_s,
                    burn_tick_s: self.burn_tick_s,
                });
            }
        }

        // Mutate `self` in-place into child 0 (same id, x, y, dist!)
        let c0 = children[0];
        let c0_stats = bloons_cfg.get(c0);
        let c0_hp = if c0_stats.is_moab {
            if moab_scale < 0.0 {
                moab_scale = RoundsConfig::moab_hp_scale(self.spawn_round);
            }
            (c0_stats.hp as f32 * moab_scale).round() as i32
        } else {
            c0_stats.hp
        };
        self.kind = c0;
        self.hp = c0_hp;
        self.camo = self.camo && !c0_stats.is_moab;
        self.regrow = self.regrow && !c0_stats.is_moab;
        self.regrow_timer = bloons_cfg.regrow_interval_s;
        self.status_flags &= STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST;
        self.freeze_s = 0.0;
        self.stun_s = 0.0;

        (total_pops, total_cash, true)
    }
}
