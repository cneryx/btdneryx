use crate::config::{BloonKind, BloonsConfig, RoundsConfig};
use crate::map::OffsideMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageType {
    Sharp,
    Shatter,   // Pops Lead & Frozen & Black/White (e.g. Juggernaut)
    Explosion, // Pops Lead, blocked by Black & Zebra (e.g. Pineapple, Spectre Bomb)
    Normal,    // Pops everything (e.g. Ground Zero nuke)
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
    pub camo: bool,
    pub regrow: bool,
    pub boosted: bool,
}

impl Bloon {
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
        let stats = bloons_cfg.get(kind);
        let hp = if stats.is_moab {
            (stats.hp as f32 * RoundsConfig::moab_hp_scale(spawn_round)).round() as i32
        } else {
            stats.hp
        };
        let (x, y) = map.path_for(is_sent).sample_pos(dist);
        Self {
            id,
            kind,
            original_kind,
            hp,
            dist,
            x,
            y,
            is_sent,
            camo,
            regrow: regrow,
            regrow_timer: bloons_cfg.regrow_interval_s,
            spawn_round,
            boosted: false,
        }
    }

    #[inline]
    pub fn is_immune(&self, dmg_type: DamageType, bloons_cfg: &BloonsConfig) -> bool {
        let stats = bloons_cfg.get(self.kind);
        match dmg_type {
            DamageType::Sharp => stats.immune_sharp,
            DamageType::Explosion => stats.immune_explosion,
            DamageType::Shatter | DamageType::Normal => false,
        }
    }

    /// Applies `damage` to this bloon, cascading through child layers if popped.
    /// Returns `(pops_dealt, cash_earned, alive_self)`. Newly spawned children are pushed into `out_children`.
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
        if damage <= 0 || self.is_immune(dmg_type, bloons_cfg) {
            return (0, 0, true);
        }

        let effective = if self.kind == BloonKind::Ceramic {
            damage + ceramic_bonus
        } else {
            damage
        };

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
        let path = map.path_for(self.is_sent);

        // Fast path (covers ~98% of pops: 1-damage hits with leftover == 0):
        // Avoids initializing the 384-byte DFS stack and skips path.sample_pos for child 0!
        if leftover == 0 {
            let moab_scale = RoundsConfig::moab_hp_scale(self.spawn_round);
            // Reverse order preserves exact LIFO child order & entity ID assignment!
            for i in (0..child_count).rev() {
                let ckind = children[i];
                let cstats = bloons_cfg.get(ckind);
                let chp = if cstats.is_moab {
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
                    camo: self.camo && !cstats.is_moab,
                    regrow: self.regrow && !cstats.is_moab,
                    regrow_timer: bloons_cfg.regrow_interval_s,
                    spawn_round: self.spawn_round,
                    boosted: self.boosted,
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
                DamageType::Shatter | DamageType::Normal => false,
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
                camo: self.camo && !cstats.is_moab,
                regrow: self.regrow && !cstats.is_moab,
                regrow_timer: bloons_cfg.regrow_interval_s,
                spawn_round: self.spawn_round,
                boosted: self.boosted,
            });
        }

        (total_pops, total_cash, false)
    }
}
