use crate::config::{BloonKind, BloonsConfig, RoundsConfig};
use crate::map::OffsideMap;
use serde::{Deserialize, Serialize};

pub const STATUS_FROZEN: u8 = 1 << 0;
pub const STATUS_STUNNED: u8 = 1 << 1;
pub const STATUS_SLOWED: u8 = 1 << 2;
pub const STATUS_BURNING: u8 = 1 << 3;
pub const STATUS_ICE_SHARDS: u8 = 1 << 4;
pub const STATUS_PERMAFROST: u8 = 1 << 5;
pub const STATUS_FLOAT_MASK: u8 = STATUS_FROZEN | STATUS_STUNNED | STATUS_SLOWED | STATUS_BURNING;

/// Cold Phase-2 status floats stored sparsely in `PlayerState::bloon_statuses` (zero memory in pure DFA!).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BloonStatus {
    pub freeze_s: f32,
    pub stun_s: f32,
    pub slow_s: f32,
    pub slow_mult: f32,
    pub burn_s: f32,
    pub burn_tick_s: f32,
}

impl Default for BloonStatus {
    #[inline]
    fn default() -> Self {
        Self {
            freeze_s: 0.0,
            stun_s: 0.0,
            slow_s: 0.0,
            slow_mult: 1.0,
            burn_s: 0.0,
            burn_tick_s: 0.0,
        }
    }
}

/// Sparse side table mapping `bloon_id -> BloonStatus`.
/// Linear scan for `<= 8` active entries (1 cache line, zero hash table allocation);
/// automatically promotes to a power-of-two open-addressing index above 8 entries so
/// global abilities (Absolute Zero, Sabotage, Pop and Awe) stay O(1)!
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BloonStatusTable {
    entries: Vec<(u32, BloonStatus)>,
    buckets: Vec<u32>,
}

impl BloonStatusTable {
    const HASH_THRESHOLD: usize = 8;

    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
        self.buckets.clear();
        if self.entries.capacity() > 64 {
            self.entries.shrink_to(16);
        }
        if self.buckets.capacity() > 128 {
            self.buckets.shrink_to(0);
        }
    }

    #[inline(always)]
    fn hash_id(id: u32) -> usize {
        id.wrapping_mul(0x9E37_79B9) as usize
    }

    fn rebuild_index(&mut self, min_buckets: usize) {
        let cap = min_buckets.max(self.entries.len().next_power_of_two() * 2).max(32);
        self.buckets.clear();
        self.buckets.resize(cap, 0);
        let mask = cap - 1;
        for (i, &(id, _)) in self.entries.iter().enumerate() {
            let mut slot = Self::hash_id(id) & mask;
            while unsafe { *self.buckets.get_unchecked(slot) } != 0 {
                slot = (slot + 1) & mask;
            }
            unsafe {
                *self.buckets.get_unchecked_mut(slot) = (i + 1) as u32;
            }
        }
    }

    #[inline]
    fn find_entry_idx(&self, id: u32) -> Option<usize> {
        if self.buckets.is_empty() {
            for (i, &(eid, _)) in self.entries.iter().enumerate() {
                if eid == id {
                    return Some(i);
                }
            }
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut slot = Self::hash_id(id) & mask;
        loop {
            let v = unsafe { *self.buckets.get_unchecked(slot) };
            if v == 0 {
                return None;
            }
            let idx = (v - 1) as usize;
            if unsafe { self.entries.get_unchecked(idx).0 } == id {
                return Some(idx);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn remove_bucket_ref(&mut self, id: u32) {
        if self.buckets.is_empty() {
            return;
        }
        let mask = self.buckets.len() - 1;
        let mut slot = Self::hash_id(id) & mask;
        loop {
            let v = unsafe { *self.buckets.get_unchecked(slot) };
            if v == 0 {
                return;
            }
            let idx = (v - 1) as usize;
            if unsafe { self.entries.get_unchecked(idx).0 } == id {
                break;
            }
            slot = (slot + 1) & mask;
        }
        // Backward-shift deletion preserves open-addressing probe chains with zero tombstones.
        let mut hole = slot;
        loop {
            slot = (slot + 1) & mask;
            let v = unsafe { *self.buckets.get_unchecked(slot) };
            if v == 0 {
                unsafe {
                    *self.buckets.get_unchecked_mut(hole) = 0;
                }
                return;
            }
            let eid = unsafe { self.entries.get_unchecked((v - 1) as usize).0 };
            let ideal = Self::hash_id(eid) & mask;
            let dist_hole = slot.wrapping_sub(hole) & mask;
            let dist_ideal = slot.wrapping_sub(ideal) & mask;
            if dist_ideal >= dist_hole {
                unsafe {
                    *self.buckets.get_unchecked_mut(hole) = v;
                }
                hole = slot;
            }
        }
    }

    #[inline]
    fn update_bucket_ref(&mut self, id: u32, old_entry_idx: usize, new_entry_idx: usize) {
        if self.buckets.is_empty() {
            return;
        }
        let target_v = (old_entry_idx + 1) as u32;
        let new_v = (new_entry_idx + 1) as u32;
        let mask = self.buckets.len() - 1;
        let mut slot = Self::hash_id(id) & mask;
        loop {
            let v = unsafe { *self.buckets.get_unchecked(slot) };
            if v == 0 {
                return;
            }
            if v == target_v {
                unsafe {
                    *self.buckets.get_unchecked_mut(slot) = new_v;
                }
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn get(&self, id: u32) -> Option<&BloonStatus> {
        let idx = self.find_entry_idx(id)?;
        Some(unsafe { &self.entries.get_unchecked(idx).1 })
    }

    #[inline]
    pub fn get_copied(&self, id: u32) -> BloonStatus {
        self.get(id).copied().unwrap_or_default()
    }

    #[inline]
    pub fn get_mut(&mut self, id: u32) -> Option<&mut BloonStatus> {
        let idx = self.find_entry_idx(id)?;
        Some(unsafe { &mut self.entries.get_unchecked_mut(idx).1 })
    }

    #[inline]
    pub fn set(&mut self, id: u32, status: BloonStatus) {
        if let Some(idx) = self.find_entry_idx(id) {
            unsafe {
                self.entries.get_unchecked_mut(idx).1 = status;
            }
            return;
        }
        let idx = self.entries.len();
        self.entries.push((id, status));
        if self.buckets.is_empty() {
            if self.entries.len() > Self::HASH_THRESHOLD {
                self.rebuild_index(32);
            }
        } else {
            if self.entries.len() * 2 >= self.buckets.len() {
                self.rebuild_index(self.buckets.len() * 2);
            } else {
                let mask = self.buckets.len() - 1;
                let mut slot = Self::hash_id(id) & mask;
                while unsafe { *self.buckets.get_unchecked(slot) } != 0 {
                    slot = (slot + 1) & mask;
                }
                unsafe {
                    *self.buckets.get_unchecked_mut(slot) = (idx + 1) as u32;
                }
            }
        }
    }

    #[inline]
    pub fn get_or_insert(&mut self, id: u32) -> &mut BloonStatus {
        if let Some(idx) = self.find_entry_idx(id) {
            return unsafe { &mut self.entries.get_unchecked_mut(idx).1 };
        }
        self.set(id, BloonStatus::default());
        let last = self.entries.len() - 1;
        unsafe { &mut self.entries.get_unchecked_mut(last).1 }
    }

    #[inline]
    pub fn remove(&mut self, id: u32) {
        if self.entries.is_empty() {
            return;
        }
        let Some(idx) = self.find_entry_idx(id) else {
            return;
        };
        let last = self.entries.len() - 1;
        self.remove_bucket_ref(id);
        self.entries.swap_remove(idx);
        if idx != last {
            let moved_id = unsafe { self.entries.get_unchecked(idx).0 };
            self.update_bucket_ref(moved_id, last, idx);
        }
        if self.entries.is_empty() && !self.buckets.is_empty() {
            self.buckets.clear();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DamageType {
    Sharp,     // Blocked by Lead & Frozen (Dart, Ninja shuriken, Tack, Boat darts/grapes, Sub darts, Ace darts)
    Shatter,   // Pops Lead & Frozen & Black/White (Spike-o-pult, Juggernaut)
    Explosion, // Pops Lead & Frozen, blocked by Black & Zebra (Pineapple, Spectre Bomb, Bomb, Mortar, Fireball, Cannon Ship)
    Fire,      // Pops Lead & Frozen & Black & White (Ring of Fire, Dragon's Breath, Phoenix, Burny Stuff)
    Energy,    // Pops Lead & Frozen & Black & White (Wizard bolts/Lightning, Bloontonium Reactor)
    Cold,      // Blocked by White, Zebra, MOABs (2-x Snap Freeze pops Lead!)
    Normal,    // Pops EVERYTHING (Ground Zero, MIB-buffed towers, First Strike, MOAB Assassin, Spikes)
}

/// Hot bloon struct packed into 36 bytes (down from 60 bytes — cold Phase-2 status floats
/// live sparsely in `PlayerState::bloon_statuses`).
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
        let path = map.path_for_lane(is_sent, lane_idx);
        let (x, y) = if dist == 0.0 {
            let p0 = unsafe { *path.samples().get_unchecked(0) };
            (p0[0], p0[1])
        } else {
            path.sample_pos(dist)
        };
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
        }
    }

    #[inline(always)]
    pub fn is_frozen(&self) -> bool {
        (self.status_flags & STATUS_FROZEN) != 0
    }

    #[inline]
    pub fn apply_freeze(
        &mut self,
        duration_s: f32,
        can_hit_lead: bool,
        with_shards: bool,
        with_permafrost: bool,
        bloons_cfg: &BloonsConfig,
        statuses: &mut BloonStatusTable,
    ) {
        let stats = bloons_cfg.get(self.kind);
        if stats.is_moab || self.kind == BloonKind::White || self.kind == BloonKind::Zebra {
            return;
        }
        if self.kind == BloonKind::Lead && !can_hit_lead {
            return;
        }
        let s = statuses.get_or_insert(self.id);
        s.freeze_s = s.freeze_s.max(duration_s);
        self.status_flags |= STATUS_FROZEN;
        if with_shards {
            self.status_flags |= STATUS_ICE_SHARDS;
        }
        if with_permafrost {
            self.status_flags |= STATUS_PERMAFROST;
        }
    }

    #[inline]
    pub fn apply_stun(&mut self, duration_s: f32, bloons_cfg: &BloonsConfig, statuses: &mut BloonStatusTable) {
        if bloons_cfg.get(self.kind).is_moab {
            return;
        }
        let s = statuses.get_or_insert(self.id);
        s.stun_s = s.stun_s.max(duration_s);
        self.status_flags |= STATUS_STUNNED;
    }

    #[inline]
    pub fn apply_slow(&mut self, duration_s: f32, speed_mult: f32, statuses: &mut BloonStatusTable) {
        let was_slowed = (self.status_flags & STATUS_SLOWED) != 0;
        let s = statuses.get_or_insert(self.id);
        if !was_slowed || speed_mult <= s.slow_mult {
            s.slow_mult = speed_mult.clamp(0.15, 1.0);
        }
        s.slow_s = s.slow_s.max(duration_s);
        self.status_flags |= STATUS_SLOWED;
    }

    #[inline]
    pub fn apply_burn(&mut self, duration_s: f32, tick_s: f32, statuses: &mut BloonStatusTable) {
        let was_burning = (self.status_flags & STATUS_BURNING) != 0;
        let s = statuses.get_or_insert(self.id);
        if !was_burning {
            s.burn_tick_s = tick_s;
        }
        s.burn_s = s.burn_s.max(duration_s);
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
        statuses: &mut BloonStatusTable,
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
            statuses,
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
        statuses: &mut BloonStatusTable,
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
        // Live BTDB1 v6.24 verified:
        //  - Ceramic bonus (e.g. Juggernaut +4 vs Ceramic) and MOAB bonus (e.g. Mauler/SHREDR) apply ONLY to that shell and do NOT cascade.
        //  - Base damage on MOAB-class shells DOES carry leftover through into child layers (1x GZ damage=400 wipes MOAB + 4 Ceramics).
        let stats = bloons_cfg.get(self.kind);
        let leftover = if stats.is_moab || self.kind == BloonKind::Ceramic {
            (damage - self.hp).max(0)
        } else {
            effective - self.hp
        };
        let mut total_pops = self.hp as u32;
        let mut total_cash = if self.is_sent { 0 } else { stats.cash_per_pop };

        let old_flags = self.status_flags;
        let has_float_status = (old_flags & STATUS_FLOAT_MASK) != 0;
        let child_float_flags = old_flags & (STATUS_SLOWED | STATUS_BURNING);
        let child_status_flags = old_flags & (STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST);

        let children = stats.children_slice();
        let child_count = children.len();
        if child_count == 0 {
            if has_float_status {
                statuses.remove(self.id);
            }
            return (total_pops, total_cash, false);
        }

        let inherited_status = if child_float_flags != 0 {
            let mut s = statuses.get_copied(self.id);
            s.freeze_s = 0.0;
            s.stun_s = 0.0;
            Some(s)
        } else {
            None
        };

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
                if let Some(st) = inherited_status {
                    statuses.set(id, st);
                }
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
                    status_flags: child_status_flags,
                });
            }
            if has_float_status && child_float_flags == 0 {
                statuses.remove(self.id);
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
                    let next_rem = if cstats.is_moab || ckind == BloonKind::Ceramic {
                        (rem_dmg - chp).max(0)
                    } else {
                        eff - chp
                    };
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
            if let Some(st) = inherited_status {
                statuses.set(id, st);
            }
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
                status_flags: child_status_flags,
            });
        }

        if has_float_status && (!reused_self_id || child_float_flags == 0) {
            statuses.remove(self.id);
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
        statuses: &mut BloonStatusTable,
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

        // Live BTDB1 v6.24 verified: Ceramic & MOAB bonuses do NOT cascade; base MOAB damage DOES carry through.
        let leftover = if stats_pre.is_moab || self.kind == BloonKind::Ceramic {
            (damage - self.hp).max(0)
        } else {
            effective - self.hp
        };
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
                statuses,
            );
        }

        let total_pops = self.hp as u32;
        let total_cash = if self.is_sent { 0 } else { stats_pre.cash_per_pop };
        let old_flags = self.status_flags;
        let has_float_status = (old_flags & STATUS_FLOAT_MASK) != 0;
        let children = stats_pre.children_slice();
        let child_count = children.len();
        if child_count == 0 {
            if has_float_status {
                statuses.remove(self.id);
            }
            return (total_pops, total_cash, false);
        }

        let child_float_flags = old_flags & (STATUS_SLOWED | STATUS_BURNING);
        let child_status_flags = old_flags & (STATUS_SLOWED | STATUS_BURNING | STATUS_PERMAFROST);
        let inherited_status = if child_float_flags != 0 {
            let mut s = statuses.get_copied(self.id);
            s.freeze_s = 0.0;
            s.stun_s = 0.0;
            statuses.set(self.id, s);
            Some(s)
        } else {
            if has_float_status {
                statuses.remove(self.id);
            }
            None
        };

        let mut moab_scale = -1.0_f32;
        if child_count > 1 {
            let spacing = bloons_cfg.child_spacing_px;
            let path = map.path_for_lane(self.is_sent, self.lane_idx);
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
                if let Some(st) = inherited_status {
                    statuses.set(nid, st);
                }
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
                    status_flags: child_status_flags,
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
        self.status_flags = child_status_flags;

        (total_pops, total_cash, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GameConfig;
    use crate::map::OffsideMap;
    use std::path::Path;

    fn load_test_cfg_and_map() -> (GameConfig, OffsideMap) {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = GameConfig::load_from_dir(&data_dir).expect("load data dir");
        let map = OffsideMap::from_config(&cfg.map);
        (cfg, map)
    }

    #[test]
    fn test_moab_bonus_does_not_cascade_into_child_ceramics() {
        let (cfg, map) = load_test_cfg_and_map();
        let mut statuses = BloonStatusTable::new();
        let mut next_id = 100u32;
        let mut children = Vec::new();

        // Spawn a MOAB with only 5 HP remaining; hit with damage=2, moab_bonus=18 (e.g. MOAB Mauler).
        // Effective MOAB damage = 20 >= 5 pops the MOAB, but leftover base damage = (2 - 5).max(0) = 0,
        // so all 4 child Ceramics must spawn at full Ceramic HP (10) without taking spilled moab_bonus!
        let mut moab = Bloon::spawn(
            1, BloonKind::Moab, BloonKind::Moab, 100.0, false, false, false, 18, &cfg.bloons, &map,
        );
        moab.hp = 5;
        let (_pops, _cash, alive) = moab.apply_damage_ext(
            2,
            DamageType::Explosion,
            0,
            18,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children,
            &mut statuses,
        );
        assert!(!alive, "MOAB shell should be popped");
        assert_eq!(children.len(), 4, "MOAB should spawn 4 Ceramics");
        let ceram_hp = cfg.bloons.get(BloonKind::Ceramic).hp;
        for c in &children {
            assert_eq!(c.kind, BloonKind::Ceramic);
            assert_eq!(c.hp, ceram_hp, "moab_bonus must NOT spill into child Ceramics");
        }

        // Also verify apply_damage_ext_inplace has identical non-cascading behavior.
        let mut children2 = Vec::new();
        let mut moab2 = Bloon::spawn(
            2, BloonKind::Moab, BloonKind::Moab, 100.0, false, false, false, 18, &cfg.bloons, &map,
        );
        moab2.hp = 5;
        let (_p2, _c2, alive2) = moab2.apply_damage_ext_inplace(
            2,
            DamageType::Explosion,
            0,
            18,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut children2,
            &mut statuses,
        );
        assert!(alive2, "inplace mutates self into child 0");
        assert_eq!(moab2.kind, BloonKind::Ceramic);
        assert_eq!(moab2.hp, ceram_hp);
        assert_eq!(children2.len(), 3);
        for c in &children2 {
            assert_eq!(c.kind, BloonKind::Ceramic);
            assert_eq!(c.hp, ceram_hp);
        }

        // Verify 0-4 Ground Zero (damage=400, moab_bonus=0) STILL cascades leftover=200 and wipes MOAB + all 4 Ceramics!
        let mut gz_children = Vec::new();
        let mut moab_gz = Bloon::spawn(
            3, BloonKind::Moab, BloonKind::Moab, 100.0, false, false, false, 18, &cfg.bloons, &map,
        );
        assert_eq!(moab_gz.hp, 200);
        let (_pgz, _cgz, alive_gz) = moab_gz.apply_damage_ext(
            400,
            DamageType::Normal,
            0,
            0,
            &cfg.bloons,
            &map,
            &mut next_id,
            &mut gz_children,
            &mut statuses,
        );
        assert!(!alive_gz, "GZ must pop MOAB");
        assert!(gz_children.is_empty(), "GZ base damage=400 must cascade and wipe all 4 child Ceramics");
    }
}
