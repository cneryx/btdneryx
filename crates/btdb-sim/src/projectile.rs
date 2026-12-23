use crate::bloon::DamageType;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ProjectileKind {
    Dart = 0,
    SpikeBall = 1,
    JuggernautBall = 2,
    Pineapple = 3,
    SpectreDart = 4,
    SpectreBomb = 5,
    Shuriken = 6,
    FlashBomb = 7,
    MagicBolt = 8,
    Fireball = 9,
    Flame = 10,
    Tack = 11,
    Blade = 12,
    Bomb = 13,
    Frag = 14,
    AirburstDart = 15,
    Missile = 16,
    Boomerang = 17,
    LaserBeam = 18,
}

pub const HIT_INLINE_CAP: usize = 7;
pub const HIT_SLAB_CAP: usize = 256;

/// Flat zero-malloc overflow slab pool for high-pierce projectiles (>7 hits: ODS, Juggernaut, Spike-o-pult).
/// Each slab is a contiguous `HIT_SLAB_CAP`-u32 slice inside `data`, recycled via `free` across ticks and resets.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HitIdArena {
    pub data: Vec<u32>,
    pub free: Vec<u32>,
}

impl HitIdArena {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn reset(&mut self) {
        self.data.clear();
        self.free.clear();
        if self.data.capacity() > HIT_SLAB_CAP * 8 {
            self.data.shrink_to(HIT_SLAB_CAP * 2);
        }
        if self.free.capacity() > 16 {
            self.free.shrink_to(8);
        }
    }

    #[inline]
    fn alloc_slab(&mut self) -> u32 {
        if let Some(slab) = self.free.pop() {
            return slab;
        }
        let slab = (self.data.len() / HIT_SLAB_CAP) as u32;
        self.data.resize(self.data.len() + HIT_SLAB_CAP, 0);
        slab
    }

    #[inline]
    fn free_slab(&mut self, slab: u32) {
        self.free.push(slab);
    }

    #[inline(always)]
    fn slab_slice(&self, slab: u32, len: usize) -> &[u32] {
        let start = (slab as usize) * HIT_SLAB_CAP;
        unsafe { self.data.get_unchecked(start..start + len) }
    }

    #[inline(always)]
    fn slab_mut(&mut self, slab: u32) -> &mut [u32] {
        let start = (slab as usize) * HIT_SLAB_CAP;
        unsafe { self.data.get_unchecked_mut(start..start + HIT_SLAB_CAP) }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum HitIds {
    /// Inline storage for up to 7 bloon IDs (32 bytes total).
    /// Covers Dart Monkey (pierce 1..=5), Ninja, Wizard, Tack, Super Monkey with ZERO arena traffic!
    Inline { buf: [u32; HIT_INLINE_CAP], len: u8 },
    /// Pooled arena fallback for high-pierce projectiles (ODS, Juggernaut, Spike-o-pult)
    /// with a 64-bit fast-reject bloom filter (`1u64 << (id & 63)`) that skips arena reads on misses!
    Arena { bloom: u64, slab: u32, len: u16 },
}

impl Default for HitIds {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            buf: [0; HIT_INLINE_CAP],
            len: 0,
        }
    }
}

impl HitIds {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Arena { bloom, len, .. } => {
                *bloom = 0;
                *len = 0;
            }
        }
    }

    #[inline]
    pub fn release(&mut self, arena: &mut HitIdArena) {
        if let Self::Arena { slab, .. } = *self {
            arena.free_slab(slab);
            *self = Self::default();
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline { len, .. } => *len == 0,
            Self::Arena { len, .. } => *len == 0,
        }
    }

    #[inline(always)]
    pub fn contains(&self, bloon_id: u32, arena: &HitIdArena) -> bool {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                let mut i = 0;
                while i < n {
                    if unsafe { *buf.get_unchecked(i) } == bloon_id {
                        return true;
                    }
                    i += 1;
                }
                false
            }
            Self::Arena { bloom, slab, len } => {
                if ((*bloom >> (bloon_id & 63)) & 1) == 0 {
                    return false;
                }
                arena.slab_slice(*slab, *len as usize).contains(&bloon_id)
            }
        }
    }

    #[inline]
    pub fn push(&mut self, bloon_id: u32, arena: &mut HitIdArena) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < HIT_INLINE_CAP {
                    unsafe {
                        *buf.get_unchecked_mut(n) = bloon_id;
                    }
                    *len = (n + 1) as u8;
                } else {
                    let mut bloom = 1u64 << (bloon_id & 63);
                    for &id in buf.iter() {
                        bloom |= 1u64 << (id & 63);
                    }
                    let slab = arena.alloc_slab();
                    let dst = arena.slab_mut(slab);
                    dst[..HIT_INLINE_CAP].copy_from_slice(buf);
                    dst[HIT_INLINE_CAP] = bloon_id;
                    *self = Self::Arena {
                        bloom,
                        slab,
                        len: (HIT_INLINE_CAP + 1) as u16,
                    };
                }
            }
            Self::Arena { bloom, slab, len } => {
                let n = *len as usize;
                if n < HIT_SLAB_CAP {
                    *bloom |= 1u64 << (bloon_id & 63);
                    unsafe {
                        *arena.slab_mut(*slab).get_unchecked_mut(n) = bloon_id;
                    }
                    *len = (n + 1) as u16;
                }
            }
        }
    }
}

/// Hot projectile struct packed to EXACTLY 64 bytes (1 L1 cache line).
/// Hit tracking lives in parallel `PlayerState::proj_hits` so movement/AABB/swept scans stay dense.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[repr(C)]
pub struct Projectile {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub lifetime_s: f32,
    pub homing_turn_rate: f32, // >0 for Neva-Miss, Seeking Shuriken, Sub darts
    pub blast_radius: f32,     // >0 for Pineapple / SpectreBomb / Bomb / Fireball / FlashBomb
    pub stun_s: f32,           // >0 for Flash Bomb / Bloon Impact
    pub push_back_px: f32,     // >0 for Distraction / Whirlwind / Tempest
    pub source_tower_id: u32,
    pub damage: i32,
    pub ceramic_bonus: i32,
    pub moab_bonus: i32,
    pub pierce_left: u16,
    pub kind: ProjectileKind,
    pub dmg_type: DamageType,
    pub sees_camo: bool,
    pub bounces_left: u8,
    pub split_count: u8,       // >0 for Airburst Darts (3), Frag Bombs (8), Cluster Bombs (8)
    pub split_is_cluster: bool,
}
