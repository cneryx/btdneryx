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

#[derive(Debug, Clone)]
pub enum HitIds {
    /// Inline storage for up to 3 bloon IDs (16 bytes total — half the size of `Vec<u32>` enum!).
    /// Covers 100% of Dart Monkey projectiles (pierce 1..=4, since the final hit needs no `mark_hit`).
    Inline { buf: [u32; 3], len: u8 },
    Heap(Box<Vec<u32>>),
}

impl Default for HitIds {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            buf: [0; 3],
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
            Self::Heap(v) => v.clear(),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline { len, .. } => *len == 0,
            Self::Heap(v) => v.is_empty(),
        }
    }

    #[inline]
    pub fn contains(&self, bloon_id: u32) -> bool {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                let mut i = 0;
                while i < n {
                    if buf[i] == bloon_id {
                        return true;
                    }
                    i += 1;
                }
                false
            }
            Self::Heap(v) => v.contains(&bloon_id),
        }
    }

    #[inline]
    pub fn push(&mut self, bloon_id: u32) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < 3 {
                    buf[n] = bloon_id;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(buf);
                    v.push(bloon_id);
                    *self = Self::Heap(Box::new(v));
                }
            }
            Self::Heap(v) => {
                if v.len() < 256 {
                    v.push(bloon_id);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Projectile {
    pub kind: ProjectileKind,
    pub source_tower_id: u32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub pierce_left: u16,
    pub damage: i32,
    pub ceramic_bonus: i32,
    pub moab_bonus: i32,
    pub dmg_type: DamageType,
    pub sees_camo: bool,
    pub lifetime_s: f32,
    pub bounces_left: u8,
    pub homing_turn_rate: f32, // >0 for Neva-Miss, Seeking Shuriken, Sub darts
    pub blast_radius: f32,     // >0 for Pineapple / SpectreBomb / Bomb / Fireball / FlashBomb
    pub stun_s: f32,           // >0 for Flash Bomb / Bloon Impact
    pub push_back_px: f32,     // >0 for Distraction / Whirlwind / Tempest
    pub split_count: u8,       // >0 for Airburst Darts (3), Frag Bombs (8), Cluster Bombs (8)
    pub split_is_cluster: bool,
    pub strip_camo: bool,
    pub hit_ids: HitIds,
}

impl Projectile {
    #[inline]
    pub fn already_hit(&self, bloon_id: u32) -> bool {
        self.hit_ids.contains(bloon_id)
    }

    #[inline]
    pub fn mark_hit(&mut self, bloon_id: u32) {
        self.hit_ids.push(bloon_id);
    }
}
