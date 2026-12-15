use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const TICK_HZ: f32 = 20.0;
pub const DT: f32 = 1.0 / TICK_HZ;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum BloonKind {
    Red = 0,
    Blue = 1,
    Green = 2,
    Yellow = 3,
    Pink = 4,
    Black = 5,
    White = 6,
    Lead = 7,
    Zebra = 8,
    Rainbow = 9,
    Ceramic = 10,
    Moab = 11,
    Bfb = 12,
    Zomg = 13,
}

impl BloonKind {
    pub const COUNT: usize = 14;

    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Red),
            1 => Some(Self::Blue),
            2 => Some(Self::Green),
            3 => Some(Self::Yellow),
            4 => Some(Self::Pink),
            5 => Some(Self::Black),
            6 => Some(Self::White),
            7 => Some(Self::Lead),
            8 => Some(Self::Zebra),
            9 => Some(Self::Rainbow),
            10 => Some(Self::Ceramic),
            11 => Some(Self::Moab),
            12 => Some(Self::Bfb),
            13 => Some(Self::Zomg),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "Red" => Ok(Self::Red),
            "Blue" => Ok(Self::Blue),
            "Green" => Ok(Self::Green),
            "Yellow" => Ok(Self::Yellow),
            "Pink" => Ok(Self::Pink),
            "Black" => Ok(Self::Black),
            "White" => Ok(Self::White),
            "Lead" => Ok(Self::Lead),
            "Zebra" => Ok(Self::Zebra),
            "Rainbow" => Ok(Self::Rainbow),
            "Ceramic" => Ok(Self::Ceramic),
            "Moab" => Ok(Self::Moab),
            "Bfb" => Ok(Self::Bfb),
            "Zomg" => Ok(Self::Zomg),
            other => Err(format!("Unknown bloon kind: {other}")),
        }
    }

    pub fn regrow_parent(self) -> Option<Self> {
        match self {
            Self::Red => Some(Self::Blue),
            Self::Blue => Some(Self::Green),
            Self::Green => Some(Self::Yellow),
            Self::Yellow => Some(Self::Pink),
            Self::Pink => Some(Self::Black),
            Self::Black | Self::White => Some(Self::Zebra),
            Self::Lead => Some(Self::Rainbow),
            Self::Zebra => Some(Self::Rainbow),
            Self::Rainbow => Some(Self::Ceramic),
            Self::Ceramic | Self::Moab | Self::Bfb | Self::Zomg => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MapConfig {
    pub name: String,
    pub width: f32,
    pub height: f32,
    pub target_rbs: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub track_collision_half_width: f32,
    pub lut_cell_size: f32,
    pub rl_grid_step: f32,
    pub ai_path: Vec<[f32; 2]>,
    pub sent_path: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BoostsConfig {
    pub starting_tower_boosts: u8,
    pub starting_bloon_boosts: u8,
    pub starting_spikes: u8,
    pub tower_boost_duration_s: f32,
    pub tower_boost_initial_cooldown_s: f32,
    pub tower_boost_cooldown_s: f32,
    pub tower_boost_attack_speed_mult: f32,
    pub bloon_boost_duration_s: f32,
    pub bloon_boost_cooldown_s: f32,
    pub bloon_boost_speed_mult: f32,
    pub spikes_pierce: u16,
    pub spikes_radius: f32,
    pub spikes_cooldown_s: f32,
    pub spikes_max_rounds: u8,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DartMonkeyConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub base_projectile_speed: f32,
    pub base_projectile_radius: f32,
    pub base_projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub long_range_bonus: f32,
    pub enhanced_eyesight_bonus: f32,
    pub juggernaut_range_bonus: f32,
    pub sharp_shots_pierce: u16,
    pub razor_sharp_pierce: u16,
    pub spikeopult_cooldown_s: f32,
    pub spikeopult_pierce: u16,
    pub spikeopult_damage: i32,
    pub spikeopult_projectile_speed: f32,
    pub spikeopult_projectile_radius: f32,
    pub spikeopult_lifetime_s: f32,
    pub juggernaut_cooldown_s: f32,
    pub juggernaut_pierce: u16,
    pub juggernaut_damage: i32,
    pub juggernaut_ceramic_bonus: i32,
    pub juggernaut_projectile_speed: f32,
    pub juggernaut_projectile_radius: f32,
    pub juggernaut_lifetime_s: f32,
    pub juggernaut_max_bounces: u8,
    pub triple_dart_spread_deg: f32,
    pub triple_dart_cooldown_s: f32,
    pub smfc_ability_cooldown_s: f32,
    pub smfc_initial_cooldown_s: f32,
    pub smfc_duration_s: f32,
    pub smfc_max_targets: usize,
    pub smfc_radius: f32,
    pub smfc_attack_cooldown_s: f32,
    pub smfc_range: f32,
    pub smfc_pierce: u16,
    pub smfc_damage: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BananaFarmConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub bunches_per_round: [u8; 5],
    pub value_per_bunch: [f32; 5],
    pub valuable_bananas_mult: f32,
    pub bank_income_by_p1: [f32; 3],
    pub bank_interest_rate: f32,
    pub bank_capacity: f32,
    pub bia_income_by_p1: [f32; 3],
    pub bia_interest_rate: f32,
    pub bia_capacity: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MonkeyAceConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub flight_speed: f32,
    pub circle_radius: f32,
    pub figure_radius: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub base_attack_cooldown_s: f32,
    pub rapid_fire_mult: f32,
    pub ods_rapid_fire_mult: f32,
    pub base_dart_count: u8,
    pub neva_miss_dart_count: u8,
    pub neva_miss_cooldown_s: f32,
    pub ods_dart_count: u8,
    pub ods_cooldown_s: f32,
    pub ods_dart_pierce: u16,
    pub base_dart_pierce: u16,
    pub sharper_darts_pierce_bonus: u16,
    pub dart_damage: i32,
    pub dart_speed: f32,
    pub dart_radius: f32,
    pub dart_lifetime_s: f32,
    pub neva_miss_turn_rate: f32,
    pub pineapple_interval_s: f32,
    pub pineapple_fuse_s: f32,
    pub pineapple_blast_radius: f32,
    pub pineapple_damage: i32,
    pub pineapple_pierce: u16,
    pub spectre_attack_cooldown_s: f32,
    pub spectre_dart_damage: i32,
    pub spectre_dart_pierce: u16,
    pub spectre_bomb_damage: i32,
    pub spectre_bomb_pierce: u16,
    pub spectre_bomb_radius: f32,
    pub spectre_projectile_speed: f32,
    pub gz_ability_cooldown_s: f32,
    pub gz_initial_cooldown_s: f32,
    pub gz_damage: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TowersConfig {
    pub sell_ratio: f32,
    pub boosts: BoostsConfig,
    pub dart_monkey: DartMonkeyConfig,
    pub banana_farm: BananaFarmConfig,
    pub monkey_ace: MonkeyAceConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct RawBloonEntry {
    id: String,
    hp: i32,
    speed_mult: f32,
    radius: f32,
    rbe: i32,
    cash_per_pop: i32,
    children: Vec<String>,
    is_moab: bool,
    immune_sharp: bool,
    immune_explosion: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawBloonsFile {
    red_speed_px_per_s: f32,
    regrow_interval_s: f32,
    child_spacing_px: f32,
    bloons: Vec<RawBloonEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct BloonStats {
    pub kind: BloonKind,
    pub hp: i32,
    pub speed_px_per_s: f32,
    pub radius: f32,
    pub rbe: i32,
    pub cash_per_pop: i32,
    pub children: [BloonKind; 4],
    pub children_len: u8,
    pub is_moab: bool,
    pub immune_sharp: bool,
    pub immune_explosion: bool,
}

impl BloonStats {
    #[inline(always)]
    pub fn children_slice(&self) -> &[BloonKind] {
        &self.children[..self.children_len as usize]
    }
}

#[derive(Debug, Clone)]
pub struct BloonsConfig {
    pub red_speed_px_per_s: f32,
    pub regrow_interval_s: f32,
    pub child_spacing_px: f32,
    pub min_radius: f32,
    pub speed_dt: [f32; BloonKind::COUNT],
    pub radius: [f32; BloonKind::COUNT],
    pub rbe: [i32; BloonKind::COUNT],
    pub is_moab: [bool; BloonKind::COUNT],
    pub stats: [BloonStats; BloonKind::COUNT],
}

impl BloonsConfig {
    #[inline(always)]
    pub fn get(&self, kind: BloonKind) -> &BloonStats {
        &self.stats[kind as usize]
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawSendEntry {
    name: String,
    bloon: String,
    camo: bool,
    regrow: bool,
    unlock_round: u32,
    lock_round: u32,
    cost: f32,
    eco_delta: f32,
    count: u16,
    spacing_s: f32,
    cooldown_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSendsFile {
    sends: Vec<RawSendEntry>,
}

#[derive(Debug, Clone)]
pub struct SendSpec {
    pub name: String,
    pub bloon: BloonKind,
    pub camo: bool,
    pub regrow: bool,
    pub unlock_round: u32,
    pub lock_round: u32,
    pub cost: f32,
    pub eco_delta: f32,
    pub count: u16,
    pub spacing_s: f32,
    pub cooldown_s: f32,
}

impl SendSpec {
    #[inline]
    pub fn is_available(&self, round: u32) -> bool {
        round >= self.unlock_round && (self.lock_round == 0 || round <= self.lock_round)
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawWaveSpec {
    start_s: f32,
    bloon: String,
    count: u16,
    spacing_s: f32,
    camo: bool,
    regrow: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawRoundSpec {
    round: u32,
    waves: Vec<RawWaveSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawRoundsFile {
    starting_cash: f32,
    starting_eco: f32,
    starting_lives: i32,
    #[serde(default = "default_pregame_s")]
    pregame_duration_s: f32,
    eco_interval_s: f32,
    post_clear_delay_s: f32,
    max_stall_after_spawn_s: f32,
    max_round: u32,
    rounds: Vec<RawRoundSpec>,
}

fn default_pregame_s() -> f32 {
    8.0
}

#[derive(Debug, Clone, Copy)]
pub struct WaveSpec {
    pub start_s: f32,
    pub bloon: BloonKind,
    pub count: u16,
    pub spacing_s: f32,
    pub camo: bool,
    pub regrow: bool,
}

#[derive(Debug, Clone)]
pub struct RoundSpec {
    pub round: u32,
    pub waves: Vec<WaveSpec>,
    pub spawn_end_s: f32,
}

#[derive(Debug, Clone)]
pub struct RoundsConfig {
    pub starting_cash: f32,
    pub starting_eco: f32,
    pub starting_lives: i32,
    pub pregame_duration_s: f32,
    pub eco_interval_s: f32,
    pub post_clear_delay_s: f32,
    pub max_stall_after_spawn_s: f32,
    pub max_round: u32,
    pub rounds: Vec<RoundSpec>,
}

impl RoundsConfig {
    /// Zero-allocation O(1) lookup for scripted rounds (R1..=R43).
    #[inline]
    pub fn get_scripted_round_idx(&self, round: u32) -> Option<usize> {
        let idx = round.checked_sub(1)? as usize;
        if let Some(r) = self.rounds.get(idx) {
            if r.round == round {
                return Some(idx);
            }
        }
        self.rounds.iter().position(|r| r.round == round)
    }

    pub fn round_spec(&self, round: u32) -> RoundSpec {
        if let Some(idx) = self.get_scripted_round_idx(round) {
            return self.rounds[idx].clone();
        }
        // Freeplay / late-game scaling beyond explicit rounds.toml entries (R26+).
        let extra = round.saturating_sub(25);
        let zomg_count = (3 + extra * 2) as u16;
        let bfb_count = (4 + extra * 2) as u16;
        let zomg_spacing = (2.2 - (extra as f32) * 0.12).max(0.55);
        let bfb_spacing = (1.4 - (extra as f32) * 0.08).max(0.35);
        let waves = vec![
            WaveSpec {
                start_s: 0.3,
                bloon: BloonKind::Zomg,
                count: zomg_count,
                spacing_s: zomg_spacing,
                camo: false,
                regrow: false,
            },
            WaveSpec {
                start_s: 3.5,
                bloon: BloonKind::Bfb,
                count: bfb_count,
                spacing_s: bfb_spacing,
                camo: false,
                regrow: false,
            },
        ];
        let spawn_end_s = waves
            .iter()
            .map(|w| w.start_s + (w.count.saturating_sub(1) as f32) * w.spacing_s)
            .fold(0.0_f32, f32::max);
        RoundSpec {
            round,
            waves,
            spawn_end_s,
        }
    }

    /// Late-game MOAB HP/speed ramping starting after Round 43 (exact BTDB1 freeplay rule).
    #[inline]
    pub fn moab_hp_scale(round: u32) -> f32 {
        if round <= 43 {
            1.0
        } else {
            1.0 + 0.20 * (round - 43) as f32
        }
    }

    #[inline]
    pub fn speed_scale(round: u32) -> f32 {
        if round <= 43 {
            1.0
        } else {
            1.0 + 0.06 * (round - 43) as f32
        }
    }
}

/// Precomputed send indices for O(1) bot send lookup (eliminates linear string search).
#[derive(Debug, Clone, Copy, Default)]
pub struct BotSendIndices {
    pub grouped_reds: Option<usize>,
    pub grouped_blues: Option<usize>,
    pub spaced_pinks: Option<usize>,
    pub grouped_greens: Option<usize>,
    pub grouped_yellows: Option<usize>,
    pub grouped_pinks: Option<usize>,
    pub spaced_leads: Option<usize>,
    pub grouped_whites: Option<usize>,
    pub grouped_blacks: Option<usize>,
    pub camo_leads: Option<usize>,
    pub grouped_zebras: Option<usize>,
    pub camo_regrow_rainbows: Option<usize>,
    pub moab: Option<usize>,
    pub fc_moab: Option<usize>,
    pub bfb: Option<usize>,
    pub fc_bfb: Option<usize>,
    pub zomg: Option<usize>,
    pub fc_zomg: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GameConfig {
    pub map: MapConfig,
    pub towers: TowersConfig,
    pub bloons: BloonsConfig,
    pub sends: Vec<SendSpec>,
    pub bot_sends: BotSendIndices,
    pub rounds: RoundsConfig,
}

impl GameConfig {
    pub fn load_from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read_str = |file: &str| -> Result<String, String> {
            let p = dir.join(file);
            fs::read_to_string(&p).map_err(|e| format!("Failed reading {}: {e}", p.display()))
        };

        let map: MapConfig =
            toml::from_str(&read_str("offside.toml")?).map_err(|e| format!("offside.toml: {e}"))?;
        let towers: TowersConfig =
            toml::from_str(&read_str("towers.toml")?).map_err(|e| format!("towers.toml: {e}"))?;
        let raw_bloons: RawBloonsFile =
            toml::from_str(&read_str("bloons.toml")?).map_err(|e| format!("bloons.toml: {e}"))?;
        let raw_sends: RawSendsFile =
            toml::from_str(&read_str("sends.toml")?).map_err(|e| format!("sends.toml: {e}"))?;
        let raw_rounds: RawRoundsFile =
            toml::from_str(&read_str("rounds.toml")?).map_err(|e| format!("rounds.toml: {e}"))?;

        let mut bloon_slots: Vec<Option<BloonStats>> = vec![None; BloonKind::COUNT];
        for entry in raw_bloons.bloons {
            let kind = BloonKind::from_name(&entry.id)?;
            if entry.children.len() > 4 {
                return Err(format!("Bloon {} has >4 children", entry.id));
            }
            let mut children = [BloonKind::Red; 4];
            for (ci, child_name) in entry.children.iter().enumerate() {
                children[ci] = BloonKind::from_name(child_name)?;
            }
            bloon_slots[kind as usize] = Some(BloonStats {
                kind,
                hp: entry.hp,
                speed_px_per_s: raw_bloons.red_speed_px_per_s * entry.speed_mult,
                radius: entry.radius,
                rbe: entry.rbe,
                cash_per_pop: entry.cash_per_pop,
                children,
                children_len: entry.children.len() as u8,
                is_moab: entry.is_moab,
                immune_sharp: entry.immune_sharp,
                immune_explosion: entry.immune_explosion,
            });
        }

        let stats: [BloonStats; BloonKind::COUNT] = bloon_slots
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.ok_or_else(|| format!("Missing bloon definition at index {i}")))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "Unexpected bloon stats array length".to_string())?;

        let mut speed_dt = [0.0_f32; BloonKind::COUNT];
        let mut radius = [0.0_f32; BloonKind::COUNT];
        let mut rbe = [0_i32; BloonKind::COUNT];
        let mut is_moab = [false; BloonKind::COUNT];
        let mut min_radius = f32::INFINITY;
        for i in 0..BloonKind::COUNT {
            speed_dt[i] = stats[i].speed_px_per_s * DT;
            radius[i] = stats[i].radius;
            rbe[i] = stats[i].rbe;
            is_moab[i] = stats[i].is_moab;
            if stats[i].radius < min_radius {
                min_radius = stats[i].radius;
            }
        }

        let bloons = BloonsConfig {
            red_speed_px_per_s: raw_bloons.red_speed_px_per_s,
            regrow_interval_s: raw_bloons.regrow_interval_s,
            child_spacing_px: raw_bloons.child_spacing_px,
            min_radius,
            speed_dt,
            radius,
            rbe,
            is_moab,
            stats,
        };

        let mut sends = Vec::with_capacity(raw_sends.sends.len());
        for s in raw_sends.sends {
            sends.push(SendSpec {
                name: s.name,
                bloon: BloonKind::from_name(&s.bloon)?,
                camo: s.camo,
                regrow: s.regrow,
                unlock_round: s.unlock_round,
                lock_round: s.lock_round,
                cost: s.cost,
                eco_delta: s.eco_delta,
                count: s.count,
                spacing_s: s.spacing_s,
                cooldown_s: s.cooldown_s,
            });
        }

        let mut rounds = Vec::with_capacity(raw_rounds.rounds.len());
        for r in raw_rounds.rounds {
            let mut waves = Vec::with_capacity(r.waves.len());
            let mut spawn_end_s = 0.0_f32;
            for w in r.waves {
                let end = w.start_s + (w.count.saturating_sub(1) as f32) * w.spacing_s;
                if end > spawn_end_s {
                    spawn_end_s = end;
                }
                waves.push(WaveSpec {
                    start_s: w.start_s,
                    bloon: BloonKind::from_name(&w.bloon)?,
                    count: w.count,
                    spacing_s: w.spacing_s,
                    camo: w.camo,
                    regrow: w.regrow,
                });
            }
            rounds.push(RoundSpec {
                round: r.round,
                waves,
                spawn_end_s,
            });
        }

        let find_send = |name: &str| sends.iter().position(|s| s.name == name);
        let bot_sends = BotSendIndices {
            grouped_reds: find_send("GroupedReds"),
            grouped_blues: find_send("GroupedBlues"),
            spaced_pinks: find_send("SpacedPinks"),
            grouped_greens: find_send("GroupedGreens"),
            grouped_yellows: find_send("GroupedYellows"),
            grouped_pinks: find_send("GroupedPinks"),
            spaced_leads: find_send("SpacedLeads"),
            grouped_whites: find_send("GroupedWhites"),
            grouped_blacks: find_send("GroupedBlacks"),
            camo_leads: find_send("CamoLeads"),
            grouped_zebras: find_send("GroupedZebras"),
            camo_regrow_rainbows: find_send("CamoRegrowRainbows"),
            moab: find_send("Moab"),
            fc_moab: find_send("FastCooldownMoab"),
            bfb: find_send("Bfb"),
            fc_bfb: find_send("FastCooldownBfb"),
            zomg: find_send("Zomg"),
            fc_zomg: find_send("FastCooldownZomg"),
        };

        Ok(Self {
            map,
            towers,
            bloons,
            sends,
            bot_sends,
            rounds: RoundsConfig {
                starting_cash: raw_rounds.starting_cash,
                starting_eco: raw_rounds.starting_eco,
                starting_lives: raw_rounds.starting_lives,
                pregame_duration_s: raw_rounds.pregame_duration_s,
                eco_interval_s: raw_rounds.eco_interval_s,
                post_clear_delay_s: raw_rounds.post_clear_delay_s,
                max_stall_after_spawn_s: raw_rounds.max_stall_after_spawn_s,
                max_round: raw_rounds.max_round,
                rounds,
            },
        })
    }

    pub fn send_index_by_name(&self, name: &str) -> Option<usize> {
        self.sends.iter().position(|s| s.name == name)
    }
}
