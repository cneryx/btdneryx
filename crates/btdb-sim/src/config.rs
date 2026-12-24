use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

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
    #[serde(default)]
    pub slug: Option<String>,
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
    #[serde(default)]
    pub terrain_lut: Option<String>,
    #[serde(default)]
    pub ai_path: Vec<[f32; 2]>,
    #[serde(default)]
    pub sent_path: Vec<[f32; 2]>,
    #[serde(default)]
    pub ai_paths: Vec<Vec<[f32; 2]>>,
    #[serde(default)]
    pub sent_paths: Vec<Vec<[f32; 2]>>,
    #[serde(default)]
    pub priority_spots: Vec<[f32; 2]>,
    /// Directory anchor used to resolve relative `terrain_lut` paths (set automatically on load).
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
}

impl MapConfig {
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let text = fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let mut cfg: MapConfig =
            toml::from_str(&text).map_err(|e| format!("parse {}: {e}", p.display()))?;
        if cfg.ai_paths.is_empty() && !cfg.ai_path.is_empty() {
            cfg.ai_paths.push(cfg.ai_path.clone());
        } else if cfg.ai_path.is_empty() && !cfg.ai_paths.is_empty() {
            cfg.ai_path = cfg.ai_paths[0].clone();
        }
        if cfg.sent_paths.is_empty() {
            if !cfg.sent_path.is_empty() {
                cfg.sent_paths.push(cfg.sent_path.clone());
            } else {
                cfg.sent_paths = cfg.ai_paths.clone();
                if !cfg.sent_paths.is_empty() {
                    cfg.sent_path = cfg.sent_paths[0].clone();
                }
            }
        } else if cfg.sent_path.is_empty() {
            cfg.sent_path = cfg.sent_paths[0].clone();
        }
        // Anchor to project root if file is inside `data/` or `data/maps/`
        let parent = p.parent().map(|d| d.to_path_buf());
        let project_root = parent.as_ref().and_then(|d| {
            if d.file_name().and_then(|n| n.to_str()) == Some("maps") {
                d.parent().and_then(|g| g.parent()).map(|r| r.to_path_buf())
            } else if d.file_name().and_then(|n| n.to_str()) == Some("data") {
                d.parent().map(|r| r.to_path_buf())
            } else {
                Some(d.clone())
            }
        });
        cfg.base_dir = project_root;
        Ok(cfg)
    }

    pub fn effective_ai_paths(&self) -> Vec<Vec<[f32; 2]>> {
        if !self.ai_paths.is_empty() {
            self.ai_paths.clone()
        } else if !self.ai_path.is_empty() {
            vec![self.ai_path.clone()]
        } else {
            Vec::new()
        }
    }

    pub fn effective_sent_paths(&self) -> Vec<Vec<[f32; 2]>> {
        if !self.sent_paths.is_empty() {
            self.sent_paths.clone()
        } else if !self.sent_path.is_empty() {
            vec![self.sent_path.clone()]
        } else {
            self.effective_ai_paths()
        }
    }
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

fn default_bank_eco_per_round() -> f32 {
    30.0
}

fn default_bia_eco_per_round() -> f32 {
    80.0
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
    #[serde(default = "default_bank_eco_per_round")]
    pub bank_eco_per_round: f32,
    pub bia_income_by_p1: [f32; 3],
    pub bia_interest_rate: f32,
    pub bia_capacity: f32,
    #[serde(default = "default_bia_eco_per_round")]
    pub bia_eco_per_round: f32,
}

fn default_ace_turn_radius() -> f32 {
    52.0
}

fn default_ace_path_switch_cooldown_s() -> f32 {
    0.20
}

#[derive(Debug, Clone, Deserialize)]
pub struct MonkeyAceConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub flight_speed: f32,
    pub circle_radius: f32,
    pub figure_radius: f32,
    #[serde(default = "default_ace_turn_radius")]
    pub turn_radius: f32,
    #[serde(default = "default_ace_path_switch_cooldown_s")]
    pub path_switch_cooldown_s: f32,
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
pub struct NinjaMonkeyConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub discipline_range_bonus: f32,
    pub discipline_rate_mult: f32,
    pub sharp_shurikens_pierce: u16,
    pub seeking_turn_rate: f32,
    pub distraction_chance: f32,
    pub distraction_push_px: f32,
    pub flash_bomb_every: u32,
    pub flash_bomb_radius: f32,
    pub flash_bomb_pierce: u16,
    pub flash_bomb_stun_s: f32,
    pub sabo_cooldown_s: f32,
    pub sabo_duration_s: f32,
    pub sabo_speed_mult: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WizardMonkeyConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub intense_pierce: u16,
    pub lightning_cooldown_s: f32,
    pub lightning_chain_radius: f32,
    pub lightning_max_hits: usize,
    pub whirlwind_cooldown_s: f32,
    pub whirlwind_push_px: f32,
    pub tempest_push_px: f32,
    pub fireball_cooldown_s: f32,
    pub fireball_blast_radius: f32,
    pub fireball_pierce: u16,
    pub dbreath_cooldown_s: f32,
    pub dbreath_pierce: u16,
    pub phoenix_cooldown_s: f32,
    pub phoenix_duration_s: f32,
    pub phoenix_attack_cooldown_s: f32,
    pub phoenix_pierce: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TackShooterConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub faster_cooldown_s: f32,
    pub even_faster_cooldown_s: f32,
    pub extra_range_bonus: f32,
    pub super_range_bonus: f32,
    pub blade_pierce: u16,
    pub rof_cooldown_s: f32,
    pub rof_pierce: u16,
    pub rof_radius: f32,
    pub maelstrom_cooldown_s: f32,
    pub maelstrom_duration_s: f32,
    pub maelstrom_blade_pierce: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MonkeyBuccaneerConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub longer_range_bonus: f32,
    pub faster_rate_mult: f32,
    pub destroyer_rate_mult: f32,
    pub grape_count: u8,
    pub grape_pierce: u16,
    pub cannon_cooldown_s: f32,
    pub cannon_blast_radius: f32,
    pub cannon_pierce: u16,
    pub carrier_plane_cooldown_s: f32,
    pub carrier_plane_pierce: u16,
    pub pirates_cooldown_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MonkeySubConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub longer_range_bonus: f32,
    pub twin_guns_rate_mult: f32,
    pub airburst_split_count: u8,
    pub airburst_split_pierce: u16,
    pub submerge_pulse_s: f32,
    pub reactor_pulse_s: f32,
    pub reactor_pierce: u16,
    pub reactor_cd_mult: f32,
    pub ballistic_cooldown_s: f32,
    pub ballistic_blast_radius: f32,
    pub ballistic_pierce: u16,
    pub ballistic_moab_bonus: i32,
    pub first_strike_cooldown_s: f32,
    pub first_strike_damage: i32,
    pub first_strike_splash_damage: i32,
    pub first_strike_splash_radius: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BombTowerConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub base_blast_radius: f32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub extra_range_bonus: f32,
    pub bigger_bombs_pierce: u16,
    pub bigger_bombs_radius: f32,
    pub missile_rate_mult: f32,
    pub missile_range_bonus: f32,
    pub mauler_moab_bonus: i32,
    pub impact_stun_s: f32,
    pub impact_pierce: u16,
    pub assassin_cooldown_s: f32,
    pub assassin_damage: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MortarTowerConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub base_blast_radius: f32,
    pub base_scatter_radius: f32,
    pub increased_accuracy_scatter_radius: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub bigger_blast_radius: f32,
    pub bigger_blast_pierce: u16,
    pub big_one_radius: f32,
    pub big_one_pierce: u16,
    pub big_one_damage: i32,
    pub rapid_reload_rate_mult: f32,
    pub burny_duration_s: f32,
    pub burny_tick_s: f32,
    pub pop_awe_cooldown_s: f32,
    pub pop_awe_duration_s: f32,
    pub pop_awe_rate_mult: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IceTowerConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_freeze_s: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub enhanced_range_bonus: f32,
    pub enhanced_cooldown_s: f32,
    pub enhanced_freeze_s: f32,
    pub arctic_wind_radius: f32,
    pub arctic_wind_slow_mult: f32,
    pub viral_frost_freeze_s: f32,
    pub permafrost_slow_mult: f32,
    pub shards_burst_hits: usize,
    pub shards_burst_radius: f32,
    pub az_cooldown_s: f32,
    pub az_freeze_s: f32,
    pub az_slow_s: f32,
    pub az_moab_slow_mult: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MonkeyVillageConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub bigger_beacon_range: f32,
    pub base_range_mult: f32,
    pub bigger_range_mult: f32,
    pub jungle_drums_rate_mult: f32,
    pub monkey_town_cash_mult: f32,
    pub heb_cd_mult: f32,
    pub cta_cooldown_s: f32,
    pub cta_duration_s: f32,
    pub cta_rate_mult: f32,
    pub cta_pierce_mult: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CobraConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub base_attack_cooldown_s: f32,
    pub double_tap_rate_mult: f32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub wired_funds_base_cash: f32,
    pub attrition_interval_s: f32,
    pub monkey_stim_cd_reduce_s: f32,
    pub finish_him_cd_reduce_s: f32,
    pub misdirection_cooldown_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HeliPilotConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub base_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub base_damage: i32,
    pub flight_speed: f32,
    pub bigger_jets_speed_mult: f32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub razor_rotors_cooldown_s: f32,
    pub razor_rotors_radius: f32,
    pub razor_rotors_pierce: u16,
    pub apache_mg_cooldown_s: f32,
    pub apache_mg_pierce: u16,
    pub apache_missile_cooldown_s: f32,
    pub apache_missile_blast_radius: f32,
    pub apache_missile_pierce: u16,
    pub apache_missile_damage: i32,
    pub apache_missile_moab_bonus: i32,
    pub downdraft_cooldown_s: f32,
    pub downdraft_radius: f32,
    pub downdraft_push_px: f32,
    pub chinook_cooldown_s: f32,
    pub chinook_cash: f32,
    pub chinook_lives: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BoomerangThrowerConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub base_attack_cooldown_s: f32,
    pub bionic_cooldown_s: f32,
    pub turbo_cooldown_s: f32,
    pub base_pierce: u16,
    pub multi_target_pierce: u16,
    pub glaive_pierce: u16,
    pub ricochet_pierce: u16,
    pub base_damage: i32,
    pub turbo_damage: i32,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub ricochet_turn_rate: f32,
    pub orbital_radius: f32,
    pub orbital_tick_s: f32,
    pub orbital_pierce: u16,
    pub turbo_ability_cooldown_s: f32,
    pub turbo_ability_duration_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SuperMonkeyConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub super_range_bonus: f32,
    pub epic_range_bonus: f32,
    pub base_attack_cooldown_s: f32,
    pub plasma_attack_cooldown_s: f32,
    pub base_pierce: u16,
    pub laser_pierce: u16,
    pub plasma_pierce: u16,
    pub sun_god_pierce: u16,
    pub temple_pierce: u16,
    pub temple_damage: i32,
    pub tt_damage: i32,
    pub tt_pierce: u16,
    pub projectile_speed: f32,
    pub projectile_radius: f32,
    pub projectile_lifetime_s: f32,
    pub tt_ability_cooldown_s: f32,
    pub tt_ability_radius: f32,
    pub tt_ability_damage: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpikeFactoryConfig {
    pub base_cost: f32,
    pub footprint_radius: f32,
    pub base_range: f32,
    pub path1_costs: [f32; 4],
    pub path2_costs: [f32; 4],
    pub base_cooldown_s: f32,
    pub faster_rate_mult: f32,
    pub even_faster_rate_mult: f32,
    pub base_pierce: u16,
    pub bigger_stacks_pierce: u16,
    pub spiked_balls_pierce: u16,
    pub spiked_balls_ceram_bonus: i32,
    pub spiked_mines_ceram_bonus: i32,
    pub spiked_mines_blast_radius: f32,
    pub spiked_mines_blast_damage: i32,
    pub spiked_mines_blast_pierce: u16,
    pub shredr_moab_bonus: i32,
    pub pile_radius: f32,
    pub storm_cooldown_s: f32,
    pub storm_pile_count: usize,
    pub storm_pile_pierce: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExtraTowersConfig {
    pub ninja_monkey: NinjaMonkeyConfig,
    pub wizard_monkey: WizardMonkeyConfig,
    pub tack_shooter: TackShooterConfig,
    pub monkey_buccaneer: MonkeyBuccaneerConfig,
    pub monkey_sub: MonkeySubConfig,
    pub bomb_tower: BombTowerConfig,
    pub mortar_tower: MortarTowerConfig,
    pub ice_tower: IceTowerConfig,
    pub monkey_village: MonkeyVillageConfig,
    pub cobra: CobraConfig,
    pub heli_pilot: HeliPilotConfig,
    pub boomerang_thrower: BoomerangThrowerConfig,
    pub super_monkey: SuperMonkeyConfig,
    pub spike_factory: SpikeFactoryConfig,
}

impl Default for ExtraTowersConfig {
    fn default() -> Self {
        toml::from_str(include_str!("../../../data/towers_extra.toml"))
            .expect("embedded data/towers_extra.toml must parse")
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TowersConfig {
    pub sell_ratio: f32,
    pub boosts: BoostsConfig,
    pub dart_monkey: DartMonkeyConfig,
    pub banana_farm: BananaFarmConfig,
    pub monkey_ace: MonkeyAceConfig,
    #[serde(default)]
    pub extra: ExtraTowersConfig,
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
    pub min_target_radius: f32,
    pub speed_dt: [f32; BloonKind::COUNT],
    pub radius: [f32; BloonKind::COUNT],
    /// Targeting hitbox radius: 1.00x hull radius for MOAB-class blimps, 0.45x visual radius for non-MOAB bloons.
    pub target_radius: [f32; BloonKind::COUNT],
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

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WaveSpec {
    pub start_s: f32,
    pub bloon: BloonKind,
    pub count: u16,
    pub spacing_s: f32,
    pub camo: bool,
    pub regrow: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub grouped_rainbows: Option<usize>,
    pub regrow_rainbows: Option<usize>,
    pub camo_regrow_rainbows: Option<usize>,
    pub fc_ceramic: Option<usize>,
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

        let canonical_offside = dir.join("maps").join("offside.toml");
        let map_path = if canonical_offside.exists() {
            canonical_offside
        } else {
            dir.join("offside.toml")
        };
        let map: MapConfig = MapConfig::load_from_file(map_path)?;
        let mut towers: TowersConfig =
            toml::from_str(&read_str("towers.toml")?).map_err(|e| format!("towers.toml: {e}"))?;
        let extra_path = dir.join("towers_extra.toml");
        if extra_path.exists() {
            let extra_str = fs::read_to_string(&extra_path)
                .map_err(|e| format!("Failed reading {}: {e}", extra_path.display()))?;
            towers.extra = toml::from_str(&extra_str)
                .map_err(|e| format!("towers_extra.toml: {e}"))?;
        }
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
        let mut target_radius = [0.0_f32; BloonKind::COUNT];
        let mut rbe = [0_i32; BloonKind::COUNT];
        let mut is_moab = [false; BloonKind::COUNT];
        let mut min_radius = f32::INFINITY;
        let mut min_target_radius = f32::INFINITY;
        for i in 0..BloonKind::COUNT {
            speed_dt[i] = stats[i].speed_px_per_s * DT;
            radius[i] = stats[i].radius;
            let tr = if stats[i].is_moab {
                stats[i].radius
            } else {
                stats[i].radius * 0.45
            };
            target_radius[i] = tr;
            rbe[i] = stats[i].rbe;
            is_moab[i] = stats[i].is_moab;
            if stats[i].radius < min_radius {
                min_radius = stats[i].radius;
            }
            if tr < min_target_radius {
                min_target_radius = tr;
            }
        }

        let bloons = BloonsConfig {
            red_speed_px_per_s: raw_bloons.red_speed_px_per_s,
            regrow_interval_s: raw_bloons.regrow_interval_s,
            child_spacing_px: raw_bloons.child_spacing_px,
            min_radius,
            min_target_radius,
            speed_dt,
            radius,
            target_radius,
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
            grouped_rainbows: find_send("GroupedRainbows"),
            regrow_rainbows: find_send("RegrowRainbows"),
            camo_regrow_rainbows: find_send("CamoRegrowRainbows"),
            fc_ceramic: find_send("FastCooldownCeramic"),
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

    /// Computes a deterministic 64-char SHA-256 hex digest over `SIM_PHYSICS_VERSION`,
    /// all canonical bloon/tower/send/round configs, and the active `BattleMap` list
    /// (including waypoints, `target_rbs`, bounds, and empirical `terrain_lut` bytes).
    pub fn sim_hash(&self, maps: &[&crate::map::BattleMap]) -> String {
        let mut h = Sha256::new();
        h.update_str(SIM_PHYSICS_VERSION);
        h.update_f32(TICK_HZ);
        h.update_f32(DT);

        // Bloons config
        h.update_f32(self.bloons.red_speed_px_per_s);
        h.update_f32(self.bloons.regrow_interval_s);
        h.update_f32(self.bloons.child_spacing_px);
        for st in &self.bloons.stats {
            h.update_u8(st.kind as u8);
            h.update_i32(st.hp);
            h.update_f32(st.speed_px_per_s);
            h.update_f32(st.radius);
            h.update_i32(st.rbe);
            h.update_i32(st.cash_per_pop);
            h.update_u8(st.children_len);
            for &ch in st.children_slice() {
                h.update_u8(ch as u8);
            }
            h.update_u8(st.is_moab as u8);
            h.update_u8(st.immune_sharp as u8);
            h.update_u8(st.immune_explosion as u8);
        }

        // Towers config (canonical core + boosts + extra via Debug/fields)
        let t = &self.towers;
        h.update_f32(t.sell_ratio);
        h.update_u8(t.boosts.starting_tower_boosts);
        h.update_u8(t.boosts.starting_bloon_boosts);
        h.update_u8(t.boosts.starting_spikes);
        h.update_f32(t.boosts.tower_boost_duration_s);
        h.update_f32(t.boosts.tower_boost_initial_cooldown_s);
        h.update_f32(t.boosts.tower_boost_cooldown_s);
        h.update_f32(t.boosts.tower_boost_attack_speed_mult);
        h.update_f32(t.boosts.bloon_boost_duration_s);
        h.update_f32(t.boosts.bloon_boost_cooldown_s);
        h.update_f32(t.boosts.bloon_boost_speed_mult);
        h.update_u16(t.boosts.spikes_pierce);
        h.update_f32(t.boosts.spikes_radius);
        h.update_f32(t.boosts.spikes_cooldown_s);
        h.update_u8(t.boosts.spikes_max_rounds);

        let d = &t.dart_monkey;
        h.update_f32(d.base_cost);
        h.update_f32(d.footprint_radius);
        h.update_f32(d.base_range);
        h.update_f32(d.base_attack_cooldown_s);
        h.update_u16(d.base_pierce);
        h.update_i32(d.base_damage);
        h.update_f32(d.base_projectile_speed);
        h.update_f32(d.base_projectile_radius);
        h.update_f32(d.base_projectile_lifetime_s);
        for &c in &d.path1_costs { h.update_f32(c); }
        for &c in &d.path2_costs { h.update_f32(c); }
        h.update_f32(d.long_range_bonus);
        h.update_f32(d.enhanced_eyesight_bonus);
        h.update_f32(d.juggernaut_range_bonus);
        h.update_u16(d.sharp_shots_pierce);
        h.update_u16(d.razor_sharp_pierce);
        h.update_f32(d.spikeopult_cooldown_s);
        h.update_u16(d.spikeopult_pierce);
        h.update_i32(d.spikeopult_damage);
        h.update_f32(d.spikeopult_projectile_speed);
        h.update_f32(d.spikeopult_projectile_radius);
        h.update_f32(d.spikeopult_lifetime_s);
        h.update_f32(d.juggernaut_cooldown_s);
        h.update_u16(d.juggernaut_pierce);
        h.update_i32(d.juggernaut_damage);
        h.update_i32(d.juggernaut_ceramic_bonus);
        h.update_f32(d.juggernaut_projectile_speed);
        h.update_f32(d.juggernaut_projectile_radius);
        h.update_f32(d.juggernaut_lifetime_s);
        h.update_u8(d.juggernaut_max_bounces);
        h.update_f32(d.triple_dart_spread_deg);
        h.update_f32(d.triple_dart_cooldown_s);
        h.update_f32(d.smfc_ability_cooldown_s);
        h.update_f32(d.smfc_initial_cooldown_s);
        h.update_f32(d.smfc_duration_s);
        h.update_u32(d.smfc_max_targets as u32);
        h.update_f32(d.smfc_radius);
        h.update_f32(d.smfc_attack_cooldown_s);
        h.update_f32(d.smfc_range);
        h.update_u16(d.smfc_pierce);
        h.update_i32(d.smfc_damage);

        let f = &t.banana_farm;
        h.update_f32(f.base_cost);
        h.update_f32(f.footprint_radius);
        for &c in &f.path1_costs { h.update_f32(c); }
        for &c in &f.path2_costs { h.update_f32(c); }
        for &b in &f.bunches_per_round { h.update_u8(b); }
        for &v in &f.value_per_bunch { h.update_f32(v); }
        h.update_f32(f.valuable_bananas_mult);
        for &v in &f.bank_income_by_p1 { h.update_f32(v); }
        h.update_f32(f.bank_interest_rate);
        h.update_f32(f.bank_capacity);
        h.update_f32(f.bank_eco_per_round);
        for &v in &f.bia_income_by_p1 { h.update_f32(v); }
        h.update_f32(f.bia_interest_rate);
        h.update_f32(f.bia_capacity);
        h.update_f32(f.bia_eco_per_round);

        let a = &t.monkey_ace;
        h.update_f32(a.base_cost);
        h.update_f32(a.footprint_radius);
        h.update_f32(a.flight_speed);
        h.update_f32(a.circle_radius);
        h.update_f32(a.figure_radius);
        h.update_f32(a.turn_radius);
        h.update_f32(a.path_switch_cooldown_s);
        for &c in &a.path1_costs { h.update_f32(c); }
        for &c in &a.path2_costs { h.update_f32(c); }
        h.update_f32(a.base_attack_cooldown_s);
        h.update_f32(a.rapid_fire_mult);
        h.update_f32(a.ods_rapid_fire_mult);
        h.update_u8(a.base_dart_count);
        h.update_u8(a.neva_miss_dart_count);
        h.update_f32(a.neva_miss_cooldown_s);
        h.update_u8(a.ods_dart_count);
        h.update_f32(a.ods_cooldown_s);
        h.update_u16(a.ods_dart_pierce);
        h.update_u16(a.base_dart_pierce);
        h.update_u16(a.sharper_darts_pierce_bonus);
        h.update_i32(a.dart_damage);
        h.update_f32(a.dart_speed);
        h.update_f32(a.dart_radius);
        h.update_f32(a.dart_lifetime_s);
        h.update_f32(a.neva_miss_turn_rate);
        h.update_f32(a.pineapple_interval_s);
        h.update_f32(a.pineapple_fuse_s);
        h.update_f32(a.pineapple_blast_radius);
        h.update_i32(a.pineapple_damage);
        h.update_u16(a.pineapple_pierce);
        h.update_f32(a.spectre_attack_cooldown_s);
        h.update_i32(a.spectre_dart_damage);
        h.update_u16(a.spectre_dart_pierce);
        h.update_i32(a.spectre_bomb_damage);
        h.update_u16(a.spectre_bomb_pierce);
        h.update_f32(a.spectre_bomb_radius);
        h.update_f32(a.spectre_projectile_speed);
        h.update_f32(a.gz_ability_cooldown_s);
        h.update_f32(a.gz_initial_cooldown_s);
        h.update_i32(a.gz_damage);

        // Extra towers config (deterministic full field hash)
        hash_extra_towers(&mut h, &t.extra);

        // Sends config
        h.update_u32(self.sends.len() as u32);
        for s in &self.sends {
            h.update_str(&s.name);
            h.update_u8(s.bloon as u8);
            h.update_u8(s.camo as u8);
            h.update_u8(s.regrow as u8);
            h.update_u32(s.unlock_round);
            h.update_u32(s.lock_round);
            h.update_f32(s.cost);
            h.update_f32(s.eco_delta);
            h.update_u16(s.count);
            h.update_f32(s.spacing_s);
            h.update_f32(s.cooldown_s);
        }

        // Rounds config
        let r = &self.rounds;
        h.update_f32(r.starting_cash);
        h.update_f32(r.starting_eco);
        h.update_i32(r.starting_lives);
        h.update_f32(r.pregame_duration_s);
        h.update_f32(r.eco_interval_s);
        h.update_f32(r.post_clear_delay_s);
        h.update_f32(r.max_stall_after_spawn_s);
        h.update_u32(r.max_round);
        h.update_u32(r.rounds.len() as u32);
        for rd in &r.rounds {
            h.update_u32(rd.round);
            h.update_u32(rd.waves.len() as u32);
            for w in &rd.waves {
                h.update_f32(w.start_s);
                h.update_u8(w.bloon as u8);
                h.update_u16(w.count);
                h.update_f32(w.spacing_s);
                h.update_u8(w.camo as u8);
                h.update_u8(w.regrow as u8);
            }
        }

        // Active maps
        h.update_u32(maps.len() as u32);
        for m in maps {
            h.update_str(&m.slug);
            h.update_f32(m.width);
            h.update_f32(m.height);
            h.update_f32(m.min_x);
            h.update_f32(m.max_x);
            h.update_f32(m.min_y);
            h.update_f32(m.max_y);
            h.update_f32(m.track_collision_half_width);
            h.update_f32(m.target_rbs);
            h.update_f32(m.effective_red_speed(self.bloons.red_speed_px_per_s));
            h.update_u8(m.same_paths as u8);
            h.update_u8(m.has_empirical_terrain as u8);
            h.update_u32(m.ai_paths.len() as u32);
            for p in &m.ai_paths {
                h.update_u32(p.waypoints.len() as u32);
                for &[x, y] in &p.waypoints {
                    h.update_f32(x);
                    h.update_f32(y);
                }
            }
            h.update_u32(m.sent_paths.len() as u32);
            for p in &m.sent_paths {
                h.update_u32(p.waypoints.len() as u32);
                for &[x, y] in &p.waypoints {
                    h.update_f32(x);
                    h.update_f32(y);
                }
            }
            let tbytes = m.terrain_lut_bytes();
            h.update_u32(tbytes.len() as u32);
            h.update(tbytes);
        }

        h.finalize_hex()
    }
}

/// Explicit physics & mechanics version stamped into `sim_hash()`.
/// Bump this whenever simulation physics, collision rules, or map mechanics change.
pub const SIM_PHYSICS_VERSION: &str = "btdb-sim-v2026.4-parity";

fn hash_extra_towers(h: &mut Sha256, ex: &ExtraTowersConfig) {
    let n = &ex.ninja_monkey;
    h.update_f32(n.base_cost); h.update_f32(n.footprint_radius); h.update_f32(n.base_range);
    h.update_f32(n.base_attack_cooldown_s); h.update_u16(n.base_pierce); h.update_i32(n.base_damage);
    h.update_f32(n.projectile_speed); h.update_f32(n.projectile_radius); h.update_f32(n.projectile_lifetime_s);
    for &c in &n.path1_costs { h.update_f32(c); }
    for &c in &n.path2_costs { h.update_f32(c); }
    h.update_f32(n.discipline_range_bonus); h.update_f32(n.discipline_rate_mult);
    h.update_u16(n.sharp_shurikens_pierce); h.update_f32(n.seeking_turn_rate);
    h.update_f32(n.distraction_chance); h.update_f32(n.distraction_push_px);
    h.update_u32(n.flash_bomb_every); h.update_f32(n.flash_bomb_radius);
    h.update_u16(n.flash_bomb_pierce); h.update_f32(n.flash_bomb_stun_s);
    h.update_f32(n.sabo_cooldown_s); h.update_f32(n.sabo_duration_s); h.update_f32(n.sabo_speed_mult);

    let w = &ex.wizard_monkey;
    h.update_f32(w.base_cost); h.update_f32(w.footprint_radius); h.update_f32(w.base_range);
    h.update_f32(w.base_attack_cooldown_s); h.update_u16(w.base_pierce); h.update_i32(w.base_damage);
    h.update_f32(w.projectile_speed); h.update_f32(w.projectile_radius); h.update_f32(w.projectile_lifetime_s);
    for &c in &w.path1_costs { h.update_f32(c); }
    for &c in &w.path2_costs { h.update_f32(c); }
    h.update_u16(w.intense_pierce); h.update_f32(w.lightning_cooldown_s);
    h.update_f32(w.lightning_chain_radius); h.update_u32(w.lightning_max_hits as u32);
    h.update_f32(w.whirlwind_cooldown_s); h.update_f32(w.whirlwind_push_px); h.update_f32(w.tempest_push_px);
    h.update_f32(w.fireball_cooldown_s); h.update_f32(w.fireball_blast_radius); h.update_u16(w.fireball_pierce);
    h.update_f32(w.dbreath_cooldown_s); h.update_u16(w.dbreath_pierce);
    h.update_f32(w.phoenix_cooldown_s); h.update_f32(w.phoenix_duration_s);
    h.update_f32(w.phoenix_attack_cooldown_s); h.update_u16(w.phoenix_pierce);

    let tk = &ex.tack_shooter;
    h.update_f32(tk.base_cost); h.update_f32(tk.footprint_radius); h.update_f32(tk.base_range);
    h.update_f32(tk.base_attack_cooldown_s); h.update_u16(tk.base_pierce); h.update_i32(tk.base_damage);
    h.update_f32(tk.projectile_speed); h.update_f32(tk.projectile_radius); h.update_f32(tk.projectile_lifetime_s);
    for &c in &tk.path1_costs { h.update_f32(c); }
    for &c in &tk.path2_costs { h.update_f32(c); }
    h.update_f32(tk.faster_cooldown_s); h.update_f32(tk.even_faster_cooldown_s);
    h.update_f32(tk.extra_range_bonus); h.update_f32(tk.super_range_bonus);
    h.update_u16(tk.blade_pierce); h.update_f32(tk.rof_cooldown_s);
    h.update_u16(tk.rof_pierce); h.update_f32(tk.rof_radius);
    h.update_f32(tk.maelstrom_cooldown_s); h.update_f32(tk.maelstrom_duration_s);
    h.update_u16(tk.maelstrom_blade_pierce);

    let b = &ex.monkey_buccaneer;
    h.update_f32(b.base_cost); h.update_f32(b.footprint_radius); h.update_f32(b.base_range);
    h.update_f32(b.base_attack_cooldown_s); h.update_u16(b.base_pierce); h.update_i32(b.base_damage);
    h.update_f32(b.projectile_speed); h.update_f32(b.projectile_radius); h.update_f32(b.projectile_lifetime_s);
    for &c in &b.path1_costs { h.update_f32(c); }
    for &c in &b.path2_costs { h.update_f32(c); }
    h.update_f32(b.longer_range_bonus); h.update_f32(b.faster_rate_mult); h.update_f32(b.destroyer_rate_mult);
    h.update_u8(b.grape_count); h.update_u16(b.grape_pierce);
    h.update_f32(b.cannon_cooldown_s); h.update_f32(b.cannon_blast_radius); h.update_u16(b.cannon_pierce);
    h.update_f32(b.carrier_plane_cooldown_s); h.update_u16(b.carrier_plane_pierce);
    h.update_f32(b.pirates_cooldown_s);

    let s = &ex.monkey_sub;
    h.update_f32(s.base_cost); h.update_f32(s.footprint_radius); h.update_f32(s.base_range);
    h.update_f32(s.base_attack_cooldown_s); h.update_u16(s.base_pierce); h.update_i32(s.base_damage);
    h.update_f32(s.projectile_speed); h.update_f32(s.projectile_radius); h.update_f32(s.projectile_lifetime_s);
    for &c in &s.path1_costs { h.update_f32(c); }
    for &c in &s.path2_costs { h.update_f32(c); }
    h.update_f32(s.longer_range_bonus); h.update_f32(s.twin_guns_rate_mult);
    h.update_u8(s.airburst_split_count); h.update_u16(s.airburst_split_pierce);
    h.update_f32(s.submerge_pulse_s); h.update_f32(s.reactor_pulse_s);
    h.update_u16(s.reactor_pierce); h.update_f32(s.reactor_cd_mult);
    h.update_f32(s.ballistic_cooldown_s); h.update_f32(s.ballistic_blast_radius);
    h.update_u16(s.ballistic_pierce); h.update_i32(s.ballistic_moab_bonus);
    h.update_f32(s.first_strike_cooldown_s); h.update_i32(s.first_strike_damage);
    h.update_i32(s.first_strike_splash_damage); h.update_f32(s.first_strike_splash_radius);

    let bm = &ex.bomb_tower;
    h.update_f32(bm.base_cost); h.update_f32(bm.footprint_radius); h.update_f32(bm.base_range);
    h.update_f32(bm.base_attack_cooldown_s); h.update_u16(bm.base_pierce); h.update_i32(bm.base_damage);
    h.update_f32(bm.base_blast_radius); h.update_f32(bm.projectile_speed);
    h.update_f32(bm.projectile_radius); h.update_f32(bm.projectile_lifetime_s);
    for &c in &bm.path1_costs { h.update_f32(c); }
    for &c in &bm.path2_costs { h.update_f32(c); }
    h.update_f32(bm.extra_range_bonus); h.update_u16(bm.bigger_bombs_pierce);
    h.update_f32(bm.bigger_bombs_radius); h.update_f32(bm.missile_rate_mult);
    h.update_f32(bm.missile_range_bonus); h.update_i32(bm.mauler_moab_bonus);
    h.update_f32(bm.impact_stun_s); h.update_u16(bm.impact_pierce);
    h.update_f32(bm.assassin_cooldown_s); h.update_i32(bm.assassin_damage);

    let m = &ex.mortar_tower;
    h.update_f32(m.base_cost); h.update_f32(m.footprint_radius); h.update_f32(m.base_attack_cooldown_s);
    h.update_u16(m.base_pierce); h.update_i32(m.base_damage); h.update_f32(m.base_blast_radius);
    h.update_f32(m.base_scatter_radius); h.update_f32(m.increased_accuracy_scatter_radius);
    for &c in &m.path1_costs { h.update_f32(c); }
    for &c in &m.path2_costs { h.update_f32(c); }
    h.update_f32(m.bigger_blast_radius); h.update_u16(m.bigger_blast_pierce);
    h.update_f32(m.big_one_radius); h.update_u16(m.big_one_pierce); h.update_i32(m.big_one_damage);
    h.update_f32(m.rapid_reload_rate_mult); h.update_f32(m.burny_duration_s); h.update_f32(m.burny_tick_s);
    h.update_f32(m.pop_awe_cooldown_s); h.update_f32(m.pop_awe_duration_s); h.update_f32(m.pop_awe_rate_mult);

    let ic = &ex.ice_tower;
    h.update_f32(ic.base_cost); h.update_f32(ic.footprint_radius); h.update_f32(ic.base_range);
    h.update_f32(ic.base_attack_cooldown_s); h.update_u16(ic.base_pierce); h.update_f32(ic.base_freeze_s);
    for &c in &ic.path1_costs { h.update_f32(c); }
    for &c in &ic.path2_costs { h.update_f32(c); }
    h.update_f32(ic.enhanced_range_bonus); h.update_f32(ic.enhanced_cooldown_s);
    h.update_f32(ic.enhanced_freeze_s); h.update_f32(ic.arctic_wind_radius);
    h.update_f32(ic.arctic_wind_slow_mult); h.update_f32(ic.viral_frost_freeze_s);
    h.update_f32(ic.permafrost_slow_mult); h.update_u32(ic.shards_burst_hits as u32);
    h.update_f32(ic.shards_burst_radius); h.update_f32(ic.az_cooldown_s);
    h.update_f32(ic.az_freeze_s); h.update_f32(ic.az_slow_s); h.update_f32(ic.az_moab_slow_mult);

    let v = &ex.monkey_village;
    h.update_f32(v.base_cost); h.update_f32(v.footprint_radius); h.update_f32(v.base_range);
    for &c in &v.path1_costs { h.update_f32(c); }
    for &c in &v.path2_costs { h.update_f32(c); }
    h.update_f32(v.bigger_beacon_range); h.update_f32(v.base_range_mult);
    h.update_f32(v.bigger_range_mult); h.update_f32(v.jungle_drums_rate_mult);
    h.update_f32(v.monkey_town_cash_mult); h.update_f32(v.heb_cd_mult);
    h.update_f32(v.cta_cooldown_s); h.update_f32(v.cta_duration_s);
    h.update_f32(v.cta_rate_mult); h.update_f32(v.cta_pierce_mult);

    let cb = &ex.cobra;
    h.update_f32(cb.base_cost); h.update_f32(cb.footprint_radius); h.update_f32(cb.base_range);
    for &c in &cb.path1_costs { h.update_f32(c); }
    for &c in &cb.path2_costs { h.update_f32(c); }
    h.update_f32(cb.base_attack_cooldown_s); h.update_f32(cb.double_tap_rate_mult);
    h.update_f32(cb.projectile_speed); h.update_f32(cb.projectile_radius); h.update_f32(cb.projectile_lifetime_s);
    h.update_f32(cb.wired_funds_base_cash); h.update_f32(cb.attrition_interval_s);
    h.update_f32(cb.monkey_stim_cd_reduce_s); h.update_f32(cb.finish_him_cd_reduce_s);
    h.update_f32(cb.misdirection_cooldown_s);

    let hp = &ex.heli_pilot;
    h.update_f32(hp.base_cost); h.update_f32(hp.footprint_radius); h.update_f32(hp.base_range);
    for &c in &hp.path1_costs { h.update_f32(c); }
    for &c in &hp.path2_costs { h.update_f32(c); }
    h.update_f32(hp.base_attack_cooldown_s); h.update_u16(hp.base_pierce); h.update_i32(hp.base_damage);
    h.update_f32(hp.flight_speed); h.update_f32(hp.bigger_jets_speed_mult);
    h.update_f32(hp.projectile_speed); h.update_f32(hp.projectile_radius); h.update_f32(hp.projectile_lifetime_s);
    h.update_f32(hp.razor_rotors_cooldown_s); h.update_f32(hp.razor_rotors_radius); h.update_u16(hp.razor_rotors_pierce);
    h.update_f32(hp.apache_mg_cooldown_s); h.update_u16(hp.apache_mg_pierce);
    h.update_f32(hp.apache_missile_cooldown_s); h.update_f32(hp.apache_missile_blast_radius);
    h.update_u16(hp.apache_missile_pierce); h.update_i32(hp.apache_missile_damage); h.update_i32(hp.apache_missile_moab_bonus);
    h.update_f32(hp.downdraft_cooldown_s); h.update_f32(hp.downdraft_radius); h.update_f32(hp.downdraft_push_px);
    h.update_f32(hp.chinook_cooldown_s); h.update_f32(hp.chinook_cash); h.update_i32(hp.chinook_lives);

    let bo = &ex.boomerang_thrower;
    h.update_f32(bo.base_cost); h.update_f32(bo.footprint_radius); h.update_f32(bo.base_range);
    for &c in &bo.path1_costs { h.update_f32(c); }
    for &c in &bo.path2_costs { h.update_f32(c); }
    h.update_f32(bo.base_attack_cooldown_s); h.update_f32(bo.bionic_cooldown_s); h.update_f32(bo.turbo_cooldown_s);
    h.update_u16(bo.base_pierce); h.update_u16(bo.multi_target_pierce);
    h.update_u16(bo.glaive_pierce); h.update_u16(bo.ricochet_pierce);
    h.update_i32(bo.base_damage); h.update_i32(bo.turbo_damage);
    h.update_f32(bo.projectile_speed); h.update_f32(bo.projectile_radius); h.update_f32(bo.projectile_lifetime_s);
    h.update_f32(bo.ricochet_turn_rate); h.update_f32(bo.orbital_radius); h.update_f32(bo.orbital_tick_s);
    h.update_u16(bo.orbital_pierce); h.update_f32(bo.turbo_ability_cooldown_s); h.update_f32(bo.turbo_ability_duration_s);

    let sm = &ex.super_monkey;
    h.update_f32(sm.base_cost); h.update_f32(sm.footprint_radius); h.update_f32(sm.base_range);
    for &c in &sm.path1_costs { h.update_f32(c); }
    for &c in &sm.path2_costs { h.update_f32(c); }
    h.update_f32(sm.super_range_bonus); h.update_f32(sm.epic_range_bonus);
    h.update_f32(sm.base_attack_cooldown_s); h.update_f32(sm.plasma_attack_cooldown_s);
    h.update_u16(sm.base_pierce); h.update_u16(sm.laser_pierce); h.update_u16(sm.plasma_pierce);
    h.update_u16(sm.sun_god_pierce); h.update_u16(sm.temple_pierce); h.update_i32(sm.temple_damage);
    h.update_i32(sm.tt_damage); h.update_u16(sm.tt_pierce);
    h.update_f32(sm.projectile_speed); h.update_f32(sm.projectile_radius); h.update_f32(sm.projectile_lifetime_s);
    h.update_f32(sm.tt_ability_cooldown_s); h.update_f32(sm.tt_ability_radius); h.update_i32(sm.tt_ability_damage);

    let sf = &ex.spike_factory;
    h.update_f32(sf.base_cost); h.update_f32(sf.footprint_radius); h.update_f32(sf.base_range);
    for &c in &sf.path1_costs { h.update_f32(c); }
    for &c in &sf.path2_costs { h.update_f32(c); }
    h.update_f32(sf.base_cooldown_s); h.update_f32(sf.faster_rate_mult); h.update_f32(sf.even_faster_rate_mult);
    h.update_u16(sf.base_pierce); h.update_u16(sf.bigger_stacks_pierce); h.update_u16(sf.spiked_balls_pierce);
    h.update_i32(sf.spiked_balls_ceram_bonus); h.update_i32(sf.spiked_mines_ceram_bonus);
    h.update_f32(sf.spiked_mines_blast_radius); h.update_i32(sf.spiked_mines_blast_damage);
    h.update_u16(sf.spiked_mines_blast_pierce); h.update_i32(sf.shredr_moab_bonus);
    h.update_f32(sf.pile_radius); h.update_f32(sf.storm_cooldown_s);
    h.update_u32(sf.storm_pile_count as u32); h.update_u16(sf.storm_pile_pierce);
}

/// Computes the deterministic SHA-256 `sim_hash()` for a `data_dir` and optional map path list
/// (defaults to the canonical map loaded from `data_dir`, i.e. `data/maps/offside.toml`).
pub fn compute_sim_hash_for_dir<P: AsRef<Path>>(
    data_dir: P,
    map_paths: Option<&[String]>,
) -> Result<String, String> {
    let cfg = GameConfig::load_from_dir(data_dir)?;
    let dr = cfg.towers.dart_monkey.footprint_radius;
    let ar = cfg.towers.monkey_ace.footprint_radius;
    let fr = cfg.towers.banana_farm.footprint_radius;
    let mut maps = Vec::new();
    if let Some(paths) = map_paths {
        for p in paths {
            let mcfg = MapConfig::load_from_file(p)?;
            maps.push(crate::map::BattleMap::from_config_with_radii(&mcfg, dr, ar, fr));
        }
    }
    if maps.is_empty() {
        maps.push(crate::map::BattleMap::from_config_with_radii(&cfg.map, dr, ar, fr));
    }
    let refs: Vec<&crate::map::BattleMap> = maps.iter().collect();
    Ok(cfg.sim_hash(&refs))
}

/// Minimal zero-dependency FIPS 180-4 SHA-256 hasher for deterministic `sim_hash()`.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        let mut offset = 0usize;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            offset += take;
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while offset + 64 <= data.len() {
            let blk: [u8; 64] = data[offset..offset + 64].try_into().unwrap();
            self.compress(&blk);
            offset += 64;
        }
        if offset < data.len() {
            let rem = data.len() - offset;
            self.buf[..rem].copy_from_slice(&data[offset..]);
            self.buf_len = rem;
        }
    }

    fn update_u8(&mut self, v: u8) { self.update(&[v]); }
    fn update_u16(&mut self, v: u16) { self.update(&v.to_le_bytes()); }
    fn update_u32(&mut self, v: u32) { self.update(&v.to_le_bytes()); }
    fn update_i32(&mut self, v: i32) { self.update(&v.to_le_bytes()); }
    fn update_f32(&mut self, v: f32) {
        let norm = if v == 0.0 { 0.0_f32 } else { v };
        self.update(&norm.to_bits().to_le_bytes());
    }
    fn update_str(&mut self, s: &str) {
        self.update_u32(s.len() as u32);
        self.update(s.as_bytes());
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.total_bits;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let mut pad = [0u8; 64];
            pad[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            self.compress(&pad);
            self.buf_len = 0;
        }
        let mut final_blk = [0u8; 64];
        final_blk[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        final_blk[56..64].copy_from_slice(&bits.to_be_bytes());
        self.compress(&final_blk);
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for word in self.state {
            for b in word.to_be_bytes() {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
        out
    }
}
