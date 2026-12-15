use crate::config::BloonKind;
use crate::projectile::ProjectileKind;
use crate::state::{MatchState, RoadSpikePile, Winner};
use crate::tower::TowerKind;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayTower {
    pub id: u32,
    pub kind: TowerKind,
    pub x: f32,
    pub y: f32,
    pub path1: u8,
    pub path2: u8,
    pub range: f32,
    pub footprint: f32,
    pub pops: u64,
    pub smfc: bool,
    pub bank_balance: f32,
    pub plane_x: f32,
    pub plane_y: f32,
    pub plane_angle: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayBloon {
    pub kind: BloonKind,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub camo: bool,
    pub regrow: bool,
    pub is_sent: bool,
    pub hp: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayProjectile {
    pub kind: ProjectileKind,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayPlayerFrame {
    pub cash: f32,
    pub eco: f32,
    pub lives: i32,
    pub tower_boosts_left: u8,
    pub tower_boost_active: bool,
    pub bloon_boosts_left: u8,
    pub bloon_boost_active: bool,
    pub spikes_left: u8,
    pub spike_piles: Vec<RoadSpikePile>,
    pub towers: Vec<ReplayTower>,
    pub bloons: Vec<ReplayBloon>,
    pub projectiles: Vec<ReplayProjectile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub tick: u64,
    pub time_s: f32,
    pub round: u32,
    pub players: [ReplayPlayerFrame; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayFile {
    pub map_name: String,
    pub half_width: f32,
    pub half_height: f32,
    pub track_half_width: f32,
    pub ai_path: Vec<[f32; 2]>,
    pub sent_path: Vec<[f32; 2]>,
    pub sample_hz: f32,
    pub player_names: [String; 2],
    pub winner: Option<Winner>,
    pub frames: Vec<ReplayFrame>,
}

impl ReplayFile {
    pub fn new(state: &MatchState, sample_hz: f32, p0_name: &str, p1_name: &str) -> Self {
        Self {
            map_name: state.config.map.name.clone(),
            half_width: state.map.width,
            half_height: state.map.height,
            track_half_width: state.map.track_collision_half_width,
            ai_path: state.map.ai_path.waypoints.clone(),
            sent_path: state.map.sent_path.waypoints.clone(),
            sample_hz,
            player_names: [p0_name.to_string(), p1_name.to_string()],
            winner: None,
            frames: Vec::new(),
        }
    }

    pub fn push_frame(&mut self, state: &MatchState) {
        let cfg = &state.config;
        let snapshot_player = |idx: usize| -> ReplayPlayerFrame {
            let p = &state.players[idx];
            let towers = p
                .towers
                .iter()
                .map(|t| ReplayTower {
                    id: t.id,
                    kind: t.kind,
                    x: t.x,
                    y: t.y,
                    path1: t.path1,
                    path2: t.path2,
                    range: t.range(&cfg.towers),
                    footprint: t.my_footprint(&cfg.towers),
                    pops: t.pops,
                    smfc: t.smfc_remaining_s > 0.0,
                    bank_balance: t.bank_balance,
                    plane_x: t.plane_x,
                    plane_y: t.plane_y,
                    plane_angle: t.plane_angle(),
                })
                .collect();
            let bloons = p
                .bloons
                .iter()
                .map(|b| ReplayBloon {
                    kind: b.kind,
                    x: b.x,
                    y: b.y,
                    radius: cfg.bloons.get(b.kind).radius,
                    camo: b.camo,
                    regrow: b.regrow,
                    is_sent: b.is_sent,
                    hp: b.hp,
                })
                .collect();
            let projectiles = p
                .projectiles
                .iter()
                .map(|pr| ReplayProjectile {
                    kind: pr.kind,
                    x: pr.x,
                    y: pr.y,
                    radius: pr.radius,
                })
                .collect();
            ReplayPlayerFrame {
                cash: p.cash,
                eco: p.eco,
                lives: p.lives,
                tower_boosts_left: p.tower_boosts_left,
                tower_boost_active: p.tower_boost_active_s > 0.0,
                bloon_boosts_left: p.bloon_boosts_left,
                bloon_boost_active: p.bloon_boost_active_s > 0.0,
                spikes_left: p.spikes_left,
                spike_piles: p.spike_piles.clone(),
                towers,
                bloons,
                projectiles,
            }
        };

        self.frames.push(ReplayFrame {
            tick: state.tick,
            time_s: state.time_s,
            round: state.round,
            players: [snapshot_player(0), snapshot_player(1)],
        });
    }

    pub fn save_json<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Failed creating replay dir: {e}"))?;
        }
        let json = serde_json::to_string(self).map_err(|e| format!("JSON serialize error: {e}"))?;
        fs::write(p, json).map_err(|e| format!("Failed writing {}: {e}", p.display()))
    }
}
