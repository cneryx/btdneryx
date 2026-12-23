use crate::tower::{AceFlightPath, TargetMode, TowerKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Action {
    Noop,
    Place {
        kind: TowerKind,
        x: f32,
        y: f32,
    },
    Upgrade {
        tower_id: u32,
        path: u8, // 0 = Path 1 (left), 1 = Path 2 (right)
    },
    Sell {
        tower_id: u32,
    },
    SetTarget {
        tower_id: u32,
        mode: TargetMode,
    },
    SetAcePath {
        tower_id: u32,
        path: AceFlightPath,
    },
    ActivateAbility {
        tower_id: u32,
    },
    CollectBank {
        tower_id: u32,
    },
    SendBloon {
        send_idx: usize,
    },
    TowerBoost,
    BloonBoost,
    /// Places a bundle of 20 Red Hot Spikes along the opponent-sent track (`sent_path`) at `track_frac` in [0.0..1.0].
    PlaceSpikes {
        track_frac: f32,
    },
    /// Places a bundle of 20 Red Hot Spikes along the natural AI track (`ai_path`) at `track_frac` in [0.0..1.0].
    PlaceSpikesAi {
        track_frac: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionResult {
    Applied,
    RejectedInvalid,
    RejectedInsufficientCash,
    RejectedPlacementBlocked,
    RejectedCooldownOrUnavailable,
}
