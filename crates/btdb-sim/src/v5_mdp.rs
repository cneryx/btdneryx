//! V5 Pure-RL Semi-MDP core:
//!   - 51-action factorized action space (Wait(1,4,12), 3 Place, 14 Pointer-Targeted Verbs on
//!     stable 24-slot towers, 3 ReservePlace + CancelReserve, 2 Boosts, 2 Spikes, 23 Bloon Sends)
//!   - Purchase Intents (tick-exact auto-upgrade & affordability wake for placement)
//!   - Interruptible macro `Wait(1, 4, 12)` (`γ^{Δt}` Semi-MDP with rush/round/leak/intent wake triggers)
//!   - Dual placement decoding (`OraclePtr` 128-candidate table & `ResUNetMicro` 1200×16 coarse-micro)
//!   - Enriched 1102-dim V5 observations (`994` V4 base + `10` private intent + `26` symmetric combat tail + `72` screen-legal extra tail)

use crate::action::{Action, ActionResult};
use crate::config::{GameConfig, TowersConfig};
use crate::map::{LiveCoarseMasks, SPATIAL_CELLS, SPATIAL_WORDS};
use crate::obs::{
    extract_global_scalars_p1_from_p0_bf16, extract_observation_v4_base_into,
    extract_observation_v4_base_into_bf16_cached, f32_slice_to_bf16,
    write_extra_econ_scalars_bf16, write_extra_obs_tail, write_extra_obs_tail_bf16,
    write_v5_player_combat_tail, write_v5_player_combat_tail_bf16, BLOON_HIST_DIM, GLOBAL_FEAT_DIM,
    OBS_DIM, OBS_EXTRA_LEAD_FRAC_DIM, PLAYER_TOWERS_DIM, V3_MAP_SCALAR_DIM, V4_BASE_OBS_DIM,
    V4_SENT_HIST_OFFSET, V5_BASE_OBS_DIM, V5_COMBAT_PLAYER_DIM, V5_COMBAT_TAIL_OFFSET,
    V5_EXTRA_ECON_START, V5_EXTRA_LEAD_FRAC_START, V5_OBS_DIM, V5_P1_COMPACT_DIM,
    V5_PRIV_INTENT_DIM, V5_PRIV_INTENT_OFFSET,
};
use crate::placement_oracle::V5OracleCandidates;
use crate::state::{MatchState, SpatialScratch, MAX_SEND_QUEUE};
use crate::tower::{AceFlightPath, TargetMode, Tower, TowerKind};

pub const V5_NUM_TYPES: usize = 52;
pub const V5_PTR_TYPE_START: usize = 6;
pub const V5_NUM_PTR_TYPES: usize = 14;
pub const V5_PLACE_TYPES: [usize; 3] = [3, 4, 5];
pub const V5_SEND_TYPE_START: usize = 28;
pub const V5_NUM_SENDS: usize = 24;
pub const V5_MICRO_CELLS: usize = 16;

/// V5 RL action-mask cooldown on `SetAceCircle`/`SetAceFigInf`/`SetAceFig8`
/// (matches V4; sim `monkey_ace.path_switch_cooldown_s = 0.20` remains authentic in `btdb-sim`).
pub const V5_ACE_PATH_MASK_COOLDOWN_S: f32 = 2.0;
/// V5 RL action-mask cooldown on `SetTargetFirst`/`Last`/`Strong`/`Close`
/// (matches V4; sim `Action::SetTarget` has authentic `0.0s` cooldown).
pub const V5_TARGET_TOGGLE_MASK_COOLDOWN_S: f32 = 1.5;
/// Explicit V5 RL action-mask version stamped into training & eval provenance.
pub const V5_MASK_VERSION: &str = "v5-mask-2026.5-tgt1.5s-ace2s-24sends";

/// Applies V5 RL action-mask anti-spam cooldowns strictly in the RL wrapper
/// (must be called *after* tick 0's `step_with_scratch` so `DT` is subtracted once, matching V4).
#[inline]
pub fn apply_v5_rl_toggle_cooldowns(state: &mut MatchState, pi: usize, act: Action) {
    match act {
        Action::SetAcePath { .. } => {
            state.players[pi].ace_path_toggle_cd_s =
                (V5_ACE_PATH_MASK_COOLDOWN_S - crate::config::DT).max(0.0);
        }
        Action::SetTarget { .. } => {
            state.players[pi].target_toggle_cd_s =
                (V5_TARGET_TOGGLE_MASK_COOLDOWN_S - crate::config::DT).max(0.0);
        }
        _ => {}
    }
}

/// Privileged indices inside the V5 tail (`[994..1030)`) that must be zeroed under `sim2real` masking:
///   - `1004..1009`: own queued-unspawned `incoming_sends` (not visible on live BTDB1 screen until spawned)
///   - `1025`: opponent `min_ability_cd_norm` (opponent ability cooldowns are hidden on live screen)
pub const V5_SIM2REAL_PRIVILEGED_TAIL_INDICES: [usize; 6] = [1004, 1005, 1006, 1007, 1008, 1025];

pub const V5_ACTION_NAMES: [&str; V5_NUM_TYPES] = [
    "Wait1",
    "Wait4",
    "Wait12",
    "PlaceDart",
    "PlaceFarm",
    "PlaceAce",
    "UpgradeP1",
    "UpgradeP2",
    "Sell",
    "SetTargetFirst",
    "SetTargetLast",
    "SetTargetStrong",
    "SetTargetClose",
    "SetAceCircle",
    "SetAceFigInf",
    "SetAceFig8",
    "Ability",
    "CollectBank",
    "ReserveUpgradeP1",
    "ReserveUpgradeP2",
    "ReservePlaceDart",
    "ReservePlaceFarm",
    "ReservePlaceAce",
    "CancelReserve",
    "TowerBoost",
    "BloonBoost",
    "PlaceSpikesSentExit",
    "PlaceSpikesAiExit",
    "SendGroupedReds",
    "SendSpacedBlues",
    "SendGroupedBlues",
    "SendSpacedPinks",
    "SendGroupedGreens",
    "SendSpacedBlacks",
    "SendGroupedYellows",
    "SendSpacedWhites",
    "SendGroupedPinks",
    "SendSpacedLeads",
    "SendGroupedWhites",
    "SendGroupedBlacks",
    "SendCamoLeads",
    "SendGroupedZebras",
    "SendRegrowRainbows",
    "SendCamoRegrowRainbows",
    "SendFastCooldownCeramic",
    "SendMoab",
    "SendFastCooldownMoab",
    "SendBfb",
    "SendFastCooldownBfb",
    "SendZomg",
    "SendFastCooldownZomg",
    "SendGroupedRainbows",
];

/// Dual V5 placement head mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum V5PlaceMode {
    /// Option A: 128-candidate micro-aware oracle pointer (`arg1 = cand_idx in 0..127`).
    OraclePtr = 0,
    /// Option B: 1200 coarse × 16 (`4×4`) micro grid (`arg1 = coarse in 0..1199, arg2 = micro in 0..15`).
    ResUNetMicro = 1,
}

impl V5PlaceMode {
    pub fn from_str_mode(s: &str) -> Result<Self, String> {
        match s {
            "oracle_ptr" => Ok(Self::OraclePtr),
            "resunet_micro" => Ok(Self::ResUNetMicro),
            other => Err(format!(
                "Invalid V5 place_mode '{other}': expected 'oracle_ptr' or 'resunet_micro'"
            )),
        }
    }
}

/// Active Purchase Intent target held per player inside `EnvSlot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveTarget {
    Upgrade {
        tower_slot: u8,
        tower_id: u32,
        path: u8,
        expected_tier: u8,
    },
    Place {
        kind: TowerKind,
    },
}

/// Factorized V5 action tuple `(action_type, arg1, arg2)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct V5Action {
    pub action_type: usize,
    pub arg1: usize,
    pub arg2: usize,
}

/// Per-player V5 Semi-MDP state (reset on every episode reset & snapshot restore).
#[derive(Debug, Clone, Copy)]
pub struct V5PlayerMdpState {
    pub wait_rem: u8,
    pub pending_dt: u8,
    pub pending_rew: f32,
    pub reserved_intent: Option<ReserveTarget>,
    pub cand_mask_ver: u32,
    pub cand_mask_map: usize,
    pub cand_masks: [[u64; 2]; 3],
}

impl Default for V5PlayerMdpState {
    fn default() -> Self {
        Self::new()
    }
}

impl V5PlayerMdpState {
    pub fn new() -> Self {
        Self {
            wait_rem: 0,
            pending_dt: 0,
            pending_rew: 0.0,
            reserved_intent: None,
            cand_mask_ver: u32::MAX,
            cand_mask_map: usize::MAX,
            cand_masks: [[0u64; 2]; 3],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.wait_rem = 0;
        self.pending_dt = 0;
        self.pending_rew = 0.0;
        self.reserved_intent = None;
        self.cand_mask_ver = u32::MAX;
        self.cand_mask_map = usize::MAX;
        self.cand_masks = [[0u64; 2]; 3];
    }

    /// Updates cached live `[u64; 2]` × 3 candidate legality bitmasks if `towers_version` or `map_idx` changed.
    #[inline]
    pub fn ensure_cand_masks_fresh(
        &mut self,
        state: &MatchState,
        player_idx: usize,
        map_idx: usize,
        oracle: &V5OracleCandidates,
    ) {
        let p = &state.players[player_idx];
        if self.cand_mask_ver == p.towers_version && self.cand_mask_map == map_idx {
            return;
        }
        self.cand_mask_ver = p.towers_version;
        self.cand_mask_map = map_idx;
        if p.towers.is_empty() {
            self.cand_masks = oracle.static_valid_bits;
            return;
        }
        let tcfg = &state.config.towers;
        let radii = [
            tcfg.dart_monkey.footprint_radius,
            tcfg.banana_farm.footprint_radius,
            tcfg.monkey_ace.footprint_radius,
        ];
        for k in 0..3 {
            let pr = radii[k];
            let mut bits = oracle.static_valid_bits[k];
            for w in 0..2 {
                let mut rem = bits[w];
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let idx = (w << 6) | b;
                    if idx >= oracle.cand_xy[k].len() {
                        bits[w] &= !(1u64 << b);
                        continue;
                    }
                    let [cx, cy] = oracle.cand_xy[k][idx];
                    for t in &p.towers {
                        let min_d = pr + t.my_footprint(tcfg);
                        let dx = cx - t.x;
                        let dy = cy - t.y;
                        if dx * dx + dy * dy < min_d * min_d {
                            bits[w] &= !(1u64 << b);
                            break;
                        }
                    }
                }
            }
            self.cand_masks[k] = bits;
        }
    }
}

/// Converts a 64-bit (`8×8` fine `2×2px`) cell mask into a 16-bit (`4×4` micro `4×4px`) cell mask,
/// where bit `my * 4 + mx` is set iff ANY of the 4 fine sub-pixels in that micro-cell is legal.
#[inline]
pub fn fine64_to_micro16(fbits: u64) -> u16 {
    let mut m = 0u16;
    for my in 0..4 {
        let row_pair = ((fbits >> (my * 16)) | (fbits >> (my * 16 + 8))) & 0xFF;
        for mx in 0..4 {
            if ((row_pair >> (mx * 2)) & 0b11) != 0 {
                m |= 1u16 << (my * 4 + mx);
            }
        }
    }
    m
}

/// Validates `reserved_intent` against live `MatchState` (auto-clearing if tower was sold, already
/// upgraded, or tower cap reached) and returns `Some((target_cost, is_affordable_now))`.
#[inline]
pub fn validate_intent_and_cost(
    state: &MatchState,
    player_idx: usize,
    intent: &mut Option<ReserveTarget>,
) -> Option<(f32, bool)> {
    let target = (*intent)?;
    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    match target {
        ReserveTarget::Upgrade {
            tower_slot,
            tower_id,
            path,
            expected_tier,
        } => {
            if let Some(t) = p.tower_by_slot(tower_slot as usize) {
                let cur_tier = if path == 0 { t.path1 } else { t.path2 };
                if t.id == tower_id && cur_tier == expected_tier {
                    if let Some(cost) = t.upgrade_cost(path, tcfg) {
                        return Some((cost, p.cash + 1e-4 >= cost));
                    }
                }
            }
            *intent = None;
            None
        }
        ReserveTarget::Place { kind } => {
            if p.towers.len() >= 24 {
                *intent = None;
                return None;
            }
            let cost = Tower::base_cost(kind, tcfg);
            Some((cost, p.cash + 1e-4 >= cost))
        }
    }
}

/// Fast natural log approximation matching `obs.rs` for `x >= 1.0`.
#[inline(always)]
const fn fast_ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (0.33333334 + u2 * 0.2));
    (exp as f32) * std::f32::consts::LN_2 + ln_m
}

/// Writes the 10-dim private Purchase Intent observation slice:
/// `[has_intent, kind_onehot(5), target_slot_norm, progress, shortfall_log, intent_ready]`.
#[inline]
pub fn write_v5_private_intent_f32(
    state: &MatchState,
    player_idx: usize,
    intent: Option<ReserveTarget>,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= V5_PRIV_INTENT_DIM);
    out[..V5_PRIV_INTENT_DIM].fill(0.0);
    let Some(target) = intent else {
        return;
    };
    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    let (kind_oh, slot_norm, cost_opt) = match target {
        ReserveTarget::Upgrade {
            tower_slot,
            tower_id,
            path,
            expected_tier,
        } => {
            let cost = p.tower_by_slot(tower_slot as usize).and_then(|t| {
                let cur_tier = if path == 0 { t.path1 } else { t.path2 };
                if t.id == tower_id && cur_tier == expected_tier {
                    t.upgrade_cost(path, tcfg)
                } else {
                    None
                }
            });
            let oh = if path == 0 { 0usize } else { 1usize };
            (oh, ((tower_slot as f32) + 1.0) * (1.0 / 24.0), cost)
        }
        ReserveTarget::Place { kind } => {
            let oh = match kind {
                TowerKind::DartMonkey => 2usize,
                TowerKind::BananaFarm => 3usize,
                _ => 4usize,
            };
            let cost = if p.towers.len() < 24 {
                Some(Tower::base_cost(kind, tcfg))
            } else {
                None
            };
            (oh, 0.0, cost)
        }
    };
    let Some(cost) = cost_opt else {
        return;
    };
    let cash = p.cash.max(0.0);
    let shortfall = (cost - cash).max(0.0);
    out[0] = 1.0;
    out[1 + kind_oh] = 1.0;
    out[6] = slot_norm;
    out[7] = (cash / cost.max(1.0)).clamp(0.0, 1.0);
    out[8] = (fast_ln(shortfall + 1.0) * 0.1).clamp(0.0, 1.5);
    out[9] = if cash + 1e-4 >= cost { 1.0 } else { 0.0 };
}

#[inline]
pub fn write_v5_private_intent_bf16(
    state: &MatchState,
    player_idx: usize,
    intent: Option<ReserveTarget>,
    out: &mut [u16],
) {
    debug_assert!(out.len() >= V5_PRIV_INTENT_DIM);
    let mut tmp = [0.0_f32; V5_PRIV_INTENT_DIM];
    write_v5_private_intent_f32(state, player_idx, intent, &mut tmp);
    f32_slice_to_bf16(&tmp, &mut out[..V5_PRIV_INTENT_DIM]);
}

/// Computes full V5 f32 observation (`1102` dims = 1030 legacy V5 + 64 `lead_frac` + 8 econ scalars) for `player_idx`.
pub fn extract_observation_v5_into(
    state: &MatchState,
    player_idx: usize,
    intent: Option<ReserveTarget>,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= V5_OBS_DIM);
    extract_observation_v4_base_into(
        state,
        player_idx,
        &state.map.tactical_zones,
        &mut out[..V4_BASE_OBS_DIM],
    );
    write_v5_private_intent_f32(
        state,
        player_idx,
        intent,
        &mut out[V5_PRIV_INTENT_OFFSET..V5_COMBAT_TAIL_OFFSET],
    );
    write_v5_player_combat_tail(
        state,
        player_idx,
        &mut out[V5_COMBAT_TAIL_OFFSET..V5_COMBAT_TAIL_OFFSET + V5_COMBAT_PLAYER_DIM],
    );
    write_v5_player_combat_tail(
        state,
        1 - player_idx,
        &mut out[V5_COMBAT_TAIL_OFFSET + V5_COMBAT_PLAYER_DIM..V5_BASE_OBS_DIM],
    );
    write_extra_obs_tail(state, player_idx, &mut out[V5_BASE_OBS_DIM..V5_OBS_DIM]);
}

/// Fast paired P0 + optional P1 V5 bf16 writer using cached P0 V4 base + map scalars + private intents
/// + symmetric combat tails + screen-legal extra tail (`64 lead_frac + 8 econ`).
/// Supports both full (`1102`) and compact (`46 = 28 globals + 10 intent + 8 econ`) `o1_row`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn extract_v5_pair_bf16(
    state: &MatchState,
    map_scalars_bf16: &[u16],
    intent_p0: Option<ReserveTarget>,
    intent_p1: Option<ReserveTarget>,
    mode_p0: u8,
    mode_p1: u8,
    o0_row: &mut [u16],
    o1_row: Option<&mut [u16]>,
    p1_compact: bool,
) -> (bool, bool) {
    debug_assert!(o0_row.len() >= V5_OBS_DIM);
    let (dyn0, dyn1) = extract_observation_v4_base_into_bf16_cached(
        state,
        &mut o0_row[..V4_BASE_OBS_DIM],
        mode_p0,
        mode_p1,
    );
    o0_row[OBS_DIM..V4_SENT_HIST_OFFSET].copy_from_slice(&map_scalars_bf16[..V3_MAP_SCALAR_DIM]);
    write_v5_private_intent_bf16(
        state,
        0,
        intent_p0,
        &mut o0_row[V5_PRIV_INTENT_OFFSET..V5_COMBAT_TAIL_OFFSET],
    );
    let c0_end = V5_COMBAT_TAIL_OFFSET + V5_COMBAT_PLAYER_DIM;
    write_v5_player_combat_tail_bf16(state, 0, &mut o0_row[V5_COMBAT_TAIL_OFFSET..c0_end]);
    write_v5_player_combat_tail_bf16(state, 1, &mut o0_row[c0_end..V5_BASE_OBS_DIM]);
    write_extra_obs_tail_bf16(state, 0, &mut o0_row[V5_BASE_OBS_DIM..V5_OBS_DIM]);

    if let Some(o1) = o1_row {
        extract_global_scalars_p1_from_p0_bf16(
            state,
            &o0_row[..GLOBAL_FEAT_DIM],
            &mut o1[..GLOBAL_FEAT_DIM],
        );
        if p1_compact {
            debug_assert!(o1.len() >= V5_P1_COMPACT_DIM);
            let intent_end = GLOBAL_FEAT_DIM + V5_PRIV_INTENT_DIM;
            write_v5_private_intent_bf16(
                state,
                1,
                intent_p1,
                &mut o1[GLOBAL_FEAT_DIM..intent_end],
            );
            write_extra_econ_scalars_bf16(
                state,
                1,
                &mut o1[intent_end..V5_P1_COMPACT_DIM],
            );
        } else {
            debug_assert!(o1.len() >= V5_OBS_DIM);
            let b0 = GLOBAL_FEAT_DIM;
            let b1 = b0 + BLOON_HIST_DIM;
            let t0 = b1 + BLOON_HIST_DIM;
            let t1 = t0 + PLAYER_TOWERS_DIM;
            let s0 = V4_SENT_HIST_OFFSET;
            let s1 = s0 + BLOON_HIST_DIM;
            o1[b0..b1].copy_from_slice(&o0_row[b1..t0]);
            o1[b1..t0].copy_from_slice(&o0_row[b0..b1]);
            o1[t0..t1].copy_from_slice(&o0_row[t1..OBS_DIM]);
            o1[t1..OBS_DIM].copy_from_slice(&o0_row[t0..t1]);
            o1[OBS_DIM..V4_SENT_HIST_OFFSET]
                .copy_from_slice(&map_scalars_bf16[..V3_MAP_SCALAR_DIM]);
            o1[s0..s1].copy_from_slice(&o0_row[s1..V4_BASE_OBS_DIM]);
            o1[s1..V4_BASE_OBS_DIM].copy_from_slice(&o0_row[s0..s1]);
            write_v5_private_intent_bf16(
                state,
                1,
                intent_p1,
                &mut o1[V5_PRIV_INTENT_OFFSET..V5_COMBAT_TAIL_OFFSET],
            );
            // Swap own/opp combat tails cleanly!
            o1[V5_COMBAT_TAIL_OFFSET..c0_end].copy_from_slice(&o0_row[c0_end..V5_BASE_OBS_DIM]);
            o1[c0_end..V5_BASE_OBS_DIM].copy_from_slice(&o0_row[V5_COMBAT_TAIL_OFFSET..c0_end]);
            // Swap own/opp 32-dim per-bucket lead_frac blocks cleanly!
            let lf_half = OBS_EXTRA_LEAD_FRAC_DIM / 2;
            let lf_mid = V5_EXTRA_LEAD_FRAC_START + lf_half;
            o1[V5_EXTRA_LEAD_FRAC_START..lf_mid]
                .copy_from_slice(&o0_row[lf_mid..V5_EXTRA_ECON_START]);
            o1[lf_mid..V5_EXTRA_ECON_START]
                .copy_from_slice(&o0_row[V5_EXTRA_LEAD_FRAC_START..lf_mid]);
            // Write P1's exact 8 screen-legal economic summary scalars!
            write_extra_econ_scalars_bf16(
                state,
                1,
                &mut o1[V5_EXTRA_ECON_START..V5_OBS_DIM],
            );
        }
    }
    (dyn0, dyn1)
}

#[inline]
fn any_coarse_set(words: &[u64; SPATIAL_WORDS]) -> bool {
    let mut acc = 0u64;
    for &w in words {
        acc |= w;
    }
    acc != 0
}

/// Computes exact V5 action type mask `(51,)` and 24-bit pointer slot masks `[u32; 14]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_v5_masks_into(
    state: &MatchState,
    player_idx: usize,
    mdp: &mut V5PlayerMdpState,
    place_mode: V5PlaceMode,
    map_idx: usize,
    oracle: Option<&V5OracleCandidates>,
    live_coarse: Option<&LiveCoarseMasks>,
    sends_avail_mask: u32,
    send_costs: &[f32; V5_NUM_SENDS],
    type_mask: &mut [bool],
    ptr_masks: &mut [u32],
) {
    compute_v5_masks_into_ext(
        state,
        player_idx,
        mdp,
        place_mode,
        map_idx,
        oracle,
        live_coarse,
        sends_avail_mask,
        send_costs,
        false,
        false,
        type_mask,
        ptr_masks,
    );
}

/// Extended V5 mask builder supporting `disable_reserve` (masks out Reserve types 18..=23 and
/// ptr_masks[12..=13]) and `wait1_only` (masks out Wait4/Wait12 types 1..=2).
#[allow(clippy::too_many_arguments)]
pub fn compute_v5_masks_into_ext(
    state: &MatchState,
    player_idx: usize,
    mdp: &mut V5PlayerMdpState,
    place_mode: V5PlaceMode,
    map_idx: usize,
    oracle: Option<&V5OracleCandidates>,
    live_coarse: Option<&LiveCoarseMasks>,
    sends_avail_mask: u32,
    send_costs: &[f32; V5_NUM_SENDS],
    disable_reserve: bool,
    wait1_only: bool,
    type_mask: &mut [bool],
    ptr_masks: &mut [u32],
) {
    debug_assert!(type_mask.len() >= V5_NUM_TYPES);
    debug_assert!(ptr_masks.len() >= V5_NUM_PTR_TYPES);

    type_mask[..V5_NUM_TYPES].fill(false);
    ptr_masks[..V5_NUM_PTR_TYPES].fill(0u32);

    if disable_reserve {
        mdp.reserved_intent = None;
    }

    // 0..=2: Interruptible Wait(1), Wait(4), Wait(12)
    type_mask[0] = true;
    type_mask[1] = !wait1_only;
    type_mask[2] = !wait1_only;

    // Validate Purchase Intent and check if currently saving (`cash < cost`)
    let intent_info = validate_intent_and_cost(state, player_idx, &mut mdp.reserved_intent);
    let saving_active = matches!(intent_info, Some((_, false)));

    let has_spot: [bool; 3] = match place_mode {
        V5PlaceMode::OraclePtr => {
            if let Some(oc) = oracle {
                mdp.ensure_cand_masks_fresh(state, player_idx, map_idx, oc);
                [
                    (mdp.cand_masks[0][0] | mdp.cand_masks[0][1]) != 0,
                    (mdp.cand_masks[1][0] | mdp.cand_masks[1][1]) != 0,
                    (mdp.cand_masks[2][0] | mdp.cand_masks[2][1]) != 0,
                ]
            } else {
                [false; 3]
            }
        }
        V5PlaceMode::ResUNetMicro => {
            if let Some(lc) = live_coarse {
                [
                    any_coarse_set(&lc.coarse[0]),
                    any_coarse_set(&lc.coarse[1]),
                    any_coarse_set(&lc.coarse[2]),
                ]
            } else {
                [false; 3]
            }
        }
    };

    let p = &state.players[player_idx];
    let tcfg: &TowersConfig = &state.config.towers;
    let cash_eps = p.cash + 1e-4;
    let dart_cost = tcfg.dart_monkey.base_cost;
    let farm_cost = tcfg.banana_farm.base_cost;
    let ace_cost = tcfg.monkey_ace.base_cost;

    // 3..=5: PlaceDart, PlaceFarm, PlaceAce
    if p.towers.len() < 24 {
        type_mask[3] = cash_eps >= dart_cost && has_spot[0];
        type_mask[4] = !saving_active && cash_eps >= farm_cost && has_spot[1];
        type_mask[5] = cash_eps >= ace_cost && has_spot[2];
    }

    // 6..=19: 14 Pointer-Targeted Verbs across stable 24-slot tower table
    let no_intent = mdp.reserved_intent.is_none();
    for slot in 0..24 {
        let Some(t) = p.tower_by_slot(slot) else {
            continue;
        };
        let bit = 1u32 << slot;

        // ptr 2 (type 8): Sell
        ptr_masks[2] |= bit;

        // ptr 0 (type 6): UpgradeP1 | ptr 12 (type 18): ReserveUpgradeP1
        if let Some(c1) = t.upgrade_cost(0, tcfg) {
            if cash_eps >= c1 {
                let blocked_farm = saving_active
                    && t.kind == TowerKind::BananaFarm
                    && !matches!(
                        mdp.reserved_intent,
                        Some(ReserveTarget::Upgrade { tower_slot, path: 0, .. }) if tower_slot as usize == slot
                    );
                if !blocked_farm {
                    ptr_masks[0] |= bit;
                }
            } else if no_intent && !disable_reserve {
                ptr_masks[12] |= bit;
            }
        }

        // ptr 1 (type 7): UpgradeP2 | ptr 13 (type 19): ReserveUpgradeP2
        if let Some(c2) = t.upgrade_cost(1, tcfg) {
            if cash_eps >= c2 {
                let blocked_farm = saving_active
                    && t.kind == TowerKind::BananaFarm
                    && !matches!(
                        mdp.reserved_intent,
                        Some(ReserveTarget::Upgrade { tower_slot, path: 1, .. }) if tower_slot as usize == slot
                    );
                if !blocked_farm {
                    ptr_masks[1] |= bit;
                }
            } else if no_intent && !disable_reserve {
                ptr_masks[13] |= bit;
            }
        }

        match t.kind {
            TowerKind::DartMonkey => {
                // ptr 3..=6 (types 9..=12): SetTargetFirst/Last/Strong/Close
                if t.target_cd_s <= 0.0 && p.target_toggle_cd_s <= 0.0 {
                    if t.target_mode != TargetMode::First {
                        ptr_masks[3] |= bit;
                    }
                    if t.target_mode != TargetMode::Last {
                        ptr_masks[4] |= bit;
                    }
                    if t.target_mode != TargetMode::Strong {
                        ptr_masks[5] |= bit;
                    }
                    if t.target_mode != TargetMode::Close {
                        ptr_masks[6] |= bit;
                    }
                }
            }
            TowerKind::MonkeyAce => {
                // ptr 7..=9 (types 13..=15): SetAceCircle/FigInf/Fig8
                if t.ace_path_cd_s <= 0.0 && p.ace_path_toggle_cd_s <= 0.0 {
                    if t.flight_path != AceFlightPath::Circle {
                        ptr_masks[7] |= bit;
                    }
                    if t.flight_path != AceFlightPath::FigureInfinite {
                        ptr_masks[8] |= bit;
                    }
                    if t.flight_path != AceFlightPath::FigureEight {
                        ptr_masks[9] |= bit;
                    }
                }
            }
            TowerKind::BananaFarm => {
                // ptr 11 (type 17): CollectBank
                if t.is_bank() && t.bank_balance > 0.0 {
                    ptr_masks[11] |= bit;
                }
            }
            _ => {}
        }

        // ptr 10 (type 16): Ability
        if t.has_activated_ability() && t.ability_cooldown <= 0.0 {
            ptr_masks[10] |= bit;
        }
    }

    for k in 0..V5_NUM_PTR_TYPES {
        type_mask[V5_PTR_TYPE_START + k] = ptr_masks[k] != 0;
    }

    // 20..=22: ReservePlaceDart / ReservePlaceFarm / ReservePlaceAce
    if !disable_reserve && no_intent && p.towers.len() < 24 {
        type_mask[20] = cash_eps < dart_cost && has_spot[0];
        type_mask[21] = cash_eps < farm_cost && has_spot[1];
        type_mask[22] = cash_eps < ace_cost && has_spot[2];
    }
    // 23: CancelReserve
    type_mask[23] = !disable_reserve && !no_intent;

    // 24..=27: Boosts & Spikes
    let in_pregame = state.pregame_remaining_s > 0.0;
    type_mask[24] = !in_pregame && p.tower_boosts_left > 0 && p.tower_boost_cooldown_s <= 0.0;
    type_mask[25] = !in_pregame
        && state.round >= 2
        && p.bloon_boosts_left > 0
        && p.bloon_boost_cooldown_s <= 0.0;
    let can_spikes = !in_pregame && p.spikes_left > 0 && p.spikes_cooldown_s <= 0.0;
    type_mask[26] = can_spikes;
    type_mask[27] = can_spikes;

    // 28..=50: Bloon Sends (masked while saving for a Purchase Intent!)
    let opp = &state.players[1 - player_idx];
    if !saving_active && !in_pregame && opp.incoming_sends.len() < MAX_SEND_QUEUE {
        let mut avail = sends_avail_mask;
        if !p.has_active_send_cooldown() {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if i < V5_NUM_SENDS && cash_eps >= send_costs[i] {
                    type_mask[V5_SEND_TYPE_START + i] = true;
                }
            }
        } else {
            while avail != 0 {
                let i = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                if i < V5_NUM_SENDS && p.send_cooldowns[i] <= 0.0 && cash_eps >= send_costs[i] {
                    type_mask[V5_SEND_TYPE_START + i] = true;
                }
            }
        }
    }
}

/// Returns `true` when player `player_idx` faces an immediate live emergency:
/// either any live MOAB-class bloon on own track (`moab_hp > 0.0`) OR severe late-track
/// sent pressure (`sent_rbe_55 > 120.0`). Used to force `wait_rem = 1` / immediate wake
/// from `Wait4`/`Wait12` sleep so V5 policies never freeze through GZ/SMFC emergencies.
#[inline]
pub fn has_v5_wait_emergency(state: &MatchState, player_idx: usize) -> bool {
    let p = &state.players[player_idx];
    if p.bloons.is_empty() {
        return false;
    }
    let bcfg = &state.config.bloons;
    let map = &state.map;
    let single_lane = map.single_lane;
    let same_paths = map.same_paths;
    let inv_ai_len = 1.0 / map.ai_path.total_length.max(1.0);
    let inv_sent_len = if same_paths {
        inv_ai_len
    } else {
        1.0 / map.sent_path.total_length.max(1.0)
    };
    let mut sent_rbe_55 = 0.0_f32;
    for b in &p.bloons {
        let k = b.kind as usize;
        if bcfg.is_moab[k] && b.hp > 0 {
            return true;
        }
        if b.is_sent {
            let inv_len = if single_lane {
                if same_paths {
                    inv_ai_len
                } else {
                    inv_sent_len
                }
            } else {
                1.0 / map.path_for_lane(true, b.lane_idx).total_length.max(1.0)
            };
            if b.dist * inv_len >= 0.55 {
                sent_rbe_55 += bcfg.rbe[k] as f32;
                if sent_rbe_55 > 120.0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Decodes a V5 action for an awake player, updates `mdp.wait_rem` & `mdp.reserved_intent`,
/// and returns the immediate `Action` to execute on tick 0 of this macro frame.
pub fn decode_v5_action(
    state: &MatchState,
    player_idx: usize,
    act: V5Action,
    mdp: &mut V5PlayerMdpState,
    place_mode: V5PlaceMode,
    oracle: Option<&V5OracleCandidates>,
) -> Action {
    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    match act.action_type {
        0 => {
            mdp.wait_rem = 1;
            Action::Noop
        }
        1 => {
            mdp.wait_rem = if has_v5_wait_emergency(state, player_idx) { 1 } else { 4 };
            Action::Noop
        }
        2 => {
            mdp.wait_rem = if has_v5_wait_emergency(state, player_idx) { 1 } else { 12 };
            Action::Noop
        }
        3..=5 => {
            mdp.wait_rem = 1;
            let k_slot = act.action_type - 3;
            let kind = match k_slot {
                0 => TowerKind::DartMonkey,
                1 => TowerKind::BananaFarm,
                _ => TowerKind::MonkeyAce,
            };
            match place_mode {
                V5PlaceMode::OraclePtr => {
                    let Some(oc) = oracle else {
                        return Action::Noop;
                    };
                    if oc.cand_xy[k_slot].is_empty() {
                        return Action::Noop;
                    }
                    let idx = act.arg1.min(oc.cand_xy[k_slot].len() - 1);
                    let [x0, y0] = oc.cand_xy[k_slot][idx];
                    if oc.cand_feats[k_slot][idx][0] <= 0.5 {
                        return Action::Noop;
                    }
                    if p.can_place_tower(kind, x0, y0, &state.map, &state.config) {
                        return Action::Place { kind, x: x0, y: y0 };
                    }
                    // Small 2px spiral snap fallback if needed
                    const SPIRAL: [(f32, f32); 12] = [
                        (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0),
                        (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0),
                        (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0),
                    ];
                    for (dx, dy) in SPIRAL {
                        let nx = x0 + dx;
                        let ny = y0 + dy;
                        if p.can_place_tower(kind, nx, ny, &state.map, &state.config) {
                            return Action::Place { kind, x: nx, y: ny };
                        }
                    }
                    Action::Noop
                }
                V5PlaceMode::ResUNetMicro => {
                    let coarse = act.arg1.min(SPATIAL_CELLS - 1);
                    let micro = act.arg2.min(V5_MICRO_CELLS - 1);
                    let sg = &state.map.spatial_grid;
                    let fbits = sg.fine_mask_for_cell(k_slot, coarse, &p.towers, tcfg);
                    if fbits == 0 {
                        return Action::Noop;
                    }
                    let mx = micro & 3;
                    let my = (micro >> 2) & 3;
                    let s0 = (my * 2) * 8 + (mx * 2);
                    let micro_fine_mask = (0b11u64 << s0) | (0b11u64 << (s0 + 8));
                    let legal_in_micro = fbits & micro_fine_mask;
                    let fine = if legal_in_micro != 0 {
                        legal_in_micro.trailing_zeros() as usize
                    } else {
                        fbits.trailing_zeros() as usize
                    };
                    let [x, y] = sg.cell_sub_to_xy(coarse, fine);
                    Action::Place { kind, x, y }
                }
            }
        }
        6 => {
            mdp.wait_rem = 1;
            p.tower_by_slot(act.arg1)
                .map(|t| Action::Upgrade { tower_id: t.id, path: 0 })
                .unwrap_or(Action::Noop)
        }
        7 => {
            mdp.wait_rem = 1;
            p.tower_by_slot(act.arg1)
                .map(|t| Action::Upgrade { tower_id: t.id, path: 1 })
                .unwrap_or(Action::Noop)
        }
        8 => {
            mdp.wait_rem = 1;
            p.tower_by_slot(act.arg1)
                .map(|t| Action::Sell { tower_id: t.id })
                .unwrap_or(Action::Noop)
        }
        9..=12 => {
            mdp.wait_rem = 1;
            let mode = match act.action_type {
                9 => TargetMode::First,
                10 => TargetMode::Last,
                11 => TargetMode::Strong,
                _ => TargetMode::Close,
            };
            p.tower_by_slot(act.arg1)
                .filter(|t| {
                    t.kind == TowerKind::DartMonkey
                        && t.target_cd_s <= 0.0
                        && p.target_toggle_cd_s <= 0.0
                        && t.target_mode != mode
                })
                .map(|t| Action::SetTarget { tower_id: t.id, mode })
                .unwrap_or(Action::Noop)
        }
        13..=15 => {
            mdp.wait_rem = 1;
            let path = match act.action_type {
                13 => AceFlightPath::Circle,
                14 => AceFlightPath::FigureInfinite,
                _ => AceFlightPath::FigureEight,
            };
            p.tower_by_slot(act.arg1)
                .filter(|t| {
                    t.kind == TowerKind::MonkeyAce
                        && t.ace_path_cd_s <= 0.0
                        && p.ace_path_toggle_cd_s <= 0.0
                        && t.flight_path != path
                })
                .map(|t| Action::SetAcePath { tower_id: t.id, path })
                .unwrap_or(Action::Noop)
        }
        16 => {
            mdp.wait_rem = 1;
            p.tower_by_slot(act.arg1)
                .map(|t| Action::ActivateAbility { tower_id: t.id })
                .unwrap_or(Action::Noop)
        }
        17 => {
            mdp.wait_rem = 1;
            p.tower_by_slot(act.arg1)
                .map(|t| Action::CollectBank { tower_id: t.id })
                .unwrap_or(Action::Noop)
        }
        18 | 19 => {
            mdp.wait_rem = 1;
            let path = if act.action_type == 18 { 0u8 } else { 1u8 };
            if mdp.reserved_intent.is_none() {
                if let Some(t) = p.tower_by_slot(act.arg1) {
                    if let Some(cost) = t.upgrade_cost(path, tcfg) {
                        if cost > p.cash + 1e-4 {
                            let expected_tier = if path == 0 { t.path1 } else { t.path2 };
                            mdp.reserved_intent = Some(ReserveTarget::Upgrade {
                                tower_slot: act.arg1 as u8,
                                tower_id: t.id,
                                path,
                                expected_tier,
                            });
                        }
                    }
                }
            }
            Action::Noop
        }
        20..=22 => {
            mdp.wait_rem = 1;
            let kind = match act.action_type {
                20 => TowerKind::DartMonkey,
                21 => TowerKind::BananaFarm,
                _ => TowerKind::MonkeyAce,
            };
            if mdp.reserved_intent.is_none()
                && p.towers.len() < 24
                && p.cash + 1e-4 < Tower::base_cost(kind, tcfg)
            {
                mdp.reserved_intent = Some(ReserveTarget::Place { kind });
            }
            Action::Noop
        }
        23 => {
            mdp.wait_rem = 1;
            mdp.reserved_intent = None;
            Action::Noop
        }
        24 => {
            mdp.wait_rem = 1;
            Action::TowerBoost
        }
        25 => {
            mdp.wait_rem = 1;
            Action::BloonBoost
        }
        26 => {
            mdp.wait_rem = 1;
            Action::PlaceSpikes { track_frac: 0.94 }
        }
        27 => {
            mdp.wait_rem = 1;
            if !state.map.same_paths {
                Action::PlaceSpikesAi { track_frac: 0.94 }
            } else {
                Action::PlaceSpikes { track_frac: 0.65 }
            }
        }
        28..=51 => {
            mdp.wait_rem = 1;
            Action::SendBloon {
                send_idx: act.action_type - V5_SEND_TYPE_START,
            }
        }
        _ => {
            mdp.wait_rem = 1;
            Action::Noop
        }
    }
}

/// Checks & executes tick-level Purchase Intent affordability triggers for player `pi`.
/// Returns `true` if a wake trigger fired (reserved upgrade auto-executed OR reserved place crossed into affordable).
#[inline]
fn process_player_intent_tick(
    state: &mut MatchState,
    pi: usize,
    mdp: &mut V5PlayerMdpState,
    place_ready_before: &mut bool,
) -> bool {
    let Some(target) = mdp.reserved_intent else {
        return false;
    };
    let Some((cost, affordable)) = validate_intent_and_cost(state, pi, &mut mdp.reserved_intent) else {
        return false;
    };
    let _ = cost;
    if !affordable {
        return false;
    }
    match target {
        ReserveTarget::Upgrade { tower_id, path, .. } => {
            let res = state.apply_action(pi, Action::Upgrade { tower_id, path });
            mdp.reserved_intent = None;
            res == ActionResult::Applied
        }
        ReserveTarget::Place { .. } => {
            if !*place_ready_before {
                *place_ready_before = true;
                true
            } else {
                false
            }
        }
    }
}

/// Advances ONE macro frame (`frame_skip` physics ticks), applying `p0_act` and `p1_acts` on tick 0,
/// applying V5 RL toggle cooldowns on RL player(s) right after tick 0's physics step,
/// running tick-level Purchase Intent checks on every tick, and returning `[woke_p0, woke_p1]`.
#[allow(clippy::too_many_arguments)]
pub fn step_v5_one_macro_frame(
    state: &mut MatchState,
    mdp: &mut [V5PlayerMdpState; 2],
    p0_act: Action,
    p1_acts: &[Action],
    frame_skip: usize,
    max_ticks: u64,
    scratch: &mut SpatialScratch,
) -> [bool; 2] {
    step_v5_one_macro_frame_rl(state, mdp, p0_act, p1_acts, frame_skip, max_ticks, false, scratch)
}

/// Same as `step_v5_one_macro_frame`, with `p1_is_rl` controlling whether `p1_acts` also receive
/// V5 RL toggle cooldowns (true for external neural P1; false for scripted bots).
#[allow(clippy::too_many_arguments)]
pub fn step_v5_one_macro_frame_rl(
    state: &mut MatchState,
    mdp: &mut [V5PlayerMdpState; 2],
    p0_act: Action,
    p1_acts: &[Action],
    frame_skip: usize,
    max_ticks: u64,
    p1_is_rl: bool,
    scratch: &mut SpatialScratch,
) -> [bool; 2] {
    let round_before = state.round;
    let lives_before = [state.players[0].lives, state.players[1].lives];
    let opp_bb_before = [
        state.players[1].bloon_boost_active_s > 0.0,
        state.players[0].bloon_boost_active_s > 0.0,
    ];
    let sent_groups_before = [
        state.players[0].sent_groups_spawned,
        state.players[1].sent_groups_spawned,
    ];
    let mut place_ready = [
        matches!(
            mdp[0].reserved_intent,
            Some(ReserveTarget::Place { kind })
                if state.players[0].cash + 1e-4 >= Tower::base_cost(kind, &state.config.towers)
        ),
        matches!(
            mdp[1].reserved_intent,
            Some(ReserveTarget::Place { kind })
                if state.players[1].cash + 1e-4 >= Tower::base_cost(kind, &state.config.towers)
        ),
    ];
    let mut intent_wake = [false; 2];

    for t_sub in 0..frame_skip {
        if state.is_done() || state.tick >= max_ticks {
            break;
        }
        if t_sub == 0 {
            if !matches!(p0_act, Action::Noop) {
                let res = state.apply_action(0, p0_act);
                if res == ActionResult::Applied {
                    if let Action::Place { kind, .. } = p0_act {
                        if matches!(mdp[0].reserved_intent, Some(ReserveTarget::Place { kind: rk }) if rk == kind) {
                            mdp[0].reserved_intent = None;
                        }
                    }
                }
            }
            for &a1 in p1_acts {
                if !matches!(a1, Action::Noop) {
                    let res = state.apply_action(1, a1);
                    if res == ActionResult::Applied {
                        if let Action::Place { kind, .. } = a1 {
                            if matches!(mdp[1].reserved_intent, Some(ReserveTarget::Place { kind: rk }) if rk == kind) {
                                mdp[1].reserved_intent = None;
                            }
                        }
                    }
                }
            }
        }
        state.step_with_scratch(&[], &[], scratch);
        if t_sub == 0 {
            apply_v5_rl_toggle_cooldowns(state, 0, p0_act);
            if p1_is_rl {
                for &a1 in p1_acts {
                    apply_v5_rl_toggle_cooldowns(state, 1, a1);
                }
            }
        }

        if process_player_intent_tick(state, 0, &mut mdp[0], &mut place_ready[0]) {
            intent_wake[0] = true;
        }
        if process_player_intent_tick(state, 1, &mut mdp[1], &mut place_ready[1]) {
            intent_wake[1] = true;
        }
    }

    let done = state.is_done() || state.tick >= max_ticks;
    let round_changed = state.round != round_before;
    let mut woke = [false; 2];
    for pi in 0..2 {
        let life_lost = state.players[pi].lives < lives_before[pi];
        let opp_bb_now = state.players[1 - pi].bloon_boost_active_s > 0.0;
        let opp_bb_activated = !opp_bb_before[pi] && opp_bb_now;
        let new_sent_spawned = state.players[pi].sent_groups_spawned != sent_groups_before[pi];
        woke[pi] = done
            || round_changed
            || life_lost
            || opp_bb_activated
            || new_sent_spawned
            || intent_wake[pi]
            || has_v5_wait_emergency(state, pi);
    }
    woke
}

/// Helper to build static send mask & costs for a round directly from `GameConfig` (for standalone Rust tests).
pub fn round_send_mask_and_costs(cfg: &GameConfig, round: u32) -> (u32, [f32; V5_NUM_SENDS]) {
    let mut mask = 0u32;
    let mut costs = [f32::INFINITY; V5_NUM_SENDS];
    for (i, spec) in cfg.sends.iter().enumerate().take(V5_NUM_SENDS) {
        costs[i] = spec.cost;
        if spec.is_available(round) {
            mask |= 1u32 << i;
        }
    }
    (mask, costs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::OffsideMap;
    use crate::placement_oracle::{build_v5_oracle_candidates_with_config, PlacementOracleConfig};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn load_env() -> (Arc<GameConfig>, Arc<OffsideMap>) {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let cfg = Arc::new(GameConfig::load_from_dir(data_dir).expect("load cfg"));
        let map = Arc::new(OffsideMap::from_config_with_radii(
            &cfg.map,
            cfg.towers.dart_monkey.footprint_radius,
            cfg.towers.monkey_ace.footprint_radius,
            cfg.towers.banana_farm.footprint_radius,
        ));
        (cfg, map)
    }

    #[test]
    fn v5_pointer_masks_and_all_dart_ace_micro_gates() {
        let (cfg, map) = load_env();
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.round = 12;
        st.pregame_remaining_s = 0.0;
        st.players[0].cash = 5000.0;

        // Place Dart at slot 0 (upgrade to 4-0 Jugg), Farm at slot 1, Ace at slot 2
        let d_xy = map.tactical_zones.dart_zones[0];
        let f_xy = map.tactical_zones.farm_slots[0];
        let a_xy = map.tactical_zones.ace_zones[0];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d_xy[0], y: d_xy[1] }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::BananaFarm, x: f_xy[0], y: f_xy[1] }), ActionResult::Applied);
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: a_xy[0], y: a_xy[1] }), ActionResult::Applied);
        let d_id = st.players[0].tower_by_slot(0).unwrap().id;
        for _ in 0..4 {
            assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: d_id, path: 0 }), ActionResult::Applied);
        }
        // Sell Farm (slot 1) -> Ace MUST remain at slot 2!
        let f_id = st.players[0].tower_by_slot(1).unwrap().id;
        assert_eq!(st.apply_action(0, Action::Sell { tower_id: f_id }), ActionResult::Applied);
        assert!(st.players[0].tower_by_slot(1).is_none());
        assert_eq!(st.players[0].tower_by_slot(2).unwrap().kind, TowerKind::MonkeyAce);

        let lc = map.spatial_grid.compute_coarse_masks(&st.players[0].towers, &cfg.towers);
        let (s_mask, s_costs) = round_send_mask_and_costs(&cfg, st.round);
        let mut mdp = V5PlayerMdpState::new();
        let mut tmask = [false; V5_NUM_TYPES];
        let mut pmask = [0u32; V5_NUM_PTR_TYPES];

        compute_v5_masks_into(
            &st, 0, &mut mdp, V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs,
            &mut tmask, &mut pmask,
        );
        // Sell (ptr 2): slots 0 and 2 set, slot 1 clear!
        assert_eq!(pmask[2], (1u32 << 0) | (1u32 << 2));
        // Juggernaut at slot 0 defaults to First -> Last (ptr 4), Strong (ptr 5), Close (ptr 6) legal, First (ptr 3) NOT!
        assert_eq!(pmask[3], 0);
        assert_eq!(pmask[4], 1u32 << 0);
        assert_eq!(pmask[5], 1u32 << 0);
        assert_eq!(pmask[6], 1u32 << 0);
        // Ace at slot 2 defaults to Circle -> FigInf (ptr 8) & Fig8 (ptr 9) legal, Circle (ptr 7) NOT!
        assert_eq!(pmask[7], 0);
        assert_eq!(pmask[8], 1u32 << 2);
        assert_eq!(pmask[9], 1u32 << 2);

        // Apply SetTargetStrong on slot 0 -> SIM-06 authentic 0.0s cooldown: Strong (ptr 5) is now masked
        // (already Strong) while First/Last/Close remain legal immediately; explicit target_cd_s > 0 still gates all.
        let act = decode_v5_action(&st, 0, V5Action { action_type: 11, arg1: 0, arg2: 0 }, &mut mdp, V5PlaceMode::ResUNetMicro, None);
        assert_eq!(st.apply_action(0, act), ActionResult::Applied);
        compute_v5_masks_into(
            &st, 0, &mut mdp, V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs,
            &mut tmask, &mut pmask,
        );
        assert_eq!(pmask[5], 0, "Already-Strong Dart must mask SetTargetStrong");
        assert_eq!(pmask[3], 1u32 << 0);
        assert_eq!(pmask[4], 1u32 << 0);
        assert_eq!(pmask[6], 1u32 << 0);
        st.players[0].towers[0].target_cd_s = 1.0;
        compute_v5_masks_into(
            &st, 0, &mut mdp, V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs,
            &mut tmask, &mut pmask,
        );
        assert_eq!(pmask[3] | pmask[4] | pmask[5] | pmask[6], 0, "Non-zero Dart target_cd_s must gate all SetTarget*");
    }

    #[test]
    fn v5_purchase_intent_auto_upgrade_and_place_wake_and_masking() {
        let (cfg, map) = load_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 4);
        st.pregame_remaining_s = 0.0;
        st.players[0].cash = 500.0;
        st.players[0].eco = 300.0;
        st.eco_timer_s = 0.05; // Eco tick fires in 3 physics ticks!

        let d_xy = map.tactical_zones.dart_zones[0];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d_xy[0], y: d_xy[1] }), ActionResult::Applied);
        // Remaining cash = $300. Upgrade path2 twice ($140 + $170 -> wait, only $300 -> buy 0-1 $140 => $160 left; 0-2 costs $170 > $160!)
        let d_id = st.players[0].tower_by_slot(0).unwrap().id;
        assert_eq!(st.apply_action(0, Action::Upgrade { tower_id: d_id, path: 1 }), ActionResult::Applied);
        assert!((st.players[0].cash - 160.0).abs() < 1e-2);

        let lc = map.spatial_grid.compute_coarse_masks(&st.players[0].towers, &cfg.towers);
        let (s_mask, s_costs) = round_send_mask_and_costs(&cfg, st.round);
        let mut mdp = [V5PlayerMdpState::new(), V5PlayerMdpState::new()];
        let mut tmask = [false; V5_NUM_TYPES];
        let mut pmask = [0u32; V5_NUM_PTR_TYPES];

        compute_v5_masks_into(
            &st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs,
            &mut tmask, &mut pmask,
        );
        // ReserveUpgradeP2 (ptr 13, type 19) must be legal for slot 0 ($170 > $160)!
        assert!(tmask[19] && (pmask[13] & 1) != 0);
        // ReservePlaceFarm (type 21) also legal ($1100 > $160)
        assert!(tmask[21]);

        // Set ReserveUpgradeP2 on slot 0
        decode_v5_action(&st, 0, V5Action { action_type: 19, arg1: 0, arg2: 0 }, &mut mdp[0], V5PlaceMode::ResUNetMicro, None);
        assert!(matches!(mdp[0].reserved_intent, Some(ReserveTarget::Upgrade { tower_slot: 0, path: 1, .. })));

        // While cash ($160) < cost ($170): sends (28..50) MUST be masked out, CancelReserve (23) legal!
        compute_v5_masks_into(
            &st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs,
            &mut tmask, &mut pmask,
        );
        assert!(tmask[23], "CancelReserve must be legal");
        assert!(tmask[28..51].iter().all(|&b| !b), "All sends must be masked while saving for intent");

        // Step 1 macro frame (6 ticks = 0.10s > 0.05s eco_timer_s): eco pays +$300 -> $460 >= $170 ->
        // Upgrade MUST auto-execute on that exact tick, clear intent, and fire Wake!
        let mut scratch = SpatialScratch::new();
        let woke = step_v5_one_macro_frame(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(woke[0], "Auto-executed reserved upgrade must fire Wake!");
        assert!(mdp[0].reserved_intent.is_none(), "Intent must clear after auto-upgrade");
        assert_eq!(st.players[0].tower_by_slot(0).unwrap().path2, 2, "Tower must be upgraded to 0-2!");

        // Now test ReservePlaceFarm wake! Cash is $290 < $1100.
        st.eco_timer_s = 0.05;
        st.players[0].eco = 900.0;
        decode_v5_action(&st, 0, V5Action { action_type: 21, arg1: 0, arg2: 0 }, &mut mdp[0], V5PlaceMode::ResUNetMicro, None);
        assert!(matches!(mdp[0].reserved_intent, Some(ReserveTarget::Place { kind: TowerKind::BananaFarm })));
        let woke2 = step_v5_one_macro_frame(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(woke2[0], "ReservePlaceFarm crossing affordability must trigger immediate Wake!");
        assert!(mdp[0].reserved_intent.is_some(), "ReservePlace stays set with intent_ready=1 until placed or cancelled");
        let mut intent_obs = [0.0_f32; V5_PRIV_INTENT_DIM];
        write_v5_private_intent_f32(&st, 0, mdp[0].reserved_intent, &mut intent_obs);
        assert_eq!(intent_obs[0], 1.0);
        assert_eq!(intent_obs[9], 1.0, "intent_ready must be 1.0 once cash >= base_cost");
    }

    #[test]
    fn v5_interruptible_wait_wakes_early_on_rush_round_and_leak() {
        let (cfg, map) = load_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 4);
        st.pregame_remaining_s = 0.0;
        st.players[1].cash = 5000.0;
        let mut mdp = [V5PlayerMdpState::new(), V5PlayerMdpState::new()];
        let mut scratch = SpatialScratch::new();

        // 1. Rush arrival wake (P1 sends SpacedPinks onto P0)
        let pink_idx = cfg.send_index_by_name("SpacedPinks").unwrap();
        let woke_rush = step_v5_one_macro_frame(
            &mut st, &mut mdp, Action::Noop, &[Action::SendBloon { send_idx: pink_idx }], 6, 10000, &mut scratch,
        );
        assert!(woke_rush[0], "P0 must wake immediately when P1 queues a rush!");

        // 2. Life-loss wake (spawn a Red bloon right at exit of P0's track)
        let mut st2 = MatchState::new_at_round(cfg.clone(), map.clone(), 1);
        st2.pregame_remaining_s = 100.0;
        let exit_dist = map.ai_path.total_length - 1.0;
        let bid = st2.players[0].alloc_id();
        let b = crate::bloon::Bloon::spawn(
            bid, crate::config::BloonKind::Red, crate::config::BloonKind::Red,
            exit_dist, false, false, false, 1, &cfg.bloons, &map,
        );
        st2.players[0].bloons.push(b);
        let woke_leak = step_v5_one_macro_frame(&mut st2, &mut mdp, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(woke_leak[0], "P0 must wake immediately on life loss!");

        // 3. Round-change wake (advance round_all_spawned + clear board -> round increments from 1 to 2)
        let mut st3 = MatchState::new(cfg.clone(), map.clone());
        st3.pregame_remaining_s = 0.0;
        st3.round_all_spawned = true;
        st3.players[0].bloons.clear();
        st3.players[1].bloons.clear();
        st3.players[0].round_clear_timer_s = 10.0;
        st3.players[1].round_clear_timer_s = 10.0;
        let woke_rnd = step_v5_one_macro_frame(&mut st3, &mut mdp, Action::Noop, &[], 6, 10000, &mut scratch);
        assert_eq!(st3.round, 2);
        assert!(woke_rnd[0], "P0 must wake immediately on round change!");
    }

    #[test]
    fn v5_dual_placement_decoding_oracle_ptr_and_resunet_micro() {
        let (cfg, map) = load_env();
        let ocfg = PlacementOracleConfig { grid_step: 16.0, top_k: 32, min_dist_px: 20.0, ace_num_phases: 2 };
        let oracle = build_v5_oracle_candidates_with_config(&map, &cfg, &ocfg, 128);
        let mut st = MatchState::new(cfg.clone(), map.clone());
        st.players[0].cash = 10_000.0;
        let mut mdp = V5PlayerMdpState::new();

        // 1. OraclePtr placement (cand_idx = 0 for Dart)
        let act_o = decode_v5_action(
            &st, 0, V5Action { action_type: 3, arg1: 0, arg2: 0 }, &mut mdp,
            V5PlaceMode::OraclePtr, Some(&oracle),
        );
        assert_eq!(st.apply_action(0, act_o), ActionResult::Applied);

        // 2. ResUNetMicro placement (pick first legal coarse cell for Farm and its first legal micro cell)
        let lc = map.spatial_grid.compute_coarse_masks(&st.players[0].towers, &cfg.towers);
        let mut chosen_c = None;
        for w in 0..SPATIAL_WORDS {
            if lc.coarse[1][w] != 0 {
                chosen_c = Some(w * 64 + lc.coarse[1][w].trailing_zeros() as usize);
                break;
            }
        }
        let coarse = chosen_c.expect("legal farm coarse cell");
        let fbits = map.spatial_grid.fine_mask_for_cell(1, coarse, &st.players[0].towers, &cfg.towers);
        let m16 = fine64_to_micro16(fbits);
        assert_ne!(m16, 0);
        let micro = m16.trailing_zeros() as usize;
        let act_m = decode_v5_action(
            &st, 0, V5Action { action_type: 4, arg1: coarse, arg2: micro }, &mut mdp,
            V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(st.apply_action(0, act_m), ActionResult::Applied);
        assert_eq!(st.players[0].towers.len(), 2);
        assert_eq!(st.players[0].tower_by_slot(0).unwrap().kind, TowerKind::DartMonkey);
        assert_eq!(st.players[0].tower_by_slot(1).unwrap().kind, TowerKind::BananaFarm);
    }

    #[test]
    fn v5_rl_toggle_cooldowns_gate_target_1_5s_and_ace_2_0s() {
        let (cfg, map) = load_env();
        let mut st = MatchState::new_at_round(cfg.clone(), map.clone(), 12);
        st.pregame_remaining_s = 0.0;
        st.players[0].cash = 50_000.0;
        let d_xy = map.tactical_zones.dart_zones[0];
        let a_xy = map.tactical_zones.ace_zones[0];
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::DartMonkey, x: d_xy[0], y: d_xy[1] }), ActionResult::Applied);
        let dart_slot = st.players[0].towers.last().unwrap().obs_slot as usize;
        assert_eq!(st.apply_action(0, Action::Place { kind: TowerKind::MonkeyAce, x: a_xy[0], y: a_xy[1] }), ActionResult::Applied);
        let ace_slot = st.players[0].towers.last().unwrap().obs_slot as usize;

        let lc = map.spatial_grid.compute_coarse_masks(&st.players[0].towers, &cfg.towers);
        let (s_mask, s_costs) = round_send_mask_and_costs(&cfg, st.round);
        let mut mdp = [V5PlayerMdpState::new(); 2];
        let mut tmask = [false; V5_NUM_TYPES];
        let mut pmask = [0u32; V5_NUM_PTR_TYPES];
        let mut scratch = SpatialScratch::new();

        // 1. SetTargetStrong on dart_slot -> 1.5s RL cooldown while authentic t.target_cd_s stays 0.0
        let act_tgt = decode_v5_action(&st, 0, V5Action { action_type: 11, arg1: dart_slot, arg2: 0 }, &mut mdp[0], V5PlaceMode::ResUNetMicro, None);
        assert!(matches!(act_tgt, Action::SetTarget { .. }));
        step_v5_one_macro_frame_rl(&mut st, &mut mdp, act_tgt, &[], 6, 10000, false, &mut scratch);
        assert_eq!(st.players[0].tower_by_slot(dart_slot).unwrap().target_cd_s, 0.0);
        assert!((st.players[0].target_toggle_cd_s - 1.20).abs() < 1e-3, "After 1 macro step (0.30s), target_toggle_cd_s should be ~1.20s, got {}", st.players[0].target_toggle_cd_s);
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_eq!(pmask[3] | pmask[4] | pmask[5] | pmask[6], 0, "All SetTarget* must be masked during 1.5s RL cooldown");
        assert!(!tmask[9] && !tmask[10] && !tmask[11] && !tmask[12]);

        // Advance 3 more macro frames (total 1.20s < 1.5s): still masked
        for _ in 0..3 {
            step_v5_one_macro_frame_rl(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, false, &mut scratch);
        }
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_eq!(pmask[3] | pmask[4] | pmask[5] | pmask[6], 0, "SetTarget* must stay masked at 1.20s < 1.5s");

        // Advance 2 more macro frames (total 1.80s > 1.5s): unlocked
        for _ in 0..2 {
            step_v5_one_macro_frame_rl(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, false, &mut scratch);
        }
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_ne!(pmask[3] | pmask[4] | pmask[6], 0, "SetTarget* must unlock after >= 1.5s");

        // 2. SetAceFigInf (type 14) on ace_slot -> 2.0s RL cooldown while authentic t.ace_path_cd_s (0.20s) expires in 1 macro frame
        let act_ace = decode_v5_action(&st, 0, V5Action { action_type: 14, arg1: ace_slot, arg2: 0 }, &mut mdp[0], V5PlaceMode::ResUNetMicro, None);
        assert!(matches!(act_ace, Action::SetAcePath { .. }));
        step_v5_one_macro_frame_rl(&mut st, &mut mdp, act_ace, &[], 6, 10000, false, &mut scratch);
        assert_eq!(st.players[0].tower_by_slot(ace_slot).unwrap().ace_path_cd_s, 0.0);
        assert!((st.players[0].ace_path_toggle_cd_s - 1.70).abs() < 1e-3, "After 0.30s, ace_path_toggle_cd_s should be ~1.70s, got {}", st.players[0].ace_path_toggle_cd_s);
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_eq!(pmask[7] | pmask[8] | pmask[9], 0, "All SetAce* must be masked during 2.0s RL cooldown");
        assert!(!tmask[13] && !tmask[14] && !tmask[15]);

        // Advance 5 more macro frames (total 1.80s < 2.0s): still masked
        for _ in 0..5 {
            step_v5_one_macro_frame_rl(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, false, &mut scratch);
        }
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_eq!(pmask[7] | pmask[8] | pmask[9], 0, "SetAce* must stay masked at 1.80s < 2.0s");

        // Advance 1 more macro frame (total 2.10s >= 2.0s): unlocked
        step_v5_one_macro_frame_rl(&mut st, &mut mdp, Action::Noop, &[], 6, 10000, false, &mut scratch);
        compute_v5_masks_into(&st, 0, &mut mdp[0], V5PlaceMode::ResUNetMicro, 0, None, Some(&lc), s_mask, &s_costs, &mut tmask, &mut pmask);
        assert_ne!(pmask[7] | pmask[9], 0, "SetAce* must unlock after >= 2.0s");
    }

    #[test]
    fn v5_wait12_wakes_immediately_on_live_moab_or_late_sent_pressure() {
        let (cfg, map) = load_env();
        let mut scratch = SpatialScratch::new();

        // 1. Calm board -> Wait12 sleeps for 12 frames and does NOT falsely wake on empty track
        let mut st_calm = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st_calm.pregame_remaining_s = 100.0;
        let mut mdp = [V5PlayerMdpState::new(); 2];
        decode_v5_action(
            &st_calm, 0, V5Action { action_type: 2, arg1: 0, arg2: 0 },
            &mut mdp[0], V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(mdp[0].wait_rem, 12, "Wait12 on calm track should set wait_rem = 12");
        let woke_calm = step_v5_one_macro_frame(&mut st_calm, &mut mdp, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(!woke_calm[0], "Calm track should not trigger emergency wake");

        // 2. Live MOAB on own track -> Wait12 & Wait4 force wait_rem = 1 AND step wakes immediately!
        let mut st_moab = MatchState::new_at_round(cfg.clone(), map.clone(), 18);
        st_moab.pregame_remaining_s = 100.0;
        let bid = st_moab.players[0].alloc_id();
        let moab = crate::bloon::Bloon::spawn(
            bid, crate::config::BloonKind::Moab, crate::config::BloonKind::Moab,
            100.0, true, false, false, 18, &cfg.bloons, &map,
        );
        st_moab.players[0].bloons.push(moab);
        assert!(has_v5_wait_emergency(&st_moab, 0));

        let mut mdp_m = [V5PlayerMdpState::new(); 2];
        decode_v5_action(
            &st_moab, 0, V5Action { action_type: 2, arg1: 0, arg2: 0 },
            &mut mdp_m[0], V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(mdp_m[0].wait_rem, 1, "Wait12 must clamp wait_rem = 1 when live MOAB is on track");
        decode_v5_action(
            &st_moab, 0, V5Action { action_type: 1, arg1: 0, arg2: 0 },
            &mut mdp_m[0], V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(mdp_m[0].wait_rem, 1, "Wait4 must clamp wait_rem = 1 when live MOAB is on track");
        mdp_m[0].wait_rem = 12; // Simulate MOAB spawning mid-sleep
        let woke_moab = step_v5_one_macro_frame(&mut st_moab, &mut mdp_m, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(woke_moab[0], "Sleeping Wait12 must wake immediately when live MOAB is on track");

        // 3. Sent bloons > 120 RBE: early track (< 0.55) does NOT wake; crossing >= 0.55 wakes immediately!
        let mut st_sent = MatchState::new_at_round(cfg.clone(), map.clone(), 13);
        st_sent.pregame_remaining_s = 100.0;
        let sent_len = map.sent_path.total_length;
        // 3 Rainbows = 3 * 47 = 141 RBE > 120.0
        for i in 0..3 {
            let id = st_sent.players[0].alloc_id();
            let b = crate::bloon::Bloon::spawn(
                id, crate::config::BloonKind::Rainbow, crate::config::BloonKind::Rainbow,
                sent_len * 0.15 + (i as f32) * 4.0, true, false, false, 13, &cfg.bloons, &map,
            );
            st_sent.players[0].bloons.push(b);
        }
        assert!(!has_v5_wait_emergency(&st_sent, 0), "Early-track sent bloons (< 0.55) should not trigger sent_rbe_55 wake");
        let mut mdp_s = [V5PlayerMdpState::new(); 2];
        decode_v5_action(
            &st_sent, 0, V5Action { action_type: 2, arg1: 0, arg2: 0 },
            &mut mdp_s[0], V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(mdp_s[0].wait_rem, 12);

        // Advance those 3 sent Rainbows past frac = 0.55 -> sent_rbe_55 = 141 > 120.0 -> immediate wake!
        for b in &mut st_sent.players[0].bloons {
            b.dist = sent_len * 0.58;
        }
        assert!(has_v5_wait_emergency(&st_sent, 0), "sent_rbe_55 > 120.0 must trigger wait emergency");
        decode_v5_action(
            &st_sent, 0, V5Action { action_type: 2, arg1: 0, arg2: 0 },
            &mut mdp_s[0], V5PlaceMode::ResUNetMicro, None,
        );
        assert_eq!(mdp_s[0].wait_rem, 1, "Wait12 must force wait_rem = 1 when sent_rbe_55 > 120.0");
        mdp_s[0].wait_rem = 12;
        let woke_sent = step_v5_one_macro_frame(&mut st_sent, &mut mdp_s, Action::Noop, &[], 6, 10000, &mut scratch);
        assert!(woke_sent[0], "Sleeping Wait12 must wake immediately when sent_rbe_55 > 120.0");
    }
}
