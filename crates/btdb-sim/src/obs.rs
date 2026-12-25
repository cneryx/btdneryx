use crate::config::BloonKind;
use crate::map::{TacticalZones, NUM_ACE_ZONES, NUM_DART_ZONES, NUM_PLACE_ZONES, ZONE_FEAT_DIM};
use crate::state::MatchState;
use crate::tower::TowerKind;

/// Number of arc-length progress buckets along the map's track(s) for bloon density features.
pub const TRACK_BUCKETS: usize = 16;
/// Fixed tower entity slots per player in canonical observation tensor.
pub const MAX_OBS_TOWERS: usize = 24;
/// Features per tower slot: [present, kind_onehot(3), x_norm, y_norm, path1, path2, ability_ready, smfc_active, bank_norm, target_norm]
pub const TOWER_FEAT_DIM: usize = 12;
/// Global scalar features across both players + match state.
pub const GLOBAL_FEAT_DIM: usize = 28;
/// Bloon features per bucket: [total_rbe_norm, count_norm, max_layer_norm, camo_frac, regrow_frac, moab_hp_norm]
pub const BUCKET_FEAT_DIM: usize = 6;

pub const BLOON_HIST_DIM: usize = TRACK_BUCKETS * BUCKET_FEAT_DIM;
pub const PLAYER_TOWERS_DIM: usize = MAX_OBS_TOWERS * TOWER_FEAT_DIM;

/// v2 Offside-only observation size (796 floats; preserved verbatim for v2 checkpoints!).
pub const OBS_DIM: usize = GLOBAL_FEAT_DIM
    + 2 * BLOON_HIST_DIM
    + 2 * PLAYER_TOWERS_DIM;

/// v3 Universal Multi-Map observation tail:
///   - 6 map geometry scalars: [ai_rbs_norm, sent_rbs_norm, num_lanes_norm, water_frac, max_farm_slots_norm, same_paths]
///   - 20 x 10 candidate placement zone descriptors (16 Dart + 4 Ace, including dynamic `occupied` bit)
pub const V3_MAP_SCALAR_DIM: usize = 6;
pub const V3_ZONE_COUNT: usize = NUM_PLACE_ZONES;
pub const V3_ZONE_FEAT_DIM: usize = ZONE_FEAT_DIM;
pub const V3_ZONES_DIM: usize = V3_ZONE_COUNT * V3_ZONE_FEAT_DIM;
pub const V3_OBS_DIM: usize = OBS_DIM + V3_MAP_SCALAR_DIM + V3_ZONES_DIM;
/// Legacy v4 base observation width (994 floats; preserved verbatim in `[0..994)` for zero-pad checkpoint compatibility!):
///   - [0..28)    : 28 global scalars
///   - [28..124)  : own AI-only bloon histogram (96)
///   - [124..220) : opp AI-only bloon histogram (96)
///   - [220..508) : own towers (288)
///   - [508..796) : opp towers (288)
///   - [796..802) : 6 map geometry scalars
///   - [802..898) : own Sent-only bloon histogram (96)
///   - [898..994) : opp Sent-only bloon histogram (96)
/// The 1200-cell spatial pointer head reads per-map geometry directly from GPU table!
pub const V4_SENT_HIST_OFFSET: usize = OBS_DIM + V3_MAP_SCALAR_DIM;
pub const V4_BASE_OBS_DIM: usize = V4_SENT_HIST_OFFSET + 2 * BLOON_HIST_DIM;

/// Screen-legal Priority #3 observation tail (+72 floats appended at the END of V4 & V5 so all legacy indices stay bit-identical!):
///   - `OBS_EXTRA_LEAD_FRAC_DIM = 64`: per-bucket `lead_frac` in `[0.0, 1.0]`:
///       * `[0..16)`  : `self_ai_lead_frac`
///       * `[16..32)` : `self_sent_lead_frac`
///       * `[32..48)` : `opp_ai_lead_frac`
///       * `[48..64)` : `opp_sent_lead_frac`
///   - `OBS_EXTRA_ECON_DIM = 8`: 100% live-screen-legal economic summary scalars (normalized to ~O(1)):
///       * `+0`: `opp_visible_farm_income_per_round / 5000.0`
///       * `+1`: `opp_visible_farm_sell_liquidity / 10000.0`
///       * `+2`: `opp_farm_sold_last_3s / 5000.0`
///       * `+3`: `opp_farm_sold_last_10s / 10000.0`
///       * `+4`: `opp_visible_send_spend_last_6s / 5000.0`
///       * `+5`: `opp_cum_visible_eco_gain / 1000.0`
///       * `+6`: `own_farm_sell_liquidity / 10000.0`
///       * `+7`: `own_farm_income_per_round / 5000.0`
pub const OBS_EXTRA_LEAD_FRAC_DIM: usize = 4 * TRACK_BUCKETS;
pub const OBS_EXTRA_ECON_DIM: usize = 8;
pub const OBS_EXTRA_DIM: usize = OBS_EXTRA_LEAD_FRAC_DIM + OBS_EXTRA_ECON_DIM;

/// v4 Unrestricted Spatial observation layout (1066 floats = 994 legacy V4 base + 72 screen-legal tail):
///   - [0..994)     : legacy V4 base (100% bit-identical to pre-Priority-#3!)
///   - [994..1058)  : 64 per-bucket `lead_frac` floats (16 self_ai, 16 self_sent, 16 opp_ai, 16 opp_sent)
///   - [1058..1066) : 8 screen-legal economic summary scalars
pub const V4_EXTRA_LEAD_FRAC_START: usize = V4_BASE_OBS_DIM;
pub const V4_EXTRA_ECON_START: usize = V4_EXTRA_LEAD_FRAC_START + OBS_EXTRA_LEAD_FRAC_DIM;
pub const V4_OBS_DIM: usize = V4_BASE_OBS_DIM + OBS_EXTRA_DIM;
/// Compact P1 obs width for V4 (28 globals + 8 econ scalars = 36; GPU swaps `[28..994)` and `[994..1058)`!).
pub const V4_P1_COMPACT_DIM: usize = GLOBAL_FEAT_DIM + OBS_EXTRA_ECON_DIM;

/// v5 Pure RL MDP observation layout (1102 floats = 1030 legacy V5 base + 72 screen-legal tail):
///   - [0..994)     : legacy V4 base (100% bit-identical!)
///   - [994..1004)  : own private Purchase Intent features (10 dims, NEVER swapped into opp view!)
///   - [1004..1017) : own extra combat/ability/send signals (13 dims, cleanly swapped with opp)
///   - [1017..1030) : opp extra combat/ability/send signals (13 dims, cleanly swapped with own)
///   - [1030..1094) : 64 per-bucket `lead_frac` floats (16 self_ai, 16 self_sent, 16 opp_ai, 16 opp_sent)
///   - [1094..1102) : 8 screen-legal economic summary scalars
pub const V5_PRIV_INTENT_OFFSET: usize = V4_BASE_OBS_DIM;
pub const V5_PRIV_INTENT_DIM: usize = 10;
pub const V5_COMBAT_TAIL_OFFSET: usize = V5_PRIV_INTENT_OFFSET + V5_PRIV_INTENT_DIM;
pub const V5_COMBAT_PLAYER_DIM: usize = 13;
pub const V5_BASE_OBS_DIM: usize = V5_COMBAT_TAIL_OFFSET + 2 * V5_COMBAT_PLAYER_DIM;
pub const V5_EXTRA_LEAD_FRAC_START: usize = V5_BASE_OBS_DIM;
pub const V5_EXTRA_ECON_START: usize = V5_EXTRA_LEAD_FRAC_START + OBS_EXTRA_LEAD_FRAC_DIM;
/// Canonical extra tail offsets inside V5 (`1030` / `1094`); use `V4_EXTRA_*` (`994` / `1058`) for V4.
pub const OBS_EXTRA_LEAD_FRAC_START: usize = V5_EXTRA_LEAD_FRAC_START;
pub const OBS_EXTRA_ECON_START: usize = V5_EXTRA_ECON_START;
pub const V5_OBS_DIM: usize = V5_BASE_OBS_DIM + OBS_EXTRA_DIM;
/// Compact P1 obs width for V5 (28 globals + 10 private intent + 8 econ scalars = 46;
/// GPU swaps `[28..994)`, `[1004..1030)`, and `[1030..1094)`!).
pub const V5_P1_COMPACT_DIM: usize = GLOBAL_FEAT_DIM + V5_PRIV_INTENT_DIM + OBS_EXTRA_ECON_DIM;

/// Bloon histogram source filter (zero-overhead via const-generic specialization).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BloonHistFilter {
    All = 0,
    AiOnly = 1,
    SentOnly = 2,
}

const FILTER_ALL: u8 = 0;
const FILTER_AI_ONLY: u8 = 1;
const FILTER_SENT_ONLY: u8 = 2;

/// Fast IEEE-754 natural log approximation for positive `x >= 1.0` (max error < 2e-4, ~10x faster than libm::lnf
/// and 30x tighter than bf16 mantissa quantization!).
#[inline(always)]
const fn fast_ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // m in [1.0, 2.0)
    // Minimax cubic on m in [1, 2): u = (m - 1) / (m + 1) in [0, 1/3) -> ln(m) ~= 2*u*(1 + u^2/3)
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (0.33333334 + u2 * 0.2));
    (exp as f32) * std::f32::consts::LN_2 + ln_m
}

#[inline]
fn write_global_scalars(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    let me = &state.players[player_idx];
    let opp = &state.players[1 - player_idx];
    let cfg = &state.config;

    let inv_starting_lives = 1.0 / cfg.rounds.starting_lives as f32;
    let inv_max_towers = 1.0 / MAX_OBS_TOWERS as f32;

    out[0] = (state.round as f32 * (1.0 / 40.0)).clamp(0.0, 2.0);
    out[1] = (state.pregame_remaining_s * (1.0 / 8.0)).clamp(0.0, 1.0);
    out[2] = (state.round_elapsed_s * (1.0 / 30.0)).clamp(0.0, 2.0);
    out[3] = if state.round_all_spawned { 1.0 } else { 0.0 };
    out[4] = (state.stall_timer_s / cfg.rounds.max_stall_after_spawn_s.max(1.0)).clamp(0.0, 1.0);
    out[5] = (state.eco_timer_s / cfg.rounds.eco_interval_s.max(1.0)).clamp(0.0, 1.0);
    out[6] = (state.time_s * (1.0 / 600.0)).clamp(0.0, 3.0);

    // Own economy & boosts
    out[7] = fast_ln(me.cash.max(0.0) + 1.0) * (1.0 / 12.0);
    out[8] = (me.eco.max(0.0) * (1.0 / 3000.0)).clamp(0.0, 2.0);
    out[9] = (me.lives as f32 * inv_starting_lives).clamp(0.0, 1.5);
    out[10] = me.tower_boosts_left as f32 * (1.0 / 3.0);
    out[11] = if me.tower_boost_active_s > 0.0 { 1.0 } else { 0.0 };
    out[12] = (me.tower_boost_cooldown_s / cfg.towers.boosts.tower_boost_cooldown_s).clamp(0.0, 1.0);
    out[13] = me.bloon_boosts_left as f32 * (1.0 / 3.0);
    out[14] = if me.bloon_boost_active_s > 0.0 { 1.0 } else { 0.0 };
    out[15] = (me.bloon_boost_cooldown_s / cfg.towers.boosts.bloon_boost_cooldown_s).clamp(0.0, 1.0);

    // Opponent visible state (public info in BTDB1 + eco estimate)
    out[16] = fast_ln(opp.cash.max(0.0) + 1.0) * (1.0 / 12.0);
    out[17] = (opp.eco.max(0.0) * (1.0 / 3000.0)).clamp(0.0, 2.0);
    out[18] = (opp.lives as f32 * inv_starting_lives).clamp(0.0, 1.5);
    out[19] = opp.tower_boosts_left as f32 * (1.0 / 3.0);
    out[20] = if opp.tower_boost_active_s > 0.0 { 1.0 } else { 0.0 };
    out[21] = opp.bloon_boosts_left as f32 * (1.0 / 3.0);
    out[22] = if opp.bloon_boost_active_s > 0.0 { 1.0 } else { 0.0 };
    out[23] = (me.towers.len() as f32 * inv_max_towers).clamp(0.0, 1.5);
    out[24] = (opp.towers.len() as f32 * inv_max_towers).clamp(0.0, 1.5);
    out[25] = me.spikes_left as f32 * (1.0 / 3.0);
    let active_spike_pierce: f32 = me.spike_piles.iter().map(|s| s.pierce_left as f32).sum();
    out[26] = (active_spike_pierce * (1.0 / 60.0)).clamp(0.0, 1.0);
    out[27] = opp.spikes_left as f32 * (1.0 / 3.0);
}

#[inline]
fn write_player_bloon_hist_filtered<const FILTER: u8>(
    state: &MatchState,
    player_idx: usize,
    out: &mut [f32],
) {
    let p = &state.players[player_idx];
    if p.bloons.is_empty() {
        out[..BLOON_HIST_DIM].fill(0.0);
        return;
    }

    let cfg = &state.config;
    let inv_ai_len = 1.0 / state.map.ai_path.total_length.max(1.0);
    let inv_sent_len = if state.map.same_paths {
        inv_ai_len
    } else {
        1.0 / state.map.sent_path.total_length.max(1.0)
    };
    let same_paths = state.map.same_paths;
    let inv_bloon_kinds = 1.0 / BloonKind::COUNT as f32;
    let rbe_lut = &cfg.bloons.rbe;
    let is_moab_lut = &cfg.bloons.is_moab;

    let mut rbe = [0.0_f32; TRACK_BUCKETS];
    let mut counts = [0.0_f32; TRACK_BUCKETS];
    let mut max_layer = [0.0_f32; TRACK_BUCKETS];
    let mut camo_cnt = [0.0_f32; TRACK_BUCKETS];
    let mut regrow_cnt = [0.0_f32; TRACK_BUCKETS];
    let mut moab_hp = [0.0_f32; TRACK_BUCKETS];

    let single_lane = state.map.single_lane;
    for b in &p.bloons {
        if FILTER == FILTER_AI_ONLY && b.is_sent {
            continue;
        }
        if FILTER == FILTER_SENT_ONLY && !b.is_sent {
            continue;
        }
        let inv_len = if single_lane {
            if FILTER == FILTER_AI_ONLY || same_paths || !b.is_sent {
                inv_ai_len
            } else {
                inv_sent_len
            }
        } else {
            1.0 / state.map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0)
        };
        let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
        let idx = (frac * TRACK_BUCKETS as f32) as usize;
        let k = b.kind as usize;
        rbe[idx] += rbe_lut[k] as f32;
        counts[idx] += 1.0;
        let layer_norm = (k as f32 + 1.0) * inv_bloon_kinds;
        if layer_norm > max_layer[idx] {
            max_layer[idx] = layer_norm;
        }
        if b.camo {
            camo_cnt[idx] += 1.0;
        }
        if b.regrow {
            regrow_cnt[idx] += 1.0;
        }
        if is_moab_lut[k] {
            moab_hp[idx] += b.hp as f32 * (1.0 / 4000.0);
        }
    }

    for idx in 0..TRACK_BUCKETS {
        let base = idx * BUCKET_FEAT_DIM;
        let c = counts[idx];
        if c == 0.0 {
            out[base] = 0.0;
            out[base + 1] = 0.0;
            out[base + 2] = 0.0;
            out[base + 3] = 0.0;
            out[base + 4] = 0.0;
            out[base + 5] = 0.0;
        } else {
            let inv_c = 1.0 / c;
            out[base] = fast_ln(rbe[idx] + 1.0) * 0.1;
            out[base + 1] = fast_ln(c + 1.0) * 0.2;
            out[base + 2] = max_layer[idx];
            out[base + 3] = camo_cnt[idx] * inv_c;
            out[base + 4] = regrow_cnt[idx] * inv_c;
            out[base + 5] = moab_hp[idx].clamp(0.0, 5.0);
        }
    }
}

#[inline]
fn write_player_bloon_hist(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    write_player_bloon_hist_filtered::<FILTER_ALL>(state, player_idx, out);
}

#[inline]
pub fn write_player_bloon_hist_with_filter(
    state: &MatchState,
    player_idx: usize,
    filter: BloonHistFilter,
    out: &mut [f32],
) {
    match filter {
        BloonHistFilter::All => write_player_bloon_hist_filtered::<FILTER_ALL>(state, player_idx, out),
        BloonHistFilter::AiOnly => write_player_bloon_hist_filtered::<FILTER_AI_ONLY>(state, player_idx, out),
        BloonHistFilter::SentOnly => write_player_bloon_hist_filtered::<FILTER_SENT_ONLY>(state, player_idx, out),
    }
}

#[inline]
fn write_single_tower_f32(
    t: &crate::tower::Tower,
    cfg: &crate::config::GameConfig,
    inv_w: f32,
    inv_h: f32,
    out: &mut [f32],
    base: usize,
) {
    let (k0, k1, k2) = match t.kind {
        TowerKind::DartMonkey => (1.0, 0.0, 0.0),
        TowerKind::BananaFarm => (0.0, 1.0, 0.0),
        TowerKind::MonkeyAce => (0.0, 0.0, 1.0),
        _ => (0.0, 0.0, 0.0),
    };
    let ability_ready = if t.has_activated_ability() && t.ability_cooldown <= 0.0 {
        1.0
    } else {
        0.0
    };
    let bank_norm = if t.is_bank() {
        (t.bank_balance / t.bank_capacity(&cfg.towers).max(1.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    out[base] = 1.0;
    out[base + 1] = k0;
    out[base + 2] = k1;
    out[base + 3] = k2;
    out[base + 4] = t.x * inv_w;
    out[base + 5] = t.y * inv_h;
    out[base + 6] = t.path1 as f32 * 0.25;
    out[base + 7] = t.path2 as f32 * 0.25;
    out[base + 8] = ability_ready;
    if t.kind == TowerKind::MonkeyAce {
        out[base + 9] = (t.plane_x * inv_w).clamp(-0.5, 1.5);
        out[base + 10] = (t.plane_y * inv_h).clamp(-0.5, 1.5);
        out[base + 11] = (t.flight_path as u8 as f32) * 0.5;
    } else {
        out[base + 9] = if t.smfc_remaining_s > 0.0 { 1.0 } else { 0.0 };
        out[base + 10] = bank_norm;
        out[base + 11] = t.target_mode as u8 as f32 * (1.0 / 3.0);
    }
}

#[inline]
fn write_player_towers(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let inv_w = 1.0 / state.map.width;
    let inv_h = 1.0 / state.map.height;

    if p.towers.is_empty() {
        out[..PLAYER_TOWERS_DIM].fill(0.0);
        return;
    }
    for slot in 0..MAX_OBS_TOWERS {
        let base = slot * TOWER_FEAT_DIM;
        let raw = p.slot_to_vec_idx[slot];
        if raw != u8::MAX && (raw as usize) < p.towers.len() {
            write_single_tower_f32(&p.towers[raw as usize], cfg, inv_w, inv_h, out, base);
        } else {
            out[base..base + TOWER_FEAT_DIM].fill(0.0);
        }
    }
}

/// Zero-allocation canonical observation writer into `out[..OBS_DIM]`.
pub fn extract_observation_into(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_DIM);
    let opp_idx = 1 - player_idx;
    write_global_scalars(state, player_idx, &mut out[0..GLOBAL_FEAT_DIM]);
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;
    write_player_bloon_hist(state, player_idx, &mut out[b0_start..b1_start]);
    write_player_bloon_hist(state, opp_idx, &mut out[b1_start..t0_start]);
    write_player_towers(state, player_idx, &mut out[t0_start..t1_start]);
    write_player_towers(state, opp_idx, &mut out[t1_start..OBS_DIM]);
}

/// Extracts BOTH players' canonical observations in one pass by computing bloon histograms
/// and tower features once and copying them in swapped order for Player 1.
pub fn extract_observations_both_into(state: &MatchState, out0: &mut [f32], out1: &mut [f32]) {
    debug_assert!(out0.len() >= OBS_DIM && out1.len() >= OBS_DIM);
    extract_observation_into(state, 0, out0);
    write_global_scalars(state, 1, &mut out1[0..GLOBAL_FEAT_DIM]);
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;
    // Swap own/opp bloon histograms and own/opp tower encodings
    out1[b0_start..b1_start].copy_from_slice(&out0[b1_start..t0_start]);
    out1[b1_start..t0_start].copy_from_slice(&out0[b0_start..b1_start]);
    out1[t0_start..t1_start].copy_from_slice(&out0[t1_start..OBS_DIM]);
    out1[t1_start..OBS_DIM].copy_from_slice(&out0[t0_start..t1_start]);
}

/// Extracts ONLY the 28 global scalar features for `player_idx` into `out[..GLOBAL_FEAT_DIM]`.
#[inline]
pub fn extract_global_scalars_into(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= GLOBAL_FEAT_DIM);
    write_global_scalars(state, player_idx, out);
}

/// IEEE 754 round-to-nearest-even f32 -> bf16 bit conversion (valid for all finite observations).
#[inline(always)]
pub const fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// SIMD-accelerated IEEE RNE slice conversion from f32 to raw bf16 u16 bits (bit-exact with `f32_to_bf16_rne`).
#[inline]
pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let v_one = _mm512_set1_epi32(1);
        let v_bias = _mm512_set1_epi32(0x7FFF);
        let sp = src.as_ptr() as *const i32;
        let dp = dst.as_mut_ptr();
        while i + 16 <= n {
            let bits = _mm512_loadu_si512(sp.add(i) as *const _);
            let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(bits), v_one);
            let rounded = _mm512_add_epi32(bits, _mm512_add_epi32(v_bias, lsb));
            let shifted = _mm512_srli_epi32::<16>(rounded);
            let packed = _mm512_cvtepi32_epi16(shifted);
            _mm256_storeu_si256(dp.add(i) as *mut _, packed);
            i += 16;
        }
    }
    while i < n {
        unsafe {
            *dst.get_unchecked_mut(i) = f32_to_bf16_rne(*src.get_unchecked(i));
        }
        i += 1;
    }
}

const BF16_LAYER_NORM_LUT: [u16; BloonKind::COUNT + 1] = {
    let mut t = [0u16; BloonKind::COUNT + 1];
    let inv = 1.0 / BloonKind::COUNT as f32;
    let mut i = 1usize;
    while i <= BloonKind::COUNT {
        t[i] = f32_to_bf16_rne((i as f32) * inv);
        i += 1;
    }
    t
};

const BF16_COUNT_NORM_LUT: [u16; 65] = {
    let mut t = [0u16; 65];
    let mut c = 1usize;
    while c <= 64 {
        t[c] = f32_to_bf16_rne(fast_ln(c as f32 + 1.0) * 0.2);
        c += 1;
    }
    t
};

const BF16_RBE_NORM_LUT: [u16; 4096] = {
    let mut t = [0u16; 4096];
    let mut r = 1usize;
    while r < 4096 {
        t[r] = f32_to_bf16_rne(fast_ln(r as f32 + 1.0) * 0.1);
        r += 1;
    }
    t
};

const INV_COUNT_LUT: [f32; 65] = {
    let mut t = [0.0_f32; 65];
    let mut c = 1usize;
    while c <= 64 {
        t[c] = 1.0 / (c as f32);
        c += 1;
    }
    t
};

/// Direct bf16 bloon histogram writer: integer accumulators + compile-time bf16 LUTs,
/// skipping float conversions on empty buckets and zero camo/regrow/MOAB channels!
/// Const-generic `FILTER` (`FILTER_ALL` / `FILTER_AI_ONLY` / `FILTER_SENT_ONLY`) compiles with zero overhead.
#[inline]
fn write_player_bloon_hist_bf16_filtered<const FILTER: u8>(
    state: &MatchState,
    player_idx: usize,
    out: &mut [u16],
) {
    let p = &state.players[player_idx];
    if p.bloons.is_empty() {
        out[..BLOON_HIST_DIM].fill(0);
        return;
    }

    let cfg = &state.config;
    let inv_ai_len = 1.0 / state.map.ai_path.total_length.max(1.0);
    let inv_sent_len = if state.map.same_paths {
        inv_ai_len
    } else {
        1.0 / state.map.sent_path.total_length.max(1.0)
    };
    let same_paths = state.map.same_paths;
    let single_lane = state.map.single_lane;
    let rbe_lut = &cfg.bloons.rbe;
    let is_moab_lut = &cfg.bloons.is_moab;

    let mut rbe = [0u32; TRACK_BUCKETS];
    let mut counts = [0u16; TRACK_BUCKETS];
    let mut max_kind1 = [0u8; TRACK_BUCKETS];
    let mut camo_cnt = [0u16; TRACK_BUCKETS];
    let mut regrow_cnt = [0u16; TRACK_BUCKETS];
    let mut moab_hp = [0.0_f32; TRACK_BUCKETS];

    if single_lane && (same_paths || FILTER != FILTER_ALL) {
        let fixed_inv_len = if FILTER == FILTER_SENT_ONLY { inv_sent_len } else { inv_ai_len };
        for b in &p.bloons {
            if FILTER == FILTER_AI_ONLY && b.is_sent {
                continue;
            }
            if FILTER == FILTER_SENT_ONLY && !b.is_sent {
                continue;
            }
            let frac = (b.dist * fixed_inv_len).clamp(0.0, 0.9999);
            let idx = (frac * TRACK_BUCKETS as f32) as usize;
            let k = b.kind as usize;
            unsafe {
                *rbe.get_unchecked_mut(idx) += *rbe_lut.get_unchecked(k) as u32;
                *counts.get_unchecked_mut(idx) += 1;
                let k1 = (k + 1) as u8;
                let mk = max_kind1.get_unchecked_mut(idx);
                if k1 > *mk {
                    *mk = k1;
                }
                *camo_cnt.get_unchecked_mut(idx) += b.camo as u16;
                *regrow_cnt.get_unchecked_mut(idx) += b.regrow as u16;
                if *is_moab_lut.get_unchecked(k) {
                    *moab_hp.get_unchecked_mut(idx) += b.hp as f32 * (1.0 / 4000.0);
                }
            }
        }
    } else if single_lane {
        for b in &p.bloons {
            let inv_len = if !b.is_sent { inv_ai_len } else { inv_sent_len };
            let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
            let idx = (frac * TRACK_BUCKETS as f32) as usize;
            let k = b.kind as usize;
            unsafe {
                *rbe.get_unchecked_mut(idx) += *rbe_lut.get_unchecked(k) as u32;
                *counts.get_unchecked_mut(idx) += 1;
                let k1 = (k + 1) as u8;
                let mk = max_kind1.get_unchecked_mut(idx);
                if k1 > *mk {
                    *mk = k1;
                }
                *camo_cnt.get_unchecked_mut(idx) += b.camo as u16;
                *regrow_cnt.get_unchecked_mut(idx) += b.regrow as u16;
                if *is_moab_lut.get_unchecked(k) {
                    *moab_hp.get_unchecked_mut(idx) += b.hp as f32 * (1.0 / 4000.0);
                }
            }
        }
    } else {
        let n_ai = state.map.ai_paths.len();
        let n_sent = state.map.sent_paths.len();
        if n_ai <= 4 && n_sent <= 4 {
            let mut inv_ai_lanes = [inv_ai_len; 4];
            for (i, path) in state.map.ai_paths.iter().enumerate() {
                inv_ai_lanes[i] = 1.0 / path.total_length.max(1.0);
            }
            let mut inv_sent_lanes = inv_ai_lanes;
            if !same_paths {
                for (i, path) in state.map.sent_paths.iter().enumerate() {
                    inv_sent_lanes[i] = 1.0 / path.total_length.max(1.0);
                }
            }
            for b in &p.bloons {
                if FILTER == FILTER_AI_ONLY && b.is_sent {
                    continue;
                }
                if FILTER == FILTER_SENT_ONLY && !b.is_sent {
                    continue;
                }
                let inv_len = if FILTER == FILTER_AI_ONLY || same_paths || !b.is_sent {
                    let li = b.lane_idx as usize;
                    let idx = if li < n_ai { li } else { li % n_ai };
                    unsafe { *inv_ai_lanes.get_unchecked(idx) }
                } else {
                    let li = b.lane_idx as usize;
                    let idx = if li < n_sent { li } else { li % n_sent };
                    unsafe { *inv_sent_lanes.get_unchecked(idx) }
                };
                let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
                let idx = (frac * TRACK_BUCKETS as f32) as usize;
                let k = b.kind as usize;
                unsafe {
                    *rbe.get_unchecked_mut(idx) += *rbe_lut.get_unchecked(k) as u32;
                    *counts.get_unchecked_mut(idx) += 1;
                    let k1 = (k + 1) as u8;
                    let mk = max_kind1.get_unchecked_mut(idx);
                    if k1 > *mk {
                        *mk = k1;
                    }
                    *camo_cnt.get_unchecked_mut(idx) += b.camo as u16;
                    *regrow_cnt.get_unchecked_mut(idx) += b.regrow as u16;
                    if *is_moab_lut.get_unchecked(k) {
                        *moab_hp.get_unchecked_mut(idx) += b.hp as f32 * (1.0 / 4000.0);
                    }
                }
            }
        } else {
            for b in &p.bloons {
                if FILTER == FILTER_AI_ONLY && b.is_sent {
                    continue;
                }
                if FILTER == FILTER_SENT_ONLY && !b.is_sent {
                    continue;
                }
                let inv_len =
                    1.0 / state.map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0);
                let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
                let idx = (frac * TRACK_BUCKETS as f32) as usize;
                let k = b.kind as usize;
                unsafe {
                    *rbe.get_unchecked_mut(idx) += *rbe_lut.get_unchecked(k) as u32;
                    *counts.get_unchecked_mut(idx) += 1;
                    let k1 = (k + 1) as u8;
                    let mk = max_kind1.get_unchecked_mut(idx);
                    if k1 > *mk {
                        *mk = k1;
                    }
                    *camo_cnt.get_unchecked_mut(idx) += b.camo as u16;
                    *regrow_cnt.get_unchecked_mut(idx) += b.regrow as u16;
                    if *is_moab_lut.get_unchecked(k) {
                        *moab_hp.get_unchecked_mut(idx) += b.hp as f32 * (1.0 / 4000.0);
                    }
                }
            }
        }
    }

    for idx in 0..TRACK_BUCKETS {
        let base = idx * BUCKET_FEAT_DIM;
        let c = counts[idx] as usize;
        if c == 0 {
            out[base] = 0;
            out[base + 1] = 0;
            out[base + 2] = 0;
            out[base + 3] = 0;
            out[base + 4] = 0;
            out[base + 5] = 0;
        } else {
            let r = rbe[idx] as usize;
            out[base] = if r < BF16_RBE_NORM_LUT.len() {
                BF16_RBE_NORM_LUT[r]
            } else {
                f32_to_bf16_rne(fast_ln(r as f32 + 1.0) * 0.1)
            };
            out[base + 1] = if c < BF16_COUNT_NORM_LUT.len() {
                BF16_COUNT_NORM_LUT[c]
            } else {
                f32_to_bf16_rne(fast_ln(c as f32 + 1.0) * 0.2)
            };
            out[base + 2] = BF16_LAYER_NORM_LUT[max_kind1[idx] as usize];
            let cc = camo_cnt[idx];
            let rc = regrow_cnt[idx];
            if (cc | rc) == 0 {
                out[base + 3] = 0;
                out[base + 4] = 0;
            } else {
                let inv_c = if c < INV_COUNT_LUT.len() {
                    INV_COUNT_LUT[c]
                } else {
                    1.0 / (c as f32)
                };
                out[base + 3] = if cc == 0 { 0 } else { f32_to_bf16_rne(cc as f32 * inv_c) };
                out[base + 4] = if rc == 0 { 0 } else { f32_to_bf16_rne(rc as f32 * inv_c) };
            }
            let mh = moab_hp[idx];
            out[base + 5] = if mh == 0.0 {
                0
            } else {
                f32_to_bf16_rne(mh.clamp(0.0, 5.0))
            };
        }
    }
}

#[inline]
fn write_player_bloon_hist_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    write_player_bloon_hist_bf16_filtered::<FILTER_ALL>(state, player_idx, out);
}

#[inline]
pub fn write_player_bloon_hist_bf16_with_filter(
    state: &MatchState,
    player_idx: usize,
    filter: BloonHistFilter,
    out: &mut [u16],
) {
    match filter {
        BloonHistFilter::All => write_player_bloon_hist_bf16_filtered::<FILTER_ALL>(state, player_idx, out),
        BloonHistFilter::AiOnly => write_player_bloon_hist_bf16_filtered::<FILTER_AI_ONLY>(state, player_idx, out),
        BloonHistFilter::SentOnly => write_player_bloon_hist_bf16_filtered::<FILTER_SENT_ONLY>(state, player_idx, out),
    }
}

/// Derives P1's 28 bf16 global scalars directly from P0's already-encoded bf16 globals,
/// avoiding redundant `fast_ln` and shared match-scalar conversions!
#[inline]
pub fn extract_global_scalars_p1_from_p0_bf16(
    state: &MatchState,
    g0: &[u16],
    out1: &mut [u16],
) {
    debug_assert!(g0.len() >= GLOBAL_FEAT_DIM && out1.len() >= GLOBAL_FEAT_DIM);
    let p1 = &state.players[1];
    let cfg = &state.config;
    // Shared match scalars 0..7 are identical for both players
    out1[0..7].copy_from_slice(&g0[0..7]);
    // P1 own economy/boosts <- P0's opp slots (16..23) + P1-only cooldowns
    out1[7] = g0[16];  // p1.cash
    out1[8] = g0[17];  // p1.eco
    out1[9] = g0[18];  // p1.lives
    out1[10] = g0[19]; // p1.tower_boosts_left
    out1[11] = g0[20]; // p1.tower_boost_active
    out1[12] = f32_to_bf16_rne(
        (p1.tower_boost_cooldown_s / cfg.towers.boosts.tower_boost_cooldown_s).clamp(0.0, 1.0),
    );
    out1[13] = g0[21]; // p1.bloon_boosts_left
    out1[14] = g0[22]; // p1.bloon_boost_active
    out1[15] = f32_to_bf16_rne(
        (p1.bloon_boost_cooldown_s / cfg.towers.boosts.bloon_boost_cooldown_s).clamp(0.0, 1.0),
    );
    // P1 opponent (P0) visible state <- P0's own slots
    out1[16] = g0[7];  // p0.cash
    out1[17] = g0[8];  // p0.eco
    out1[18] = g0[9];  // p0.lives
    out1[19] = g0[10]; // p0.tower_boosts_left
    out1[20] = g0[11]; // p0.tower_boost_active
    out1[21] = g0[13]; // p0.bloon_boosts_left
    out1[22] = g0[14]; // p0.bloon_boost_active
    out1[23] = g0[24]; // p1.towers.len
    out1[24] = g0[23]; // p0.towers.len
    out1[25] = g0[27]; // p1.spikes_left
    let active_spike_pierce: f32 = p1.spike_piles.iter().map(|s| s.pierce_left as f32).sum();
    out1[26] = f32_to_bf16_rne((active_spike_pierce * (1.0 / 60.0)).clamp(0.0, 1.0));
    out1[27] = g0[25]; // p0.spikes_left
}

/// Zero-allocation canonical observation writer directly into bf16 (`u16`) output slice.
/// Avoids zero-initializing or converting empty tower slots and empty bloon histograms!
pub fn extract_observation_into_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= OBS_DIM);
    let opp_idx = 1 - player_idx;

    // 1. Global scalars (28, padded to 32 for 2 full AVX-512 vectors with zero scalar tail)
    let mut g_tmp = [0.0_f32; 32];
    write_global_scalars(state, player_idx, &mut g_tmp);
    let mut g_bf = [0u16; 32];
    f32_slice_to_bf16(&g_tmp, &mut g_bf);
    out[0..GLOBAL_FEAT_DIM].copy_from_slice(&g_bf[0..GLOBAL_FEAT_DIM]);

    // 2. Bloon histograms (96 + 96) — write directly to bf16, skipping empty buckets!
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;

    write_player_bloon_hist_bf16(state, player_idx, &mut out[b0_start..b1_start]);
    write_player_bloon_hist_bf16(state, opp_idx, &mut out[b1_start..t0_start]);

    // 3. Tower encodings (288 + 288) — convert ONLY active towers, zero-fill unused slots directly in u16!
    write_player_towers_bf16(state, player_idx, &mut out[t0_start..t1_start]);
    write_player_towers_bf16(state, opp_idx, &mut out[t1_start..OBS_DIM]);
}

/// Same as `extract_observation_into_bf16`, with per-player tower caching mode:
/// - `0`: full rewrite of all 24 tower slots
/// - `1`: unchanged & non-dynamic — skip completely (0 writes!)
/// - `2`: unchanged tower list, dynamic only — update only `(ability_ready, smfc_active, bank_norm)` on active slots!
#[inline]
pub fn extract_observation_into_bf16_cached(
    state: &MatchState,
    out: &mut [u16],
    mode_p0: u8,
    mode_p1: u8,
) -> (bool, bool) {
    debug_assert!(out.len() >= OBS_DIM);

    // 1. Global scalars (28, padded to 32 for 2 full AVX-512 vectors with zero scalar tail)
    let mut g_tmp = [0.0_f32; 32];
    write_global_scalars(state, 0, &mut g_tmp);
    let mut g_bf = [0u16; 32];
    f32_slice_to_bf16(&g_tmp, &mut g_bf);
    out[0..GLOBAL_FEAT_DIM].copy_from_slice(&g_bf[0..GLOBAL_FEAT_DIM]);

    // 2. Bloon histograms (96 + 96)
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;

    write_player_bloon_hist_bf16(state, 0, &mut out[b0_start..b1_start]);
    write_player_bloon_hist_bf16(state, 1, &mut out[b1_start..t0_start]);

    // 3. Tower encodings (288 + 288)
    let dyn0 = match mode_p0 {
        1 => false,
        2 => update_player_towers_dynamic_bf16(state, 0, &mut out[t0_start..t1_start]),
        _ => write_player_towers_bf16(state, 0, &mut out[t0_start..t1_start]),
    };
    let dyn1 = match mode_p1 {
        1 => false,
        2 => update_player_towers_dynamic_bf16(state, 1, &mut out[t1_start..OBS_DIM]),
        _ => write_player_towers_bf16(state, 1, &mut out[t1_start..OBS_DIM]),
    };
    (dyn0, dyn1)
}

#[inline]
fn update_player_towers_dynamic_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) -> bool {
    const BF16_ONE: u16 = 0x3F80;
    const BF16_ZERO: u16 = 0x0000;
    const BF16_ACE_PATH: [u16; 4] = [0x0000, 0x3F00, 0x3F80, 0x3FC0]; // 0.0, 0.5, 1.0, 1.5
    let p = &state.players[player_idx];
    if p.towers.is_empty() {
        return false;
    }
    let cfg = &state.config;
    let inv_w = 1.0 / state.map.width;
    let inv_h = 1.0 / state.map.height;
    let mut any_dynamic = false;
    for slot in 0..MAX_OBS_TOWERS {
        let raw = p.slot_to_vec_idx[slot];
        if raw == u8::MAX || (raw as usize) >= p.towers.len() {
            continue;
        }
        let t = &p.towers[raw as usize];
        let base = slot * TOWER_FEAT_DIM;
        let has_ab = t.has_activated_ability();
        let is_bk = t.is_bank();
        let smfc_on = t.smfc_remaining_s > 0.0;
        let is_ace = t.kind == TowerKind::MonkeyAce;
        if has_ab || is_bk || smfc_on || is_ace {
            any_dynamic = true;
        }
        out[base + 8] = if has_ab && t.ability_cooldown <= 0.0 { BF16_ONE } else { BF16_ZERO };
        if is_ace {
            out[base + 9] = f32_to_bf16_rne((t.plane_x * inv_w).clamp(-0.5, 1.5));
            out[base + 10] = f32_to_bf16_rne((t.plane_y * inv_h).clamp(-0.5, 1.5));
            out[base + 11] = BF16_ACE_PATH[(t.flight_path as usize).min(3)];
        } else {
            out[base + 9] = if smfc_on { BF16_ONE } else { BF16_ZERO };
            out[base + 10] = if is_bk {
                f32_to_bf16_rne((t.bank_balance / t.bank_capacity(&cfg.towers).max(1.0)).clamp(0.0, 1.0))
            } else {
                BF16_ZERO
            };
        }
    }
    any_dynamic
}

#[inline]
fn write_single_tower_bf16(
    t: &crate::tower::Tower,
    cfg: &crate::config::GameConfig,
    inv_w: f32,
    inv_h: f32,
    out: &mut [u16],
    base: usize,
) -> bool {
    const BF16_ONE: u16 = 0x3F80;
    const BF16_ZERO: u16 = 0x0000;
    const BF16_TIER: [u16; 5] = [0x0000, 0x3E80, 0x3F00, 0x3F40, 0x3F80];
    const BF16_TARGET: [u16; 4] = [0x0000, 0x3EAB, 0x3F2B, 0x3F80];
    const BF16_ACE_PATH: [u16; 4] = [0x0000, 0x3F00, 0x3F80, 0x3FC0];

    let (k0, k1, k2) = match t.kind {
        TowerKind::DartMonkey => (BF16_ONE, BF16_ZERO, BF16_ZERO),
        TowerKind::BananaFarm => (BF16_ZERO, BF16_ONE, BF16_ZERO),
        TowerKind::MonkeyAce => (BF16_ZERO, BF16_ZERO, BF16_ONE),
        _ => (BF16_ZERO, BF16_ZERO, BF16_ZERO),
    };
    let has_ab = t.has_activated_ability();
    let is_bk = t.is_bank();
    let smfc_on = t.smfc_remaining_s > 0.0;
    let is_ace = t.kind == TowerKind::MonkeyAce;
    let is_dyn = has_ab || is_bk || smfc_on || is_ace;
    let ability_ready = if has_ab && t.ability_cooldown <= 0.0 {
        BF16_ONE
    } else {
        BF16_ZERO
    };
    let bank_norm = if is_bk {
        f32_to_bf16_rne((t.bank_balance / t.bank_capacity(&cfg.towers).max(1.0)).clamp(0.0, 1.0))
    } else {
        BF16_ZERO
    };
    out[base] = BF16_ONE;
    out[base + 1] = k0;
    out[base + 2] = k1;
    out[base + 3] = k2;
    out[base + 4] = f32_to_bf16_rne(t.x * inv_w);
    out[base + 5] = f32_to_bf16_rne(t.y * inv_h);
    out[base + 6] = BF16_TIER[(t.path1 as usize).min(4)];
    out[base + 7] = BF16_TIER[(t.path2 as usize).min(4)];
    out[base + 8] = ability_ready;
    if is_ace {
        out[base + 9] = f32_to_bf16_rne((t.plane_x * inv_w).clamp(-0.5, 1.5));
        out[base + 10] = f32_to_bf16_rne((t.plane_y * inv_h).clamp(-0.5, 1.5));
        out[base + 11] = BF16_ACE_PATH[(t.flight_path as usize).min(3)];
    } else {
        out[base + 9] = if smfc_on { BF16_ONE } else { BF16_ZERO };
        out[base + 10] = bank_norm;
        out[base + 11] = BF16_TARGET[(t.target_mode as usize).min(3)];
    }
    is_dyn
}

#[inline]
fn write_player_towers_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) -> bool {
    let p = &state.players[player_idx];
    if p.towers.is_empty() {
        out[..PLAYER_TOWERS_DIM].fill(0);
        return false;
    }
    let cfg = &state.config;
    let inv_w = 1.0 / state.map.width;
    let inv_h = 1.0 / state.map.height;

    let mut any_dynamic = false;
    for slot in 0..MAX_OBS_TOWERS {
        let base = slot * TOWER_FEAT_DIM;
        let raw = p.slot_to_vec_idx[slot];
        if raw != u8::MAX && (raw as usize) < p.towers.len() {
            any_dynamic |= write_single_tower_bf16(&p.towers[raw as usize], cfg, inv_w, inv_h, out, base);
        } else {
            out[base..base + TOWER_FEAT_DIM].fill(0);
        }
    }
    any_dynamic
}

/// Extracts ONLY the 28 global scalar features for `player_idx` directly into bf16 (`u16`).
#[inline]
pub fn extract_global_scalars_into_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= GLOBAL_FEAT_DIM);
    let mut tmp = [0.0_f32; GLOBAL_FEAT_DIM];
    write_global_scalars(state, player_idx, &mut tmp);
    f32_slice_to_bf16(&tmp, &mut out[..GLOBAL_FEAT_DIM]);
}

/// Extracts BOTH players' canonical observations into bf16 (`u16`) slices in one pass.
pub fn extract_observations_both_into_bf16(
    state: &MatchState,
    out0: &mut [u16],
    out1: &mut [u16],
) {
    debug_assert!(out0.len() >= OBS_DIM && out1.len() >= OBS_DIM);
    extract_observation_into_bf16(state, 0, out0);
    extract_global_scalars_p1_from_p0_bf16(state, &out0[..GLOBAL_FEAT_DIM], &mut out1[..GLOBAL_FEAT_DIM]);
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;
    out1[b0_start..b1_start].copy_from_slice(&out0[b1_start..t0_start]);
    out1[b1_start..t0_start].copy_from_slice(&out0[b0_start..b1_start]);
    out1[t0_start..t1_start].copy_from_slice(&out0[t1_start..OBS_DIM]);
    out1[t1_start..OBS_DIM].copy_from_slice(&out0[t0_start..t1_start]);
}

/// Extracts a normalized, canonical left-side observation vector for `player_idx` (0 or 1).
/// Both players always perceive the active map in the exact same coordinate frame (left half [0..480] x [0..640]),
/// giving free 2x sample efficiency during self-play RL.
pub fn extract_observation(state: &MatchState, player_idx: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; OBS_DIM];
    extract_observation_into(state, player_idx, &mut out);
    out
}

#[inline]
fn write_v3_tail(state: &MatchState, player_idx: usize, zones: &TacticalZones, out: &mut [f32]) {
    debug_assert!(out.len() >= V3_MAP_SCALAR_DIM + V3_ZONES_DIM);
    let map = &state.map;
    let red_spd = map.effective_red_speed(state.config.bloons.red_speed_px_per_s).max(1.0);
    out[0] = (map.ai_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
    out[1] = (map.sent_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
    out[2] = (map.num_ai_lanes() as f32 * 0.25).clamp(0.0, 2.0);
    out[3] = map.water_frac.clamp(0.0, 1.0);
    out[4] = (zones.max_farm_slots as f32 * (1.0 / 16.0)).clamp(0.0, 1.0);
    out[5] = if map.same_paths { 1.0 } else { 0.0 };

    let p = &state.players[player_idx];
    let tcfg = &state.config.towers;
    let dart_r = tcfg.dart_monkey.footprint_radius;
    let ace_r = tcfg.monkey_ace.footprint_radius;

    let z_out = &mut out[V3_MAP_SCALAR_DIM..V3_MAP_SCALAR_DIM + V3_ZONES_DIM];
    for zi in 0..NUM_DART_ZONES {
        let base = zi * V3_ZONE_FEAT_DIM;
        let feats = zones.zone_feats[zi];
        z_out[base..base + V3_ZONE_FEAT_DIM].copy_from_slice(&feats);
        if zones.dart_valid[zi] {
            let [zx, zy] = zones.dart_zones[zi];
            let mut occ = 0.0_f32;
            for other in &p.towers {
                let min_d = dart_r + other.my_footprint(tcfg);
                let dx = zx - other.x;
                let dy = zy - other.y;
                if dx * dx + dy * dy < min_d * min_d {
                    occ = 1.0;
                    break;
                }
            }
            z_out[base + 9] = occ;
        }
    }
    for ai in 0..NUM_ACE_ZONES {
        let zi = NUM_DART_ZONES + ai;
        let base = zi * V3_ZONE_FEAT_DIM;
        let feats = zones.zone_feats[zi];
        z_out[base..base + V3_ZONE_FEAT_DIM].copy_from_slice(&feats);
        if zones.ace_valid[ai] {
            let [zx, zy] = zones.ace_zones[ai];
            let mut occ = 0.0_f32;
            for other in &p.towers {
                let min_d = ace_r + other.my_footprint(tcfg);
                let dx = zx - other.x;
                let dy = zy - other.y;
                if dx * dx + dy * dy < min_d * min_d {
                    occ = 1.0;
                    break;
                }
            }
            z_out[base + 9] = occ;
        }
    }
}

/// Zero-allocation v3 observation writer (`1002` f32s: v2 796 + 6 map scalars + 20x10 zone descriptors).
pub fn extract_observation_v3_into(
    state: &MatchState,
    player_idx: usize,
    zones: &TacticalZones,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= V3_OBS_DIM);
    extract_observation_into(state, player_idx, &mut out[..OBS_DIM]);
    write_v3_tail(state, player_idx, zones, &mut out[OBS_DIM..V3_OBS_DIM]);
}

/// Zero-allocation v3 observation writer directly into bf16 (`u16`) slice (`1002` dims).
pub fn extract_observation_v3_into_bf16(
    state: &MatchState,
    player_idx: usize,
    zones: &TacticalZones,
    out: &mut [u16],
) {
    debug_assert!(out.len() >= V3_OBS_DIM);
    extract_observation_into_bf16(state, player_idx, &mut out[..OBS_DIM]);
    let mut tail = [0.0_f32; V3_MAP_SCALAR_DIM + V3_ZONES_DIM];
    write_v3_tail(state, player_idx, zones, &mut tail);
    f32_slice_to_bf16(&tail, &mut out[OBS_DIM..V3_OBS_DIM]);
}

/// Extracts BOTH players' v3 observations directly into bf16 (`u16`) slices in one pass.
pub fn extract_observations_v3_both_into_bf16(
    state: &MatchState,
    zones: &TacticalZones,
    out0: &mut [u16],
    out1: &mut [u16],
) {
    debug_assert!(out0.len() >= V3_OBS_DIM && out1.len() >= V3_OBS_DIM);
    extract_observations_both_into_bf16(state, &mut out0[..OBS_DIM], &mut out1[..OBS_DIM]);
    let mut tail0 = [0.0_f32; V3_MAP_SCALAR_DIM + V3_ZONES_DIM];
    write_v3_tail(state, 0, zones, &mut tail0);
    f32_slice_to_bf16(&tail0, &mut out0[OBS_DIM..V3_OBS_DIM]);
    let mut tail1 = [0.0_f32; V3_MAP_SCALAR_DIM + V3_ZONES_DIM];
    write_v3_tail(state, 1, zones, &mut tail1);
    f32_slice_to_bf16(&tail1, &mut out1[OBS_DIM..V3_OBS_DIM]);
}

pub fn extract_observation_v3(state: &MatchState, player_idx: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; V3_OBS_DIM];
    extract_observation_v3_into(state, player_idx, &state.map.tactical_zones, &mut out);
    out
}

#[inline]
fn write_map_scalars(state: &MatchState, zones: &TacticalZones, out: &mut [f32]) {
    debug_assert!(out.len() >= V3_MAP_SCALAR_DIM);
    let map = &state.map;
    let red_spd = map.effective_red_speed(state.config.bloons.red_speed_px_per_s).max(1.0);
    out[0] = (map.ai_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
    out[1] = (map.sent_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);
    out[2] = (map.num_ai_lanes() as f32 * 0.25).clamp(0.0, 2.0);
    out[3] = map.water_frac.clamp(0.0, 1.0);
    out[4] = (zones.max_farm_slots as f32 * (1.0 / 16.0)).clamp(0.0, 1.0);
    out[5] = if map.same_paths { 1.0 } else { 0.0 };
}

/// Zero-allocation legacy v4 base observation writer (`994` f32s):
/// AI-only bloons in `28..220`, towers in `220..796`, 6 map scalars in `796..802`, Sent-only bloons in `802..994`.
pub fn extract_observation_v4_base_into(
    state: &MatchState,
    player_idx: usize,
    zones: &TacticalZones,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= V4_BASE_OBS_DIM);
    let opp_idx = 1 - player_idx;
    let b0 = GLOBAL_FEAT_DIM;
    let b1 = b0 + BLOON_HIST_DIM;
    let t0 = b1 + BLOON_HIST_DIM;
    let t1 = t0 + PLAYER_TOWERS_DIM;
    let s0 = V4_SENT_HIST_OFFSET;
    let s1 = s0 + BLOON_HIST_DIM;

    write_global_scalars(state, player_idx, &mut out[0..GLOBAL_FEAT_DIM]);
    write_player_bloon_hist_filtered::<FILTER_AI_ONLY>(state, player_idx, &mut out[b0..b1]);
    write_player_bloon_hist_filtered::<FILTER_AI_ONLY>(state, opp_idx, &mut out[b1..t0]);
    write_player_towers(state, player_idx, &mut out[t0..t1]);
    write_player_towers(state, opp_idx, &mut out[t1..OBS_DIM]);
    write_map_scalars(state, zones, &mut out[OBS_DIM..V4_SENT_HIST_OFFSET]);
    write_player_bloon_hist_filtered::<FILTER_SENT_ONLY>(state, player_idx, &mut out[s0..s1]);
    write_player_bloon_hist_filtered::<FILTER_SENT_ONLY>(state, opp_idx, &mut out[s1..V4_BASE_OBS_DIM]);
}

/// Zero-allocation v4 Spatial observation writer (`1066` f32s = 994 legacy V4 base + 64 `lead_frac` + 8 econ scalars).
pub fn extract_observation_v4_into(
    state: &MatchState,
    player_idx: usize,
    zones: &TacticalZones,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= V4_OBS_DIM);
    extract_observation_v4_base_into(state, player_idx, zones, &mut out[..V4_BASE_OBS_DIM]);
    write_extra_obs_tail(state, player_idx, &mut out[V4_BASE_OBS_DIM..V4_OBS_DIM]);
}

/// Zero-allocation v4 Spatial observation writer directly into bf16 (`u16`) slice (`1066` dims).
pub fn extract_observation_v4_into_bf16(
    state: &MatchState,
    player_idx: usize,
    zones: &TacticalZones,
    out: &mut [u16],
) {
    debug_assert!(out.len() >= V4_OBS_DIM);
    let opp_idx = 1 - player_idx;
    let b0 = GLOBAL_FEAT_DIM;
    let b1 = b0 + BLOON_HIST_DIM;
    let t0 = b1 + BLOON_HIST_DIM;
    let t1 = t0 + PLAYER_TOWERS_DIM;
    let s0 = V4_SENT_HIST_OFFSET;
    let s1 = s0 + BLOON_HIST_DIM;

    let mut g_tmp = [0.0_f32; 32];
    write_global_scalars(state, player_idx, &mut g_tmp);
    let mut g_bf = [0u16; 32];
    f32_slice_to_bf16(&g_tmp, &mut g_bf);
    out[0..GLOBAL_FEAT_DIM].copy_from_slice(&g_bf[0..GLOBAL_FEAT_DIM]);

    write_player_bloon_hist_bf16_filtered::<FILTER_AI_ONLY>(state, player_idx, &mut out[b0..b1]);
    write_player_bloon_hist_bf16_filtered::<FILTER_AI_ONLY>(state, opp_idx, &mut out[b1..t0]);
    write_player_towers_bf16(state, player_idx, &mut out[t0..t1]);
    write_player_towers_bf16(state, opp_idx, &mut out[t1..OBS_DIM]);

    let mut m_tmp = [0.0_f32; V3_MAP_SCALAR_DIM];
    write_map_scalars(state, zones, &mut m_tmp);
    f32_slice_to_bf16(&m_tmp, &mut out[OBS_DIM..V4_SENT_HIST_OFFSET]);

    write_player_bloon_hist_bf16_filtered::<FILTER_SENT_ONLY>(state, player_idx, &mut out[s0..s1]);
    write_player_bloon_hist_bf16_filtered::<FILTER_SENT_ONLY>(state, opp_idx, &mut out[s1..V4_BASE_OBS_DIM]);

    write_extra_obs_tail_bf16(state, player_idx, &mut out[V4_BASE_OBS_DIM..V4_OBS_DIM]);
}

/// Fast P0 v4 base bf16 writer (`[0..994)`) with per-player tower caching (leaves `[796..802)` for caller's
/// pre-encoded map scalars): writes globals `0..28`, AI-only hists `28..220`, cached towers `220..796`,
/// and Sent-only hists `802..994`.
#[inline]
pub fn extract_observation_v4_base_into_bf16_cached(
    state: &MatchState,
    out: &mut [u16],
    mode_p0: u8,
    mode_p1: u8,
) -> (bool, bool) {
    debug_assert!(out.len() >= V4_BASE_OBS_DIM);

    let mut g_tmp = [0.0_f32; 32];
    write_global_scalars(state, 0, &mut g_tmp);
    let mut g_bf = [0u16; 32];
    f32_slice_to_bf16(&g_tmp, &mut g_bf);
    out[0..GLOBAL_FEAT_DIM].copy_from_slice(&g_bf[0..GLOBAL_FEAT_DIM]);

    let b0 = GLOBAL_FEAT_DIM;
    let b1 = b0 + BLOON_HIST_DIM;
    let t0 = b1 + BLOON_HIST_DIM;
    let t1 = t0 + PLAYER_TOWERS_DIM;
    let s0 = V4_SENT_HIST_OFFSET;
    let s1 = s0 + BLOON_HIST_DIM;

    write_player_bloon_hist_bf16_filtered::<FILTER_AI_ONLY>(state, 0, &mut out[b0..b1]);
    write_player_bloon_hist_bf16_filtered::<FILTER_AI_ONLY>(state, 1, &mut out[b1..t0]);

    let dyn0 = match mode_p0 {
        1 => false,
        2 => update_player_towers_dynamic_bf16(state, 0, &mut out[t0..t1]),
        _ => write_player_towers_bf16(state, 0, &mut out[t0..t1]),
    };
    let dyn1 = match mode_p1 {
        1 => false,
        2 => update_player_towers_dynamic_bf16(state, 1, &mut out[t1..OBS_DIM]),
        _ => write_player_towers_bf16(state, 1, &mut out[t1..OBS_DIM]),
    };

    write_player_bloon_hist_bf16_filtered::<FILTER_SENT_ONLY>(state, 0, &mut out[s0..s1]);
    write_player_bloon_hist_bf16_filtered::<FILTER_SENT_ONLY>(state, 1, &mut out[s1..V4_BASE_OBS_DIM]);

    (dyn0, dyn1)
}

/// Fast P0 full v4 bf16 writer (`1066` dims) with per-player tower caching (leaves `[796..802)` for caller's
/// pre-encoded map scalars): writes `[0..994)` base + `[994..1066)` screen-legal extra tail.
#[inline]
pub fn extract_observation_v4_into_bf16_cached(
    state: &MatchState,
    out: &mut [u16],
    mode_p0: u8,
    mode_p1: u8,
) -> (bool, bool) {
    debug_assert!(out.len() >= V4_OBS_DIM);
    let dyn_pair = extract_observation_v4_base_into_bf16_cached(state, &mut out[..V4_BASE_OBS_DIM], mode_p0, mode_p1);
    write_extra_obs_tail_bf16(state, 0, &mut out[V4_BASE_OBS_DIM..V4_OBS_DIM]);
    dyn_pair
}

pub fn extract_observation_v4(state: &MatchState, player_idx: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; V4_OBS_DIM];
    extract_observation_v4_into(state, player_idx, &state.map.tactical_zones, &mut out);
    out
}

/// Writes 32 per-bucket `lead_frac` floats for `player_idx` in a single pass over `p.bloons`:
///   - `out[0..16)`  : AI-only track `lead_frac` (fraction of AI bloons in bucket that are `BloonKind::Lead`)
///   - `out[16..32)` : Sent-only track `lead_frac` (fraction of Sent bloons in bucket that are `BloonKind::Lead`)
#[inline]
pub fn write_player_lead_frac_pair(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= 2 * TRACK_BUCKETS);
    let p = &state.players[player_idx];
    if p.bloons.is_empty() {
        out[..2 * TRACK_BUCKETS].fill(0.0);
        return;
    }

    let inv_ai_len = 1.0 / state.map.ai_path.total_length.max(1.0);
    let inv_sent_len = if state.map.same_paths {
        inv_ai_len
    } else {
        1.0 / state.map.sent_path.total_length.max(1.0)
    };
    let same_paths = state.map.same_paths;
    let single_lane = state.map.single_lane;

    let mut ai_cnt = [0u32; TRACK_BUCKETS];
    let mut ai_lead = [0u32; TRACK_BUCKETS];
    let mut sent_cnt = [0u32; TRACK_BUCKETS];
    let mut sent_lead = [0u32; TRACK_BUCKETS];

    for b in &p.bloons {
        let inv_len = if single_lane {
            if same_paths || !b.is_sent {
                inv_ai_len
            } else {
                inv_sent_len
            }
        } else {
            1.0 / state.map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0)
        };
        let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
        let idx = (frac * TRACK_BUCKETS as f32) as usize;
        let is_lead = (b.kind == BloonKind::Lead) as u32;
        if b.is_sent {
            sent_cnt[idx] += 1;
            sent_lead[idx] += is_lead;
        } else {
            ai_cnt[idx] += 1;
            ai_lead[idx] += is_lead;
        }
    }

    for idx in 0..TRACK_BUCKETS {
        let ac = ai_cnt[idx] as usize;
        let al = ai_lead[idx];
        out[idx] = if al == 0 {
            0.0
        } else {
            let inv_c = if ac < INV_COUNT_LUT.len() {
                INV_COUNT_LUT[ac]
            } else {
                1.0 / (ac as f32)
            };
            (al as f32) * inv_c
        };

        let sc = sent_cnt[idx] as usize;
        let sl = sent_lead[idx];
        out[TRACK_BUCKETS + idx] = if sl == 0 {
            0.0
        } else {
            let inv_c = if sc < INV_COUNT_LUT.len() {
                INV_COUNT_LUT[sc]
            } else {
                1.0 / (sc as f32)
            };
            (sl as f32) * inv_c
        };
    }
}

/// Direct bf16 version of `write_player_lead_frac_pair` (bit-exact with `f32_slice_to_bf16`).
#[inline]
pub fn write_player_lead_frac_pair_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= 2 * TRACK_BUCKETS);
    let p = &state.players[player_idx];
    if p.bloons.is_empty() {
        out[..2 * TRACK_BUCKETS].fill(0);
        return;
    }

    let inv_ai_len = 1.0 / state.map.ai_path.total_length.max(1.0);
    let inv_sent_len = if state.map.same_paths {
        inv_ai_len
    } else {
        1.0 / state.map.sent_path.total_length.max(1.0)
    };
    let same_paths = state.map.same_paths;
    let single_lane = state.map.single_lane;

    let mut ai_cnt = [0u32; TRACK_BUCKETS];
    let mut ai_lead = [0u32; TRACK_BUCKETS];
    let mut sent_cnt = [0u32; TRACK_BUCKETS];
    let mut sent_lead = [0u32; TRACK_BUCKETS];

    for b in &p.bloons {
        let inv_len = if single_lane {
            if same_paths || !b.is_sent {
                inv_ai_len
            } else {
                inv_sent_len
            }
        } else {
            1.0 / state.map.path_for_lane(b.is_sent, b.lane_idx).total_length.max(1.0)
        };
        let frac = (b.dist * inv_len).clamp(0.0, 0.9999);
        let idx = (frac * TRACK_BUCKETS as f32) as usize;
        let is_lead = (b.kind == BloonKind::Lead) as u32;
        if b.is_sent {
            sent_cnt[idx] += 1;
            sent_lead[idx] += is_lead;
        } else {
            ai_cnt[idx] += 1;
            ai_lead[idx] += is_lead;
        }
    }

    for idx in 0..TRACK_BUCKETS {
        let ac = ai_cnt[idx] as usize;
        let al = ai_lead[idx];
        out[idx] = if al == 0 {
            0
        } else {
            let inv_c = if ac < INV_COUNT_LUT.len() {
                INV_COUNT_LUT[ac]
            } else {
                1.0 / (ac as f32)
            };
            f32_to_bf16_rne((al as f32) * inv_c)
        };

        let sc = sent_cnt[idx] as usize;
        let sl = sent_lead[idx];
        out[TRACK_BUCKETS + idx] = if sl == 0 {
            0
        } else {
            let inv_c = if sc < INV_COUNT_LUT.len() {
                INV_COUNT_LUT[sc]
            } else {
                1.0 / (sc as f32)
            };
            f32_to_bf16_rne((sl as f32) * inv_c)
        };
    }
}

/// Writes all 64 per-bucket `lead_frac` floats into `out[..OBS_EXTRA_LEAD_FRAC_DIM]`:
///   `[0..16) self_ai, [16..32) self_sent, [32..48) opp_ai, [48..64) opp_sent`.
#[inline]
pub fn write_extra_lead_frac_tail(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_EXTRA_LEAD_FRAC_DIM);
    let half = 2 * TRACK_BUCKETS;
    write_player_lead_frac_pair(state, player_idx, &mut out[0..half]);
    write_player_lead_frac_pair(state, 1 - player_idx, &mut out[half..OBS_EXTRA_LEAD_FRAC_DIM]);
}

/// Direct bf16 version of `write_extra_lead_frac_tail` (bit-exact with `f32_slice_to_bf16`).
#[inline]
pub fn write_extra_lead_frac_tail_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= OBS_EXTRA_LEAD_FRAC_DIM);
    let half = 2 * TRACK_BUCKETS;
    write_player_lead_frac_pair_bf16(state, player_idx, &mut out[0..half]);
    write_player_lead_frac_pair_bf16(state, 1 - player_idx, &mut out[half..OBS_EXTRA_LEAD_FRAC_DIM]);
}

/// Writes the 8 100% live-screen-legal opponent & own economic summary scalars into `out[..OBS_EXTRA_ECON_DIM]`:
///   0: `opp_visible_farm_income_per_round / 5000.0`
///   1: `opp_visible_farm_sell_liquidity / 10000.0` (excludes hidden opponent bank_balance!)
///   2: `opp_farm_sold_last_3s / 5000.0`
///   3: `opp_farm_sold_last_10s / 10000.0`
///   4: `opp_visible_send_spend_last_6s / 5000.0`
///   5: `opp_cum_visible_eco_gain / 1000.0`
///   6: `own_farm_sell_liquidity / 10000.0` (includes own visible bank_balance)
///   7: `own_farm_income_per_round / 5000.0`
#[inline]
pub fn write_extra_econ_scalars(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_EXTRA_ECON_DIM);
    let me = &state.players[player_idx];
    let opp = &state.players[1 - player_idx];
    let tcfg = &state.config.towers;
    let now = state.time_s;

    let mut opp_farm_inc = 0.0_f32;
    let mut opp_farm_liq = 0.0_f32;
    for t in &opp.towers {
        if t.kind == TowerKind::BananaFarm {
            opp_farm_inc += t.farm_income_per_round(tcfg);
            opp_farm_liq += t.visible_sell_value(tcfg);
        }
    }

    let mut opp_sold_3s = 0.0_f32;
    let mut opp_sold_10s = 0.0_f32;
    for &(ts, sell_val) in &opp.farm_sells_history {
        let age = now - ts;
        if age >= -1e-4 && age <= 10.0 + 1e-4 {
            opp_sold_10s += sell_val;
            if age <= 3.0 + 1e-4 {
                opp_sold_3s += sell_val;
            }
        }
    }

    let mut opp_send_spend_6s = 0.0_f32;
    for &(ts, cost) in &me.sent_groups_history {
        let age = now - ts;
        if age >= -1e-4 && age <= 6.0 + 1e-4 {
            opp_send_spend_6s += cost;
        }
    }

    let mut own_farm_liq = 0.0_f32;
    let mut own_farm_inc = 0.0_f32;
    for t in &me.towers {
        if t.kind == TowerKind::BananaFarm {
            own_farm_liq += t.sell_value(tcfg);
            own_farm_inc += t.farm_income_per_round(tcfg);
        }
    }

    out[0] = (opp_farm_inc * (1.0 / 5000.0)).clamp(0.0, 10.0);
    out[1] = (opp_farm_liq * (1.0 / 10000.0)).clamp(0.0, 20.0);
    out[2] = (opp_sold_3s * (1.0 / 5000.0)).clamp(0.0, 20.0);
    out[3] = (opp_sold_10s * (1.0 / 10000.0)).clamp(0.0, 20.0);
    out[4] = (opp_send_spend_6s * (1.0 / 5000.0)).clamp(0.0, 20.0);
    out[5] = (me.cum_visible_eco_gain * (1.0 / 1000.0)).clamp(-5.0, 10.0);
    out[6] = (own_farm_liq * (1.0 / 10000.0)).clamp(0.0, 20.0);
    out[7] = (own_farm_inc * (1.0 / 5000.0)).clamp(0.0, 10.0);
}

/// Direct bf16 writer for the 8 screen-legal economic summary scalars (bit-exact with `f32_slice_to_bf16`).
#[inline]
pub fn write_extra_econ_scalars_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= OBS_EXTRA_ECON_DIM);
    let mut tmp = [0.0_f32; OBS_EXTRA_ECON_DIM];
    write_extra_econ_scalars(state, player_idx, &mut tmp);
    f32_slice_to_bf16(&tmp, &mut out[..OBS_EXTRA_ECON_DIM]);
}

/// Writes the full 72-dim screen-legal extra observation tail (`64 lead_frac + 8 econ scalars`) into `out[..OBS_EXTRA_DIM]`.
#[inline]
pub fn write_extra_obs_tail(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_EXTRA_DIM);
    write_extra_lead_frac_tail(state, player_idx, &mut out[..OBS_EXTRA_LEAD_FRAC_DIM]);
    write_extra_econ_scalars(state, player_idx, &mut out[OBS_EXTRA_LEAD_FRAC_DIM..OBS_EXTRA_DIM]);
}

/// Direct bf16 writer for the full 72-dim screen-legal extra observation tail.
#[inline]
pub fn write_extra_obs_tail_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= OBS_EXTRA_DIM);
    write_extra_lead_frac_tail_bf16(state, player_idx, &mut out[..OBS_EXTRA_LEAD_FRAC_DIM]);
    write_extra_econ_scalars_bf16(state, player_idx, &mut out[OBS_EXTRA_LEAD_FRAC_DIM..OBS_EXTRA_DIM]);
}

/// Writes the 13-dim per-player V5 extra combat/ability/send signals for `player_idx` into `out[..13]`.
/// Layout:
///   [incoming_sends_count/8, incoming_sends_rbe_log/10, has_incoming_moab, has_incoming_camo,
///    has_incoming_lead, tower_boost_rem_s/15, bloon_boost_rem_s/15, smfc_active_rem_s/15,
///    min_ability_cd_norm, ace_vel_x_mean, ace_vel_y_mean, sent_has_lead_or_camo, cap_summary]
#[inline]
pub fn write_v5_player_combat_tail(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= V5_COMBAT_PLAYER_DIM);
    let p = &state.players[player_idx];
    let rbe_lut = &state.config.bloons.rbe;
    let is_moab_lut = &state.config.bloons.is_moab;

    let mut inc_rbe = 0.0_f32;
    let mut inc_moab = false;
    let mut inc_camo = false;
    let mut inc_lead = false;
    for s in &p.incoming_sends {
        let k = s.bloon as usize;
        inc_rbe += (s.remaining as f32) * (rbe_lut[k] as f32);
        if is_moab_lut[k] {
            inc_moab = true;
        }
        if s.camo {
            inc_camo = true;
        }
        if s.bloon == BloonKind::Lead {
            inc_lead = true;
        }
    }

    let mut max_smfc = 0.0_f32;
    let mut min_ab_cd = f32::INFINITY;
    let mut ace_vx = 0.0_f32;
    let mut ace_vy = 0.0_f32;
    let mut ace_cnt = 0u32;
    let mut cap_mask = 0u8;

    for t in &p.towers {
        if t.smfc_remaining_s > max_smfc {
            max_smfc = t.smfc_remaining_s;
        }
        if t.has_activated_ability() && t.ability_cooldown < min_ab_cd {
            min_ab_cd = t.ability_cooldown;
        }
        if t.kind == TowerKind::MonkeyAce {
            ace_vx += t.plane_dx;
            ace_vy += t.plane_dy;
            ace_cnt += 1;
        }
        let tags = t.capability_tags();
        for bit in 0..5 {
            if tags[bit] > 0.5 {
                cap_mask |= 1u8 << bit;
            }
        }
    }

    let mut sent_lead_or_camo = false;
    for b in &p.bloons {
        if b.is_sent && (b.camo || b.kind == BloonKind::Lead) {
            sent_lead_or_camo = true;
            break;
        }
    }

    let inv_ace = if ace_cnt > 0 { 1.0 / (ace_cnt as f32) } else { 0.0 };
    out[0] = (p.incoming_sends.len() as f32 * (1.0 / 8.0)).clamp(0.0, 1.5);
    out[1] = fast_ln(inc_rbe + 1.0) * 0.1;
    out[2] = if inc_moab { 1.0 } else { 0.0 };
    out[3] = if inc_camo { 1.0 } else { 0.0 };
    out[4] = if inc_lead { 1.0 } else { 0.0 };
    out[5] = (p.tower_boost_active_s * (1.0 / 15.0)).clamp(0.0, 1.0);
    out[6] = (p.bloon_boost_active_s * (1.0 / 15.0)).clamp(0.0, 1.0);
    out[7] = (max_smfc * (1.0 / 15.0)).clamp(0.0, 1.0);
    out[8] = if min_ab_cd.is_finite() {
        (min_ab_cd * (1.0 / 50.0)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    out[9] = (ace_vx * inv_ace).clamp(-1.0, 1.0);
    out[10] = (ace_vy * inv_ace).clamp(-1.0, 1.0);
    out[11] = if sent_lead_or_camo { 1.0 } else { 0.0 };
    out[12] = (cap_mask.count_ones() as f32) * 0.2;
}

/// Writes the 13-dim per-player V5 combat tail directly into bf16 (`u16`).
#[inline]
pub fn write_v5_player_combat_tail_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= V5_COMBAT_PLAYER_DIM);
    let mut tmp = [0.0_f32; V5_COMBAT_PLAYER_DIM];
    write_v5_player_combat_tail(state, player_idx, &mut tmp);
    f32_slice_to_bf16(&tmp, &mut out[..V5_COMBAT_PLAYER_DIM]);
}
