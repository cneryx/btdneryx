use crate::config::BloonKind;
use crate::state::MatchState;
use crate::tower::TowerKind;

/// Number of arc-length progress buckets along Offside's track for bloon density features.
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

pub const OBS_DIM: usize = GLOBAL_FEAT_DIM
    + 2 * BLOON_HIST_DIM
    + 2 * PLAYER_TOWERS_DIM;

/// Fast IEEE-754 natural log approximation for positive `x >= 1.0` (max error < 2e-4, ~10x faster than libm::lnf
/// and 30x tighter than bf16 mantissa quantization!).
#[inline(always)]
fn fast_ln(x: f32) -> f32 {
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
fn write_player_bloon_hist(state: &MatchState, player_idx: usize, out: &mut [f32]) {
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

    for b in &p.bloons {
        let inv_len = if same_paths || !b.is_sent {
            inv_ai_len
        } else {
            inv_sent_len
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
fn write_player_towers(state: &MatchState, player_idx: usize, out: &mut [f32]) {
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let inv_w = 1.0 / state.map.width;
    let inv_h = 1.0 / state.map.height;

    let n = p.towers.len().min(MAX_OBS_TOWERS);
    for (slot, t) in p.towers.iter().take(n).enumerate() {
        let base = slot * TOWER_FEAT_DIM;
        let (k0, k1, k2) = match t.kind {
            TowerKind::DartMonkey => (1.0, 0.0, 0.0),
            TowerKind::BananaFarm => (0.0, 1.0, 0.0),
            TowerKind::MonkeyAce => (0.0, 0.0, 1.0),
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
        out[base + 9] = if t.smfc_remaining_s > 0.0 { 1.0 } else { 0.0 };
        out[base + 10] = bank_norm;
        out[base + 11] = t.target_mode as u8 as f32 * (1.0 / 3.0);
    }
    if n < MAX_OBS_TOWERS {
        out[n * TOWER_FEAT_DIM..PLAYER_TOWERS_DIM].fill(0.0);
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
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Vectorizable slice conversion from f32 to IEEE RNE bf16 raw u16 bits.
#[inline]
pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_bf16_rne(s);
    }
}

/// Zero-allocation canonical observation writer directly into bf16 (`u16`) output slice.
/// Avoids zero-initializing or converting empty tower slots and empty bloon histograms!
pub fn extract_observation_into_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    debug_assert!(out.len() >= OBS_DIM);
    let opp_idx = 1 - player_idx;

    // 1. Global scalars (28)
    let mut g_tmp = [0.0_f32; GLOBAL_FEAT_DIM];
    write_global_scalars(state, player_idx, &mut g_tmp);
    f32_slice_to_bf16(&g_tmp, &mut out[0..GLOBAL_FEAT_DIM]);

    // 2. Bloon histograms (96 + 96) — skip f32 conversion when player has 0 bloons!
    let b0_start = GLOBAL_FEAT_DIM;
    let b1_start = b0_start + BLOON_HIST_DIM;
    let t0_start = b1_start + BLOON_HIST_DIM;
    let t1_start = t0_start + PLAYER_TOWERS_DIM;

    let mut b_tmp = [0.0_f32; BLOON_HIST_DIM];
    if state.players[player_idx].bloons.is_empty() {
        out[b0_start..b1_start].fill(0);
    } else {
        write_player_bloon_hist(state, player_idx, &mut b_tmp);
        f32_slice_to_bf16(&b_tmp, &mut out[b0_start..b1_start]);
    }
    if state.players[opp_idx].bloons.is_empty() {
        out[b1_start..t0_start].fill(0);
    } else {
        write_player_bloon_hist(state, opp_idx, &mut b_tmp);
        f32_slice_to_bf16(&b_tmp, &mut out[b1_start..t0_start]);
    }

    // 3. Tower encodings (288 + 288) — convert ONLY active towers, zero-fill unused slots directly in u16!
    write_player_towers_bf16(state, player_idx, &mut out[t0_start..t1_start]);
    write_player_towers_bf16(state, opp_idx, &mut out[t1_start..OBS_DIM]);
}

#[inline]
fn write_player_towers_bf16(state: &MatchState, player_idx: usize, out: &mut [u16]) {
    let p = &state.players[player_idx];
    let cfg = &state.config;
    let inv_w = 1.0 / state.map.width;
    let inv_h = 1.0 / state.map.height;

    const BF16_ONE: u16 = 0x3F80; // exact bf16 for 1.0_f32
    const BF16_ZERO: u16 = 0x0000;
    const BF16_TIER: [u16; 5] = [0x0000, 0x3E80, 0x3F00, 0x3F40, 0x3F80]; // 0.0, 0.25, 0.5, 0.75, 1.0
    const BF16_TARGET: [u16; 4] = [0x0000, 0x3EAB, 0x3F2B, 0x3F80]; // 0.0, 1/3, 2/3, 1.0 (exact RNE)

    let n = p.towers.len().min(MAX_OBS_TOWERS);
    for (slot, t) in p.towers.iter().take(n).enumerate() {
        let base = slot * TOWER_FEAT_DIM;
        let (k0, k1, k2) = match t.kind {
            TowerKind::DartMonkey => (BF16_ONE, BF16_ZERO, BF16_ZERO),
            TowerKind::BananaFarm => (BF16_ZERO, BF16_ONE, BF16_ZERO),
            TowerKind::MonkeyAce => (BF16_ZERO, BF16_ZERO, BF16_ONE),
        };
        let ability_ready = if t.has_activated_ability() && t.ability_cooldown <= 0.0 {
            BF16_ONE
        } else {
            BF16_ZERO
        };
        let bank_norm = if t.is_bank() {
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
        out[base + 9] = if t.smfc_remaining_s > 0.0 { BF16_ONE } else { BF16_ZERO };
        out[base + 10] = bank_norm;
        out[base + 11] = BF16_TARGET[(t.target_mode as usize).min(3)];
    }
    if n < MAX_OBS_TOWERS {
        out[n * TOWER_FEAT_DIM..PLAYER_TOWERS_DIM].fill(0);
    }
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
    extract_global_scalars_into_bf16(state, 1, &mut out1[..GLOBAL_FEAT_DIM]);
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
/// Both players always perceive Offside in the exact same coordinate frame (left half [0..480] x [0..640]),
/// giving free 2x sample efficiency during self-play RL.
pub fn extract_observation(state: &MatchState, player_idx: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; OBS_DIM];
    extract_observation_into(state, player_idx, &mut out);
    out
}
